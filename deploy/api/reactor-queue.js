const {
  K_ORDER,
  K_SEEN,
  K_GRANTS,
  K_GRANTS_LOCAL,
  K_LOCAL_NODE,
  STALE_MS,
  GRANT_MS,
  redisPipeline,
  parseLocalNode,
  signLocalToken,
  getReactorCapacity,
} = require("./_reactor");

const VALID_ID = /^[a-zA-Z0-9_-]{8,64}$/;

function parseBody(req) {
  if (req.body && typeof req.body === "object") return req.body;
  if (typeof req.body === "string") {
    try { return JSON.parse(req.body); } catch (e) { return {}; }
  }
  return {};
}

module.exports = async function handler(req, res) {
  res.setHeader("Cache-Control", "no-store");
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    return res.status(405).json({ error: "Method not allowed" });
  }

  const body = parseBody(req);
  const action = String(body.action || "poll");
  const id = String(body.id || "");
  if (!VALID_ID.test(id)) {
    return res.status(400).json({ error: "Invalid ticket id" });
  }

  try {
    if (action === "leave") {
      await redisPipeline([
        ["ZREM", K_ORDER, id],
        ["ZREM", K_SEEN, id],
        ["ZREM", K_GRANTS, id],
        ["ZREM", K_GRANTS_LOCAL, id],
      ]).catch(() => {});
      return res.status(200).json({ ok: true });
    }

    const now = Date.now();
    if (action === "release") {
      await redisPipeline([
        ["ZREM", K_GRANTS, id],
        ["ZREM", K_GRANTS_LOCAL, id],
        ["ZADD", K_ORDER, "NX", String(now), id],
        ["ZADD", K_SEEN, String(now), id],
      ]).catch(() => {});
      return res.status(200).json({ ok: true });
    }

    const [reactor, pipe1] = await Promise.all([
      getReactorCapacity(2000),
      redisPipeline([
        ["ZRANGEBYSCORE", K_SEEN, "-inf", String(now - STALE_MS)],
        ["ZREMRANGEBYSCORE", K_GRANTS, "-inf", String(now)],
        ["ZREMRANGEBYSCORE", K_GRANTS_LOCAL, "-inf", String(now)],
        ["ZADD", K_ORDER, "NX", String(now), id],
        ["ZADD", K_SEEN, String(now), id],
        ["ZRANK", K_ORDER, id],
        ["ZCARD", K_ORDER],
        ["ZCARD", K_GRANTS],
        ["ZCARD", K_GRANTS_LOCAL],
        ["ZSCORE", K_GRANTS, id],
        ["ZSCORE", K_GRANTS_LOCAL, id],
        ["GET", K_LOCAL_NODE],
      ]).catch(() => null),
    ]);

    if (!pipe1) {
      return res.status(200).json({
        admit: reactor.headroom > 0,
        backend: "reactor",
        position: null,
        total: 0,
        queued: 0,
        ...reactor,
        redis: false,
      });
    }

    const expired = Array.isArray(pipe1[0]) ? pipe1[0] : [];
    let rank = pipe1[5] !== null && pipe1[5] !== undefined ? Number(pipe1[5]) : null;
    let total = Number(pipe1[6] || 0);
    let reactorGrants = Number(pipe1[7] || 0);
    let localGrants = Number(pipe1[8] || 0);
    const myReactorGrant = pipe1[9] !== null && pipe1[9] !== undefined ? Number(pipe1[9]) : 0;
    const myLocalGrant = pipe1[10] !== null && pipe1[10] !== undefined ? Number(pipe1[10]) : 0;
    const local = parseLocalNode(pipe1[11], now);

    if (expired.length > 0) {
      const pipe2 = await redisPipeline([
        ["ZREM", K_ORDER, ...expired],
        ["ZREM", K_SEEN, ...expired],
        ["ZREM", K_GRANTS, ...expired],
        ["ZREM", K_GRANTS_LOCAL, ...expired],
        ["ZRANK", K_ORDER, id],
        ["ZCARD", K_ORDER],
        ["ZCARD", K_GRANTS],
        ["ZCARD", K_GRANTS_LOCAL],
      ]).catch(() => null);
      if (pipe2) {
        rank = pipe2[4] !== null && pipe2[4] !== undefined ? Number(pipe2[4]) : rank;
        total = Number(pipe2[5] || 0);
        reactorGrants = Number(pipe2[6] || 0);
        localGrants = Number(pipe2[7] || 0);
      }
    }

    const active = reactor.active + (local ? local.active : 0);
    const capacity = reactor.capacity + (local ? local.capacity : 0);
    const gpu_slots = reactor.gpu_slots + (local ? local.capacity : 0);
    const headroom = reactor.headroom + (local ? local.headroom : 0);
    const totalGrants = reactorGrants + localGrants;

    const hasReactorGrant = myReactorGrant > now;
    const hasLocalGrant = myLocalGrant > now && !!local;

    let admit = false;
    let backend = null;
    let wsUrl = null;
    let token = null;

    const supportsLocal = body.supportsLocal === true;
    const reactorAvail = Math.max(0, reactor.headroom - reactorGrants);
    const localAvail = local ? Math.max(0, local.headroom - localGrants) : 0;

    if (hasReactorGrant) {
      admit = true;
      backend = "reactor";
    } else if (hasLocalGrant && supportsLocal) {
      const signed = signLocalToken(id);
      if (signed) {
        admit = true;
        backend = "local";
        wsUrl = local.wsUrl;
        token = signed;
      }
    } else if (rank !== null) {
      // Prefer Reactor first (home GPU stays idle off-peak); overflow seamlessly to local RTX 6000 Ada.
      if (reactorAvail > 0 && rank < reactor.headroom && totalGrants < headroom) {
        await redisPipeline([["ZADD", K_GRANTS, String(now + GRANT_MS), id]]).catch(() => {});
        reactorGrants += 1;
        admit = true;
        backend = "reactor";
      } else if (supportsLocal && local && localAvail > 0) {
        const signed = signLocalToken(id);
        if (signed) {
          await redisPipeline([["ZADD", K_GRANTS_LOCAL, String(now + GRANT_MS), id]]).catch(() => {});
          localGrants += 1;
          admit = true;
          backend = "local";
          wsUrl = local.wsUrl;
          token = signed;
        }
      }
    }

    const position = rank !== null ? rank + 1 : 1;
    const waitingTotal = Math.max(0, total - (reactorGrants + localGrants));
    return res.status(200).json({
      admit,
      backend,
      wsUrl,
      token,
      position: admit ? 0 : position,
      total: admit ? waitingTotal : Math.max(position, total),
      queued: waitingTotal,
      active,
      capacity,
      gpu_slots,
      headroom,
      local_online: !!local,
      redis: true,
    });
  } catch (err) {
    return res.status(502).json({ error: "Failed to check Reactor queue" });
  }
};
