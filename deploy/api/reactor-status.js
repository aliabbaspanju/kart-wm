const { getReactorCapacity, getRedisSnapshot } = require("./_reactor");

let cache = { at: 0, data: null };

module.exports = async function handler(req, res) {
  if (req.method !== "GET") {
    res.setHeader("Allow", "GET");
    return res.status(405).json({ error: "Method not allowed" });
  }

  const now = Date.now();
  if (cache.data && now - cache.at < 3000) {
    res.setHeader("Cache-Control", "public, s-maxage=3, stale-while-revalidate=5");
    return res.status(200).json(cache.data);
  }

  try {
    const [reactor, snap] = await Promise.all([
      getReactorCapacity(2500),
      getRedisSnapshot(),
    ]);
    const local = snap.local;
    const active = reactor.active + (local ? local.active : 0);
    const capacity = reactor.capacity + (local ? local.capacity : 0);
    const headroom = reactor.headroom + (local ? local.headroom : 0);
    const payload = {
      active,
      capacity,
      gpu_slots: reactor.gpu_slots + (local ? local.capacity : 0),
      headroom,
      queued: snap.queued,
      local_online: !!local,
    };
    cache = { at: now, data: payload };
    res.setHeader("Cache-Control", "public, s-maxage=3, stale-while-revalidate=5");
    return res.status(200).json(payload);
  } catch (err) {
    return res.status(502).json({ error: "Failed to reach Reactor API" });
  }
};
