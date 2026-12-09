const crypto = require("crypto");

const PROJECT_ID = (process.env.REACTOR_PROJECT_ID || "").trim();
const ACCOUNT_ID = (process.env.REACTOR_ACCOUNT_ID || "").trim();
const MODEL_NAME = (process.env.REACTOR_MODEL_NAME || "").trim();
const API_BASE = (process.env.REACTOR_API_BASE || "https://api.reactor.inc").trim().replace(/\/$/, "");

const K_ORDER = "mkds:q:order";
const K_SEEN = "mkds:q:seen";
const K_GRANTS = "mkds:q:grants";
const K_GRANTS_LOCAL = "mkds:q:grants:local";
const K_LOCAL_NODE = "mkds:local:node";
const STALE_MS = 18000;
const GRANT_MS = 12000;
const LOCAL_MAX_AGE_MS = 20000;
const ALLOWED_LOCAL_WS_RE = /^wss:\/\/[a-z0-9-]+\.trycloudflare\.com\/ws$/i;

let reactorCache = { at: 0, data: null };

function getRedisCreds() {
  const url = (process.env.KV_REST_API_URL || process.env.UPSTASH_REDIS_REST_URL || "").trim().replace(/\/$/, "");
  const token = (process.env.KV_REST_API_TOKEN || process.env.UPSTASH_REDIS_REST_TOKEN || "").trim();
  return url && token ? { url, token } : null;
}

async function redisPipeline(commands) {
  const creds = getRedisCreds();
  if (!creds) return null;
  const res = await fetch(`${creds.url}/pipeline`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${creds.token}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify(commands),
  });
  if (!res.ok) {
    throw new Error(`Upstash pipeline HTTP ${res.status}`);
  }
  const items = await res.json();
  if (!Array.isArray(items)) return null;
  return items.map(item => (item && item.error ? null : item.result));
}

function parseLocalNode(raw, now = Date.now()) {
  const secret = (process.env.LOCAL_GPU_SECRET || "").trim();
  if (!raw || !secret) return null;
  try {
    const obj = typeof raw === "string" ? JSON.parse(raw) : raw;
    if (!obj || typeof obj !== "object") return null;
    const wsUrl = String(obj.wsUrl || "");
    const capacity = Number(obj.capacity || 0);
    const active = Math.max(0, Number(obj.active || 0));
    const updatedAt = Number(obj.updatedAt || 0);
    if (!ALLOWED_LOCAL_WS_RE.test(wsUrl)) return null;
    if (capacity < 1 || capacity > 32) return null;
    if (!updatedAt || now - updatedAt > LOCAL_MAX_AGE_MS) return null;
    const clampedActive = Math.min(capacity, active);
    return {
      active: clampedActive,
      capacity,
      headroom: Math.max(0, capacity - clampedActive),
      wsUrl,
    };
  } catch (e) {
    return null;
  }
}

function signLocalToken(ticketId) {
  const secret = (process.env.LOCAL_GPU_SECRET || "").trim();
  if (!secret) return null;
  const base = String(ticketId || "t").replace(/[^a-zA-Z0-9_-]/g, "").slice(0, 44);
  const jti = `${base}_${crypto.randomBytes(4).toString("hex")}`;
  const exp = Math.floor(Date.now() / 1000) + 25;
  const sig = crypto.createHmac("sha256", secret).update(`${jti}.${exp}`).digest("hex");
  return `${jti}.${exp}.${sig}`;
}

async function getReactorCapacity(maxAgeMs = 2500) {
  const now = Date.now();
  if (reactorCache.data && now - reactorCache.at < maxAgeMs) {
    return reactorCache.data;
  }

  const apiKey = (process.env.REACTOR_API_KEY || "").trim();
  if (!apiKey || !PROJECT_ID || !ACCOUNT_ID || !MODEL_NAME) {
    throw new Error("REACTOR_API_KEY, REACTOR_PROJECT_ID, REACTOR_ACCOUNT_ID, and REACTOR_MODEL_NAME must be configured");
  }

  const headers = { Authorization: `Bearer ${apiKey}` };
  const [envRes, sessRes] = await Promise.all([
    fetch(`${API_BASE}/projects/${PROJECT_ID}/environments/production/status`, { headers }),
    fetch(
      `${API_BASE}/accounts/${ACCOUNT_ID}/sessions?status=active&model=${encodeURIComponent(MODEL_NAME)}&limit=100`,
      { headers },
    ),
  ]);

  let gpuCapacity = 0;
  let fallbackGpuCapacity = 0;
  let slotInSession = 0;
  let slotReady = 0;
  if (envRes.ok) {
    const env = await envRes.json();
    for (const region of env.regions || []) {
      const revs = Array.isArray(region.revisions) ? region.revisions : [region];
      for (const rev of revs) {
        const slots = rev && rev.summary && rev.summary.slots;
        if (!slots) continue;
        const inSess = Number(slots.in_session || 0);
        const ready = Number(slots.ready || 0);
        if (rev.state === "superseded" || rev.state === "stopped") {
          fallbackGpuCapacity += inSess + ready;
          continue;
        }
        slotInSession += inSess;
        slotReady += ready;
      }
    }
    gpuCapacity = slotInSession + slotReady || fallbackGpuCapacity;
  }

  let runningCount = slotInSession;
  if (sessRes.ok) {
    const sdata = await sessRes.json();
    const sessions = Array.isArray(sdata.sessions) ? sdata.sessions : [];
    runningCount = 0;
    for (const s of sessions) {
      const st = String(s.state || "").toUpperCase();
      if (!st.includes("WAIT") && !st.includes("PEND") && !st.includes("QUEUE")) {
        runningCount++;
      }
    }
  }

  const envLimit = Number(process.env.REACTOR_CONCURRENT_LIMIT || 0);
  const rawCap = gpuCapacity > 0 ? gpuCapacity : 14;
  const capacity = envLimit > 0 ? Math.min(rawCap, envLimit) : rawCap;
  const active = Math.min(capacity, runningCount);
  const headroom = Math.max(0, capacity - active);

  const data = { active, capacity, gpu_slots: rawCap, headroom };
  reactorCache = { at: now, data };
  return data;
}

async function getRedisSnapshot() {
  const now = Date.now();
  try {
    const res = await redisPipeline([
      ["ZCOUNT", K_SEEN, String(now - STALE_MS), "+inf"],
      ["ZCOUNT", K_GRANTS, String(now), "+inf"],
      ["ZCOUNT", K_GRANTS_LOCAL, String(now), "+inf"],
      ["GET", K_LOCAL_NODE],
    ]);
    if (!res) return { queued: 0, local: null };
    const seen = Number(res[0] || 0);
    const grants = Number(res[1] || 0) + Number(res[2] || 0);
    const local = parseLocalNode(res[3], now);
    return { queued: Math.max(0, seen - grants), local };
  } catch (e) {
    return { queued: 0, local: null };
  }
}

module.exports = {
  MODEL_NAME,
  API_BASE,
  K_ORDER,
  K_SEEN,
  K_GRANTS,
  K_GRANTS_LOCAL,
  K_LOCAL_NODE,
  STALE_MS,
  GRANT_MS,
  getRedisCreds,
  redisPipeline,
  parseLocalNode,
  signLocalToken,
  getReactorCapacity,
  getRedisSnapshot,
};
