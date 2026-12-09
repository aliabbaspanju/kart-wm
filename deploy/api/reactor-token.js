const { MODEL_NAME, API_BASE } = require("./_reactor");

const TOKEN_LIFETIME_SECONDS = 60 * 60;
const MAX_SESSIONS = 10;
const MAX_SESSION_DURATION_SECONDS = 5 * 60;
const CACHE_SKEW_SECONDS = 60;

module.exports = async function handler(req, res) {
  if (req.method !== "GET" && req.method !== "POST") {
    res.setHeader("Allow", "GET, POST");
    return res.status(405).json({ error: "Method not allowed" });
  }

  const apiKey = (process.env.REACTOR_API_KEY || "").trim();
  if (!apiKey || !MODEL_NAME) {
    return res.status(500).json({ error: "REACTOR_API_KEY and REACTOR_MODEL_NAME must be configured" });
  }

  try {
    const upstream = await fetch(`${API_BASE}/tokens`, {
      method: "POST",
      headers: {
        Authorization: `Bearer ${apiKey}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        expires_after: TOKEN_LIFETIME_SECONDS,
        authorization_details: [
          {
            type: "session",
            resources: { models: { match: [MODEL_NAME] } },
            constraints: {
              max_sessions: MAX_SESSIONS,
              max_session_duration_seconds: MAX_SESSION_DURATION_SECONDS,
            },
          },
        ],
      }),
    });

    if (!upstream.ok) {
      const detail = await upstream.text().catch(() => "");
      return res.status(502).json({
        error: `Reactor rejected token request (${upstream.status}) ${detail}`.trim(),
      });
    }

    const { jwt, expires_at } = await upstream.json();
    const maxAge = Math.max(0, expires_at - Math.floor(Date.now() / 1000) - CACHE_SKEW_SECONDS);
    res.setHeader("Cache-Control", `private, max-age=${maxAge}`);
    return res.status(200).json({ jwt, expires_at });
  } catch (err) {
    return res.status(502).json({ error: "Failed to reach Reactor API" });
  }
};
