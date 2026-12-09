"""Generating video with the world model, one frame at a time.

Flow matching in one paragraph
------------------------------
We define a straight line between a clean latent x0 (t=0) and pure Gaussian noise
eps (t=1):  x_t = (1 - t) * x0 + t * eps.  Moving along that line, the velocity is
constant: dx/dt = eps - x0. The model is trained to predict that velocity from x_t.
To *generate*, start at pure noise (t=1) and walk backwards to t=0 in small steps,
each time asking the model which way to go:  x <- x + (t_next - t_now) * v.
That's the Euler method for solving an ODE; more steps = more accurate, but slower.

Guidance in one paragraph
-------------------------
Because training sometimes hides the keys (action dropout), the model can make two
predictions for the same frame: one that sees your keys (v_keys) and one that doesn't
(v_blind). Their difference is "what the keys change". Guidance exaggerates it:
    v = v_blind + guidance * (v_keys - v_blind)
guidance = 1 is the plain prediction; 2-4 makes the keys matter more (turn harder,
respond sooner), at the cost of a second model call per step. Too high looks unnatural.
"""
import torch


@torch.no_grad()
def generate(model, context, actions, n_frames, steps=10, context_noise=0.1, window=None, generator=None,
             guidance=1.0, cache=True, kart=None):
    """Autoregressively generate `n_frames` new latent frames.

    context:  (B, Kc, C, H, W) real (normalized) latents to start from
    actions:  (B, Kc + n_frames, 8) keys that produced each frame, context included
    window:   how many frames the model sees at once (defaults to model.max_frames)
    context_noise: the noise level applied to past frames. Generated frames are never
        perfect; lightly noising the past hides small errors from the model so they don't
        snowball. This is the main defense against rollouts "collapsing". The model knows
        the past is noisy because we pass that noise level in, and training with
        per-frame noise levels (diffusion forcing) taught it to handle exactly this.
    guidance: strength of the keys (see above). 1 = no guidance.
    kart:     optional (B,) kart index, for models conditioned on the kart
    cache: run the past frames once per new frame instead of once per denoising step
        (model.prefill / model.step_cached). Same frames, several times faster.

    Returns (B, Kc + n_frames, C, H, W): the context followed by the generated frames.
    """
    window = window or model.max_frames
    frames = list(context.unbind(1))
    B, device = context.shape[0], context.device
    ts = torch.linspace(1.0, 0.0, steps + 1, device=device)  # noise levels to step through
    # With guidance, run the batch twice in one call: first half sees the keys, second doesn't.
    drop = torch.arange(2 * B, device=device) >= B if guidance != 1.0 else None
    kart2 = kart.repeat(2) if kart is not None and drop is not None else None

    for _ in range(n_frames):
        past = torch.stack(frames[-(window - 1):], dim=1)   # leave room for the new frame
        k = past.shape[1]
        n_seen = len(frames)                                 # index of the frame being made
        acts = actions[:, n_seen - k:n_seen + 1]             # keys for the past frames + the new one
        noise = torch.randn(past.shape, device=device, generator=generator)
        past_noisy = (1 - context_noise) * past + context_noise * noise
        x = torch.randn(past[:, :1].shape, device=device, generator=generator)  # new frame = pure noise
        t_past = torch.full((B, k), context_noise, device=device)
        if cache:
            # The past is the same at every denoising step, so encode it once.
            if drop is None:
                kv = model.prefill(past_noisy, t_past, acts[:, :k], kart=kart)
            else:
                kv = model.prefill(past_noisy.repeat(2, 1, 1, 1, 1), t_past.repeat(2, 1), acts[:, :k].repeat(2, 1, 1),
                                   drop_actions=drop, kart=kart2)
            for i in range(steps):
                t_new = ts[i].expand(B, 1)
                if drop is None:
                    v = model.step_cached(x, t_new, acts[:, k:], kv, kart=kart)
                else:
                    v_keys, v_blind = model.step_cached(x.repeat(2, 1, 1, 1, 1), t_new.repeat(2, 1), acts[:, k:].repeat(2, 1, 1),
                                                        kv, drop_actions=drop, kart=kart2).chunk(2)
                    v = v_blind + guidance * (v_keys - v_blind)
                x = x + (ts[i + 1] - ts[i]) * v
            frames.append(x[:, 0])
            continue
        for i in range(steps):
            t = torch.cat([t_past, ts[i].expand(B, 1)], dim=1)
            z = torch.cat([past_noisy, x], dim=1)
            if drop is None:
                v = model(z, t, acts, kart=kart)[:, -1:]
            else:
                v_keys, v_blind = model(z.repeat(2, 1, 1, 1, 1), t.repeat(2, 1), acts.repeat(2, 1, 1),
                                        drop_actions=drop, kart=kart2)[:, -1:].chunk(2)
                v = v_blind + guidance * (v_keys - v_blind)
            x = x + (ts[i + 1] - ts[i]) * v                  # one Euler step toward t=0
        frames.append(x[:, 0])
    return torch.stack(frames, dim=1)
