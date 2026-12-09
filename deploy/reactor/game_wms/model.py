"""The world model: a causal latent Diffusion Transformer (DiT).

Big picture
-----------
The model sees a short clip of K video frames (as VAE latents) plus the keys that were
pressed before each frame. Every frame has been corrupted with its *own* amount of
noise, and the model's job is to predict, for every frame, the direction that removes
that noise. This trick is called *diffusion forcing*:

  * During training, noise levels are random per frame, so the model learns to clean up
    any frame given past frames that may themselves be clean, a bit noisy, or very noisy.
  * When playing, past frames are (almost) clean and only the newest frame starts as pure
    noise. The model denoises it step by step, conditioned on the past and on your keys.
    That new frame then becomes part of the past for the next one.

Shapes used throughout (B = batch, K = frames per clip):
    latents  (B, K, C, H, W)   C=16 channels, H=W=16 for our FLUX latents
    t        (B, K)            noise level per frame: 0 = clean, 1 = pure noise
    actions  (B, K, 8)         keys (0/1) that produced each frame

How a transformer sees images
-----------------------------
Transformers work on sequences of vectors ("tokens"). We cut each 16x16 latent into
2x2 patches, giving an 8x8 grid = 64 tokens per frame. A clip of K frames becomes a
sequence of K*64 tokens. Each token is projected to a vector of size `dim` and refined
by a stack of transformer blocks. At the end every token is projected back into its
2x2 patch, and the patches are stitched back into latents.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# Model sizes. "tiny" is for quickly checking the pipeline works (it should be able to
# memorize one episode); "base" is the first real model.
PRESETS = {
    "tiny": dict(dim=384, depth=8, heads=6),    # ~22M parameters
    "base": dict(dim=768, depth=12, heads=12),  # ~130M parameters
}


def modulate(x, shift, scale):
    """Adaptive LayerNorm ("adaLN"): instead of a fixed scale/shift after normalizing, use
    a scale/shift computed from the conditioning (noise level + keys) of each frame. This
    is how the noise level and the keys steer the whole network."""
    return x * (1 + scale) + shift


class TimestepEmbedding(nn.Module):
    """Turn a noise level t in [0, 1] into a vector the network can use.

    A single number is hard for a network to use well, so we first expand it into many
    sine/cosine waves of different frequencies (the same idea as positional encodings in
    the original Transformer paper), then pass that through a small MLP."""

    def __init__(self, dim, freq_dim=256):
        super().__init__()
        self.freq_dim = freq_dim
        self.mlp = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, t):
        half = self.freq_dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
        args = (t.float() * 1000)[..., None] * freqs  # scale t up so the waves vary enough
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


class Attention(nn.Module):
    """Multi-head self-attention: every token looks at other tokens and pulls in
    information from the ones it finds relevant. A mask restricts which tokens each token
    may look at; we use it so frames can only see themselves and the past (see
    `block_causal_mask`)."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, dim * 3)
        # Normalizing queries and keys ("QK-norm") keeps attention scores from blowing up,
        # a common cause of training instability in transformers.
        self.q_norm = nn.RMSNorm(dim // heads)
        self.k_norm = nn.RMSNorm(dim // heads)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, mask, past=None, store=None):
        """past/store are only used when generating with a cache (see WorldModelDiT.prefill):
        store collects this layer's keys and values, past prepends earlier frames' ones."""
        shape = x.shape                                    # (B, K, T, D): K frames of T tokens
        x = x.flatten(1, 2)                                # one sequence of K*T tokens
        B, L, D = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        if store is not None:
            store.append((k, v))
        if past is not None:
            k, v = torch.cat([past[0], k], dim=2), torch.cat([past[1], v], dim=2)
        # PyTorch's fused attention kernel: softmax(q k^T / sqrt(d)) v, honoring the mask.
        x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(x.transpose(1, 2).reshape(B, L, D)).view(shape)


class DiTBlock(nn.Module):
    """One transformer block: attention (tokens talk to each other) followed by an MLP
    (each token is processed on its own). Both are wrapped with adaLN conditioning and a
    residual connection (x + f(x)), which lets very deep networks train stably."""

    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(approximate="tanh"), nn.Linear(hidden, dim))
        # From the conditioning vector, produce shift/scale/gate for attention and for the
        # MLP: 6 vectors in total.
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x, c, mask, past=None, store=None):
        # x: (B, K, T, D) tokens, T per frame; c: (B, K, D) conditioning, one per frame.
        # The 6 vectors are computed once per frame and broadcast (the [:, :, None]) to all
        # of that frame's tokens, rather than recomputed for every token: same result, a
        # lot less memory and compute.
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(c)[:, :, None].chunk(6, dim=-1)
        x = x + gate1 * self.attn(modulate(self.norm1(x), shift1, scale1), mask, past, store)
        x = x + gate2 * self.mlp(modulate(self.norm2(x), shift2, scale2))
        return x


class WorldModelDiT(nn.Module):
    def __init__(self, dim, depth, heads, latent_channels=16, latent_size=16, patch=2,
                 max_frames=32, n_actions=8, n_karts=0):
        super().__init__()
        self.patch = patch
        self.latent_channels = latent_channels
        self.grid = latent_size // patch           # 8 -> 8x8 patches per frame
        self.tokens_per_frame = self.grid ** 2     # 64
        patch_dim = latent_channels * patch * patch  # 16 * 2 * 2 = 64 numbers per patch

        # Tokens in, tokens out.
        self.patch_in = nn.Linear(patch_dim, dim)
        self.patch_out_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.patch_out_ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim))
        self.patch_out = nn.Linear(dim, patch_dim)

        # Position embeddings tell the model *where* a token is: which patch within the
        # frame (spatial) and which frame within the clip (temporal). Without them,
        # attention would treat the tokens as an unordered bag.
        self.pos_space = nn.Parameter(torch.zeros(1, 1, self.tokens_per_frame, dim))
        self.pos_time = nn.Parameter(torch.zeros(1, max_frames, 1, dim))

        # Conditioning: noise level and keys, one vector per frame, summed together.
        self.t_embed = TimestepEmbedding(dim)
        self.action_embed = nn.Sequential(nn.Linear(n_actions, dim), nn.SiLU(), nn.Linear(dim, dim))
        # A learned "keys unknown" vector, used instead of the action embedding when keys
        # are hidden (action dropout). It must be its own vector: all-zero keys already
        # mean "nothing pressed", which is a real action with real consequences.
        self.null_action = nn.Parameter(torch.zeros(dim))
        # Optional: which kart is driving (MKDS), one learned vector per kart added to every
        # frame's conditioning. The frames alone can't say once the kart is off screen.
        self.kart_embed = nn.Embedding(n_karts, dim) if n_karts else None

        self.blocks = nn.ModuleList(DiTBlock(dim, heads) for _ in range(depth))
        self.max_frames = max_frames
        self._init_weights()

    def _init_weights(self):
        def basic(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
        self.apply(basic)
        nn.init.normal_(self.pos_space, std=0.02)
        nn.init.normal_(self.pos_time, std=0.02)
        nn.init.normal_(self.null_action, std=0.02)
        if self.kart_embed is not None:
            nn.init.zeros_(self.kart_embed.weight)  # starts as "no kart", so loaded weights behave as before
        # "adaLN-Zero" (from the DiT paper): start every block's gates and the output layer
        # at zero, so the untrained network is close to the identity / outputs zero. This
        # makes the start of training much more stable.
        for blk in self.blocks:
            nn.init.zeros_(blk.ada[-1].weight)
            nn.init.zeros_(blk.ada[-1].bias)
        nn.init.zeros_(self.patch_out_ada[-1].weight)
        nn.init.zeros_(self.patch_out_ada[-1].bias)
        nn.init.zeros_(self.patch_out.weight)
        nn.init.zeros_(self.patch_out.bias)

    def patchify(self, z):
        """(B, K, C, H, W) latents -> (B, K, 64, C*p*p) tokens."""
        B, K, C, H, W = z.shape
        p, g = self.patch, self.grid
        z = z.view(B, K, C, g, p, g, p).permute(0, 1, 3, 5, 2, 4, 6)
        return z.reshape(B, K, g * g, C * p * p)

    def unpatchify(self, x):
        """(B, K, 64, C*p*p) tokens -> (B, K, C, H, W) latents."""
        B, K = x.shape[:2]
        p, g, C = self.patch, self.grid, self.latent_channels
        x = x.view(B, K, g, g, C, p, p).permute(0, 1, 4, 2, 5, 3, 6)
        return x.reshape(B, K, C, g * p, g * p)

    def block_causal_mask(self, K, device):
        """Which tokens may attend to which (True = allowed).

        Tokens attend to every token in their own frame (so a frame is seen as a whole)
        and to all tokens of *earlier* frames, never later ones. This is what makes the
        model usable one frame at a time when playing: the future simply isn't visible.

        For K=3 frames, viewed per frame (each cell is a 64x64 block of tokens):
                   frame0 frame1 frame2
            frame0   ✓      ✗      ✗
            frame1   ✓      ✓      ✗
            frame2   ✓      ✓      ✓
        """
        frame = torch.arange(K, device=device).repeat_interleave(self.tokens_per_frame)
        return frame[:, None] >= frame[None, :]

    def forward(self, z, t, actions, drop_actions=None, kart=None):
        """Predict the velocity (noise - clean) for every frame. See train.py for how the
        velocity is used.

        drop_actions: optional (B,) bool. For those clips the keys are hidden and the
        model sees the learned "keys unknown" vector instead (action dropout / guidance).
        kart: optional (B,) kart index, for models built with n_karts."""
        x, c = self.embed(z, t, actions, drop_actions, kart=kart)
        mask = self.block_causal_mask(z.shape[1], z.device)
        for blk in self.blocks:
            x = blk(x, c, mask)
        return self.head(x, c)

    def embed(self, z, t, actions, drop_actions=None, first_frame=0, kart=None):
        """Latents -> tokens x (B, K, 64, D), and noise level + keys -> conditioning c
        (B, K, D). first_frame is the time position of z's first frame."""
        K = z.shape[1]
        assert first_frame + K <= self.max_frames, f"frame {first_frame + K} exceeds max_frames={self.max_frames}"
        x = self.patch_in(self.patchify(z))                     # (B, K, 64, D)
        x = x + self.pos_space + self.pos_time[:, first_frame:first_frame + K]
        a = self.action_embed(actions)                          # (B, K, D)
        if drop_actions is not None:
            a = torch.where(drop_actions[:, None, None], self.null_action.to(a.dtype), a)
        c = self.t_embed(t) + a                                 # (B, K, D): one vector per frame
        if kart is not None:
            c = c + self.kart_embed(kart)[:, None].to(c.dtype)
        return x, c

    def head(self, x, c):
        """Final adaLN + projection: tokens -> predicted velocity latents (B, K, C, H, W)."""
        shift, scale = self.patch_out_ada(c)[:, :, None].chunk(2, dim=-1)
        x = self.patch_out(modulate(self.patch_out_norm(x), shift, scale))
        return self.unpatchify(x)

    # ---- Fast generation with a cache ----
    # While generating one new frame, the past frames stay exactly the same for all the
    # denoising steps, and thanks to the block-causal mask they never look at the new
    # frame. So their keys and values in every layer are the same at every step:
    # compute them once (prefill), then each step only runs the new frame's 64 tokens
    # (step_cached). Same result as forward(), several times faster.

    @torch.no_grad()
    def prefill(self, z, t, actions, drop_actions=None, kart=None):
        """Run the past frames once. Returns each layer's (keys, values) for step_cached."""
        x, c = self.embed(z, t, actions, drop_actions, kart=kart)
        mask = self.block_causal_mask(z.shape[1], z.device)
        cache = []
        for blk in self.blocks:
            x = blk(x, c, mask, store=cache)
        return cache

    @torch.no_grad()
    def step_cached(self, z, t, actions, cache, drop_actions=None, kart=None):
        """Velocity for one new frame z (B, 1, C, H, W) that comes right after the cached
        past frames. t: (B, 1) noise level, actions: (B, 1, 8) its keys."""
        n_past = cache[0][0].shape[2] // self.tokens_per_frame
        x, c = self.embed(z, t, actions, drop_actions, first_frame=n_past, kart=kart)
        for blk, past in zip(self.blocks, cache):
            x = blk(x, c, None, past=past)  # no mask: the new frame may see everything
        return self.head(x, c)


def extend_time_positions(state_dict, max_frames):
    """Let weights trained on short clips start training on longer ones (fine-tuning).

    pos_time holds one learned vector per frame slot in the window. A model trained on
    16-frame clips has 16 of them; for 64-frame clips we need 64. The new slots start as
    copies of the last learned one (the newest frame the model knows about), so at first
    the model treats them as "recent", then learns how they differ during fine-tuning."""
    pt = state_dict["pos_time"]                         # (1, old_frames, 1, D)
    if pt.shape[1] < max_frames:
        extra = pt[:, -1:].expand(-1, max_frames - pt.shape[1], -1, -1)
        state_dict = {**state_dict, "pos_time": torch.cat([pt, extra], dim=1)}
    return state_dict


def build_model(preset, max_frames, latent_size=16, n_actions=8, n_karts=0):
    """latent_size: 16 for 128 px frames, 32 for 256 px (the VAE shrinks each side 8x).
    n_actions: keys per frame (8 for TuxKart, 9 for SM64). n_karts: karts to condition on (0 = none)."""
    return WorldModelDiT(**PRESETS[preset], max_frames=max_frames, latent_size=latent_size, n_actions=n_actions,
                         n_karts=n_karts)
