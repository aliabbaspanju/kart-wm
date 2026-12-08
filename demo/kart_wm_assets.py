"""Read the kart-wm config and check the source checkout and the weights folder."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import yaml

PREPARE_COMMAND = "HF_TOKEN=<your token> python prepare_weights.py --output ./weights"

# Files that load() reads, relative to the weights folder, grouped by the
# Hugging Face repository that supplies them.
CHECKPOINT_FILES = (
    "ckpt.pt",
    "data/stats.json",
    "data/val/actions.npy",
    "data/val/episode_start.npy",
    "data/val/lap_distance.npy",
    "data/val/latents.npy",
    "data/val/mode.npy",
    "data/val/track_offset.npy",
)
VAE_FILES = (
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
)


@dataclass(frozen=True)
class KartWmConfig:
    """Hold the pinned sources and the inference settings from kart_wm.yaml."""

    source_path: Path
    source_revision: str
    checkpoint_repo_id: str
    checkpoint_revision: str
    vae_repo_id: str
    vae_revision: str
    denoising_steps: int


@dataclass(frozen=True)
class KartWmWeights:
    """Locate the files of a checked weights folder."""

    checkpoint: Path
    data: Path
    vae: Path


def read_config(path: Path | None) -> KartWmConfig:
    """Parse kart_wm.yaml; a relative source path resolves against the file."""
    if path is None:
        raise ValueError("kart-wm requires runtime.config in reactor.yaml")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"{path}: expected a YAML mapping")
    steps = int(raw["inference"]["denoising_steps"])
    if not 1 <= steps <= 20:
        raise ValueError("inference.denoising_steps must be from 1 to 20")
    return KartWmConfig(
        source_path=(
            path.parent / Path(str(raw["source"]["path"])).expanduser()
        ).resolve(),
        source_revision=str(raw["source"]["revision"]),
        checkpoint_repo_id=str(raw["checkpoint"]["repo_id"]),
        checkpoint_revision=str(raw["checkpoint"]["revision"]),
        vae_repo_id=str(raw["vae"]["repo_id"]),
        vae_revision=str(raw["vae"]["revision"]),
        denoising_steps=steps,
    )


def check_source(config: KartWmConfig) -> Path:
    """Return the upstream checkout the image build made, after checking its revision."""
    root = config.source_path
    if not (root / ".git").exists():
        raise FileNotFoundError(
            f"kart-wm source not found at {root}; rebuild the image with `reactor build`"
        )
    revision = subprocess.check_output(
        ["git", "-c", f"safe.directory={root}", "-C", str(root), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    if revision != config.source_revision:
        raise RuntimeError(
            f"kart-wm source revision {revision} does not match pinned {config.source_revision}"
        )
    return root


def resolve_weights(weights_root: Path) -> KartWmWeights:
    """Return the checkpoint, data and VAE paths in the weights folder; never download."""
    missing = [
        name
        for name in (*CHECKPOINT_FILES, *VAE_FILES)
        if not (weights_root / name).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            f"kart-wm weights missing under {weights_root}: {', '.join(missing)}; "
            f"run `{PREPARE_COMMAND}` and deploy with `--weights ./weights`"
        )
    return KartWmWeights(
        checkpoint=weights_root / "ckpt.pt",
        data=weights_root / "data",
        vae=weights_root / "vae",
    )
