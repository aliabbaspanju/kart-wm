"""Build the kart-wm weights folder from the pinned Hugging Face revisions.

Run it once, on any machine with about 1 GB free, before ``reactor run`` or
``reactor deploy``. The folder joins two repositories: the SuperTuxKart world
model (``alipanju/supertuxkart-wm``: the checkpoint and the held-out drives a
race starts from) and the FLUX.1 VAE that decodes its frames
(``black-forest-labs/FLUX.1-schnell``, ``vae/`` only). FLUX.1-schnell is
gated: accept its terms on the model card, then pass a token that can read it::

    pip install "huggingface-hub>=1.33" pyyaml
    HF_TOKEN=<your token> python prepare_weights.py --output ./weights

``load()`` reads the folder read-only. A second run downloads only the files
that are missing.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from kart_wm_assets import CHECKPOINT_FILES, VAE_FILES, read_config, resolve_weights

_MODEL_DIR = Path(__file__).resolve().parent


def prepare(config_path: Path, output: Path) -> None:
    """Download the pinned files into ``output``, then check them as ``load()`` does."""
    from huggingface_hub import snapshot_download

    config = read_config(config_path)
    snapshot_download(
        repo_id=config.checkpoint_repo_id,
        revision=config.checkpoint_revision,
        allow_patterns=list(CHECKPOINT_FILES),
        local_dir=output,
    )
    snapshot_download(
        repo_id=config.vae_repo_id,
        revision=config.vae_revision,
        allow_patterns=list(VAE_FILES),
        local_dir=output,
    )
    resolve_weights(output)


def main(argv: list[str] | None = None) -> None:
    """Parse the command line and build the weights folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--output", type=Path, default=_MODEL_DIR / "weights")
    parser.add_argument("--config", type=Path, default=_MODEL_DIR / "kart_wm.yaml")
    args = parser.parse_args(argv)
    prepare(args.config, args.output)
    print(f"weights ready in {args.output}; deploy with --weights {args.output}")


if __name__ == "__main__":
    main()
