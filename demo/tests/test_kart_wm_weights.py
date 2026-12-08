"""The weight check never downloads, and prepare_weights.py builds what it checks."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import kart_wm_assets
import prepare_weights
from kart_wm_assets import CHECKPOINT_FILES, VAE_FILES, read_config, resolve_weights
from kart_wm_model import KartWmModel

MODEL_DIR = Path(__file__).parents[1]
CONFIG = read_config(MODEL_DIR / "kart_wm.yaml")


def _fill(root: Path, names: tuple[str, ...]) -> None:
    for name in names:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")


def test_manifest_uses_prepared_folder_offline() -> None:
    manifest = yaml.safe_load((MODEL_DIR / "reactor.yaml").read_text())
    assert manifest["$schema"] == "reactor/v2"
    assert manifest["runtime"]["weights_path"] == "./weights"
    assert manifest["build"]["runtime_env"]["HF_HUB_OFFLINE"] == "1"
    run = " ".join(manifest["build"]["run"])
    assert "aliabbaspanju/kart-wm.git" in run and CONFIG.source_revision in run
    assert "--mount" not in run
    assert "weights/" in (MODEL_DIR / ".dockerignore").read_text().splitlines()


def test_every_source_is_pinned_by_full_commit() -> None:
    for revision in (
        CONFIG.source_revision,
        CONFIG.checkpoint_revision,
        CONFIG.vae_revision,
    ):
        assert len(revision) == 40 and int(revision, 16) >= 0


def test_check_accepts_a_complete_folder(tmp_path: Path) -> None:
    _fill(tmp_path, CHECKPOINT_FILES + VAE_FILES)

    weights = resolve_weights(tmp_path)

    assert weights.checkpoint == tmp_path / "ckpt.pt"
    assert weights.data == tmp_path / "data"
    assert weights.vae == tmp_path / "vae"


def test_missing_weights_name_the_fix_and_write_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    _fill(tmp_path, CHECKPOINT_FILES)

    with pytest.raises(
        FileNotFoundError, match="prepare_weights.py --output ./weights"
    ) as missing:
        resolve_weights(tmp_path)

    assert "vae/diffusion_pytorch_model.safetensors" in str(missing.value)
    assert sorted(
        p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*") if p.is_file()
    ) == sorted(CHECKPOINT_FILES)


def test_missing_checkout_asks_for_a_rebuild_and_runs_no_git(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("the check must not run git")

    monkeypatch.setattr(kart_wm_assets.subprocess, "check_output", refuse)
    config = read_config(MODEL_DIR / "kart_wm.yaml")
    config = type(config)(**{**config.__dict__, "source_path": tmp_path / "kart-wm"})

    with pytest.raises(FileNotFoundError, match="rebuild the image"):
        kart_wm_assets.check_source(config)


def test_model_load_stops_before_the_gpu_without_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    monkeypatch.setattr("kart_wm_model.check_source", lambda config: tmp_path)

    with pytest.raises(FileNotFoundError, match="prepare_weights.py"):
        KartWmModel().load(MODEL_DIR / "kart_wm.yaml", tmp_path / "weights", rows=1)


def test_prepare_builds_the_folder_that_the_check_accepts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str]] = []

    def fake_snapshot(
        repo_id: str, revision: str, allow_patterns: list[str], local_dir: Path
    ) -> str:
        calls.append((repo_id, revision))
        _fill(Path(local_dir), tuple(allow_patterns))
        return str(local_dir)

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=fake_snapshot)
    )
    out = tmp_path / "weights"

    prepare_weights.main(["--output", str(out)])

    resolve_weights(out)
    assert calls == [
        (CONFIG.checkpoint_repo_id, CONFIG.checkpoint_revision),
        (CONFIG.vae_repo_id, CONFIG.vae_revision),
    ]
