"""The browser client's generated model client matches the contract the model serves.

The client in ``client/lib/kart_wm/`` is generated from the rendered schema. A
change to a command, a message or ``model.version`` that does not regenerate
it fails here instead of in the browser.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from reactor_runtime.interface.model.contract import ModelContract

from kart_wm import KartWm
from kart_wm_model import KEYS, START_POSITIONS

MODEL_DIR = Path(__file__).parents[1]
CLIENT = MODEL_DIR / "client" / "lib" / "kart_wm"
MANIFEST = yaml.safe_load((MODEL_DIR / "reactor.yaml").read_text())


def _core() -> str:
    return (CLIENT / "client.ts").read_text(encoding="utf-8")


def _react() -> str:
    return (CLIENT / "client.react.tsx").read_text(encoding="utf-8")


def _union(interface: str, field: str) -> list[str]:
    body = re.search(rf"interface {interface} \{{(.*?)\n\}}", _core(), re.S)
    assert body, f"{interface} is missing from the generated client"
    values = re.search(rf"\b{field}\?: ([^;]+);", body.group(1))
    assert values, f"{interface}.{field} is missing from the generated client"
    return re.findall(r'"([^"]+)"', values.group(1))


def test_client_names_the_manifest_model_and_version() -> None:
    assert f'MODEL_NAME = "{MANIFEST["model"]["name"]}"' in _core()
    assert f'MODEL_VERSION = "{MANIFEST["model"]["version"]}"' in _core()


def test_client_sends_exactly_the_served_commands() -> None:
    sent = set(re.findall(r'sendCommand\("([a-z_]+)"', _react()))
    assert sent == set(ModelContract.of(KartWm).commands)


def test_client_listens_for_exactly_the_published_messages() -> None:
    document = ModelContract.of(KartWm).render_schema().to_openapi()
    listened = set(re.findall(r'm\.type === "([a-z_]+)"', _react()))
    assert listened == set(document["webhooks"])


def test_client_offers_the_model_keys_and_start_positions() -> None:
    assert _union("KartWmSetKeyStateParams", "key") == list(KEYS)
    assert _union("KartWmResetParams", "start") == list(START_POSITIONS)
