from __future__ import annotations

import importlib
import os
import sys
import zipfile
from pathlib import Path

from .settings import settings

SDK_ROOT = settings.dmv_sdk_root
SDK_WHEEL = SDK_ROOT / "Development" / "Python" / "dmvsdk-1.6.1-py3-none-any.whl"
EXTRACT_ROOT = Path(__file__).resolve().parents[2] / ".dmvsdk"


def load_dmvsdk():
    os.environ.setdefault("DmvcRoot", str(SDK_ROOT))
    if str(EXTRACT_ROOT) not in sys.path:
        sys.path.insert(0, str(EXTRACT_ROOT))

    try:
        return importlib.import_module("DmvSDK")
    except ImportError:
        if not SDK_WHEEL.exists():
            raise RuntimeError(f"DMV-SDK wheel not found: {SDK_WHEEL}") from None
        extract_wheel()
        importlib.invalidate_caches()
        return importlib.import_module("DmvSDK")


def extract_wheel() -> None:
    package_dir = EXTRACT_ROOT / "DmvSDK"
    if package_dir.exists():
        return

    EXTRACT_ROOT.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SDK_WHEEL) as wheel:
        wheel.extractall(EXTRACT_ROOT)
