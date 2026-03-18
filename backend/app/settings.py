from __future__ import annotations

import configparser
import os
from dataclasses import dataclass
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT_DIR / "config.ini"


def _load_config() -> configparser.ConfigParser:
    config = configparser.ConfigParser()
    config.read(CONFIG_PATH, encoding="utf-8")
    return config


_config = _load_config()


def _get_config(section: str, option: str, env_name: str, default: str | None = None) -> str | None:
    env_value = os.getenv(env_name)
    if env_value is not None:
        return env_value

    if _config.has_option(section, option):
        return _config.get(section, option)

    return default


def _get_bool(name: str, default: bool) -> bool:
    value = _get_config("dmv", name.removeprefix("DMV_").lower(), name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    value = _get_config("dmv", name.removeprefix("DMV_").lower(), name)
    return int(value) if value else default


@dataclass(frozen=True)
class AppSettings:
    dmv_sdk_root: Path
    dmv_device_model: str | None
    dmv_device_ip: str | None
    dmv_device_serial: str | None
    dmv_device_mac: str | None
    dmv_device_user_name: str | None
    dmv_allow_busy: bool
    dmv_stream_timeout_ms: int
    dmv_stream_buffer_count: int
    dmv_align_target: str
    dmv_stream_output_dir: Path

    @classmethod
    def from_sources(cls) -> "AppSettings":
        output_dir = _get_config("dmv", "stream_output_dir", "DMV_STREAM_OUTPUT_DIR", ".camera_stream")
        output_path = Path(output_dir)
        if not output_path.is_absolute():
            output_path = ROOT_DIR / output_dir

        return cls(
            dmv_sdk_root=Path(
                _get_config(
                    "dmv",
                    "sdk_root",
                    "DMV_SDK_ROOT",
                    r"C:\Program Files\Delta Industrial Automation\DIAVision\DMV-SDK",
                )
            ),
            dmv_device_model=_get_config("dmv", "device_model", "DMV_DEVICE_MODEL") or None,
            dmv_device_ip=_get_config("dmv", "device_ip", "DMV_DEVICE_IP") or None,
            dmv_device_serial=_get_config("dmv", "device_serial", "DMV_DEVICE_SERIAL") or None,
            dmv_device_mac=_get_config("dmv", "device_mac", "DMV_DEVICE_MAC") or None,
            dmv_device_user_name=_get_config("dmv", "device_user_name", "DMV_DEVICE_USER_NAME") or None,
            dmv_allow_busy=_get_bool("DMV_ALLOW_BUSY", False),
            dmv_stream_timeout_ms=_get_int("DMV_STREAM_TIMEOUT_MS", 3000),
            dmv_stream_buffer_count=_get_int("DMV_STREAM_BUFFER_COUNT", 8),
            dmv_align_target=(
                _get_config("dmv", "align_target", "DMV_ALIGN_TARGET", "range") or "range"
            ).strip().lower(),
            dmv_stream_output_dir=output_path,
        )


settings = AppSettings.from_sources()
