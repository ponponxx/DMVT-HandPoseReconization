from __future__ import annotations

import configparser
import os
from dataclasses import dataclass
from ipaddress import IPv4Address
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT_DIR / "config.ini"
ENV_PATH = ROOT_DIR / ".env"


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


@dataclass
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
            dmv_stream_buffer_count=_get_int("DMV_STREAM_BUFFER_COUNT", 3),
            dmv_align_target=(
                _get_config("dmv", "align_target", "DMV_ALIGN_TARGET", "range") or "range"
            ).strip().lower(),
            dmv_stream_output_dir=output_path,
        )

    def update_device_ip(self, device_ip: str | None) -> None:
        if device_ip:
            device_ip = str(IPv4Address(device_ip.strip()))

        self.dmv_device_ip = device_ip or None
        if os.getenv("DMV_DEVICE_IP") is not None:
            os.environ["DMV_DEVICE_IP"] = self.dmv_device_ip or ""

        self._write_device_ip_to_config()
        self._write_device_ip_to_env()

    def _write_device_ip_to_config(self) -> None:
        value = self.dmv_device_ip or ""
        if not CONFIG_PATH.exists():
            CONFIG_PATH.write_text(f"[dmv]\ndevice_ip = {value}\n", encoding="utf-8")
            return

        lines = CONFIG_PATH.read_text(encoding="utf-8").splitlines(keepends=True)
        output: list[str] = []
        in_dmv = False
        saw_dmv = False
        replaced = False

        for line in lines:
            stripped = line.strip()
            if stripped.startswith("[") and stripped.endswith("]"):
                if in_dmv and not replaced:
                    output.append(f"device_ip = {value}\n")
                    replaced = True
                in_dmv = stripped.lower() == "[dmv]"
                saw_dmv = saw_dmv or in_dmv

            if in_dmv and stripped.lower().startswith("device_ip"):
                output.append(f"device_ip = {value}\n")
                replaced = True
                continue

            output.append(line)

        if in_dmv and not replaced:
            output.append(f"device_ip = {value}\n")
        elif not saw_dmv:
            if output and not output[-1].endswith("\n"):
                output[-1] = f"{output[-1]}\n"
            output.extend(["\n", "[dmv]\n", f"device_ip = {value}\n"])

        CONFIG_PATH.write_text("".join(output), encoding="utf-8")

    def _write_device_ip_to_env(self) -> None:
        value = self.dmv_device_ip or ""
        if not ENV_PATH.exists():
            return

        lines = ENV_PATH.read_text(encoding="utf-8").splitlines(keepends=True)
        output: list[str] = []
        replaced = False
        for line in lines:
            if line.strip().startswith("DMV_DEVICE_IP="):
                output.append(f"DMV_DEVICE_IP={value}\n")
                replaced = True
            else:
                output.append(line)

        if not replaced:
            if output and not output[-1].endswith("\n"):
                output[-1] = f"{output[-1]}\n"
            output.append(f"DMV_DEVICE_IP={value}\n")

        ENV_PATH.write_text("".join(output), encoding="utf-8")


settings = AppSettings.from_sources()
