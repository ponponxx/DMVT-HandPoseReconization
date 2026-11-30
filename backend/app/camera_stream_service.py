from __future__ import annotations

import logging
import threading
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from time import perf_counter

import numpy as np

from .dmvsdk_loader import load_dmvsdk
from .pcd_service import OrganizedCloud, create_organized_cloud
from .settings import AppSettings

logger = logging.getLogger(__name__)
STREAM_FIFO_SIZE = 3


@dataclass
class CameraStreamSnapshot:
    cloud: OrganizedCloud
    sequence: int
    captured_at: str


class ConnectionLostCallbackBase:
    def __init__(self, DmvSDK, on_lost) -> None:
        class _ConnectionLost(DmvSDK.ConnectLostOp):
            def __init__(self):
                DmvSDK.ConnectLostOp.__init__(self)

            def handle(self, device):
                on_lost()

        self.instance = _ConnectionLost()


class CameraStreamService:
    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._state = "stopped"
        self._error: str | None = None
        self._connected = False
        self._device_name: str | None = None
        self._latest: CameraStreamSnapshot | None = None
        self._sequence = 0
        self._snapshot_buffer: deque[CameraStreamSnapshot] = deque(maxlen=STREAM_FIFO_SIZE)
        self._leased_sequences: dict[int, int] = {}

    def start(self) -> dict[str, object]:
        with self._lock:
            if self._thread and self._thread.is_alive():
                pass
            else:
                self._stop_event.clear()
                self._latest = None
                self._snapshot_buffer.clear()
                self._leased_sequences.clear()
                self._state = "starting"
                self._error = None
                logger.info("Starting camera stream")
                self._thread = threading.Thread(target=self._run, name="camera-stream", daemon=True)
                self._thread.start()
        return self.status()

    def stop(self) -> dict[str, object]:
        thread = None
        should_wait = False
        with self._lock:
            logger.info("Abort requested by user")
            self._stop_event.set()
            thread = self._thread
            if self._state not in {"error", "disconnected", "stopped"}:
                self._state = "stopping"
            should_wait = thread is not None and thread.is_alive()
        if should_wait:
            thread.join(timeout=0.2)
        with self._lock:
            self._latest = None
            self._snapshot_buffer.clear()
            self._leased_sequences.clear()
            if should_wait and thread is not None and thread.is_alive():
                logger.warning("Camera stream abort is pending; worker thread is still alive")
                self._error = self._error or "Abort requested; waiting for the current SDK call to return."
            else:
                self._thread = None
                if self._state not in {"error", "disconnected"}:
                    self._state = "stopped"
                logger.info("Camera stream stopped, final state=%s", self._state)
        return self.status()

    def status(self) -> dict[str, object]:
        with self._lock:
            running = self._state in {
                "starting",
                "device_opened",
                "configuring_stream",
                "allocating_buffers",
                "waiting_first_frame",
                "running",
                "stopping",
            }
            latest = self._latest if running else None
            return {
                "running": running,
                "connected": self._connected,
                "state": self._state,
                "error": self._error,
                "device_name": self._device_name,
                "latest_filename": latest.cloud.filename if latest else None,
                "sequence": latest.sequence if latest else None,
                "last_frame_at": latest.captured_at if latest else None,
            }

    def acquire_latest(self) -> CameraStreamSnapshot | None:
        with self._lock:
            if self._latest is None:
                return None
            self._leased_sequences[self._latest.sequence] = self._leased_sequences.get(self._latest.sequence, 0) + 1
            return self._latest

    def release_snapshot(self, snapshot: CameraStreamSnapshot | None) -> None:
        if snapshot is None:
            return
        with self._lock:
            current = self._leased_sequences.get(snapshot.sequence, 0)
            if current <= 1:
                self._leased_sequences.pop(snapshot.sequence, None)
            else:
                self._leased_sequences[snapshot.sequence] = current - 1

    def _mark_disconnected(self) -> None:
        with self._lock:
            self._state = "disconnected"
            self._error = "Camera connection lost."
            self._connected = False
            self._latest = None
            self._snapshot_buffer.clear()
            self._leased_sequences.clear()
            self._stop_event.set()
        logger.error("Camera connection lost")

    def _run(self) -> None:
        DmvSDK = load_dmvsdk()
        system = DmvSDK.DcSystemCreate()
        device = None
        data_stream = None
        callback_handle = None
        callback = None
        buffers = []
        raw_color = None
        raw_point_cloud = None
        color_cloud = None

        try:
            device = self._get_device(DmvSDK, system)
            if device is None:
                raise RuntimeError("No DMV camera detected.")

            DmvSDK.DcDeviceOpen(device, DmvSDK.DC_DEVICE_ACCESS_TYPE_CONTROL)
            device_name = DmvSDK.DcDeviceGetInfo(device, DmvSDK.DC_DEVICE_INFO_DISPLAY_NAME)
            logger.info("DMV device opened: %s", device_name)
            with self._lock:
                self._connected = True
                self._device_name = device_name
                self._state = "device_opened"

            logger.info("Registering connection lost callback")
            callback = ConnectionLostCallbackBase(DmvSDK, self._mark_disconnected)
            callback_handle = DmvSDK.DcDeviceRegisterConnectionLostCallback(device, callback.instance)
            logger.info("Connection lost callback registered")

            with self._lock:
                self._state = "configuring_stream"
            logger.info("Configuring camera for continuous acquisition")
            self._setup_streaming(DmvSDK, device)
            logger.info("Camera streaming configuration applied")

            logger.info("Getting data stream 0")
            data_stream = DmvSDK.DcDeviceGetDataStream(device, 0)
            logger.info("Data stream 0 acquired")
            with self._lock:
                self._state = "allocating_buffers"
            stream_buffer_count = STREAM_FIFO_SIZE
            logger.info("Allocating %s stream buffers", stream_buffer_count)
            for _ in range(stream_buffer_count):
                buffer = DmvSDK.DcDataStreamAllocAndAnnounceBuffer(data_stream)
                DmvSDK.DcDataStreamQueueBuffer(data_stream, buffer)
                buffers.append(buffer)

            raw_color = DmvSDK.DcImageCreate()
            raw_point_cloud = DmvSDK.DcImageCreate()
            color_cloud = DmvSDK.DcImageCreate()

            DmvSDK.DcDataStreamStartAcquisition(data_stream)
            logger.info("DMV acquisition started, waiting for first frame")
            with self._lock:
                self._state = "waiting_first_frame"

            while not self._stop_event.is_set():
                try:
                    wait_started = perf_counter()
                    buffer = DmvSDK.DcDataStreamGetFilledBuffer(data_stream, self.settings.dmv_stream_timeout_ms)
                    wait_ms = (perf_counter() - wait_started) * 1000
                except RuntimeError as exc:
                    if self._stop_event.is_set():
                        break
                    logger.warning("Waiting for filled buffer failed: %s", exc)
                    with self._lock:
                        self._state = "error"
                        self._error = f"Stream timeout or buffer failure: {exc}"
                    continue

                try:
                    if DmvSDK.DcBufferIsComplete(buffer) is False:
                        continue

                    frame_started = perf_counter()
                    image = DmvSDK.DcBufferGetImage(buffer)
                    info = DmvSDK.DcDeviceGetComponentInfo(device)
                    extract_started = perf_counter()
                    has_color, has_range = self._extract_components(
                        DmvSDK,
                        image,
                        info,
                        raw_color,
                        raw_point_cloud,
                    )
                    extract_ms = (perf_counter() - extract_started) * 1000
                    if not has_color or not has_range:
                        raise RuntimeError("Stream frame is missing RGB or Range component.")

                    align_started = perf_counter()
                    DmvSDK.DcDeviceAlignColoredTofPointCloud(
                        device,
                        raw_color,
                        raw_point_cloud,
                        self._get_align_target(DmvSDK),
                        color_cloud,
                    )
                    align_ms = (perf_counter() - align_started) * 1000

                    pack_started = perf_counter()
                    snapshot = self._build_snapshot(DmvSDK, color_cloud)
                    pack_ms = (perf_counter() - pack_started) * 1000
                    frame_ms = (perf_counter() - frame_started) * 1000
                    with self._lock:
                        self._latest = snapshot
                        self._state = "running"
                        self._error = None
                    frame_logger = logger.info if snapshot.sequence == 1 or snapshot.sequence % 30 == 0 else logger.debug
                    frame_logger(
                        "Stream frame ready: %s | wait=%.1fms extract=%.1fms align=%.1fms pack=%.1fms total=%.1fms",
                        snapshot.cloud.filename,
                        wait_ms,
                        extract_ms,
                        align_ms,
                        pack_ms,
                        frame_ms,
                    )
                finally:
                    DmvSDK.DcDataStreamQueueBuffer(data_stream, buffer)
        except Exception as exc:
            logger.exception("Camera stream failed")
            with self._lock:
                if self._state != "disconnected":
                    self._state = "error"
                    self._error = str(exc)
        finally:
            if callback_handle is not None and device is not None:
                try:
                    DmvSDK.DcDeviceDeregisterConnectionLostCallback(device, callback_handle)
                except Exception:
                    pass
            if data_stream is not None:
                try:
                    DmvSDK.DcDataStreamStopAcquisition(data_stream, True)
                except Exception:
                    pass
            for image_handle in (raw_color, raw_point_cloud, color_cloud):
                if image_handle is not None:
                    try:
                        DmvSDK.DcImageDestroy(image_handle)
                    except Exception:
                        pass
            for buffer in buffers:
                try:
                    DmvSDK.DcBufferRevoke(buffer)
                except Exception:
                    pass
            if device is not None:
                try:
                    DmvSDK.DcDeviceClose(device)
                except Exception:
                    pass
            try:
                DmvSDK.DcSystemDestroy(system)
            except Exception:
                pass
            with self._lock:
                self._connected = False
                self._thread = None
                self._latest = None
                self._snapshot_buffer.clear()
                self._leased_sequences.clear()
                if self._state == "stopping":
                    self._state = "stopped"

    def _get_device(self, DmvSDK, system):
        hint = None
        if self.settings.dmv_device_ip:
            hint = DmvSDK.DcDeviceIPHint(self.settings.dmv_device_ip)
        elif self.settings.dmv_device_serial:
            hint = DmvSDK.DcDeviceSerialNumberHint(self.settings.dmv_device_serial)
        elif self.settings.dmv_device_mac:
            hint = DmvSDK.DcDeviceMacHint(self.settings.dmv_device_mac)
        elif self.settings.dmv_device_user_name:
            hint = DmvSDK.DcDeviceUserDefinedNameHint(self.settings.dmv_device_user_name)
        elif self.settings.dmv_device_model:
            hint = DmvSDK.DcDeviceModelNameHint(self.settings.dmv_device_model)

        if hint is not None:
            hint.allow_busy = self.settings.dmv_allow_busy
            device = DmvSDK.DcSystemGetDevice(system, hint)
            if device is not None:
                return device

        return DmvSDK.DcSystemGetDevice(system, None)

    def _setup_streaming(self, DmvSDK, device) -> None:
        nodelist = DmvSDK.DcDeviceGetRemoteNodeList(device)
        logger.info("Setting AcquisitionMode=Continuous")
        DmvSDK.DcNodeListSetValue(nodelist, "AcquisitionMode", "Continuous")
        logger.info("AcquisitionMode set")
        logger.info("Disabling TriggerMode")
        DmvSDK.DcNodeListSetSelectedValue(nodelist, "TriggerSelector", "", "TriggerMode", "Off")
        logger.info("TriggerMode disabled")
        logger.info("Enabling Range component: CALIBRATED_ABC_GRID / 16-bit")
        DmvSDK.DcDeviceSetComponent(
            device,
            DmvSDK.DC_COMPONENT_TYPE_RANGE_CALIBRATED_ABC_GRID,
            DmvSDK.DC_COMPONENT_FORMAT_16,
        )
        logger.info("Range component enabled")
        logger.info("Enabling RGB component: 8-bit")
        DmvSDK.DcDeviceSetComponent(
            device,
            DmvSDK.DC_COMPONENT_TYPE_RGB,
            DmvSDK.DC_COMPONENT_FORMAT_8,
        )
        logger.info("RGB component enabled")

    def _extract_components(self, DmvSDK, image, info, raw_color, raw_point_cloud) -> tuple[bool, bool]:
        has_color = False
        has_range = False
        for index in range(info.count):
            component = DmvSDK.component_info_getitem(info.component, index)
            if component.name == "RGB":
                DmvSDK.DcImageGetComponent(image, info, index, raw_color)
                has_color = True
            elif component.name == "Range":
                DmvSDK.DcImageGetComponent(image, info, index, raw_point_cloud)
                has_range = True
        return has_color, has_range

    def _build_snapshot(self, DmvSDK, color_cloud) -> CameraStreamSnapshot:
        now = datetime.now()
        stamp = now.strftime("%Y%m%d_%H%M%S_%f")
        with self._lock:
            self._sequence += 1
            sequence = self._sequence

        cloud = self._color_cloud_to_organized_cloud(
            DmvSDK,
            color_cloud,
            filename=f"stream_{stamp}.pcd",
        )

        snapshot = CameraStreamSnapshot(
            cloud=cloud,
            sequence=sequence,
            captured_at=now.isoformat(timespec="seconds"),
        )
        with self._lock:
            if len(self._snapshot_buffer) == self._snapshot_buffer.maxlen:
                stale_snapshot = self._snapshot_buffer[0]
                logger.debug("FIFO dropped stale snapshot: %s", stale_snapshot.cloud.filename)
            self._snapshot_buffer.append(snapshot)
            self._prune_leases_locked()

        return snapshot

    def _prune_leases_locked(self) -> None:
        live_sequences = {snapshot.sequence for snapshot in self._snapshot_buffer}
        if self._latest is not None:
            live_sequences.add(self._latest.sequence)
        for sequence in list(self._leased_sequences):
            if sequence not in live_sequences:
                self._leased_sequences.pop(sequence, None)

    def _get_align_target(self, DmvSDK) -> int:
        return (
            DmvSDK.DC_IMAGE_ALIGN_TARGET_COLOR
            if self.settings.dmv_align_target == "color"
            else DmvSDK.DC_IMAGE_ALIGN_TARGET_RANGE
        )

    def _color_cloud_to_organized_cloud(self, DmvSDK, color_cloud, filename: str) -> OrganizedCloud:
        width = DmvSDK.DcImageGetWidth(color_cloud)
        height = DmvSDK.DcImageGetHeight(color_cloud)
        pixel_format = DmvSDK.DcImageGetPixelFormat(color_cloud)
        if pixel_format != DmvSDK.Coord3D_ABC32fBGRa8:
            raise RuntimeError(
                f"Unexpected color cloud pixel format: {DmvSDK.DcPixelFormatToString(pixel_format)}"
            )

        data = DmvSDK.DcImageGetData(color_cloud)
        pixel_dtype = np.dtype(
            [
                ("x", "<f4"),
                ("y", "<f4"),
                ("z", "<f4"),
                ("b", "u1"),
                ("g", "u1"),
                ("r", "u1"),
                ("a", "u1"),
            ]
        )
        pixels = np.frombuffer(data, dtype=pixel_dtype, count=width * height).reshape(height, width)
        xyz_map = np.stack((pixels["x"], pixels["y"], pixels["z"]), axis=-1).astype(np.float32, copy=False)
        rgb_image = np.stack((pixels["r"], pixels["g"], pixels["b"]), axis=-1).astype(np.uint8, copy=False)
        return create_organized_cloud(filename, xyz_map, rgb_image)
