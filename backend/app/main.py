from __future__ import annotations

import logging
from pathlib import Path
from time import sleep
from time import perf_counter

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .camera_service import CameraCaptureService
from .camera_stream_service import CameraStreamService
from .models import (
    CameraSettings,
    CameraSettingsUpdate,
    CameraStreamStatus,
    FingertipFrame,
    PixelCoordInput,
    PlaneCalibrationRequest,
    PlaneCalibrationStatus,
    Point3D,
    PointCloudPayload,
    ProcessedFrame,
)
from .pcd_service import OrganizedCloud, encode_rgb_image, list_pcd_files, load_organized_cloud, sample_point_cloud
from .pcd_service import valid_sensor_points
from .plane_service import PlaneCalibrationService
from .pose_service import PoseEstimator, render_debug_overlay, render_fingertip_overlay
from .settings import settings


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "pcdData"
logger = logging.getLogger(__name__)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

app = FastAPI(title="3D Motion Backend", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

pose_estimator = PoseEstimator()
camera_capture_service = CameraCaptureService(DATA_DIR)
camera_stream_service = CameraStreamService(settings)
plane_calibration_service = PlaneCalibrationService(ROOT_DIR / ".camera_stream" / "plane_calibration.json")


@app.on_event("shutdown")
def shutdown_services() -> None:
    camera_stream_service.stop()
    pose_estimator.close()


@app.get("/api/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/camera/settings", response_model=CameraSettings)
def get_camera_settings() -> CameraSettings:
    status = camera_stream_service.status()
    return CameraSettings(device_ip=settings.dmv_device_ip, locked=bool(status["running"]))


@app.put("/api/camera/settings", response_model=CameraSettings)
def update_camera_settings(update: CameraSettingsUpdate) -> CameraSettings:
    status = camera_stream_service.status()
    if status["running"]:
        raise HTTPException(status_code=409, detail="Camera settings are locked while streaming is active.")

    try:
        settings.update_device_ip(update.device_ip)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Device IP must be a valid IPv4 address.") from exc

    return CameraSettings(device_ip=settings.dmv_device_ip, locked=False)


@app.get("/api/plane", response_model=PlaneCalibrationStatus)
def get_plane_calibration() -> PlaneCalibrationStatus:
    return plane_calibration_service.status()


@app.delete("/api/plane", response_model=PlaneCalibrationStatus)
def clear_plane_calibration() -> PlaneCalibrationStatus:
    return plane_calibration_service.clear()


@app.post("/api/plane/calibrate", response_model=PlaneCalibrationStatus)
def calibrate_plane(request: PlaneCalibrationRequest) -> PlaneCalibrationStatus:
    if len(request.pixels) != 4:
        raise HTTPException(status_code=400, detail="Select exactly four calibration points.")
    status = camera_stream_service.status()
    if not status["running"]:
        raise HTTPException(status_code=409, detail="Start camera streaming before calibrating the plane.")

    try:
        points = [_average_pixel_point(pixel) for pixel in request.pixels]
        return plane_calibration_service.set_from_points(points)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _average_pixel_point(pixel: PixelCoordInput) -> Point3D:
    samples: list[Point3D] = []
    seen_sequences: set[int] = set()
    deadline = perf_counter() + 5.0

    while len(samples) < 9 and perf_counter() < deadline:
        snapshot = camera_stream_service.acquire_latest()
        if snapshot is None:
            sleep(0.04)
            continue
        try:
            if snapshot.sequence in seen_sequences:
                sleep(0.04)
                continue
            seen_sequences.add(snapshot.sequence)
            if pixel.u < 0 or pixel.v < 0 or pixel.u >= snapshot.cloud.width or pixel.v >= snapshot.cloud.height:
                raise ValueError("Calibration point is outside the image.")
            point = _average_pixel_patch_point(snapshot.cloud.xyz_map, pixel.u, pixel.v)
            if point is not None:
                samples.append(point)
        finally:
            camera_stream_service.release_snapshot(snapshot)
        sleep(0.04)

    if len(samples) < 3:
        raise ValueError(f"Calibration point ({pixel.u}, {pixel.v}) does not have enough valid depth samples.")

    samples_by_z = sorted(samples, key=lambda point: point.z)
    trimmed = samples_by_z[1:-1] if len(samples_by_z) >= 5 else samples_by_z
    x = sum(point.x for point in trimmed) / len(trimmed)
    y = sum(point.y for point in trimmed) / len(trimmed)
    z = sum(point.z for point in trimmed) / len(trimmed)
    return Point3D(x=float(x), y=float(y), z=float(z))


def _average_pixel_patch_point(xyz_map, u: int, v: int, radius: int = 2) -> Point3D | None:
    height, width = xyz_map.shape[:2]
    u_min = max(0, u - radius)
    u_max = min(width, u + radius + 1)
    v_min = max(0, v - radius)
    v_max = min(height, v + radius + 1)

    patch = xyz_map[v_min:v_max, u_min:u_max].reshape(-1, 3)
    valid = patch[valid_sensor_points(patch)]
    if len(valid) == 0:
        return None

    mean_point = np.mean(valid, axis=0)
    return Point3D(x=float(mean_point[0]), y=float(mean_point[1]), z=float(mean_point[2]))


@app.get("/api/pcd-files")
def get_pcd_files() -> dict[str, list[str]]:
    if not DATA_DIR.exists():
        return {"files": []}
    return {"files": list_pcd_files(DATA_DIR)}


@app.get("/api/process/{filename}", response_model=ProcessedFrame)
def process_frame(
    filename: str,
    stride: int = Query(default=4, ge=1, le=12),
    session_id: str = Query(default="default"),
) -> ProcessedFrame:
    path = DATA_DIR / filename
    if not path.exists() or path.suffix.lower() != ".pcd":
        raise HTTPException(status_code=404, detail=f"PCD file not found: {filename}")

    if camera_stream_service.status()["running"]:
        raise HTTPException(status_code=409, detail="PCD file switching is disabled while camera streaming is active.")

    return build_processed_frame(path, stride, session_id)


def build_processed_frame(path: Path, stride: int, session_id: str) -> ProcessedFrame:
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"PCD file not found: {path.name}")

    try:
        load_started = perf_counter()
        organized_cloud = load_organized_cloud(path)
        load_ms = (perf_counter() - load_started) * 1000
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process {path.name}: {exc}") from exc
    return build_processed_frame_from_cloud(organized_cloud, stride, session_id, load_ms=load_ms)


def build_processed_frame_from_cloud(
    organized_cloud: OrganizedCloud,
    stride: int,
    session_id: str,
    load_ms: float = 0.0,
) -> ProcessedFrame:
    try:
        total_started = perf_counter()
        detect_started = perf_counter()
        detection_bundle = pose_estimator.detect(
            organized_cloud.rgb_image,
            organized_cloud.xyz_map,
            session_id=session_id,
        )
        detect_ms = (perf_counter() - detect_started) * 1000

        sample_started = perf_counter()
        positions, colors = sample_point_cloud(organized_cloud.xyz_map, organized_cloud.rgb_image, stride)
        sample_ms = (perf_counter() - sample_started) * 1000

        encode_started = perf_counter()
        rgb_image_b64 = encode_rgb_image(organized_cloud.rgb_image)
        debug_image_b64 = encode_rgb_image(
            render_debug_overlay(
                organized_cloud.rgb_image,
                detection_bundle.pose_landmarks,
                detection_bundle.hands,
            )
        )
        encode_ms = (perf_counter() - encode_started) * 1000
        total_ms = (perf_counter() - total_started) * 1000
        logger.info(
            "Frame pipeline %s | load=%.1fms detect=%.1fms sample=%.1fms encode=%.1fms total=%.1fms",
            organized_cloud.filename,
            load_ms,
            detect_ms,
            sample_ms,
            encode_ms,
            total_ms + load_ms,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process {organized_cloud.filename}: {exc}") from exc

    return ProcessedFrame(
        filename=organized_cloud.filename,
        width=organized_cloud.width,
        height=organized_cloud.height,
        scale_applied=organized_cloud.scale_applied,
        rgb_image_b64=rgb_image_b64,
        debug_image_b64=debug_image_b64,
        point_cloud=PointCloudPayload(positions=positions, colors=colors),
        joint_points=detection_bundle.joint_points,
        pose_landmarks=detection_bundle.pose_landmarks,
        hands=detection_bundle.hands,
        segments=detection_bundle.segments,
        metrics=detection_bundle.metrics,
    )


@app.post("/api/camera/capture", response_model=ProcessedFrame)
def capture_camera_frame(
    stride: int = Query(default=4, ge=1, le=12),
    session_id: str = Query(default="viewer"),
) -> ProcessedFrame:
    try:
        capture_paths = camera_capture_service.capture()
        return build_processed_frame(capture_paths.pcd_path, stride, session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Camera capture failed: {exc}") from exc


@app.post("/api/camera/stream/start", response_model=CameraStreamStatus)
def start_camera_stream() -> CameraStreamStatus:
    return CameraStreamStatus(**camera_stream_service.start())


@app.post("/api/camera/stream/stop", response_model=CameraStreamStatus)
def stop_camera_stream() -> CameraStreamStatus:
    return CameraStreamStatus(**camera_stream_service.stop())


@app.get("/api/camera/stream/status", response_model=CameraStreamStatus)
def get_camera_stream_status() -> CameraStreamStatus:
    return CameraStreamStatus(**camera_stream_service.status())


@app.get("/api/camera/stream/frame", response_model=ProcessedFrame)
def get_camera_stream_frame(
    stride: int = Query(default=4, ge=1, le=12),
    session_id: str = Query(default="viewer"),
) -> ProcessedFrame:
    request_started = perf_counter()
    snapshot = camera_stream_service.acquire_latest()
    status = camera_stream_service.status()
    if snapshot is None:
        raise HTTPException(status_code=404, detail=status["error"] or "No streamed frame available yet.")
    try:
        frame = build_processed_frame_from_cloud(snapshot.cloud, stride, session_id)
    finally:
        camera_stream_service.release_snapshot(snapshot)
    request_ms = (perf_counter() - request_started) * 1000
    response_logger = logger.info if snapshot.sequence == 1 or snapshot.sequence % 30 == 0 else logger.debug
    response_logger(
        "Stream response ready %s | sequence=%s total=%.1fms",
        snapshot.cloud.filename,
        snapshot.sequence,
        request_ms,
    )
    return frame


@app.get("/api/camera/stream/fingertips", response_model=FingertipFrame)
def get_camera_stream_fingertips(stride: int = Query(default=4, ge=1, le=12)) -> FingertipFrame:
    request_started = perf_counter()
    snapshot = camera_stream_service.acquire_latest()
    status = camera_stream_service.status()
    if snapshot is None:
        raise HTTPException(status_code=404, detail=status["error"] or "No streamed frame available yet.")
    try:
        detect_started = perf_counter()
        fingertips = pose_estimator.detect_fingertips(
            snapshot.cloud.rgb_image,
            snapshot.cloud.xyz_map,
            plane_calibration_service.height_for_point,
        )
        detect_ms = (perf_counter() - detect_started) * 1000
        sample_started = perf_counter()
        positions, colors = sample_point_cloud(snapshot.cloud.xyz_map, snapshot.cloud.rgb_image, stride)
        sample_ms = (perf_counter() - sample_started) * 1000
        encode_started = perf_counter()
        rgb_image_b64 = encode_rgb_image(snapshot.cloud.rgb_image)
        debug_image_b64 = encode_rgb_image(render_fingertip_overlay(snapshot.cloud.rgb_image, fingertips))
        encode_ms = (perf_counter() - encode_started) * 1000
        pipeline_logger = logger.info if snapshot.sequence == 1 or snapshot.sequence % 30 == 0 else logger.debug
        pipeline_logger(
            "Fingertip pipeline %s | sequence=%s detect=%.1fms sample=%.1fms encode=%.1fms total=%.1fms",
            snapshot.cloud.filename,
            snapshot.sequence,
            detect_ms,
            sample_ms,
            encode_ms,
            (perf_counter() - request_started) * 1000,
        )
        return FingertipFrame(
            filename=snapshot.cloud.filename,
            width=snapshot.cloud.width,
            height=snapshot.cloud.height,
            scale_applied=snapshot.cloud.scale_applied,
            rgb_image_b64=rgb_image_b64,
            debug_image_b64=debug_image_b64,
            point_cloud=PointCloudPayload(positions=positions, colors=colors),
            fingertips=fingertips,
            plane=plane_calibration_service.status(),
        )
    finally:
        camera_stream_service.release_snapshot(snapshot)


@app.post("/api/filter/reset")
def reset_filter(session_id: str = Query(default="default")) -> dict[str, str]:
    pose_estimator.reset_filter(session_id)
    return {"status": "reset", "session_id": session_id}
