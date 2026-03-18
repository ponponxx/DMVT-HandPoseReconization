from __future__ import annotations

import logging
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .camera_service import CameraCaptureService
from .camera_stream_service import CameraStreamService
from .models import CameraStreamStatus, PointCloudPayload, ProcessedFrame
from .pcd_service import OrganizedCloud, encode_rgb_image, list_pcd_files, load_organized_cloud, sample_point_cloud
from .pose_service import PoseEstimator, render_debug_overlay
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


@app.get("/api/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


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
    logger.info(
        "Stream response ready %s | sequence=%s total=%.1fms",
        snapshot.cloud.filename,
        snapshot.sequence,
        request_ms,
    )
    return frame


@app.post("/api/filter/reset")
def reset_filter(session_id: str = Query(default="default")) -> dict[str, str]:
    pose_estimator.reset_filter(session_id)
    return {"status": "reset", "session_id": session_id}
