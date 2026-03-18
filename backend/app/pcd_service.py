from __future__ import annotations

import base64
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d


@dataclass
class OrganizedCloud:
    filename: str
    width: int
    height: int
    scale_applied: float
    xyz_map: np.ndarray
    rgb_image: np.ndarray


def list_pcd_files(data_dir: Path) -> list[str]:
    return sorted(path.name for path in data_dir.glob("*.pcd"))


def create_organized_cloud(filename: str, xyz_map: np.ndarray, rgb_image: np.ndarray) -> OrganizedCloud:
    if xyz_map.ndim != 3 or xyz_map.shape[2] != 3:
        raise ValueError("xyz_map must have shape (H, W, 3).")
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3:
        raise ValueError("rgb_image must have shape (H, W, 3).")
    if xyz_map.shape[:2] != rgb_image.shape[:2]:
        raise ValueError("xyz_map and rgb_image dimensions do not match.")

    points = xyz_map.reshape(-1, 3).astype(np.float32, copy=False)
    scale_applied = infer_metric_scale(points)
    scaled_xyz_map = xyz_map.astype(np.float32, copy=False) * scale_applied
    height, width = rgb_image.shape[:2]

    return OrganizedCloud(
        filename=filename,
        width=width,
        height=height,
        scale_applied=scale_applied,
        xyz_map=scaled_xyz_map,
        rgb_image=np.ascontiguousarray(rgb_image.astype(np.uint8, copy=False)),
    )


def _read_pcd_header(path: Path) -> dict[str, str]:
    header: dict[str, str] = {}
    with path.open("rb") as handle:
        while True:
            raw_line = handle.readline()
            if not raw_line:
                break
            line = raw_line.decode("ascii", errors="ignore").strip()
            if not line:
                continue
            if line.startswith("DATA"):
                header["DATA"] = line.split(maxsplit=1)[1]
                break
            if line.startswith("#"):
                continue
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                header[parts[0].upper()] = parts[1]
    return header


def _resolve_dimensions(header: dict[str, str], point_count: int) -> tuple[int, int]:
    width = int(header.get("WIDTH", "0") or 0)
    height = int(header.get("HEIGHT", "0") or 0)
    if width and height:
        if width * height != point_count:
            raise ValueError(
                f"PCD width*height ({width}x{height}) does not match point count {point_count}."
            )
        return width, height
    if point_count == 640 * 480:
        return 640, 480
    raise ValueError("Unable to infer organized point cloud dimensions from the PCD header.")


def load_organized_cloud(path: Path) -> OrganizedCloud:
    pcd = o3d.io.read_point_cloud(str(path))
    points = np.asarray(pcd.points, dtype=np.float32)
    if points.size == 0:
        raise ValueError(f"PCD has no points: {path.name}")

    header = _read_pcd_header(path)
    width, height = _resolve_dimensions(header, len(points))
    xyz_map = points.reshape(height, width, 3)

    colors = np.asarray(pcd.colors, dtype=np.float32)
    if colors.shape != points.shape:
        colors = np.zeros_like(points, dtype=np.float32)
    rgb_image = np.clip(colors.reshape(height, width, 3) * 255.0, 0, 255).astype(np.uint8)

    return create_organized_cloud(path.name, xyz_map, rgb_image)


def encode_rgb_image(rgb_image: np.ndarray) -> str:
    bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    success, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not success:
        raise ValueError("Failed to encode RGB preview image.")
    image_b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{image_b64}"


def sample_point_cloud(xyz_map: np.ndarray, rgb_image: np.ndarray, stride: int) -> tuple[list[list[float]], list[list[float]]]:
    sampled_points = xyz_map[::stride, ::stride, :].reshape(-1, 3)
    sampled_colors = rgb_image[::stride, ::stride, :].reshape(-1, 3).astype(np.float32) / 255.0
    valid_mask = valid_sensor_points(sampled_points)
    filtered_points = sampled_points[valid_mask]
    filtered_colors = sampled_colors[valid_mask]
    return filtered_points.tolist(), filtered_colors.tolist()


def valid_sensor_points(points: np.ndarray) -> np.ndarray:
    finite_mask = np.isfinite(points).all(axis=1)
    non_zero_mask = np.linalg.norm(points, axis=1) > 1e-6
    positive_depth_mask = points[:, 2] > 1e-6
    return finite_mask & non_zero_mask & positive_depth_mask


def infer_metric_scale(points: np.ndarray) -> float:
    valid_mask = valid_sensor_points(points)
    if not np.any(valid_mask):
        return 1.0
    max_abs = float(np.nanmax(np.abs(points[valid_mask])))
    return 0.001 if max_abs > 20.0 else 1.0
