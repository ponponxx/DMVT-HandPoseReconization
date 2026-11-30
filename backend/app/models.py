from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class Point3D(BaseModel):
    x: float
    y: float
    z: float


class PixelCoordInput(BaseModel):
    u: int
    v: int


class PixelCoord(BaseModel):
    u: int
    v: int


class Landmark3D(BaseModel):
    name: str
    pixel: PixelCoord
    point: Point3D | None
    visibility: float | None = None


class SkeletonSegment(BaseModel):
    start: Point3D
    end: Point3D
    group: Literal["pose", "left_hand", "right_hand"]


class JointPoint(BaseModel):
    name: str
    group: Literal["pose", "left_hand", "right_hand"]
    point: Point3D


class HandResult(BaseModel):
    label: Literal["Left", "Right"]
    landmarks: list[Landmark3D]
    palm_center: Point3D | None
    wrist: Point3D | None


class Metrics(BaseModel):
    palm_coordinate: Point3D | None
    wrist_coordinate: Point3D | None
    forearm_length: float | None
    upper_arm_length: float | None


class PointCloudPayload(BaseModel):
    positions: list[list[float]]
    colors: list[list[float]]


class ProcessedFrame(BaseModel):
    filename: str
    width: int
    height: int
    scale_applied: float
    rgb_image_b64: str
    debug_image_b64: str
    point_cloud: PointCloudPayload
    joint_points: list[JointPoint]
    pose_landmarks: list[Landmark3D]
    hands: list[HandResult]
    segments: list[SkeletonSegment]
    metrics: Metrics


class CameraStreamStatus(BaseModel):
    running: bool
    connected: bool
    state: str
    error: str | None
    device_name: str | None
    latest_filename: str | None
    sequence: int | None
    last_frame_at: str | None


class CameraSettings(BaseModel):
    device_ip: str | None
    locked: bool


class CameraSettingsUpdate(BaseModel):
    device_ip: str


class PlaneEquation(BaseModel):
    a: float
    b: float
    c: float
    d: float


class PlaneCalibrationStatus(BaseModel):
    calibrated: bool
    equation: PlaneEquation | None
    points: list[Point3D]


class PlaneCalibrationRequest(BaseModel):
    pixels: list[PixelCoordInput]


class FingertipPoint(BaseModel):
    hand: Literal["Left", "Right"]
    name: str
    pixel: PixelCoord
    point: Point3D | None
    height: float | None


class FingertipFrame(BaseModel):
    filename: str
    width: int
    height: int
    scale_applied: float
    rgb_image_b64: str
    debug_image_b64: str
    point_cloud: PointCloudPayload
    fingertips: list[FingertipPoint]
    plane: PlaneCalibrationStatus
