from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np

from .models import FingertipPoint, HandResult, JointPoint, Landmark3D, Metrics, PixelCoord, Point3D, SkeletonSegment
from .pcd_service import valid_sensor_points


POSE_CONNECTIONS = [
    ("LEFT_SHOULDER", "RIGHT_SHOULDER"),
    ("LEFT_SHOULDER", "LEFT_ELBOW"),
    ("LEFT_ELBOW", "LEFT_WRIST"),
    ("RIGHT_SHOULDER", "RIGHT_ELBOW"),
    ("RIGHT_ELBOW", "RIGHT_WRIST"),
    ("LEFT_SHOULDER", "LEFT_HIP"),
    ("RIGHT_SHOULDER", "RIGHT_HIP"),
    ("LEFT_HIP", "RIGHT_HIP"),
]

HAND_CONNECTIONS = list(mp.solutions.hands.HAND_CONNECTIONS)
HAND_LANDMARK_NAMES = [name for name in mp.solutions.hands.HandLandmark.__members__.keys()]
POSE_LANDMARK_NAMES = [name for name in mp.solutions.pose.PoseLandmark.__members__.keys()]
FINGERTIP_NAMES = {"THUMB_TIP", "INDEX_FINGER_TIP", "MIDDLE_FINGER_TIP", "RING_FINGER_TIP", "PINKY_TIP"}


@dataclass
class DetectionBundle:
    joint_points: list[JointPoint]
    pose_landmarks: list[Landmark3D]
    hands: list[HandResult]
    segments: list[SkeletonSegment]
    metrics: Metrics


class XYLowPassFilter:
    def __init__(self, alpha: float = 0.35) -> None:
        self.alpha = alpha
        self.state: dict[str, tuple[float, float]] = {}

    def apply(self, key: str, point: Point3D | None) -> Point3D | None:
        if point is None:
            return None

        previous = self.state.get(key)
        if previous is None:
            filtered_x, filtered_y = point.x, point.y
        else:
            filtered_x = self.alpha * point.x + (1.0 - self.alpha) * previous[0]
            filtered_y = self.alpha * point.y + (1.0 - self.alpha) * previous[1]

        self.state[key] = (filtered_x, filtered_y)
        return Point3D(x=float(filtered_x), y=float(filtered_y), z=point.z)


class MedianMovingAverageFilter:
    def __init__(self, median_window: int = 3, average_window: int = 8) -> None:
        self._median_window = median_window
        self._average_window = average_window
        self._median_values: deque[float] = deque(maxlen=median_window)
        self._average_values: deque[float] = deque(maxlen=average_window)

    def apply(self, value: float | None) -> float | None:
        if value is None:
            return None

        self._median_values.append(value)
        if len(self._median_values) < self._median_window:
            return None

        median_value = float(np.median(np.array(self._median_values, dtype=np.float32)))
        self._average_values.append(median_value)
        if len(self._average_values) < self._average_window:
            return None

        return float(np.mean(np.array(self._average_values, dtype=np.float32)))


class PoseEstimator:
    def __init__(self, filter_alpha: float = 0.35) -> None:
        self._pose = None
        self._hands = None
        self._filter_alpha = filter_alpha
        self._filters: dict[str, XYLowPassFilter] = {}
        self._fingertip_height_filters: dict[str, MedianMovingAverageFilter] = {}

    @property
    def pose(self):
        if self._pose is None:
            self._pose = mp.solutions.pose.Pose(
                static_image_mode=True,
                model_complexity=2,
                enable_segmentation=False,
                smooth_landmarks=False,
                min_detection_confidence=0.35,
            )
        return self._pose

    @property
    def hands(self):
        if self._hands is None:
            self._hands = mp.solutions.hands.Hands(
                static_image_mode=True,
                max_num_hands=2,
                min_detection_confidence=0.5,
            )
        return self._hands

    def reset_filter(self, session_id: str = "default") -> None:
        self._filters.pop(session_id, None)
        if session_id == "fingertips":
            self._fingertip_height_filters.clear()

    def close(self) -> None:
        for instance_name in ("_pose", "_hands"):
            instance = getattr(self, instance_name)
            if instance is None:
                continue
            try:
                instance.close()
            finally:
                setattr(self, instance_name, None)
        self._filters.clear()
        self._fingertip_height_filters.clear()

    def detect_fingertips(self, rgb_image: np.ndarray, xyz_map: np.ndarray, height_for_point) -> list[FingertipPoint]:
        hand_result = self.hands.process(rgb_image)
        if not hand_result.multi_hand_landmarks or not hand_result.multi_handedness:
            return []

        image_height, image_width = xyz_map.shape[:2]
        fingertips: list[FingertipPoint] = []
        for hand_landmarks, handedness in zip(hand_result.multi_hand_landmarks, hand_result.multi_handedness):
            hand_label = handedness.classification[0].label
            normalized_label = "Left" if hand_label.lower() == "left" else "Right"
            for index, landmark in enumerate(hand_landmarks.landmark):
                name = HAND_LANDMARK_NAMES[index]
                if name not in FINGERTIP_NAMES:
                    continue
                pixel = normalized_to_pixel(landmark.x, landmark.y, image_width, image_height)
                point = lookup_world_point(xyz_map, pixel.u, pixel.v)
                filtered_height = self._filter_fingertip_height(
                    f"{normalized_label}:{name}",
                    height_for_point(point),
                )
                fingertips.append(
                    FingertipPoint(
                        hand=normalized_label,
                        name=name,
                        pixel=pixel,
                        point=point,
                        height=filtered_height,
                    )
                )
        return fingertips

    def _filter_fingertip_height(self, key: str, height: float | None) -> float | None:
        return self._fingertip_height_filters.setdefault(key, MedianMovingAverageFilter()).apply(height)

    def detect(self, rgb_image: np.ndarray, xyz_map: np.ndarray, session_id: str = "default") -> DetectionBundle:
        pose_result = self._run_pose_with_fallback(rgb_image)
        hand_result = self.hands.process(rgb_image)
        xy_filter = self._filters.setdefault(session_id, XYLowPassFilter(alpha=self._filter_alpha))

        pose_landmarks = self._build_pose_landmarks(pose_result.pose_landmarks, xyz_map, xy_filter)
        hands = self._build_hands(hand_result, xyz_map, xy_filter)
        joint_points = self._build_joint_points(pose_landmarks, hands)
        segments = self._build_segments(pose_landmarks, hands)
        metrics = self._build_metrics(pose_landmarks, hands)

        return DetectionBundle(
            joint_points=joint_points,
            pose_landmarks=pose_landmarks,
            hands=hands,
            segments=segments,
            metrics=metrics,
        )

    def _run_pose_with_fallback(self, rgb_image: np.ndarray):
        pose_result = self.pose.process(rgb_image)
        if self._pose_result_is_usable(pose_result):
            return pose_result

        enhanced_rgb = enhance_pose_input(rgb_image)
        enhanced_result = self.pose.process(enhanced_rgb)
        return enhanced_result if self._pose_result_is_usable(enhanced_result) else pose_result

    def _pose_result_is_usable(self, pose_result) -> bool:
        if pose_result.pose_landmarks is None:
            return False

        torso_names = [
            "LEFT_SHOULDER",
            "RIGHT_SHOULDER",
            "LEFT_HIP",
            "RIGHT_HIP",
        ]
        visibility_values = []
        for landmark_name in torso_names:
            landmark = pose_result.pose_landmarks.landmark[mp.solutions.pose.PoseLandmark[landmark_name].value]
            visibility_values.append(float(landmark.visibility))

        return float(np.mean(visibility_values)) >= 0.45

    def _build_pose_landmarks(
        self,
        pose_landmarks,
        xyz_map: np.ndarray,
        xy_filter: XYLowPassFilter,
    ) -> list[Landmark3D]:
        if pose_landmarks is None:
            return []

        result: list[Landmark3D] = []
        height, width = xyz_map.shape[:2]
        for index, landmark in enumerate(pose_landmarks.landmark):
            pixel = normalized_to_pixel(landmark.x, landmark.y, width, height)
            sensor_point = lookup_world_point(xyz_map, pixel.u, pixel.v)
            filtered_point = xy_filter.apply(f"pose:{POSE_LANDMARK_NAMES[index]}", sensor_point)
            result.append(
                Landmark3D(
                    name=POSE_LANDMARK_NAMES[index],
                    pixel=pixel,
                    point=filtered_point,
                    visibility=float(landmark.visibility),
                )
            )
        return result

    def _build_hands(
        self,
        hand_result,
        xyz_map: np.ndarray,
        xy_filter: XYLowPassFilter,
    ) -> list[HandResult]:
        if not hand_result.multi_hand_landmarks or not hand_result.multi_handedness:
            return []

        height, width = xyz_map.shape[:2]
        hands: list[HandResult] = []
        for hand_landmarks, handedness in zip(
            hand_result.multi_hand_landmarks,
            hand_result.multi_handedness,
        ):
            hand_label = handedness.classification[0].label
            landmarks: list[Landmark3D] = []

            for index, landmark in enumerate(hand_landmarks.landmark):
                pixel = normalized_to_pixel(landmark.x, landmark.y, width, height)
                sensor_point = lookup_world_point(xyz_map, pixel.u, pixel.v)
                filtered_point = xy_filter.apply(f"hand:{hand_label}:{HAND_LANDMARK_NAMES[index]}", sensor_point)
                landmarks.append(
                    Landmark3D(
                        name=HAND_LANDMARK_NAMES[index],
                        pixel=pixel,
                        point=filtered_point,
                    )
                )

            palm_center = average_points(
                landmark.point
                for landmark in landmarks
                if landmark.name in {"WRIST", "INDEX_FINGER_MCP", "MIDDLE_FINGER_MCP", "RING_FINGER_MCP", "PINKY_MCP"}
            )
            wrist = next((landmark.point for landmark in landmarks if landmark.name == "WRIST"), None)
            hands.append(
                HandResult(
                    label="Left" if hand_label.lower() == "left" else "Right",
                    landmarks=landmarks,
                    palm_center=palm_center,
                    wrist=wrist,
                )
            )

        return hands

    def _build_joint_points(self, pose_landmarks: list[Landmark3D], hands: list[HandResult]) -> list[JointPoint]:
        joint_points: list[JointPoint] = []

        for landmark in pose_landmarks:
            if landmark.point is None:
                continue
            joint_points.append(JointPoint(name=landmark.name, group="pose", point=landmark.point))

        for hand in hands:
            group = "left_hand" if hand.label == "Left" else "right_hand"
            for landmark in hand.landmarks:
                if landmark.point is None:
                    continue
                joint_points.append(JointPoint(name=landmark.name, group=group, point=landmark.point))

        return joint_points

    def _build_segments(self, pose_landmarks: list[Landmark3D], hands: list[HandResult]) -> list[SkeletonSegment]:
        segments: list[SkeletonSegment] = []

        pose_map = {landmark.name: landmark.point for landmark in pose_landmarks}
        for start_name, end_name in POSE_CONNECTIONS:
            start = pose_map.get(start_name)
            end = pose_map.get(end_name)
            if start and end:
                segments.append(SkeletonSegment(start=start, end=end, group="pose"))

        for hand in hands:
            point_map = {landmark.name: landmark.point for landmark in hand.landmarks}
            for start_idx, end_idx in HAND_CONNECTIONS:
                start = point_map.get(HAND_LANDMARK_NAMES[start_idx])
                end = point_map.get(HAND_LANDMARK_NAMES[end_idx])
                if start and end:
                    segments.append(
                        SkeletonSegment(
                            start=start,
                            end=end,
                            group="left_hand" if hand.label == "Left" else "right_hand",
                        )
                    )

        return segments

    def _build_metrics(self, pose_landmarks: list[Landmark3D], hands: list[HandResult]) -> Metrics:
        if not hands:
            return Metrics(
                palm_coordinate=None,
                wrist_coordinate=None,
                forearm_length=None,
                upper_arm_length=None,
            )

        primary_hand = next((hand for hand in hands if hand.palm_center and hand.wrist), hands[0])
        side = "LEFT" if primary_hand.label == "Left" else "RIGHT"
        pose_map = {landmark.name: landmark.point for landmark in pose_landmarks}

        wrist = primary_hand.wrist
        elbow = pose_map.get(f"{side}_ELBOW")
        shoulder = pose_map.get(f"{side}_SHOULDER")

        return Metrics(
            palm_coordinate=primary_hand.palm_center,
            wrist_coordinate=wrist,
            forearm_length=distance_between(wrist, elbow),
            upper_arm_length=distance_between(elbow, shoulder),
        )


def normalized_to_pixel(x: float, y: float, width: int, height: int) -> PixelCoord:
    # MediaPipe outputs normalized coordinates in [0, 1]. Convert them back to image pixels
    # before looking up the organized RGBXYZ matrix at xyz_map[v, u].
    u = int(round(x * (width - 1)))
    v = int(round(y * (height - 1)))
    return PixelCoord(
        u=min(max(u, 0), width - 1),
        v=min(max(v, 0), height - 1),
    )


def lookup_world_point(xyz_map: np.ndarray, u: int, v: int) -> Point3D | None:
    height, width = xyz_map.shape[:2]
    center_point = xyz_map[v, u]
    center_valid = bool(valid_sensor_points(center_point.reshape(1, 3))[0])

    for radius in range(1, 3):
        u_min = max(0, u - radius)
        u_max = min(width, u + radius + 1)
        v_min = max(0, v - radius)
        v_max = min(height, v + radius + 1)
        patch = xyz_map[v_min:v_max, u_min:u_max]
        flat_patch = patch.reshape(-1, 3)
        valid_mask = valid_sensor_points(flat_patch)
        valid = flat_patch[valid_mask]
        if len(valid):
            z_value = robust_patch_median_z(valid)
            xy_source = center_point if center_valid else nearest_valid_point(patch, u - u_min, v - v_min)
            if xy_source is None:
                continue
            return Point3D(
                x=float(xy_source[0]),
                y=float(xy_source[1]),
                z=float(z_value),
            )
    return None


def robust_patch_median_z(valid_points: np.ndarray) -> float:
    median_z = float(np.median(valid_points[:, 2]))
    depth_tolerance = max(0.01, median_z * 0.05)
    depth_inliers = valid_points[np.abs(valid_points[:, 2] - median_z) <= depth_tolerance]
    points = depth_inliers if len(depth_inliers) else valid_points
    return float(np.median(points[:, 2]))


def nearest_valid_point(patch: np.ndarray, center_u: int, center_v: int) -> np.ndarray | None:
    height, width = patch.shape[:2]
    best_distance = None
    best_point: np.ndarray | None = None

    for local_v in range(height):
        for local_u in range(width):
            point = patch[local_v, local_u]
            if not valid_sensor_points(point.reshape(1, 3))[0]:
                continue
            distance = abs(local_u - center_u) + abs(local_v - center_v)
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best_point = point

    return best_point


def average_points(points) -> Point3D | None:
    valid = np.array([[point.x, point.y, point.z] for point in points if point is not None], dtype=np.float32)
    if valid.size == 0:
        return None
    mean_point = valid.mean(axis=0)
    return Point3D(x=float(mean_point[0]), y=float(mean_point[1]), z=float(mean_point[2]))


def distance_between(a: Point3D | None, b: Point3D | None) -> float | None:
    if a is None or b is None:
        return None
    vector = np.array([a.x - b.x, a.y - b.y, a.z - b.z], dtype=np.float32)
    return float(np.linalg.norm(vector))


def render_debug_overlay(
    rgb_image: np.ndarray,
    pose_landmarks: list[Landmark3D],
    hands: list[HandResult],
) -> np.ndarray:
    overlay = cv2.cvtColor(rgb_image.copy(), cv2.COLOR_RGB2BGR)

    draw_landmarks(overlay, pose_landmarks, (30, 144, 255), draw_labels=False)
    for hand in hands:
        color = (20, 220, 180) if hand.label == "Left" else (255, 160, 60)
        draw_landmarks(overlay, hand.landmarks, color, draw_labels=False)

    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)


def render_fingertip_overlay(rgb_image: np.ndarray, fingertips: list[FingertipPoint]) -> np.ndarray:
    overlay = cv2.cvtColor(rgb_image.copy(), cv2.COLOR_RGB2BGR)
    for fingertip in fingertips:
        color = (20, 220, 180) if fingertip.hand == "Left" else (255, 160, 60)
        u = fingertip.pixel.u
        v = fingertip.pixel.v
        cv2.circle(overlay, (u, v), 7, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(overlay, (u, v), 11, (255, 255, 255), 2, lineType=cv2.LINE_AA)
        label = f"{fingertip.hand[0]} {fingertip.name.replace('_FINGER', '').replace('_TIP', '')}"
        cv2.putText(
            overlay,
            label,
            (u + 10, max(v - 10, 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )
    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)


def draw_landmarks(
    image: np.ndarray,
    landmarks: list[Landmark3D],
    color: tuple[int, int, int],
    draw_labels: bool,
) -> None:
    for landmark in landmarks:
        u = landmark.pixel.u
        v = landmark.pixel.v
        cv2.circle(image, (u, v), 4, color, -1, lineType=cv2.LINE_AA)
        if draw_labels:
            cv2.putText(
                image,
                landmark.name,
                (u + 6, v - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                color,
                1,
            cv2.LINE_AA,
            )


def enhance_pose_input(rgb_image: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    l_channel = clahe.apply(l_channel)

    merged_lab = cv2.merge((l_channel, a_channel, b_channel))
    enhanced_bgr = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)

    hsv = cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.12, 0, 255)
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] * 1.05, 0, 255)
    enhanced_bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return cv2.cvtColor(enhanced_bgr, cv2.COLOR_BGR2RGB)
