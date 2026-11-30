export type Point3D = {
  x: number;
  y: number;
  z: number;
};

export type PixelCoord = {
  u: number;
  v: number;
};

export type Landmark3D = {
  name: string;
  pixel: PixelCoord;
  point: Point3D | null;
  visibility?: number | null;
};

export type HandResult = {
  label: "Left" | "Right";
  landmarks: Landmark3D[];
  palm_center: Point3D | null;
  wrist: Point3D | null;
};

export type SkeletonSegment = {
  start: Point3D;
  end: Point3D;
  group: "pose" | "left_hand" | "right_hand";
};

export type JointPoint = {
  name: string;
  group: "pose" | "left_hand" | "right_hand";
  point: Point3D;
};

export type Metrics = {
  palm_coordinate: Point3D | null;
  wrist_coordinate: Point3D | null;
  forearm_length: number | null;
  upper_arm_length: number | null;
};

export type ProcessedFrame = {
  filename: string;
  width: number;
  height: number;
  scale_applied: number;
  rgb_image_b64: string;
  debug_image_b64: string;
  point_cloud: {
    positions: number[][];
    colors: number[][];
  };
  joint_points: JointPoint[];
  pose_landmarks: Landmark3D[];
  hands: HandResult[];
  segments: SkeletonSegment[];
  metrics: Metrics;
};

export type CameraStreamStatus = {
  running: boolean;
  connected: boolean;
  state: string;
  error: string | null;
  device_name: string | null;
  latest_filename: string | null;
  sequence: number | null;
  last_frame_at: string | null;
};

export type CameraSettings = {
  device_ip: string | null;
  locked: boolean;
};

export type PlaneEquation = {
  a: number;
  b: number;
  c: number;
  d: number;
};

export type PlaneCalibrationStatus = {
  calibrated: boolean;
  equation: PlaneEquation | null;
  points: Point3D[];
};

export type FingertipPoint = {
  hand: "Left" | "Right";
  name: string;
  pixel: PixelCoord;
  point: Point3D | null;
  height: number | null;
};

export type FingertipFrame = {
  filename: string;
  width: number;
  height: number;
  scale_applied: number;
  rgb_image_b64: string;
  debug_image_b64: string;
  point_cloud: {
    positions: number[][];
    colors: number[][];
  };
  fingertips: FingertipPoint[];
  plane: PlaneCalibrationStatus;
};
