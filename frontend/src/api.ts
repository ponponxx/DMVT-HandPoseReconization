import type {
  CameraSettings,
  CameraStreamStatus,
  FingertipFrame,
  PixelCoord,
  PlaneCalibrationStatus,
  ProcessedFrame,
} from "./types";

const API_BASE = import.meta.env.VITE_API_BASE ?? "http://127.0.0.1:8000";

export async function fetchPcdFiles(): Promise<string[]> {
  const response = await fetch(`${API_BASE}/api/pcd-files?ts=${Date.now()}`, {
    cache: "no-store",
  });
  if (!response.ok) {
    throw new Error("Failed to load PCD file list.");
  }
  const payload = (await response.json()) as { files: string[] };
  return payload.files;
}

export async function fetchCameraSettings(): Promise<CameraSettings> {
  const response = await fetch(`${API_BASE}/api/camera/settings?ts=${Date.now()}`, {
    cache: "no-store",
  });
  if (!response.ok) {
    const payload = (await response.json()) as { detail?: string };
    throw new Error(payload.detail ?? "Failed to load camera settings.");
  }
  return (await response.json()) as CameraSettings;
}

export async function updateCameraSettings(deviceIp: string): Promise<CameraSettings> {
  const response = await fetch(`${API_BASE}/api/camera/settings`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ device_ip: deviceIp }),
  });
  if (!response.ok) {
    const payload = (await response.json()) as { detail?: string };
    throw new Error(payload.detail ?? "Failed to update camera settings.");
  }
  return (await response.json()) as CameraSettings;
}

export async function fetchProcessedFrame(filename: string, stride: number): Promise<ProcessedFrame> {
  const response = await fetch(
    `${API_BASE}/api/process/${encodeURIComponent(filename)}?stride=${stride}&session_id=viewer`,
  );
  if (!response.ok) {
    const payload = (await response.json()) as { detail?: string };
    throw new Error(payload.detail ?? "Failed to process frame.");
  }
  return (await response.json()) as ProcessedFrame;
}

export async function captureCameraFrame(stride: number): Promise<ProcessedFrame> {
  const response = await fetch(`${API_BASE}/api/camera/capture?stride=${stride}&session_id=viewer`, {
    method: "POST",
  });
  if (!response.ok) {
    const payload = (await response.json()) as { detail?: string };
    throw new Error(payload.detail ?? "Failed to capture frame from camera.");
  }
  return (await response.json()) as ProcessedFrame;
}

export async function startCameraStream(): Promise<CameraStreamStatus> {
  const response = await fetch(`${API_BASE}/api/camera/stream/start`, { method: "POST" });
  if (!response.ok) {
    const payload = (await response.json()) as { detail?: string };
    throw new Error(payload.detail ?? "Failed to start camera stream.");
  }
  return (await response.json()) as CameraStreamStatus;
}

export async function stopCameraStream(): Promise<CameraStreamStatus> {
  const response = await fetch(`${API_BASE}/api/camera/stream/stop`, { method: "POST" });
  if (!response.ok) {
    const payload = (await response.json()) as { detail?: string };
    throw new Error(payload.detail ?? "Failed to stop camera stream.");
  }
  return (await response.json()) as CameraStreamStatus;
}

export async function fetchCameraStreamStatus(): Promise<CameraStreamStatus> {
  const response = await fetch(`${API_BASE}/api/camera/stream/status?ts=${Date.now()}`, {
    cache: "no-store",
  });
  if (!response.ok) {
    const payload = (await response.json()) as { detail?: string };
    throw new Error(payload.detail ?? "Failed to get camera stream status.");
  }
  return (await response.json()) as CameraStreamStatus;
}

export async function fetchCameraStreamFrame(stride: number): Promise<ProcessedFrame> {
  const response = await fetch(`${API_BASE}/api/camera/stream/frame?stride=${stride}&session_id=viewer`);
  if (!response.ok) {
    const payload = (await response.json()) as { detail?: string };
    throw new Error(payload.detail ?? "Failed to get latest stream frame.");
  }
  return (await response.json()) as ProcessedFrame;
}

export async function fetchCameraStreamFingertips(stride: number): Promise<FingertipFrame> {
  const response = await fetch(`${API_BASE}/api/camera/stream/fingertips?stride=${stride}&ts=${Date.now()}`, {
    cache: "no-store",
  });
  if (!response.ok) {
    const payload = (await response.json()) as { detail?: string };
    throw new Error(payload.detail ?? "Failed to get latest fingertips.");
  }
  return (await response.json()) as FingertipFrame;
}

export async function fetchPlaneCalibration(): Promise<PlaneCalibrationStatus> {
  const response = await fetch(`${API_BASE}/api/plane?ts=${Date.now()}`, {
    cache: "no-store",
  });
  if (!response.ok) {
    const payload = (await response.json()) as { detail?: string };
    throw new Error(payload.detail ?? "Failed to load plane calibration.");
  }
  return (await response.json()) as PlaneCalibrationStatus;
}

export async function calibratePlane(pixels: PixelCoord[]): Promise<PlaneCalibrationStatus> {
  const response = await fetch(`${API_BASE}/api/plane/calibrate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ pixels }),
  });
  if (!response.ok) {
    const payload = (await response.json()) as { detail?: string };
    throw new Error(payload.detail ?? "Failed to calibrate plane.");
  }
  return (await response.json()) as PlaneCalibrationStatus;
}

export async function clearPlaneCalibration(): Promise<PlaneCalibrationStatus> {
  const response = await fetch(`${API_BASE}/api/plane`, { method: "DELETE" });
  if (!response.ok) {
    const payload = (await response.json()) as { detail?: string };
    throw new Error(payload.detail ?? "Failed to clear plane calibration.");
  }
  return (await response.json()) as PlaneCalibrationStatus;
}
