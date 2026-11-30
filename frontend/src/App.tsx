import { OrbitControls } from "@react-three/drei";
import { Canvas } from "@react-three/fiber";
import type { Dispatch, MouseEvent, SetStateAction } from "react";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";

import {
  calibratePlane,
  clearPlaneCalibration,
  fetchCameraSettings,
  fetchCameraStreamFingertips,
  fetchCameraStreamStatus,
  fetchPcdFiles,
  fetchPlaneCalibration,
  fetchProcessedFrame,
  startCameraStream,
  stopCameraStream,
  updateCameraSettings,
} from "./api";
import type {
  CameraStreamStatus,
  FingertipFrame,
  FingertipPoint,
  Metrics,
  PixelCoord,
  PlaneCalibrationStatus,
  Point3D,
  ProcessedFrame,
  SkeletonSegment,
} from "./types";

function formatPoint(point: Point3D | null): string {
  if (!point) {
    return "N/A";
  }
  return `${point.x.toFixed(3)}, ${point.y.toFixed(3)}, ${point.z.toFixed(3)}`;
}

function formatLength(length: number | null): string {
  return length === null ? "N/A" : `${length.toFixed(3)} m`;
}

function formatD(value: number | null): string {
  return value === null ? "N/A" : `${value.toFixed(1)} mm`;
}

function PointCloudLayer({ frame }: { frame: ProcessedFrame }) {
  const resources = useMemo(() => {
    const nextGeometry = new THREE.BufferGeometry();
    const positions = new Float32Array(frame.point_cloud.positions.flat());
    const colors = new Float32Array(frame.point_cloud.colors.flat());
    nextGeometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    nextGeometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    return {
      geometry: nextGeometry,
      material: new THREE.PointsMaterial({ size: 0.008, vertexColors: true, sizeAttenuation: true }),
    };
  }, [frame.filename, frame.point_cloud.positions, frame.point_cloud.colors]);

  useEffect(
    () => () => {
      resources.geometry.dispose();
      resources.material.dispose();
    },
    [resources],
  );

  return <points key={frame.filename} geometry={resources.geometry} material={resources.material} />;
}

function FingertipCloudLayer({ frame }: { frame: FingertipFrame }) {
  const resources = useMemo(() => {
    const pointGeometry = new THREE.BufferGeometry();
    const positions = new Float32Array(frame.point_cloud.positions.flat());
    const colors = new Float32Array(frame.point_cloud.colors.flat());
    pointGeometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    pointGeometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));

    return {
      pointGeometry,
      pointMaterial: new THREE.PointsMaterial({ size: 0.008, vertexColors: true, sizeAttenuation: true }),
      markerGeometry: new THREE.SphereGeometry(0.018, 20, 20),
      leftMaterial: new THREE.MeshStandardMaterial({
        color: "#2dd4bf",
        emissive: "#2dd4bf",
        emissiveIntensity: 0.65,
      }),
      rightMaterial: new THREE.MeshStandardMaterial({
        color: "#60a5fa",
        emissive: "#60a5fa",
        emissiveIntensity: 0.65,
      }),
    };
  }, [frame.filename, frame.point_cloud.positions, frame.point_cloud.colors]);

  useEffect(
    () => () => {
      resources.pointGeometry.dispose();
      resources.pointMaterial.dispose();
      resources.markerGeometry.dispose();
      resources.leftMaterial.dispose();
      resources.rightMaterial.dispose();
    },
    [resources],
  );

  const validFingertips = useMemo(() => frame.fingertips.filter((tip) => tip.point), [frame.fingertips]);

  return (
    <group key={frame.filename}>
      <points geometry={resources.pointGeometry} material={resources.pointMaterial} />
      {validFingertips.map((tip) => (
        <mesh
          key={`${tip.hand}:${tip.name}`}
          geometry={resources.markerGeometry}
          material={tip.hand === "Left" ? resources.leftMaterial : resources.rightMaterial}
          position={[tip.point!.x, tip.point!.y, tip.point!.z]}
        />
      ))}
    </group>
  );
}

function SkeletonTube({ segment }: { segment: SkeletonSegment }) {
  const geometry = useMemo(() => {
    const start = new THREE.Vector3(segment.start.x, segment.start.y, segment.start.z);
    const end = new THREE.Vector3(segment.end.x, segment.end.y, segment.end.z);
    const curve = new THREE.CatmullRomCurve3([start, end]);
    return new THREE.TubeGeometry(curve, 8, 0.006, 10, false);
  }, [segment.start.x, segment.start.y, segment.start.z, segment.end.x, segment.end.y, segment.end.z]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  const color =
    segment.group === "pose" ? "#f97316" : segment.group === "left_hand" ? "#14b8a6" : "#3b82f6";

  return (
    <mesh geometry={geometry}>
      <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.35} />
    </mesh>
  );
}

function JointMarker({
  point,
  group,
}: {
  point: Point3D;
  group: "pose" | "left_hand" | "right_hand";
}) {
  const color = group === "pose" ? "#fb923c" : group === "left_hand" ? "#2dd4bf" : "#60a5fa";
  return (
    <mesh position={[point.x, point.y, point.z]}>
      <sphereGeometry args={[0.012, 18, 18]} />
      <meshStandardMaterial color={color} emissive={color} emissiveIntensity={0.45} />
    </mesh>
  );
}

function Scene({ frame }: { frame: ProcessedFrame }) {
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const controlsInitializedRef = useRef(false);
  const center = useMemo(() => {
    const positions = frame.point_cloud.positions;
    if (!positions.length) {
      return [0, 0, 0] as const;
    }

    let sumX = 0;
    let sumY = 0;
    let sumZ = 0;
    for (const [x, y, z] of positions) {
      sumX += x;
      sumY += y;
      sumZ += z;
    }
    const count = positions.length;
    return [sumX / count, sumY / count, sumZ / count] as const;
  }, [frame]);

  const orbitTarget = useMemo(() => [-center[0], -center[1], -center[2]] as const, [center]);

  useEffect(() => {
    const controls = controlsRef.current;
    if (!controls || controlsInitializedRef.current) {
      return;
    }
    controls.target.set(orbitTarget[0], orbitTarget[1], orbitTarget[2]);
    controls.update();
    controlsInitializedRef.current = true;
  }, [orbitTarget]);

  return (
    <>
      <ambientLight intensity={0.8} />
      <directionalLight position={[4, 4, 4]} intensity={1.3} />
      <group rotation={[Math.PI, 0, 0]} position={[-center[0], -center[1], -center[2]]}>
        <PointCloudLayer frame={frame} />
        {frame.segments.map((segment, index) => (
          <SkeletonTube key={`${segment.group}-${index}`} segment={segment} />
        ))}
        {frame.joint_points.map((joint, index) => (
          <JointMarker key={`${joint.group}:${joint.name}:${index}`} point={joint.point} group={joint.group} />
        ))}
      </group>
      <OrbitControls
        ref={controlsRef}
        makeDefault
        enablePan
        enableRotate
        enableZoom
        zoomSpeed={2.2}
        mouseButtons={{
          LEFT: THREE.MOUSE.ROTATE,
          MIDDLE: THREE.MOUSE.DOLLY,
          RIGHT: THREE.MOUSE.PAN,
        }}
      />
    </>
  );
}

function FingertipScene({ frame }: { frame: FingertipFrame }) {
  const controlsRef = useRef<OrbitControlsImpl | null>(null);
  const controlsInitializedRef = useRef(false);
  const center = useMemo(() => {
    const positions = frame.point_cloud.positions;
    if (!positions.length) {
      return [0, 0, 0] as const;
    }
    let sumX = 0;
    let sumY = 0;
    let sumZ = 0;
    for (const [x, y, z] of positions) {
      sumX += x;
      sumY += y;
      sumZ += z;
    }
    const count = positions.length;
    return [sumX / count, sumY / count, sumZ / count] as const;
  }, [frame]);
  const orbitTarget = useMemo(() => [-center[0], -center[1], -center[2]] as const, [center]);

  useEffect(() => {
    const controls = controlsRef.current;
    if (!controls || controlsInitializedRef.current) {
      return;
    }
    controls.target.set(orbitTarget[0], orbitTarget[1], orbitTarget[2]);
    controls.update();
    controlsInitializedRef.current = true;
  }, [orbitTarget]);

  return (
    <>
      <ambientLight intensity={0.8} />
      <directionalLight position={[4, 4, 4]} intensity={1.3} />
      <group rotation={[Math.PI, 0, 0]} position={[-center[0], -center[1], -center[2]]}>
        <FingertipCloudLayer frame={frame} />
      </group>
      <OrbitControls
        ref={controlsRef}
        makeDefault
        enablePan
        enableRotate
        enableZoom
        zoomSpeed={2.2}
        mouseButtons={{
          LEFT: THREE.MOUSE.ROTATE,
          MIDDLE: THREE.MOUSE.DOLLY,
          RIGHT: THREE.MOUSE.PAN,
        }}
      />
    </>
  );
}

function MetricCard({ title, value, accent }: { title: string; value: string; accent: string }) {
  return (
    <article className="metric-card" style={{ ["--accent" as string]: accent }}>
      <span>{title}</span>
      <strong>{value}</strong>
    </article>
  );
}

function MetricsPanel({ metrics }: { metrics: Metrics }) {
  return (
    <section className="metrics-grid">
      <MetricCard title="Palm Coordinate" value={formatPoint(metrics.palm_coordinate)} accent="#14b8a6" />
      <MetricCard title="Wrist Coordinate" value={formatPoint(metrics.wrist_coordinate)} accent="#3b82f6" />
      <MetricCard title="Forearm Length" value={formatLength(metrics.forearm_length)} accent="#f97316" />
      <MetricCard title="Upper Arm Length" value={formatLength(metrics.upper_arm_length)} accent="#ef4444" />
    </section>
  );
}

function IndexDCard({
  hand,
  fingertip,
  lower,
  upper,
  onLowerChange,
  onUpperChange,
}: {
  hand: "Left" | "Right";
  fingertip: FingertipPoint | undefined;
  lower: number;
  upper: number;
  onLowerChange: (value: number) => void;
  onUpperChange: (value: number) => void;
}) {
  const d = fingertip?.height ?? null;
  const outOfRange = d !== null && (d < lower || d > upper);
  return (
    <article className="index-d-card">
      <span>{hand} Index D</span>
      <strong className={outOfRange ? "alert" : ""}>{formatD(d)}</strong>
      <div className="threshold-grid">
        <label>
          Lower
          <input type="number" value={lower} onChange={(event) => onLowerChange(Number(event.target.value))} />
        </label>
        <label>
          Upper
          <input type="number" value={upper} onChange={(event) => onUpperChange(Number(event.target.value))} />
        </label>
      </div>
    </article>
  );
}

function IndexDPanel({
  fingertips,
  thresholds,
  setThresholds,
}: {
  fingertips: FingertipPoint[];
  thresholds: Record<"Left" | "Right", { lower: number; upper: number }>;
  setThresholds: Dispatch<SetStateAction<Record<"Left" | "Right", { lower: number; upper: number }>>>;
}) {
  const leftIndex = fingertips.find((tip) => tip.hand === "Left" && tip.name === "INDEX_FINGER_TIP");
  const rightIndex = fingertips.find((tip) => tip.hand === "Right" && tip.name === "INDEX_FINGER_TIP");
  return (
    <section className="index-d-panel">
      <IndexDCard
        hand="Left"
        fingertip={leftIndex}
        lower={thresholds.Left.lower}
        upper={thresholds.Left.upper}
        onLowerChange={(lower) => setThresholds((current) => ({ ...current, Left: { ...current.Left, lower } }))}
        onUpperChange={(upper) => setThresholds((current) => ({ ...current, Left: { ...current.Left, upper } }))}
      />
      <IndexDCard
        hand="Right"
        fingertip={rightIndex}
        lower={thresholds.Right.lower}
        upper={thresholds.Right.upper}
        onLowerChange={(lower) => setThresholds((current) => ({ ...current, Right: { ...current.Right, lower } }))}
        onUpperChange={(upper) => setThresholds((current) => ({ ...current, Right: { ...current.Right, upper } }))}
      />
    </section>
  );
}

export default function App() {
  const lastStreamSequenceRef = useRef<number | null>(null);
  const [files, setFiles] = useState<string[]>([]);
  const [selectedFile, setSelectedFile] = useState("");
  const [stride, setStride] = useState(4);
  const [frame, setFrame] = useState<ProcessedFrame | null>(null);
  const [fingertipFrame, setFingertipFrame] = useState<FingertipFrame | null>(null);
  const [planeStatus, setPlaneStatus] = useState<PlaneCalibrationStatus>({
    calibrated: false,
    equation: null,
    points: [],
  });
  const [activeTab, setActiveTab] = useState<"viewer" | "plane">("viewer");
  const [calibrationPixels, setCalibrationPixels] = useState<PixelCoord[]>([]);
  const [calibratingPlane, setCalibratingPlane] = useState(false);
  const [indexDThresholds, setIndexDThresholds] = useState<Record<"Left" | "Right", { lower: number; upper: number }>>({
    Left: { lower: 10, upper: 80 },
    Right: { lower: 10, upper: 80 },
  });
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [streamActionPending, setStreamActionPending] = useState<"starting" | "stopping" | null>(null);
  const [cameraIpInput, setCameraIpInput] = useState("192.168.1.77");
  const [savedCameraIp, setSavedCameraIp] = useState("192.168.1.77");
  const [cameraSettingsSaving, setCameraSettingsSaving] = useState(false);
  const [streamStatus, setStreamStatus] = useState<CameraStreamStatus>({
    running: false,
    connected: false,
    state: "stopped",
    error: null,
    device_name: null,
    latest_filename: null,
    sequence: null,
    last_frame_at: null,
  });
  const isStreaming = streamStatus.running;
  const isStarting = streamActionPending === "starting" || streamStatus.state === "starting";
  const cameraSettingsLocked = isStreaming || isStarting || streamActionPending !== null;
  const cameraIpChanged = cameraIpInput.trim() !== savedCameraIp;
  const streamButtonClass = `trigger-button ${(isStreaming || isStarting) ? "stop" : ""} ${streamStatus.connected ? "connected" : ""} ${streamStatus.error ? "error" : ""}`;
  const previewFrame = isStreaming ? fingertipFrame : frame;
  const planeEquationText = planeStatus.equation
    ? `${planeStatus.equation.a.toFixed(5)}x + ${planeStatus.equation.b.toFixed(5)}y - z + ${planeStatus.equation.d.toFixed(5)} = 0`
    : "Not calibrated";

  useEffect(() => {
    fetchPcdFiles()
      .then((items) => {
        setFiles(items);
        if (items.length) {
          setSelectedFile((current) => (current && items.includes(current) ? current : items[0]));
        } else {
          setSelectedFile("");
        }
      })
      .catch((fetchError: Error) => setError(fetchError.message));

    fetchCameraStreamStatus()
      .then((status) => setStreamStatus(status))
      .catch((fetchError: Error) => setError(fetchError.message));

    fetchCameraSettings()
      .then((settings) => {
        const deviceIp = settings.device_ip ?? "";
        setCameraIpInput(deviceIp);
        setSavedCameraIp(deviceIp);
      })
      .catch((fetchError: Error) => setError(fetchError.message));

    fetchPlaneCalibration()
      .then((status) => setPlaneStatus(status))
      .catch((fetchError: Error) => setError(fetchError.message));
  }, []);

  useEffect(() => {
    if (isStreaming) {
      return;
    }

    fetchPcdFiles()
      .then((items) => {
        setFiles(items);
        setSelectedFile((current) => {
          if (!items.length) {
            return "";
          }
          return current && items.includes(current) ? current : items[0];
        });
      })
      .catch((fetchError: Error) => setError(fetchError.message));
  }, [isStreaming]);

  useEffect(() => {
    let cancelled = false;
    let timer: number | null = null;

    const pollStatus = async () => {
      try {
        const status = await fetchCameraStreamStatus();
        if (cancelled) {
          return;
        }
        setStreamStatus(status);
        if (!status.running && status.error) {
          setError(status.error);
        }
      } catch (statusError) {
        if (!cancelled) {
          setError(statusError instanceof Error ? statusError.message : "Failed to get stream status.");
        }
      } finally {
        if (!cancelled) {
          timer = window.setTimeout(pollStatus, 1000);
        }
      }
    };

    pollStatus();
    return () => {
      cancelled = true;
      if (timer !== null) {
        window.clearTimeout(timer);
      }
    };
  }, []);

  useEffect(() => {
    if (!selectedFile || isStreaming) {
      return;
    }

    setLoading(true);
    setError("");
    fetchProcessedFrame(selectedFile, stride)
      .then((payload) => setFrame(payload))
      .catch((fetchError: Error) => {
        setFrame(null);
        setError(fetchError.message);
      })
      .finally(() => setLoading(false));
  }, [selectedFile, stride, isStreaming]);

  useEffect(() => {
    if (!isStreaming) {
      lastStreamSequenceRef.current = null;
      setFingertipFrame(null);
      return;
    }

    setFrame(null);
    let cancelled = false;
    let timer: number | null = null;

    const poll = async () => {
      try {
        const status = await fetchCameraStreamStatus();
        if (cancelled) {
          return;
        }
        setStreamStatus(status);

        if (
          status.running &&
          status.latest_filename &&
          status.sequence !== null &&
          status.sequence !== lastStreamSequenceRef.current
        ) {
          const payload = await fetchCameraStreamFingertips(stride);
          if (cancelled) {
            return;
          }
          lastStreamSequenceRef.current = status.sequence;
          setFingertipFrame(payload);
          setPlaneStatus(payload.plane);
          setError("");
        } else if (!status.running && status.error) {
          setError(status.error);
        }
      } catch (pollError) {
        if (!cancelled) {
          setError(pollError instanceof Error ? pollError.message : "Failed to poll stream.");
        }
      } finally {
        if (!cancelled && isStreaming) {
          timer = window.setTimeout(poll, 80);
        }
      }
    };

    poll();
    return () => {
      cancelled = true;
      if (timer !== null) {
        window.clearTimeout(timer);
      }
    };
  }, [isStreaming, stride]);

  async function handleStreamToggle() {
    setError("");
    try {
      if (isStreaming || isStarting) {
        setStreamActionPending("stopping");
        const status = await stopCameraStream();
        setStreamStatus(status);
      } else {
        setStreamActionPending("starting");
        const status = await startCameraStream();
        setStreamStatus(status);
      }
    } catch (streamError) {
      setError(streamError instanceof Error ? streamError.message : "Failed to toggle camera stream.");
    } finally {
      setStreamActionPending(null);
    }
  }

  async function handleCameraSettingsSave() {
    const nextIp = cameraIpInput.trim();
    setError("");
    setCameraSettingsSaving(true);
    try {
      const settings = await updateCameraSettings(nextIp);
      const deviceIp = settings.device_ip ?? "";
      setCameraIpInput(deviceIp);
      setSavedCameraIp(deviceIp);
    } catch (settingsError) {
      setError(settingsError instanceof Error ? settingsError.message : "Failed to update camera settings.");
    } finally {
      setCameraSettingsSaving(false);
    }
  }

  function handleCalibrationImageClick(event: MouseEvent<HTMLImageElement>) {
    const image = event.currentTarget;
    const rect = image.getBoundingClientRect();
    const imageRatio = image.naturalWidth / image.naturalHeight;
    const boxRatio = rect.width / rect.height;
    const renderedWidth = boxRatio > imageRatio ? rect.height * imageRatio : rect.width;
    const renderedHeight = boxRatio > imageRatio ? rect.height : rect.width / imageRatio;
    const offsetX = (rect.width - renderedWidth) / 2;
    const offsetY = (rect.height - renderedHeight) / 2;
    const localX = event.clientX - rect.left - offsetX;
    const localY = event.clientY - rect.top - offsetY;
    if (localX < 0 || localY < 0 || localX > renderedWidth || localY > renderedHeight) {
      return;
    }
    const u = Math.round((localX / renderedWidth) * (image.naturalWidth - 1));
    const v = Math.round((localY / renderedHeight) * (image.naturalHeight - 1));
    setCalibrationPixels((current) => [...current, { u, v }].slice(-4));
  }

  async function handlePlaneCalibrate() {
    setError("");
    setCalibratingPlane(true);
    try {
      const status = await calibratePlane(calibrationPixels);
      setPlaneStatus(status);
      setActiveTab("viewer");
    } catch (calibrationError) {
      setError(calibrationError instanceof Error ? calibrationError.message : "Failed to calibrate plane.");
    } finally {
      setCalibratingPlane(false);
    }
  }

  async function handlePlaneClear() {
    setError("");
    try {
      const status = await clearPlaneCalibration();
      setPlaneStatus(status);
    } catch (clearError) {
      setError(clearError instanceof Error ? clearError.message : "Failed to clear plane calibration.");
    }
  }

  return (
    <main className="app-shell">
      <section className="hero-panel">
        <div>
          <p className="eyebrow">3D Motion Pipeline</p>
          <h1>Fingertip Tracking + D Plane</h1>
          <p className="hero-copy">
            Stream only hand landmarks, map fingertips back to
            <code> xyz_map[v, u] </code>
            , then calculate D in millimeters from the saved calibration plane.
          </p>
        </div>
        <div className="control-panel">
          <button
            className={streamButtonClass}
            type="button"
            onClick={handleStreamToggle}
            disabled={streamActionPending === "stopping" || (cameraIpChanged && !cameraSettingsLocked)}
          >
            {streamActionPending === "starting"
              ? "Starting..."
              : streamActionPending === "stopping"
                ? "Stopping..."
                : isStarting
                  ? "Abort Starting"
                  : isStreaming
                  ? "Stop Streaming"
                  : "Start Streaming"}
          </button>
          <label>
            Camera IP
            <div className="inline-control">
              <input
                type="text"
                value={cameraIpInput}
                onChange={(event) => setCameraIpInput(event.target.value)}
                disabled={cameraSettingsLocked || cameraSettingsSaving}
                inputMode="decimal"
                placeholder="192.168.1.77"
              />
              <button
                type="button"
                onClick={handleCameraSettingsSave}
                disabled={cameraSettingsLocked || cameraSettingsSaving || !cameraIpChanged || !cameraIpInput.trim()}
              >
                {cameraSettingsSaving ? "Saving" : "Save"}
              </button>
            </div>
            <span className="control-hint">
              {cameraSettingsLocked
                ? "Locked while streaming"
                : cameraIpChanged
                  ? "Save before streaming"
                  : `Saved: ${savedCameraIp || "none"}`}
            </span>
          </label>
          <label>
            PCD File
            <select
              value={selectedFile}
              onChange={(event) => setSelectedFile(event.target.value)}
              disabled={isStreaming}
            >
              {files.map((file) => (
                <option key={file} value={file}>
                  {file}
                </option>
              ))}
            </select>
            <span className="control-hint">
              Loaded files: {files.length}
              {isStreaming ? " | Locked while streaming" : ""}
            </span>
          </label>
          <label>
            Point Cloud Stride: {stride}
            <input
              type="range"
              min={1}
              max={12}
              value={stride}
              onChange={(event) => setStride(Number(event.target.value))}
            />
            <span className="control-hint">
              Stream state: {streamStatus.state}
              {streamStatus.device_name ? ` | ${streamStatus.device_name}` : ""}
            </span>
            <span className="control-hint">
              {streamStatus.latest_filename ? `Latest: ${streamStatus.latest_filename}` : "Latest: none"}
              {streamStatus.last_frame_at ? ` | At: ${streamStatus.last_frame_at}` : ""}
            </span>
            <span className="control-hint">
              Connected: {streamStatus.connected ? "yes" : "no"}
              {streamStatus.error ? ` | Error: ${streamStatus.error}` : ""}
            </span>
          </label>
        </div>
      </section>

      <nav className="tab-bar">
        <button className={activeTab === "viewer" ? "active" : ""} type="button" onClick={() => setActiveTab("viewer")}>
          Viewer
        </button>
        <button className={activeTab === "plane" ? "active" : ""} type="button" onClick={() => setActiveTab("plane")}>
          Plane
        </button>
      </nav>

      {!isStreaming ? (
        <MetricsPanel
          metrics={
            frame?.metrics ?? {
              palm_coordinate: null,
              wrist_coordinate: null,
              forearm_length: null,
              upper_arm_length: null,
            }
          }
        />
      ) : null}

      {activeTab === "viewer" ? (
        <section className="viewer-layout">
          <div className="canvas-panel">
            {isStreaming && fingertipFrame ? (
              <Canvas camera={{ position: [0.4, -0.6, 1.4], fov: 52 }}>
                <FingertipScene frame={fingertipFrame} />
              </Canvas>
            ) : isStreaming ? (
              <div className="empty-state">Waiting for fingertip stream.</div>
            ) : frame ? (
              <Canvas camera={{ position: [0.4, -0.6, 1.4], fov: 52 }}>
                <Scene frame={frame} />
              </Canvas>
            ) : (
              <div className="empty-state">
                Add an organized `.pcd` file to `pcdData/` to render the cloud and skeleton.
              </div>
            )}
            {loading ? <div className="status-badge">Processing...</div> : null}
            {error ? <div className="status-badge error">{error}</div> : null}
            {previewFrame ? <div className="status-badge scale">Scale x{previewFrame.scale_applied}</div> : null}
            {isStreaming ? <div className="status-badge stream">Streaming</div> : null}
          </div>

          <aside className="preview-panel joint-preview-panel">
            <div className="preview-header">
              <h2>Joint Preview</h2>
              <span>{isStreaming ? `${fingertipFrame?.fingertips.length ?? 0} points` : "Pose + Hands"}</span>
            </div>
            {isStreaming && fingertipFrame ? (
              <img src={fingertipFrame.debug_image_b64} alt="2D fingertip debug overlay" />
            ) : frame ? (
              <img src={frame.debug_image_b64} alt="2D joint debug overlay" />
            ) : (
              <div className="empty-preview" />
            )}
          </aside>

          <section className="viewer-d-panel">
            <IndexDPanel
              fingertips={fingertipFrame?.fingertips ?? []}
              thresholds={indexDThresholds}
              setThresholds={setIndexDThresholds}
            />
          </section>
        </section>
      ) : activeTab === "plane" ? (
        <section className="calibration-layout">
          <div className="calibration-panel">
            <div className="preview-header">
              <h2>Plane Calibration</h2>
              <span>{calibrationPixels.length}/4 points</span>
            </div>
            <div className="calibration-image-wrap">
              {fingertipFrame ? (
                <>
                  <img src={fingertipFrame.rgb_image_b64} alt="Plane calibration" onClick={handleCalibrationImageClick} />
                  {calibrationPixels.map((pixel, index) => (
                    <span
                      className="calibration-point"
                      key={`${pixel.u}:${pixel.v}:${index}`}
                      style={{
                        left: `${(pixel.u / fingertipFrame.width) * 100}%`,
                        top: `${(pixel.v / fingertipFrame.height) * 100}%`,
                      }}
                    >
                      {index + 1}
                    </span>
                  ))}
                </>
              ) : (
                <div className="empty-state">Start streaming to select calibration points.</div>
              )}
            </div>
          </div>
          <aside className="preview-panel calibration-side">
            <div className="preview-header">
              <h2>Plane</h2>
              <span>{planeStatus.calibrated ? "Saved" : "Empty"}</span>
            </div>
            <p className="equation-text">{planeEquationText}</p>
            <div className="calibration-actions">
              <button type="button" onClick={() => setCalibrationPixels([])} disabled={!calibrationPixels.length}>
                Reset Points
              </button>
              <button
                type="button"
                onClick={handlePlaneCalibrate}
                disabled={calibrationPixels.length !== 4 || !isStreaming || calibratingPlane}
              >
                {calibratingPlane ? "Calibrating" : "Calibrate"}
              </button>
              <button type="button" onClick={handlePlaneClear} disabled={!planeStatus.calibrated}>
                Clear Plane
              </button>
            </div>
            <div className="point-table">
              {calibrationPixels.map((pixel, index) => (
                <span key={`${pixel.u}:${pixel.v}:${index}`}>P{index + 1}: {pixel.u}, {pixel.v}</span>
              ))}
            </div>
          </aside>
        </section>
      ) : null}
    </main>
  );
}
