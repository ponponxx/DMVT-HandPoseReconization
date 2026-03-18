import { OrbitControls } from "@react-three/drei";
import { Canvas } from "@react-three/fiber";
import { useEffect, useMemo, useRef, useState } from "react";
import * as THREE from "three";
import type { OrbitControls as OrbitControlsImpl } from "three-stdlib";

import {
  fetchCameraStreamFrame,
  fetchCameraStreamStatus,
  fetchPcdFiles,
  fetchProcessedFrame,
  startCameraStream,
  stopCameraStream,
} from "./api";
import type { CameraStreamStatus, Metrics, Point3D, ProcessedFrame, SkeletonSegment } from "./types";

function formatPoint(point: Point3D | null): string {
  if (!point) {
    return "N/A";
  }
  return `${point.x.toFixed(3)}, ${point.y.toFixed(3)}, ${point.z.toFixed(3)}`;
}

function formatLength(length: number | null): string {
  return length === null ? "N/A" : `${length.toFixed(3)} m`;
}

function PointCloudLayer({ frame }: { frame: ProcessedFrame }) {
  const geometry = new THREE.BufferGeometry();
  const positions = new Float32Array(frame.point_cloud.positions.flat());
  const colors = new Float32Array(frame.point_cloud.colors.flat());
  geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
  return (
    <points geometry={geometry}>
      <pointsMaterial size={0.008} vertexColors sizeAttenuation />
    </points>
  );
}

function SkeletonTube({ segment }: { segment: SkeletonSegment }) {
  const start = new THREE.Vector3(segment.start.x, segment.start.y, segment.start.z);
  const end = new THREE.Vector3(segment.end.x, segment.end.y, segment.end.z);
  const curve = new THREE.CatmullRomCurve3([start, end]);
  const geometry = new THREE.TubeGeometry(curve, 8, 0.006, 10, false);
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
    if (!controls) {
      return;
    }
    controls.target.set(orbitTarget[0], orbitTarget[1], orbitTarget[2]);
    controls.update();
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

export default function App() {
  const lastStreamSequenceRef = useRef<number | null>(null);
  const [files, setFiles] = useState<string[]>([]);
  const [selectedFile, setSelectedFile] = useState("");
  const [stride, setStride] = useState(4);
  const [frame, setFrame] = useState<ProcessedFrame | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [streamActionPending, setStreamActionPending] = useState<"starting" | "stopping" | null>(null);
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
  const streamButtonClass = `trigger-button ${(isStreaming || isStarting) ? "stop" : ""} ${streamStatus.connected ? "connected" : ""} ${streamStatus.error ? "error" : ""}`;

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
      return;
    }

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
          const payload = await fetchCameraStreamFrame(stride);
          if (cancelled) {
            return;
          }
          lastStreamSequenceRef.current = status.sequence;
          setFrame(payload);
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
          timer = window.setTimeout(poll, 400);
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

  return (
    <main className="app-shell">
      <section className="hero-panel">
        <div>
          <p className="eyebrow">3D Motion Pipeline</p>
          <h1>Organized PCD + MediaPipe Pose / Hands</h1>
          <p className="hero-copy">
            Load an organized point cloud, extract its RGB image, run
            <code>MediaPipe Pose / Hands</code>
            on the RGB image for body and hand landmarks, then map each landmark back to 3D with
            <code> xyz_map[v, u] </code>
            . Invalid zero-depth points are rejected, and millimeter-scale clouds are converted to meters while
            <code>x/y</code>
            is low-pass filtered.
          </p>
        </div>
        <div className="control-panel">
          <button
            className={streamButtonClass}
            type="button"
            onClick={handleStreamToggle}
            disabled={streamActionPending === "stopping"}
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

      <section className="viewer-layout">
        <div className="canvas-panel">
          {frame ? (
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
          {frame ? <div className="status-badge scale">Scale x{frame.scale_applied}</div> : null}
          {isStreaming ? <div className="status-badge stream">Streaming</div> : null}
        </div>

        <aside className="preview-panel">
          <div className="preview-stack">
            <section className="preview-card">
              <div className="preview-header">
                <h2>RGB Preview</h2>
                <span>{frame ? `${frame.width} x ${frame.height}` : "No frame"}</span>
              </div>
              {frame ? <img src={frame.rgb_image_b64} alt="RGB preview" /> : <div className="empty-preview" />}
            </section>
            <section className="preview-card">
              <div className="preview-header">
                <h2>2D Joint Debug</h2>
                <span>Pose + Hands</span>
              </div>
              {frame ? <img src={frame.debug_image_b64} alt="2D joint debug overlay" /> : <div className="empty-preview" />}
            </section>
          </div>
        </aside>
      </section>
    </main>
  );
}
