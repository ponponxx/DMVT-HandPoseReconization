# 3D Motion

This project implements the following pipeline:

1. Read `.pcd` files from `pcdData/`
2. Reshape the organized point cloud into `xyz_map[v, u]`
3. Extract the RGB image as `(480, 640, 3)`
4. Run `MediaPipe Holistic` on the RGB image
5. Use keypoint `(u, v)` to look up `xyz_map[v, u]`
6. Render the point cloud and 3D skeleton in React + Three.js

The MediaPipe-estimated `z` value is ignored. Final 3D coordinates come from the sensor-aligned RGB/XYZ map:

`P_final = (Filter(x), Filter(y), Z_sensor)`

Only `x/y` are low-pass filtered. `z` is taken directly from the point cloud sensor value.

## Structure

- `backend/`: FastAPI backend
- `frontend/`: React + Vite + Three.js frontend
- `pcdData/`: input `.pcd` files
- `requirements.txt`: Python dependencies
- `start-dev.bat`: start backend and frontend together

## Configuration

Runtime settings live in `config.ini` at the project root.

Set these fields before starting the backend:

1. `sdk_root`
   This must point to your local DMV SDK installation folder.
   Example: `C:\Program Files\Delta Industrial Automation\DIAVision\DMV-SDK`
2. `device_ip`
   Set this to the IPv4 address of the DMV camera you want to connect to.
   Example: `192.168.1.66`

Relevant part of `config.ini`:

```ini
[dmv]
sdk_root = C:\Program Files\Delta Industrial Automation\DIAVision\DMV-SDK
device_model = DMV-TM
device_ip = 192.168.1.66
allow_busy = false
stream_timeout_ms = 3000
stream_buffer_count = 8
align_target = range
stream_output_dir = .camera_stream
```

Notes:

- `sdk_root` should be the SDK root that contains `Development/`, `Runtime/`, and related folders.
- If `device_ip` is empty, the backend falls back to other camera hints and then to the first available device.
- The backend reads `config.ini` directly, so you do not need a `.env` file for DMV settings.

## Python Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Frontend Install

```powershell
cd frontend
npm install
```

## Start Services

Start manually:

```powershell
uvicorn backend.app.main:app --reload
```

In another terminal:

```powershell
cd frontend
npm run dev
```

Or start both with:

```powershell
.\start-dev.bat
```

## API

- `GET /api/health`
- `GET /api/pcd-files`
- `GET /api/process/{filename}?stride=4&session_id=viewer`
- `POST /api/filter/reset?session_id=viewer`
