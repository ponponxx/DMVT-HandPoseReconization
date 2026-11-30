from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .models import PlaneCalibrationStatus, PlaneEquation, Point3D


@dataclass
class Plane:
    a: float
    b: float
    c: float
    d: float
    points: list[Point3D]


class PlaneCalibrationService:
    def __init__(self, storage_path: Path) -> None:
        self.storage_path = storage_path
        self._plane = self._load()

    def status(self) -> PlaneCalibrationStatus:
        if self._plane is None:
            return PlaneCalibrationStatus(calibrated=False, equation=None, points=[])
        return PlaneCalibrationStatus(
            calibrated=True,
            equation=PlaneEquation(
                a=self._plane.a,
                b=self._plane.b,
                c=self._plane.c,
                d=self._plane.d,
            ),
            points=self._plane.points,
        )

    def set_from_points(self, points: list[Point3D]) -> PlaneCalibrationStatus:
        if len(points) < 3:
            raise ValueError("At least three valid points are required to fit a plane.")

        matrix = np.array([[point.x, point.y, 1.0] for point in points], dtype=np.float64)
        z_values = np.array([point.z for point in points], dtype=np.float64)
        alpha, beta, gamma = np.linalg.lstsq(matrix, z_values, rcond=None)[0]

        # Store as ax + by + cz + d = 0, with c=-1, equivalent to z = ax + by + d.
        self._plane = Plane(
            a=float(alpha),
            b=float(beta),
            c=-1.0,
            d=float(gamma),
            points=points,
        )
        self._save()
        return self.status()

    def clear(self) -> PlaneCalibrationStatus:
        self._plane = None
        if self.storage_path.exists():
            self.storage_path.unlink()
        return self.status()

    def height_for_point(self, point: Point3D | None) -> float | None:
        if point is None or self._plane is None:
            return None
        plane_z = self._plane.a * point.x + self._plane.b * point.y + self._plane.d
        return float(abs(point.z - plane_z) * 1000.0)

    def _load(self) -> Plane | None:
        if not self.storage_path.exists():
            return None
        payload = json.loads(self.storage_path.read_text(encoding="utf-8"))
        return Plane(
            a=float(payload["equation"]["a"]),
            b=float(payload["equation"]["b"]),
            c=float(payload["equation"]["c"]),
            d=float(payload["equation"]["d"]),
            points=[Point3D(**point) for point in payload.get("points", [])],
        )

    def _save(self) -> None:
        if self._plane is None:
            return
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "equation": {
                "a": self._plane.a,
                "b": self._plane.b,
                "c": self._plane.c,
                "d": self._plane.d,
            },
            "points": [point.model_dump() for point in self._plane.points],
        }
        self.storage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
