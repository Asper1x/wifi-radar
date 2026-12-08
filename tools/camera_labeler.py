#!/usr/bin/env python3


from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import socket
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALIBRATION_PATH = PROJECT_ROOT / "calibration.json"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "pose_landmarker_full.task"

DEFAULT_PI_HOST = "10.42.0.2"
DEFAULT_PI_PORT = 5600
DEFAULT_SYNC_INTERVAL_S = 30.0
DEFAULT_SYNC_PROBES = 9
DEFAULT_MIN_VISIBILITY = 0.5
DEFAULT_MARGIN_M = 0.30
DEFAULT_TARGET_FPS = 30


FOOT_LANDMARK_INDICES: Tuple[int, ...] = (
    27,
    28,
    29,
    30,
    31,
    32,
)


POSE_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
    (0, 11), (0, 12),
)

CORNER_PROMPTS: Tuple[str, ...] = (
    "1/4: Top-Left corner (0, 0)",
    "2/4: Top-Right corner (W, 0)",
    "3/4: Bottom-Right corner (W, D)",
    "4/4: Bottom-Left corner (0, D)",
)


@dataclass
class FloorHomography:


    image_points: np.ndarray
    width_m: float
    depth_m: float
    H: np.ndarray
    H_inv: np.ndarray

    @classmethod
    def from_corners(
        cls,
        image_points: Sequence[Sequence[float]],
        width_m: float,
        depth_m: float,
    ) -> "FloorHomography":
        pts = np.asarray(image_points, dtype=np.float32)
        if pts.shape != (4, 2):
            raise ValueError(f"Expected 4 image corners of shape (4, 2), got {pts.shape}")
        if width_m <= 0.0 or depth_m <= 0.0:
            raise ValueError(f"Room dimensions must be positive, got W={width_m}, D={depth_m}")


        area = float(cv2.contourArea(pts))
        if area < 100.0:
            raise ValueError(
                f"Selected 4 floor corners are nearly collinear or too small (area={area:.1f} px^2)."
            )

        dst = np.array(
            [
                [0.0, 0.0],
                [float(width_m), 0.0],
                [float(width_m), float(depth_m)],
                [0.0, float(depth_m)],
            ],
            dtype=np.float32,
        )
        H = cv2.getPerspectiveTransform(pts, dst).astype(np.float64)
        det = float(np.linalg.det(H))
        if not math.isfinite(det) or abs(det) < 1e-12:
            raise ValueError("Computed homography matrix is singular; please re-click corners.")
        H_inv = np.linalg.inv(H)
        return cls(
            image_points=pts,
            width_m=float(width_m),
            depth_m=float(depth_m),
            H=H,
            H_inv=H_inv,
        )

    def pixel_to_room(self, u: float, v: float) -> Tuple[float, float]:

        vec = np.array([float(u), float(v), 1.0], dtype=np.float64)
        proj = self.H @ vec
        if abs(float(proj[2])) < 1e-9:
            return float("nan"), float("nan")
        return float(proj[0] / proj[2]), float(proj[1] / proj[2])

    def room_to_pixel(self, x: float, y: float) -> Tuple[float, float]:

        vec = np.array([float(x), float(y), 1.0], dtype=np.float64)
        proj = self.H_inv @ vec
        if abs(float(proj[2])) < 1e-9:
            return float("nan"), float("nan")
        return float(proj[0] / proj[2]), float(proj[1] / proj[2])

    def is_inside(self, x: float, y: float, margin_m: float = DEFAULT_MARGIN_M) -> bool:

        if not (math.isfinite(x) and math.isfinite(y)):
            return False
        m = max(0.0, float(margin_m))
        return (-m <= x <= self.width_m + m) and (-m <= y <= self.depth_m + m)

    @property
    def calibration_hash(self) -> str:

        payload = json.dumps(
            {
                "w": round(float(self.width_m), 3),
                "d": round(float(self.depth_m), 3),
                "pts": np.round(self.image_points, 1).tolist(),
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()[:12]

    def to_dict(self) -> Dict[str, object]:
        return {
            "version": 1,
            "calibrated_at": round(time.time(), 2),
            "calibration_hash": self.calibration_hash,
            "corner_order": ["top_left", "top_right", "bottom_right", "bottom_left"],
            "room_width_m": round(self.width_m, 4),
            "room_depth_m": round(self.depth_m, 4),
            "image_points": np.round(self.image_points, 2).tolist(),
            "homography": self.H.tolist(),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "FloorHomography":
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.from_corners(
            image_points=data["image_points"],
            width_m=float(data["room_width_m"]),
            depth_m=float(data["room_depth_m"]),
        )


@dataclass
class FloorContact:
    u: float
    v: float
    conf: float
    valid: bool
    used_indices: Tuple[int, ...]


def compute_floor_contact_point(
    landmarks: Optional[Sequence[object]],
    img_w: int,
    img_h: int,
    min_visibility: float = DEFAULT_MIN_VISIBILITY,
) -> FloorContact:

    if not landmarks or img_w <= 0 or img_h <= 0:
        return FloorContact(0.0, 0.0, 0.0, False, ())

    n_lm = len(landmarks)
    xs: List[float] = []
    ys: List[float] = []
    vis_list: List[float] = []
    used: List[int] = []

    for idx in FOOT_LANDMARK_INDICES:
        if idx >= n_lm:
            continue
        lm = landmarks[idx]
        if isinstance(lm, dict):
            lx = float(lm.get("x", 0.0))
            ly = float(lm.get("y", 0.0))
            vis = float(lm.get("visibility", 0.0))
        else:
            lx = float(getattr(lm, "x", 0.0))
            ly = float(getattr(lm, "y", 0.0))
            raw_vis = getattr(lm, "visibility", None)
            vis = float(raw_vis) if raw_vis is not None else 0.0


        if vis > min_visibility and (0.0 <= lx <= 1.0) and (0.0 <= ly <= 1.0):
            xs.append(lx * float(img_w))
            ys.append(ly * float(img_h))
            vis_list.append(vis)
            used.append(idx)

    if not xs:
        return FloorContact(0.0, 0.0, 0.0, False, ())

    return FloorContact(
        u=float(sum(xs) / len(xs)),
        v=float(sum(ys) / len(ys)),
        conf=float(sum(vis_list) / len(vis_list)),
        valid=True,
        used_indices=tuple(used),
    )


class ConstantVelocityKalman2D:


    def __init__(
        self,
        process_accel_std: float = 2.0,
        meas_std: float = 0.07,
        max_gap_s: float = 0.6,
    ) -> None:
        self.q_std = float(process_accel_std)
        self.r_var = float(meas_std) ** 2
        self.max_gap_s = float(max_gap_s)
        self.x: Optional[np.ndarray] = None
        self.P: Optional[np.ndarray] = None
        self.last_t: Optional[float] = None
        self._H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self._I = np.eye(4, dtype=np.float64)

    def reset(self) -> None:
        self.x = None
        self.P = None
        self.last_t = None

    def update(self, meas_x: float, meas_y: float, timestamp: float) -> Tuple[float, float]:
        t = float(timestamp)
        if self.x is None or self.P is None or self.last_t is None or (t - self.last_t) > self.max_gap_s:
            self.x = np.array([float(meas_x), float(meas_y), 0.0, 0.0], dtype=np.float64)
            self.P = np.diag([self.r_var, self.r_var, 1.0, 1.0]).astype(np.float64)
            self.last_t = t
            return float(meas_x), float(meas_y)

        dt = max(1e-3, min(self.max_gap_s, t - self.last_t))
        self.last_t = t

        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q = self.q_std ** 2
        Q = q * np.array(
            [
                [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
                [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
                [0.5 * dt3, 0.0, dt2, 0.0],
                [0.0, 0.5 * dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )


        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + Q


        z = np.array([float(meas_x), float(meas_y)], dtype=np.float64)
        y = z - (self._H @ x_pred)
        R = np.diag([self.r_var, self.r_var])
        S = self._H @ P_pred @ self._H.T + R
        K = P_pred @ self._H.T @ np.linalg.inv(S)

        self.x = x_pred + K @ y
        I_KH = self._I - K @ self._H

        self.P = I_KH @ P_pred @ I_KH.T + K @ R @ K.T
        return float(self.x[0]), float(self.x[1])


class PositionEMA2D:


    def __init__(self, tau_s: float = 0.12, max_gap_s: float = 0.6) -> None:
        self.tau_s = max(1e-3, float(tau_s))
        self.max_gap_s = float(max_gap_s)
        self.x: Optional[float] = None
        self.y: Optional[float] = None
        self.last_t: Optional[float] = None

    def reset(self) -> None:
        self.x = None
        self.y = None
        self.last_t = None

    def update(self, meas_x: float, meas_y: float, timestamp: float) -> Tuple[float, float]:
        t = float(timestamp)
        if self.x is None or self.y is None or self.last_t is None or (t - self.last_t) > self.max_gap_s:
            self.x = float(meas_x)
            self.y = float(meas_y)
            self.last_t = t
            return self.x, self.y

        dt = max(1e-3, min(self.max_gap_s, t - self.last_t))
        self.last_t = t
        alpha = 1.0 - math.exp(-dt / self.tau_s)
        self.x = alpha * float(meas_x) + (1.0 - alpha) * self.x
        self.y = alpha * float(meas_y) + (1.0 - alpha) * self.y
        return self.x, self.y


@dataclass
class ClockSyncResult:
    offset_s: float
    rtt_s: float
    samples_ok: int
    updated_at: float


def estimate_clock_offset(
    samples: Sequence[Tuple[float, float, float, float]],
) -> Optional[ClockSyncResult]:

    best_rtt: Optional[float] = None
    best_offset: Optional[float] = None
    valid_count = 0

    for t1, t2, t3, t4 in samples:
        rtt = (float(t4) - float(t1)) - (float(t3) - float(t2))
        if not math.isfinite(rtt) or rtt < -1e-4:
            continue
        rtt_clamped = max(0.0, rtt)
        offset = ((float(t2) - float(t1)) + (float(t3) - float(t4))) * 0.5
        if not math.isfinite(offset):
            continue
        valid_count += 1
        if best_rtt is None or rtt_clamped < best_rtt:
            best_rtt = rtt_clamped
            best_offset = offset

    if best_rtt is None or best_offset is None:
        return None
    return ClockSyncResult(
        offset_s=best_offset,
        rtt_s=best_rtt,
        samples_ok=valid_count,
        updated_at=time.monotonic(),
    )


class ClockSyncClient:


    def __init__(
        self,
        pi_host: str,
        pi_port: int,
        sync_interval_s: float = DEFAULT_SYNC_INTERVAL_S,
        n_probes: int = DEFAULT_SYNC_PROBES,
        probe_timeout_s: float = 0.25,
    ) -> None:
        self.pi_host = pi_host
        self.pi_port = int(pi_port)
        self.sync_interval_s = max(2.0, float(sync_interval_s))
        self.n_probes = max(3, int(n_probes))
        self.probe_timeout_s = float(probe_timeout_s)

        self._lock = threading.Lock()
        self._result: Optional[ClockSyncResult] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._seq = 0

    def run_once(self) -> Optional[ClockSyncResult]:

        samples: List[Tuple[float, float, float, float]] = []
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.settimeout(self.probe_timeout_s)
        try:
            for _ in range(self.n_probes):
                self._seq += 1
                seq = self._seq
                t1 = time.monotonic()
                pkt = json.dumps({"type": "sync_ping", "seq": seq, "t1": t1}).encode("utf-8")
                try:
                    sock.sendto(pkt, (self.pi_host, self.pi_port))
                except OSError:
                    break

                deadline = time.monotonic() + self.probe_timeout_s
                while time.monotonic() < deadline:
                    try:
                        raw, _addr = sock.recvfrom(1024)
                    except socket.timeout:
                        break
                    except OSError:
                        break
                    t4 = time.monotonic()
                    try:
                        msg = json.loads(raw.decode("utf-8"))
                    except ValueError:
                        continue
                    if msg.get("type") == "sync_pong" and msg.get("seq") == seq:
                        t2 = float(msg["t2"])
                        t3 = float(msg["t3"])
                        samples.append((t1, t2, t3, t4))
                        break
                time.sleep(0.012)
        finally:
            sock.close()

        res = estimate_clock_offset(samples)
        if res is not None:
            with self._lock:
                self._result = res
        return res

    def start(self) -> None:
        if self._thread is not None:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="clock-sync", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            self.run_once()
            self._stop_event.wait(self.sync_interval_s)

    def latest(self) -> Optional[ClockSyncResult]:
        with self._lock:
            return self._result


class UDPLabelStreamer:


    def __init__(self, pi_host: str, pi_port: int) -> None:
        self.target = (pi_host, int(pi_port))
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.sent_count = 0

    def send_label(
        self,
        t_mac: float,
        x: Optional[float],
        y: Optional[float],
        conf: float,
        valid: bool,
        room_w: float,
        room_d: float,
        clock_offset: Optional[float] = None,
        calib_hash: Optional[str] = None,
    ) -> None:
        payload: Dict[str, object] = {
            "type": "label",
            "t_mac": round(float(t_mac), 6),
            "x": round(float(x), 4) if (valid and x is not None) else None,
            "y": round(float(y), 4) if (valid and y is not None) else None,
            "conf": round(float(conf), 4) if valid else 0.0,
            "valid": bool(valid),
            "room_w": round(float(room_w), 4),
            "room_d": round(float(room_d), 4),
        }
        if clock_offset is not None:
            payload["clock_offset"] = round(float(clock_offset), 6)
        if calib_hash:
            payload["calib_hash"] = str(calib_hash)
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        try:
            self.sock.sendto(raw, self.target)
            self.sent_count += 1
        except OSError:
            pass

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def _prompt_positive_float(prompt_text: str) -> float:
    while True:
        raw = input(prompt_text).strip().replace(",", ".")
        try:
            val = float(raw)
            if val > 0.1 and math.isfinite(val):
                return val
        except ValueError:
            pass
        print("  Please enter a valid positive number in meters (e.g. 3.5).")


def run_floor_calibration(
    cap: cv2.VideoCapture,
    save_path: Path,
    room_width_m: Optional[float] = None,
    room_depth_m: Optional[float] = None,
) -> FloorHomography:

    win_name = "Floor Calibration - Click 4 Corners"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    points: List[Tuple[float, float]] = []
    mouse_xy: List[int] = [-1, -1]
    frozen_frame: Optional[np.ndarray] = None

    def on_mouse(event: int, x: int, y: int, _flags: int, _param: object) -> None:
        mouse_xy[0] = x
        mouse_xy[1] = y
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((float(x), float(y)))

    cv2.setMouseCallback(win_name, on_mouse)

    print("\n=== Floor Calibration ===")
    print("Click 4 corners of a known rectangle on the floor in this exact order:")
    for line in CORNER_PROMPTS:
        print(f"  {line}")
    print("Keys: [SPACE] freeze/unfreeze frame, [U] undo last click, [R] reset, [ENTER] confirm, [Q] cancel\n")

    try:
        while True:
            if frozen_frame is None:
                ok, frame = cap.read()
                if not ok or frame is None:
                    raise RuntimeError("Could not read frame from camera during calibration.")
                base = frame
            else:
                base = frozen_frame

            canvas = base.copy()
            h_img, w_img = canvas.shape[:2]


            for idx, (px, py) in enumerate(points):
                pt_i = (int(round(px)), int(round(py)))
                cv2.circle(canvas, pt_i, 7, (0, 220, 255), -1, cv2.LINE_AA)
                cv2.circle(canvas, pt_i, 11, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(
                    canvas,
                    str(idx + 1),
                    (pt_i[0] + 12, pt_i[1] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 220, 255),
                    2,
                    cv2.LINE_AA,
                )
                if idx > 0:
                    prev_i = (int(round(points[idx - 1][0])), int(round(points[idx - 1][1])))
                    cv2.line(canvas, prev_i, pt_i, (0, 220, 255), 2, cv2.LINE_AA)

            if len(points) == 4:
                p0 = (int(round(points[0][0])), int(round(points[0][1])))
                p3 = (int(round(points[3][0])), int(round(points[3][1])))
                cv2.line(canvas, p3, p0, (0, 255, 140), 2, cv2.LINE_AA)
                poly = np.array(points, dtype=np.int32)
                overlay = canvas.copy()
                cv2.fillPoly(overlay, [poly], (0, 210, 140))
                cv2.addWeighted(overlay, 0.18, canvas, 0.82, 0, canvas)


            if len(points) < 4 and mouse_xy[0] >= 0:
                mx, my = mouse_xy
                cv2.line(canvas, (mx - 16, my), (mx + 16, my), (255, 255, 255), 1, cv2.LINE_AA)
                cv2.line(canvas, (mx, my - 16), (mx, my + 16), (255, 255, 255), 1, cv2.LINE_AA)


            cv2.rectangle(canvas, (0, 0), (w_img, 64), (16, 24, 38), -1)
            if len(points) < 4:
                title = f"Click {CORNER_PROMPTS[len(points)]}"
                col = (0, 220, 255)
            else:

                p0, p1 = points[0], points[1]
                if abs(p1[1] - p0[1]) > abs(p1[0] - p0[0]) or p1[0] < p0[0]:
                    title = "WARNING: 1->2 should be TOP-LEFT -> TOP-RIGHT! Press R to redo"
                    col = (60, 120, 255)
                else:
                    title = "4 corners selected! Press ENTER to confirm (or R to redo)"
                    col = (80, 255, 140)
            cv2.putText(canvas, title, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, col, 2, cv2.LINE_AA)
            freeze_str = "FROZEN" if frozen_frame is not None else "LIVE"
            sub = f"[{freeze_str}] SPACE: freeze  |  U: undo  |  R: reset  |  ENTER: confirm  |  Q: quit"
            cv2.putText(canvas, sub, (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 215, 232), 1, cv2.LINE_AA)

            cv2.imshow(win_name, canvas)
            key = cv2.waitKey(16) & 0xFF

            if key in (ord("q"), 27):
                raise KeyboardInterrupt("Calibration canceled by user.")
            elif key == ord(" "):
                if frozen_frame is None:
                    frozen_frame = base.copy()
                else:
                    frozen_frame = None
            elif key in (ord("u"), 8, 127):
                if points:
                    points.pop()
            elif key == ord("r"):
                points.clear()
            elif key in (13, 10) and len(points) == 4:
                break
    finally:
        cv2.destroyWindow(win_name)
        cv2.waitKey(1)

    w_m = room_width_m if (room_width_m and room_width_m > 0) else _prompt_positive_float(
        "Enter rectangle WIDTH W in meters (distance from corner 1 -> 2): "
    )
    d_m = room_depth_m if (room_depth_m and room_depth_m > 0) else _prompt_positive_float(
        "Enter rectangle DEPTH D in meters (distance from corner 1 -> 4): "
    )

    homog = FloorHomography.from_corners(points, w_m, d_m)
    homog.save(save_path)
    print(f"[OK] Saved floor calibration ({w_m:.2f} m x {d_m:.2f} m) to {save_path}")
    return homog


def draw_overlay(
    frame: np.ndarray,
    homog: FloorHomography,
    landmarks: Optional[Sequence[object]],
    contact: FloorContact,
    room_xy: Optional[Tuple[float, float]],
    raw_room_xy: Optional[Tuple[float, float]],
    valid: bool,
    fps: float,
    trail: Sequence[Tuple[float, float]],
    sync_info: Optional[ClockSyncResult],
    streaming: bool,
    smooth_mode: str,
) -> np.ndarray:

    out = frame.copy()
    h_img, w_img = out.shape[:2]


    step = 0.5
    gx = 0.0
    while gx <= homog.width_m + 1e-6:
        p0 = homog.room_to_pixel(gx, 0.0)
        p1 = homog.room_to_pixel(gx, homog.depth_m)
        if all(math.isfinite(c) for c in (*p0, *p1)):
            is_edge = (gx < 1e-4) or (abs(gx - homog.width_m) < 1e-4)
            cv2.line(
                out,
                (int(round(p0[0])), int(round(p0[1]))),
                (int(round(p1[0])), int(round(p1[1]))),
                (0, 210, 255) if is_edge else (120, 175, 210),
                2 if is_edge else 1,
                cv2.LINE_AA,
            )
        gx += step

    gy = 0.0
    while gy <= homog.depth_m + 1e-6:
        p0 = homog.room_to_pixel(0.0, gy)
        p1 = homog.room_to_pixel(homog.width_m, gy)
        if all(math.isfinite(c) for c in (*p0, *p1)):
            is_edge = (gy < 1e-4) or (abs(gy - homog.depth_m) < 1e-4)
            cv2.line(
                out,
                (int(round(p0[0])), int(round(p0[1]))),
                (int(round(p1[0])), int(round(p1[1]))),
                (0, 210, 255) if is_edge else (120, 175, 210),
                2 if is_edge else 1,
                cv2.LINE_AA,
            )
        gy += step


    tl_px = homog.room_to_pixel(0.0, 0.0)
    if math.isfinite(tl_px[0]) and math.isfinite(tl_px[1]):
        cv2.putText(
            out,
            "(0,0)",
            (int(tl_px[0]) + 4, int(tl_px[1]) - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 220, 255),
            1,
            cv2.LINE_AA,
        )


    if landmarks:
        n_lm = len(landmarks)
        pts_px: Dict[int, Tuple[int, int, float]] = {}
        for i in range(n_lm):
            lm = landmarks[i]
            lx = float(lm["x"] if isinstance(lm, dict) else getattr(lm, "x", 0.0))
            ly = float(lm["y"] if isinstance(lm, dict) else getattr(lm, "y", 0.0))
            vis = float(lm["visibility"] if isinstance(lm, dict) else (getattr(lm, "visibility", 0.0) or 0.0))
            pts_px[i] = (int(round(lx * w_img)), int(round(ly * h_img)), vis)

        for a, b in POSE_CONNECTIONS:
            if a in pts_px and b in pts_px:
                xa, ya, va = pts_px[a]
                xb, yb, vb = pts_px[b]
                if va > 0.35 and vb > 0.35:
                    cv2.line(out, (xa, ya), (xb, yb), (80, 220, 255), 2, cv2.LINE_AA)

        for i, (px, py, vis) in pts_px.items():
            if i in FOOT_LANDMARK_INDICES:
                col = (60, 255, 110) if i in contact.used_indices else (110, 110, 130)
                rad = 6 if i in contact.used_indices else 4
                cv2.circle(out, (px, py), rad, col, -1, cv2.LINE_AA)
            elif vis > 0.45:
                cv2.circle(out, (px, py), 3, (235, 245, 255), -1, cv2.LINE_AA)


    if contact.valid:
        cu, cv_y = int(round(contact.u)), int(round(contact.v))
        col_c = (60, 255, 120) if valid else (40, 120, 255)
        cv2.circle(out, (cu, cv_y), 10, col_c, 2, cv2.LINE_AA)
        cv2.line(out, (cu - 14, cv_y), (cu + 14, cv_y), col_c, 2, cv2.LINE_AA)
        cv2.line(out, (cu, cv_y - 14), (cu, cv_y + 14), col_c, 2, cv2.LINE_AA)


    map_max_w = max(170, min(250, w_img // 4))
    map_max_h = max(150, min(230, h_img // 3))
    scale_m = min((map_max_w - 36) / max(0.1, homog.width_m), (map_max_h - 46) / max(0.1, homog.depth_m))
    inner_w = max(60, int(round(homog.width_m * scale_m)))
    inner_h = max(60, int(round(homog.depth_m * scale_m)))
    box_w = inner_w + 36
    box_h = inner_h + 48
    x0 = max(10, w_img - box_w - 14)
    y0 = max(66, h_img - box_h - 14)
    ox = x0 + 18
    oy = y0 + 28

    panel = out.copy()
    cv2.rectangle(panel, (x0, y0), (x0 + box_w, y0 + box_h), (14, 22, 36), -1)
    cv2.addWeighted(panel, 0.82, out, 0.18, 0, out)
    cv2.rectangle(out, (x0, y0), (x0 + box_w, y0 + box_h), (90, 130, 175), 1)
    cv2.putText(
        out,
        f"Room {homog.width_m:.1f}x{homog.depth_m:.1f}m",
        (x0 + 10, y0 + 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (210, 226, 244),
        1,
        cv2.LINE_AA,
    )


    cv2.rectangle(out, (ox, oy), (ox + inner_w, oy + inner_h), (0, 195, 240), 1)
    gx = 1.0
    while gx < homog.width_m - 1e-4:
        px = ox + int(round(gx * scale_m))
        cv2.line(out, (px, oy), (px, oy + inner_h), (48, 74, 104), 1)
        gx += 1.0
    gy = 1.0
    while gy < homog.depth_m - 1e-4:
        py = oy + int(round(gy * scale_m))
        cv2.line(out, (ox, py), (ox + inner_w, py), (48, 74, 104), 1)
        gy += 1.0

    def to_mini(rx: float, ry: float) -> Tuple[int, int]:
        mx = ox + int(round(max(-0.2, min(homog.width_m + 0.2, rx)) * scale_m))
        my = oy + int(round(max(-0.2, min(homog.depth_m + 0.2, ry)) * scale_m))
        return mx, my


    if len(trail) >= 2:
        n_tr = len(trail)
        for i in range(1, n_tr):
            frac = i / n_tr
            p_prev = to_mini(trail[i - 1][0], trail[i - 1][1])
            p_cur = to_mini(trail[i][0], trail[i][1])
            col = (int(40 + 30 * frac), int(150 + 95 * frac), int(255 * frac))
            cv2.line(out, p_prev, p_cur, col, 2, cv2.LINE_AA)

    if raw_room_xy is not None and valid:
        rp = to_mini(raw_room_xy[0], raw_room_xy[1])
        cv2.circle(out, rp, 3, (160, 190, 220), -1, cv2.LINE_AA)

    if room_xy is not None and valid:
        mp_pt = to_mini(room_xy[0], room_xy[1])
        cv2.circle(out, mp_pt, 6, (60, 255, 130), -1, cv2.LINE_AA)
        cv2.circle(out, mp_pt, 9, (255, 255, 255), 1, cv2.LINE_AA)


    cv2.rectangle(out, (0, 0), (w_img, 54), (14, 22, 36), -1)

    badge_col = (40, 195, 85) if valid else (45, 55, 220)
    badge_txt = "LABEL VALID" if valid else "NO VALID LABEL"
    cv2.rectangle(out, (12, 10), (186, 44), badge_col, -1)
    cv2.putText(
        out,
        badge_txt,
        (22, 33),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if valid and room_xy is not None:
        pos_txt = f"x={room_xy[0]:.2f}m  y={room_xy[1]:.2f}m  conf={contact.conf:.2f}"
    else:
        pos_txt = "x=--  y=--  (feet not visible or out of bounds)"
    cv2.putText(
        out,
        pos_txt,
        (202, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (235, 244, 255),
        1,
        cv2.LINE_AA,
    )

    if not streaming:
        sync_txt = "UDP: LOCAL (--no-stream)"
    elif sync_info is not None:
        sync_txt = f"UDP: SYNC rtt={sync_info.rtt_s * 1000.0:.1f}ms"
    else:
        sync_txt = "UDP: WAITING FOR PI SYNC"

    meta_txt = f"FPS: {fps:4.1f}  |  Filter: {smooth_mode}  |  {sync_txt}  |  [C] Recal  [Q] Quit"
    cv2.putText(
        out,
        meta_txt,
        (202, 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (165, 190, 215),
        1,
        cv2.LINE_AA,
    )
    return out


class PoseTracker:


    def __init__(self, model_path: Path, min_conf: float = 0.5) -> None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        if not model_path.is_file():
            raise FileNotFoundError(
                f"MediaPipe pose model not found at {model_path}. "
                "Place pose_landmarker_full.task (or lite) at this path or pass --model-path."
            )

        self._mp = mp
        opts = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_conf,
            min_pose_presence_confidence=min_conf,
            min_tracking_confidence=min_conf,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(opts)
        self._last_ts_ms = -1

    def detect(self, bgr_frame: np.ndarray, timestamp_ms: int) -> Optional[Sequence[object]]:
        if timestamp_ms <= self._last_ts_ms:
            timestamp_ms = self._last_ts_ms + 1
        self._last_ts_ms = timestamp_ms

        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._landmarker.detect_for_video(mp_img, timestamp_ms)
        if res.pose_landmarks:
            return res.pose_landmarks[0]
        return None

    def close(self) -> None:
        self._landmarker.close()


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Webcam Pose -> Floor Homography -> UDP CSI ground-truth labeler"
    )
    parser.add_argument(
        "--camera",
        default="0",
        help="Camera index (default: 0) or path to a local video file",
    )
    parser.add_argument(
        "--calibration",
        type=Path,
        default=DEFAULT_CALIBRATION_PATH,
        help=f"Path to floor homography JSON (default: {DEFAULT_CALIBRATION_PATH})",
    )
    parser.add_argument(
        "--recalibrate",
        action="store_true",
        help="Force interactive 4-corner floor calibration even if calibration file exists",
    )
    parser.add_argument("--room-width", type=float, default=None, help="Optional floor width W (meters)")
    parser.add_argument("--room-depth", type=float, default=None, help="Optional floor depth D (meters)")
    parser.add_argument("--pi-host", default=DEFAULT_PI_HOST, help=f"Pi IP address (default: {DEFAULT_PI_HOST})")
    parser.add_argument("--pi-port", type=int, default=DEFAULT_PI_PORT, help=f"Pi UDP port (default: {DEFAULT_PI_PORT})")
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Local webcam test mode: do not send UDP labels or run Pi clock sync",
    )
    parser.add_argument(
        "--drop-invalid",
        action="store_true",
        help="When label is invalid, omit UDP packet completely instead of sending valid=false",
    )
    parser.add_argument(
        "--smooth",
        choices=("kalman", "ema", "none"),
        default="kalman",
        help="Position smoother (default: kalman)",
    )
    parser.add_argument(
        "--min-vis",
        type=float,
        default=DEFAULT_MIN_VISIBILITY,
        help=f"Minimum foot landmark visibility (default: {DEFAULT_MIN_VISIBILITY})",
    )
    parser.add_argument(
        "--margin",
        type=float,
        default=DEFAULT_MARGIN_M,
        help=f"Allowed room margin in meters before rejecting out-of-bounds points (default: {DEFAULT_MARGIN_M})",
    )
    parser.add_argument(
        "--sync-interval",
        type=float,
        default=DEFAULT_SYNC_INTERVAL_S,
        help=f"Seconds between NTP-style Pi clock sync bursts (default: {DEFAULT_SYNC_INTERVAL_S})",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to MediaPipe PoseLandmarker .task file (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument("--width-px", type=int, default=1280, help="Requested capture width in pixels")
    parser.add_argument("--height-px", type=int, default=720, help="Requested capture height in pixels")
    parser.add_argument("--fps", type=int, default=DEFAULT_TARGET_FPS, help="Requested capture FPS (default: 30)")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    cam_src: object = int(args.camera) if str(args.camera).isdigit() else str(args.camera)
    cap = cv2.VideoCapture(cam_src)
    if not cap.isOpened():
        print(f"[ERROR] Could not open camera/video source: {args.camera}", file=sys.stderr)
        return 1

    if isinstance(cam_src, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width_px)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height_px)
        cap.set(cv2.CAP_PROP_FPS, args.fps)


    if args.recalibrate or not args.calibration.is_file():
        try:
            homog = run_floor_calibration(
                cap,
                save_path=args.calibration,
                room_width_m=args.room_width,
                room_depth_m=args.room_depth,
            )
        except KeyboardInterrupt:
            cap.release()
            return 0
    else:
        homog = FloorHomography.load(args.calibration)
        print(
            f"[OK] Loaded calibration from {args.calibration} "
            f"({homog.width_m:.2f} m x {homog.depth_m:.2f} m)"
        )

    tracker = PoseTracker(model_path=args.model_path, min_conf=0.5)

    smoother: Optional[object]
    if args.smooth == "kalman":
        smoother = ConstantVelocityKalman2D()
    elif args.smooth == "ema":
        smoother = PositionEMA2D()
    else:
        smoother = None

    streamer: Optional[UDPLabelStreamer] = None
    sync_client: Optional[ClockSyncClient] = None
    if not args.no_stream:
        streamer = UDPLabelStreamer(args.pi_host, args.pi_port)
        sync_client = ClockSyncClient(
            args.pi_host, args.pi_port, sync_interval_s=args.sync_interval
        )
        sync_client.start()
        print(f"[UDP] Streaming labels to {args.pi_host}:{args.pi_port} (NTP sync every {args.sync_interval:.0f} s)")
    else:
        print("[LOCAL] Running webcam-only preview (--no-stream).")

    win_name = "Wi-Fi CSI Camera Labeler"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    trail: Deque[Tuple[float, float]] = collections.deque(maxlen=120)
    fps_times: Deque[float] = collections.deque(maxlen=30)
    t_start = time.monotonic()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                if isinstance(cam_src, str):
                    print("[INFO] End of video file reached.")
                    break
                time.sleep(0.01)
                continue

            t_now = time.monotonic()
            fps_times.append(t_now)
            fps = (
                (len(fps_times) - 1) / max(1e-6, fps_times[-1] - fps_times[0])
                if len(fps_times) >= 2
                else 0.0
            )

            h_img, w_img = frame.shape[:2]
            ts_ms = int((t_now - t_start) * 1000.0)
            landmarks = tracker.detect(frame, ts_ms)
            contact = compute_floor_contact_point(
                landmarks, w_img, h_img, min_visibility=args.min_vis
            )

            raw_xy: Optional[Tuple[float, float]] = None
            smooth_xy: Optional[Tuple[float, float]] = None
            label_valid = False

            if contact.valid:
                rx, ry = homog.pixel_to_room(contact.u, contact.v)
                if homog.is_inside(rx, ry, margin_m=args.margin):
                    raw_xy = (rx, ry)
                    if smoother is not None:
                        sx, sy = smoother.update(rx, ry, t_now)
                    else:
                        sx, sy = rx, ry

                    sx = max(0.0, min(homog.width_m, sx))
                    sy = max(0.0, min(homog.depth_m, sy))
                    smooth_xy = (sx, sy)
                    label_valid = True
                    trail.append(smooth_xy)

            sync_res = sync_client.latest() if sync_client is not None else None
            if streamer is not None:
                if label_valid and smooth_xy is not None:
                    streamer.send_label(
                        t_mac=t_now,
                        x=smooth_xy[0],
                        y=smooth_xy[1],
                        conf=contact.conf,
                        valid=True,
                        room_w=homog.width_m,
                        room_d=homog.depth_m,
                        clock_offset=sync_res.offset_s if sync_res else None,
                        calib_hash=homog.calibration_hash,
                    )
                elif not args.drop_invalid:
                    streamer.send_label(
                        t_mac=t_now,
                        x=None,
                        y=None,
                        conf=0.0,
                        valid=False,
                        room_w=homog.width_m,
                        room_d=homog.depth_m,
                        clock_offset=sync_res.offset_s if sync_res else None,
                        calib_hash=homog.calibration_hash,
                    )

            vis_frame = draw_overlay(
                frame=frame,
                homog=homog,
                landmarks=landmarks,
                contact=contact,
                room_xy=smooth_xy,
                raw_room_xy=raw_xy,
                valid=label_valid,
                fps=fps,
                trail=trail,
                sync_info=sync_res,
                streaming=not args.no_stream,
                smooth_mode=args.smooth,
            )
            cv2.imshow(win_name, vis_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("r"):
                trail.clear()
                if smoother is not None:
                    smoother.reset()
            elif key == ord("c"):
                try:
                    homog = run_floor_calibration(cap, save_path=args.calibration)
                    trail.clear()
                    if smoother is not None:
                        smoother.reset()
                except KeyboardInterrupt:
                    pass
    finally:
        if sync_client is not None:
            sync_client.stop()
        if streamer is not None:
            streamer.close()
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
