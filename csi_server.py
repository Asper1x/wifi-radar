#!/usr/bin/env python3


import argparse
import http.server
import json
import math
import mimetypes
import os
import queue
import re
import signal
import socket
import struct
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse

import numpy as np


ACTIVE_INDICES = list(range(6, 32)) + list(range(33, 59))
NUM_SUBCARRIERS = len(ACTIVE_INDICES)
SUBCARRIER_LABELS = list(range(-26, 0)) + list(range(1, 27))


DEFAULT_PICO_MAC = "88:a2:9e:ec:4c:40"
DEFAULT_ESP32_MAC = "94:51:dc:4c:8f:d0"
KNOWN_TX_LINKS: Dict[str, Tuple[str, str]] = {
    DEFAULT_PICO_MAC: ("pico", "TX1 (Pico)"),
    DEFAULT_ESP32_MAC: ("esp32", "TX2 (ESP32)"),
    "aa:bb:cc:dd:ee:02": ("esp32", "TX2 (ESP32)"),
}


def parse_tx_mac_specs(raw_specs: Optional[Sequence[str]]) -> List[Tuple[str, Optional[str]]]:

    out: List[Tuple[str, Optional[str]]] = []
    seen: set = set()
    if not raw_specs:
        return out
    for item in raw_specs:
        for piece in str(item or "").split(","):
            tok = piece.strip().lower()
            if not tok or tok in ("all", "*"):
                continue
            explicit_id: Optional[str] = None
            if "=" in tok:
                lid_raw, mac_part = tok.split("=", 1)
                lid_clean = re.sub(r"[^a-z0-9_-]+", "", lid_raw.strip())
                explicit_id = lid_clean or None
                mac_norm = mac_part.strip()
            else:
                mac_norm = tok
            if mac_norm and mac_norm not in seen:
                seen.add(mac_norm)
                out.append((mac_norm, explicit_id))
    return out


def resolve_link_identity(
    mac: str,
    slot: int,
    used_link_ids: set,
    explicit_link_id: Optional[str] = None,
) -> Tuple[str, str]:

    mac_norm = (mac or "").strip().lower()
    if explicit_link_id:
        lid = explicit_link_id
        if lid == "pico":
            name = "TX{} (Pico)".format(slot + 1)
        elif lid == "esp32":
            name = "TX{} (ESP32)".format(slot + 1)
        else:
            name = "TX{} ({})".format(slot + 1, lid)
        return lid, name

    if mac_norm in KNOWN_TX_LINKS:
        lid, name = KNOWN_TX_LINKS[mac_norm]
        if lid not in used_link_ids:
            return lid, name

    slot_defaults = (
        ("pico", "TX1 (Pico)"),
        ("esp32", "TX2 (ESP32)"),
        ("tx3", "TX3"),
        ("tx4", "TX4"),
    )
    if 0 <= slot < len(slot_defaults) and slot_defaults[slot][0] not in used_link_ids:
        return slot_defaults[slot]

    idx = slot + 1
    while "tx{}".format(idx) in used_link_ids:
        idx += 1
    return "tx{}".format(idx), "TX{}".format(idx)

STATIC_DIR = Path(__file__).resolve().parent / "static"
ROOM_MAP_FILE = Path(__file__).resolve().parent / "room_map.json"
DEFAULT_LAYOUT_FILE = Path(__file__).resolve().parent / "device_layout.json"
DEFAULT_MODEL_FILE = Path(__file__).resolve().parent / "model.npz"
DEFAULT_DATASET_DIR = Path(__file__).resolve().parent / "datasets"
DEFAULT_LABEL_PORT = 5600
COVERAGE_COLS = 16
COVERAGE_ROWS = 12


LOCATOR_ZONES = [
    {"id": "empty", "name": "Empty", "short": "Empty", "x": None, "y": None},
    {"id": "z1", "name": "Zone 1 (Left)", "short": "Zone 1", "x": -0.58, "y": 0.14},
    {"id": "z2", "name": "Zone 2 (Center)", "short": "Zone 2", "x": 0.0, "y": 0.14},
    {"id": "z3", "name": "Zone 3 (Right)", "short": "Zone 3", "x": 0.58, "y": 0.14},
    {"id": "z4", "name": "Zone 4 (Side)", "short": "Zone 4", "x": 0.0, "y": -0.48},
]
ZONE_BY_ID = {z["id"]: z for z in LOCATOR_ZONES}


_HALF_T = np.linspace(-1.0, 1.0, 24, dtype=np.float32)
_HALF_T_DENOM = float(np.dot(_HALF_T, _HALF_T))


def extract_sanitized_phase(csi_active_52: np.ndarray) -> np.ndarray:

    out = np.zeros(NUM_SUBCARRIERS, dtype=np.float32)
    kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)

    for sl in (slice(0, 24), slice(28, 52)):
        seg = csi_active_52[sl]
        if np.all(np.abs(seg) < 1e-6):
            continue
        ang = np.unwrap(np.angle(seg)).astype(np.float32)
        mean_a = float(np.mean(ang))
        slope = float(np.dot(_HALF_T, ang - mean_a)) / _HALF_T_DENOM
        resid = ang - (mean_a + slope * _HALF_T)
        smooth = np.convolve(np.pad(resid, 1, mode="edge"), kernel, mode="valid")
        out[sl] = np.tanh(smooth / 1.15).astype(np.float32)
    return out


class CSIZoneLocator:


    MAX_POSES_PER_ZONE = 3
    MAX_SAMPLES_PER_POSE = 55
    RIDGE_LAMBDA = 0.015
    PHASE_WEIGHT = 0.22

    def __init__(self, map_path: Path = ROOM_MAP_FILE) -> None:
        self.map_path = map_path

        self.zone_poses: Dict[str, List[np.ndarray]] = {}
        self.zone_spread: Dict[str, float] = {}


        self.trained_ids: List[str] = []
        self.use_phase: bool = False
        self.zone_subcentroids: Dict[str, List[np.ndarray]] = {}
        self.ridge_mu: Optional[np.ndarray] = None
        self.ridge_W: Optional[np.ndarray] = None
        self.ridge_b: Optional[np.ndarray] = None


        self.rec_state: str = "idle"
        self.rec_zone_id: Optional[str] = None
        self.rec_append: bool = True
        self.rec_phase_start: float = 0.0
        self.rec_countdown_sec: float = 5.0
        self.rec_duration_sec: float = 4.0
        self.rec_buffer: List[np.ndarray] = []


        self.probs: Dict[str, float] = {}
        self.predicted_zone: Optional[str] = None
        self.confidence: float = 0.0
        self.est_x: Optional[float] = None
        self.est_y: Optional[float] = None
        self._last_infer_time: float = 0.0

        self._load_from_disk()

    @classmethod
    def extract_clean_features(
        cls, amp_52: np.ndarray, phase_52: Optional[np.ndarray] = None, use_phase: bool = True
    ) -> np.ndarray:

        a = np.asarray(amp_52, dtype=np.float32)
        left = a[:24]
        right = a[28:]
        kernel = np.array([0.25, 0.5, 0.25], dtype=np.float32)
        left_s = np.convolve(np.pad(left, 1, mode="edge"), kernel, mode="valid")
        right_s = np.convolve(np.pad(right, 1, mode="edge"), kernel, mode="valid")
        amp_vec = np.concatenate([left_s, right_s]).astype(np.float32)
        norm = float(np.linalg.norm(amp_vec))
        if norm > 1e-6:
            amp_vec = amp_vec / norm

        if use_phase and phase_52 is not None:
            p = np.asarray(phase_52, dtype=np.float32)
            p_vec = np.concatenate([p[:24], p[28:]]).astype(np.float32)
            p_norm = float(np.linalg.norm(p_vec))
            if p_norm > 1e-5:
                p_vec = (p_vec / p_norm) * cls.PHASE_WEIGHT
            else:
                p_vec = np.zeros(48, dtype=np.float32)
        else:
            p_vec = np.zeros(48, dtype=np.float32)

        return np.concatenate([amp_vec, p_vec]).astype(np.float32)

    @classmethod
    def _clean_recorded_buffer(cls, raw_mat: np.ndarray) -> np.ndarray:

        n = len(raw_mat)
        if n < 12:
            return raw_mat

        start = int(n * 0.20)
        sub = raw_mat[start:]
        feats = np.asarray(
            [cls.extract_clean_features(row[:52], row[52:104], use_phase=True) for row in sub],
            dtype=np.float32,
        )
        med = np.median(feats, axis=0)
        dists = np.linalg.norm(feats - med, axis=1)
        mad = float(np.median(dists)) + 1e-6
        cutoff = max(2.2 * mad, float(np.percentile(dists, 76)))
        keep = dists <= cutoff
        if int(np.sum(keep)) >= 8:
            sub = sub[keep]

        if len(sub) > cls.MAX_SAMPLES_PER_POSE:
            idx = np.linspace(0, len(sub) - 1, cls.MAX_SAMPLES_PER_POSE, dtype=int)
            sub = sub[idx]
        return sub

    def _rebuild_model(self) -> None:
        trained_ids = [
            zid
            for zid in ZONE_BY_ID
            if zid in self.zone_poses and sum(len(p) for p in self.zone_poses[zid]) >= 5
        ]
        self.trained_ids = trained_ids
        self.zone_subcentroids = {}
        self.zone_spread = {}

        if len(trained_ids) < 2:
            self.ridge_mu = None
            self.ridge_W = None
            self.ridge_b = None
            self.probs = {}
            self.predicted_zone = None
            self.confidence = 0.0
            self.est_x = None
            self.est_y = None
            return


        phase_energy = 0.0
        for zid in trained_ids:
            for pose_mat in self.zone_poses[zid]:
                if pose_mat.shape[1] >= 104:
                    phase_energy = max(phase_energy, float(np.max(np.abs(pose_mat[:, 52:104]))))
        self.use_phase = phase_energy > 1e-4

        X_list: List[np.ndarray] = []
        Y_list: List[np.ndarray] = []
        W_list: List[np.ndarray] = []
        k_cls = len(trained_ids)

        for cls_idx, zid in enumerate(trained_ids):
            pose_mats = self.zone_poses[zid]
            sub_cents: List[np.ndarray] = []
            zone_clean_parts: List[np.ndarray] = []
            spreads: List[float] = []

            for pose_mat in pose_mats:
                clean_pose = np.asarray(
                    [
                        self.extract_clean_features(
                            r[:52], r[52:104] if len(r) >= 104 else None, use_phase=self.use_phase
                        )
                        for r in pose_mat
                    ],
                    dtype=np.float32,
                )
                c_pose = np.mean(clean_pose, axis=0).astype(np.float32)
                sub_cents.append(c_pose)
                zone_clean_parts.append(clean_pose)
                spreads.append(float(np.mean(np.linalg.norm(clean_pose - c_pose, axis=1))))

            self.zone_subcentroids[zid] = sub_cents
            self.zone_spread[zid] = float(np.mean(spreads)) if spreads else 0.0

            clean_zone = np.vstack(zone_clean_parts)
            n_c = len(clean_zone)
            y_c = np.zeros((n_c, k_cls), dtype=np.float32)
            y_c[:, cls_idx] = 1.0
            X_list.append(clean_zone)
            Y_list.append(y_c)
            W_list.append(np.full(n_c, 1.0 / float(n_c), dtype=np.float32))

        X = np.vstack(X_list)
        Y = np.vstack(Y_list)
        sw = np.concatenate(W_list)
        w_sum = float(np.sum(sw))

        mu = (np.sum(sw[:, None] * X, axis=0) / w_sum).astype(np.float32)
        Xc = X - mu
        d_feat = Xc.shape[1]

        A_mat = (Xc.T * sw) @ Xc + self.RIDGE_LAMBDA * np.eye(d_feat, dtype=np.float32)
        B_mat = (Xc.T * sw) @ Y
        self.ridge_mu = mu
        self.ridge_W = np.linalg.solve(A_mat, B_mat).astype(np.float32)
        self.ridge_b = (np.sum(sw[:, None] * Y, axis=0) / w_sum).astype(np.float32)

    def _save_to_disk(self) -> None:
        try:
            payload = {
                "version": 3,
                "saved_at": round(time.time(), 2),
                "zones": {
                    zid: [np.round(p, 5).tolist() for p in poses]
                    for zid, poses in self.zone_poses.items()
                },
            }
            self.map_path.write_text(json.dumps(payload), encoding="utf-8")
        except OSError:
            pass

    def _load_from_disk(self) -> None:
        if not self.map_path.is_file():
            return
        try:
            data = json.loads(self.map_path.read_text(encoding="utf-8"))
            ver = int(data.get("version", 1))
            zones = data.get("zones", {})
            for zid, entry in zones.items():
                if zid not in ZONE_BY_ID or not isinstance(entry, list) or len(entry) == 0:
                    continue
                if ver >= 3 and isinstance(entry[0], list) and len(entry[0]) > 0 and isinstance(entry[0][0], list):
                    poses_loaded: List[np.ndarray] = []
                    for pose_rows in entry[: self.MAX_POSES_PER_ZONE]:
                        arr = np.asarray(pose_rows, dtype=np.float32)
                        if arr.ndim == 2 and arr.shape[1] == 104 and len(arr) >= 5:
                            poses_loaded.append(arr[: self.MAX_SAMPLES_PER_POSE])
                    if poses_loaded:
                        self.zone_poses[zid] = poses_loaded
                else:

                    arr = np.asarray(entry, dtype=np.float32)
                    if arr.ndim == 2 and arr.shape[1] >= NUM_SUBCARRIERS and len(arr) >= 5:
                        amps = arr[:, :NUM_SUBCARRIERS]
                        padded = np.hstack([amps, np.zeros((len(amps), NUM_SUBCARRIERS), dtype=np.float32)])
                        if ver < 2:
                            padded = self._clean_recorded_buffer(padded)
                        self.zone_poses[zid] = [padded[: self.MAX_SAMPLES_PER_POSE]]
            self._rebuild_model()
        except Exception:
            pass

    def start_record(
        self, zone_id: str, countdown: float = 5.0, duration: float = 4.0, append: bool = True
    ) -> bool:
        if zone_id not in ZONE_BY_ID:
            return False
        self.rec_zone_id = zone_id
        self.rec_append = bool(append)
        self.rec_countdown_sec = max(0.0, min(10.0, float(countdown)))
        self.rec_duration_sec = max(1.0, min(10.0, float(duration)))
        self.rec_phase_start = time.time()
        self.rec_buffer = []
        self.rec_state = "countdown" if self.rec_countdown_sec > 0.05 else "recording"
        return True

    def cancel_record(self) -> None:
        self.rec_state = "idle"
        self.rec_zone_id = None
        self.rec_buffer = []

    def clear_zone(self, zone_id: Optional[str] = None) -> None:
        if zone_id is None:
            self.zone_poses = {}
        elif zone_id in self.zone_poses:
            del self.zone_poses[zone_id]
        self._rebuild_model()
        self._save_to_disk()

    def export_dataset(self) -> Dict[str, Any]:
        zones_flat: Dict[str, Any] = {}
        for zid, poses in self.zone_poses.items():
            stacked = np.vstack(poses) if poses else np.zeros((0, 104), dtype=np.float32)
            zones_flat[zid] = np.round(stacked, 5).tolist()
        return {
            "version": 3,
            "feature_dim": 104,
            "description": "52 AGC-normalized OFDM amplitudes + 52 sanitized nonlinear phase residuals (CFO/SFO detrended)",
            "zones": zones_flat,
        }

    def update(
        self,
        amp_52: np.ndarray,
        phase_52: np.ndarray,
        motion_ratio: float,
        now: float,
    ) -> None:
        amp_vec = np.asarray(amp_52, dtype=np.float32)
        phase_vec = np.asarray(phase_52, dtype=np.float32)
        raw_104 = np.concatenate([amp_vec, phase_vec]).astype(np.float32)


        if self.rec_state == "countdown":
            if now - self.rec_phase_start >= self.rec_countdown_sec:
                self.rec_state = "recording"
                self.rec_phase_start = now
                self.rec_buffer = []
        elif self.rec_state == "recording":
            self.rec_buffer.append(raw_104)
            if now - self.rec_phase_start >= self.rec_duration_sec:
                if self.rec_zone_id and len(self.rec_buffer) >= 5:
                    raw_mat = np.asarray(self.rec_buffer, dtype=np.float32)
                    clean_pose = self._clean_recorded_buffer(raw_mat)
                    existing = self.zone_poses.get(self.rec_zone_id, []) if self.rec_append else []
                    existing = (existing + [clean_pose])[-self.MAX_POSES_PER_ZONE :]
                    self.zone_poses[self.rec_zone_id] = existing
                    self._rebuild_model()
                    self._save_to_disk()
                self.rec_state = "idle"
                self.rec_zone_id = None
                self.rec_buffer = []


        if (
            self.ridge_mu is None
            or self.ridge_W is None
            or self.ridge_b is None
            or len(self.trained_ids) < 2
        ):
            return

        x_clean = self.extract_clean_features(amp_vec, phase_vec, use_phase=self.use_phase)
        ridge_scores = (x_clean - self.ridge_mu) @ self.ridge_W + self.ridge_b


        moving = max(0.0, min(1.0, float(motion_ratio)))
        sticky_bonus = 0.075 * (1.0 - moving)

        zids = self.trained_ids
        scores = np.empty(len(zids), dtype=np.float32)
        for idx, zid in enumerate(zids):
            sub_cents = self.zone_subcentroids[zid]
            min_d = min(float(np.linalg.norm(x_clean - c)) for c in sub_cents)
            bonus = sticky_bonus if zid == self.predicted_zone else 0.0
            scores[idx] = float(ridge_scores[idx]) - 2.35 * min_d + bonus

        s_max = float(np.max(scores))
        temp = 0.22
        logits = (scores - s_max) / temp
        exp_v = np.exp(np.clip(logits, -30.0, 0.0))
        prob_vec = exp_v / float(np.sum(exp_v))


        dt_loc = (
            min(0.25, max(0.004, now - self._last_infer_time))
            if self._last_infer_time > 0.0
            else 0.02
        )
        self._last_infer_time = now
        tau = 0.50 - 0.34 * moving
        alpha = 1.0 - math.exp(-dt_loc / tau)
        new_probs: Dict[str, float] = {}
        for zid, p_raw in zip(zids, prob_vec):
            prev = self.probs.get(zid, float(p_raw))
            new_probs[zid] = alpha * float(p_raw) + (1.0 - alpha) * prev

        p_sum = sum(new_probs.values()) or 1.0
        self.probs = {z: v / p_sum for z, v in new_probs.items()}

        best_z = max(self.probs.items(), key=lambda kv: kv[1])
        self.predicted_zone = best_z[0]
        self.confidence = float(best_z[1])


        empty_p = self.probs.get("empty", 0.0)
        if empty_p >= 0.55:
            self.est_x = None
            self.est_y = None
        else:
            wx = 0.0
            wy = 0.0
            wsum = 0.0
            for zid, pval in self.probs.items():
                zinfo = ZONE_BY_ID[zid]
                if zinfo["x"] is not None:
                    wx += pval * float(zinfo["x"])
                    wy += pval * float(zinfo["y"])
                    wsum += pval
            if wsum > 0.05:
                self.est_x = wx / wsum
                self.est_y = wy / wsum
            else:
                self.est_x = None
                self.est_y = None

    def get_status(self, now: float, signal_active: bool) -> Dict[str, Any]:
        rec_progress = 0.0
        rec_remaining = 0.0
        if self.rec_state == "countdown":
            elapsed = now - self.rec_phase_start
            rec_remaining = max(0.0, self.rec_countdown_sec - elapsed)
            rec_progress = min(1.0, max(0.0, elapsed / max(0.1, self.rec_countdown_sec)))
        elif self.rec_state == "recording":
            elapsed = now - self.rec_phase_start
            rec_remaining = max(0.0, self.rec_duration_sec - elapsed)
            rec_progress = min(1.0, max(0.0, elapsed / max(0.1, self.rec_duration_sec)))

        trained_count = len(self.trained_ids)
        zones_meta = []
        for z in LOCATOR_ZONES:
            zid = z["id"]
            poses = self.zone_poses.get(zid, [])
            n_samples = sum(len(p) for p in poses)
            zones_meta.append(
                {
                    "id": zid,
                    "name": z["name"],
                    "short": z["short"],
                    "x": z["x"],
                    "y": z["y"],
                    "samples": int(n_samples),
                    "poses": int(len(poses)),
                    "spread": round(float(self.zone_spread.get(zid, 0.0)), 4),
                    "prob": round(float(self.probs.get(zid, 0.0)), 4) if signal_active else 0.0,
                }
            )

        return {
            "ready": trained_count >= 2,
            "trained_count": trained_count,
            "use_phase": self.use_phase,
            "rec_state": self.rec_state,
            "rec_zone": self.rec_zone_id,
            "rec_progress": round(rec_progress, 3),
            "rec_remaining": round(rec_remaining, 1),
            "predicted_zone": self.predicted_zone if (signal_active and trained_count >= 2) else None,
            "confidence": round(self.confidence, 4) if (signal_active and trained_count >= 2) else 0.0,
            "est_x": round(self.est_x, 4) if (signal_active and self.est_x is not None) else None,
            "est_y": round(self.est_y, 4) if (signal_active and self.est_y is not None) else None,
            "zones": zones_meta,
        }


def sanitize_session_name(raw_name: Optional[str]) -> str:

    text = (raw_name or "").strip()
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", text).strip("_")
    if not cleaned:
        cleaned = time.strftime("session_%Y%m%d_%H%M%S")
    return cleaned[:64]


def compute_metric_grid_dims(room_w: float, room_d: float, cell_m: float = 0.30) -> Tuple[int, int]:

    rw = max(0.2, float(room_w))
    rd = max(0.2, float(room_d))
    cols = max(4, min(20, int(round(rw / max(0.15, float(cell_m))))))
    rows = max(4, min(24, int(round(rd / max(0.15, float(cell_m))))))
    return cols, rows


def infer_obstacles_from_grid(
    occ: np.ndarray,
    room_w: float,
    room_d: float,
    min_visits: int = 3,
    min_total_labels: int = 200,
) -> List[Dict[str, Any]]:

    if occ.ndim != 2 or occ.size == 0:
        return []
    rows, cols = int(occ.shape[0]), int(occ.shape[1])
    total_valid = int(np.sum(occ))
    visited = occ > int(min_visits)
    walked_frac = float(np.mean(visited))
    if total_valid < int(min_total_labels) or walked_frac < 0.35:
        return []

    rw = max(0.2, float(room_w))
    rd = max(0.2, float(room_d))
    dx = rw / float(cols)
    dy = rd / float(rows)
    unvis = ~visited
    seen = np.zeros((rows, cols), dtype=np.bool_)
    obstacles: List[Dict[str, Any]] = []
    oid = 0

    for r in range(rows):
        for c in range(cols):
            if unvis[r, c] and not seen[r, c]:
                stack = [(r, c)]
                seen[r, c] = True
                comp: List[Tuple[int, int]] = []
                while stack:
                    rr, cc = stack.pop()
                    comp.append((rr, cc))
                    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        nr, nc = rr + dr, cc + dc
                        if 0 <= nr < rows and 0 <= nc < cols and unvis[nr, nc] and not seen[nr, nc]:
                            seen[nr, nc] = True
                            stack.append((nr, nc))
                area_m2 = len(comp) * dx * dy
                if len(comp) >= 2 or area_m2 >= 0.16:
                    oid += 1
                    rs = [pt[0] for pt in comp]
                    cs_ = [pt[1] for pt in comp]
                    obstacles.append(
                        {
                            "id": oid,
                            "x0": round(min(cs_) * dx, 3),
                            "x1": round((max(cs_) + 1) * dx, 3),
                            "y0": round(min(rs) * dy, 3),
                            "y1": round((max(rs) + 1) * dy, 3),
                            "area_m2": round(area_m2, 2),
                            "n_cells": len(comp),
                            "cells": [[int(rr), int(cc)] for rr, cc in comp],
                        }
                    )
    return obstacles


def pair_link_windows(
    link_times: Dict[str, np.ndarray],
    window_s: float = 1.0,
    stride_s: float = 0.1,
    min_packets_per_link: int = 8,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:

    link_ids = list(link_times.keys())
    dropped_by_link: Dict[str, int] = {lid: 0 for lid in link_ids}
    if not link_ids or any(len(link_times[lid]) == 0 for lid in link_ids):
        return [], {
            "total_candidates": 0,
            "paired_windows": 0,
            "dropped_unpaired": 0,
            "dropped_by_link": dropped_by_link,
            "overlap_s": 0.0,
        }

    t_lo_ov = max(float(link_times[lid][0]) for lid in link_ids)
    t_hi_ov = min(float(link_times[lid][-1]) for lid in link_ids)
    overlap_s = max(0.0, t_hi_ov - t_lo_ov)
    if overlap_s < float(window_s):
        return [], {
            "total_candidates": 0,
            "paired_windows": 0,
            "dropped_unpaired": 0,
            "dropped_by_link": dropped_by_link,
            "overlap_s": round(overlap_s, 3),
        }

    windows: List[Dict[str, Any]] = []
    total_cand = 0
    dropped_unpaired = 0
    t_cur = t_lo_ov + float(window_s)
    step = max(0.01, float(stride_s))
    min_pkts = max(1, int(min_packets_per_link))

    while t_cur <= t_hi_ov + 1e-6:
        total_cand += 1
        t_start = t_cur - float(window_s)
        slices: Dict[str, Tuple[int, int]] = {}
        ok_all = True
        for lid in link_ids:
            arr_t = link_times[lid]
            i0 = int(np.searchsorted(arr_t, t_start, side="left"))
            i1 = int(np.searchsorted(arr_t, t_cur, side="right"))
            slices[lid] = (i0, i1)
            if (i1 - i0) < min_pkts:
                dropped_by_link[lid] += 1
                ok_all = False
        if ok_all:
            windows.append(
                {
                    "t_start": t_start,
                    "t_end": t_cur,
                    "t_center": t_cur - 0.5 * float(window_s),
                    "slices": slices,
                }
            )
        else:
            dropped_unpaired += 1
        t_cur += step

    return windows, {
        "total_candidates": total_cand,
        "paired_windows": len(windows),
        "dropped_unpaired": dropped_unpaired,
        "dropped_by_link": dropped_by_link,
        "overlap_s": round(overlap_s, 3),
    }


class SessionRecorder:


    def __init__(
        self,
        dataset_dir: Path = DEFAULT_DATASET_DIR,
        save_raw: bool = False,
        sim_mode: bool = False,
    ) -> None:
        self.dataset_dir = Path(dataset_dir)
        self.save_raw = bool(save_raw)
        self.sim_mode = bool(sim_mode)
        self._lock = threading.Lock()


        self.active: bool = False
        self.session_name: Optional[str] = None
        self.empty_room: bool = False
        self.trim_ends_s: float = 0.0
        self.start_mono: float = 0.0
        self.start_wall: float = 0.0


        self._csi_t: List[float] = []
        self._csi_amp: List[np.ndarray] = []
        self._csi_phase: List[np.ndarray] = []
        self._csi_rssi: List[int] = []
        self._csi_motion: List[float] = []
        self._csi_tx_id: List[int] = []
        self._csi_raw: List[np.ndarray] = []
        self._rec_tx_macs: List[str] = []
        self._rec_tx_link_ids: List[str] = []
        self._rec_tx_mac_to_id: Dict[str, int] = {}
        self._rec_link_counts: Dict[str, int] = {}

        self._lbl_t: List[float] = []
        self._lbl_x: List[float] = []
        self._lbl_y: List[float] = []
        self._lbl_conf: List[float] = []
        self._lbl_valid: List[bool] = []


        self._room_w: float = 4.0
        self._room_d: float = 3.0
        self._calib_hash: Optional[str] = None
        self._lbl_rate_ts: deque = deque(maxlen=150)
        self._latest_label: Optional[Dict[str, Any]] = None
        self._last_label_recv_mono: float = 0.0
        self._sync_pings: int = 0
        self._last_sync_mono: float = 0.0


        init_cols, init_rows = compute_metric_grid_dims(self._room_w, self._room_d)
        self._cov_cols: int = init_cols
        self._cov_rows: int = init_rows
        self._coverage_grid: np.ndarray = np.zeros((init_rows, init_cols), dtype=np.int32)
        self._rec_labels_total: int = 0
        self._rec_labels_valid: int = 0
        self._last_saved: Optional[Dict[str, Any]] = None


        self._recent_pts: deque = deque(maxlen=90)
        self._live_speed_mps: float = 0.0


        self._saved_cache_sig: Optional[Tuple[Any, ...]] = None
        self._saved_cache_data: Dict[str, Any] = {}

    def note_sync_ping(self, now_mono: float) -> None:
        with self._lock:
            self._sync_pings += 1
            self._last_sync_mono = float(now_mono)

    def start(
        self,
        session_name: Optional[str] = None,
        empty_room: Optional[bool] = None,
        trim_ends_s: float = 0.0,
    ) -> Dict[str, Any]:
        safe_name = sanitize_session_name(session_name)
        is_empty = bool(empty_room) if empty_room is not None else safe_name.lower().startswith("empty")
        trim_s = max(0.0, min(60.0, float(trim_ends_s or 0.0)))
        now_mono = time.monotonic()
        now_wall = time.time()

        with self._lock:
            if self.active:
                return {
                    "ok": False,
                    "error": "Recording already in progress",
                    "session": self.session_name,
                    "active": True,
                }
            self.session_name = safe_name
            self.empty_room = is_empty
            self.trim_ends_s = trim_s
            self.start_mono = now_mono
            self.start_wall = now_wall

            self._csi_t = []
            self._csi_amp = []
            self._csi_phase = []
            self._csi_rssi = []
            self._csi_motion = []
            self._csi_tx_id = []
            self._csi_raw = []
            self._rec_tx_macs = []
            self._rec_tx_link_ids = []
            self._rec_tx_mac_to_id = {}
            self._rec_link_counts = {}

            self._lbl_t = []
            self._lbl_x = []
            self._lbl_y = []
            self._lbl_conf = []
            self._lbl_valid = []

            cols, rows = compute_metric_grid_dims(self._room_w, self._room_d)
            self._cov_cols = cols
            self._cov_rows = rows
            self._coverage_grid = np.zeros((rows, cols), dtype=np.int32)
            self._rec_labels_total = 0
            self._rec_labels_valid = 0
            self._recent_pts.clear()
            self._live_speed_mps = 0.0
            self.active = True

        return {
            "ok": True,
            "active": True,
            "session": safe_name,
            "empty_room": is_empty,
            "trim_ends_s": round(trim_s, 1),
            "save_raw": self.save_raw,
        }

    def record_csi(
        self,
        t_mono: float,
        amp_52: np.ndarray,
        phase_52: np.ndarray,
        rssi: int,
        motion: float,
        raw_csi_64: Optional[np.ndarray] = None,
        tx_id: Optional[int] = None,
        tx_mac: str = "",
        link_id: str = "",
    ) -> None:

        if not self.active:
            return
        with self._lock:
            if not self.active:
                return
            mac_norm = (tx_mac or "").strip().lower()
            lid_norm = re.sub(r"[^a-z0-9_]+", "", (link_id or "").strip().lower())
            if tx_id is not None and int(tx_id) >= 0:
                tid = int(tx_id)
                while len(self._rec_tx_macs) <= tid:
                    self._rec_tx_macs.append("")
                while len(self._rec_tx_link_ids) <= tid:
                    self._rec_tx_link_ids.append("")
                if mac_norm and not self._rec_tx_macs[tid]:
                    self._rec_tx_macs[tid] = mac_norm
                    self._rec_tx_mac_to_id[mac_norm] = tid
            elif mac_norm:
                if mac_norm not in self._rec_tx_mac_to_id:
                    tid = len(self._rec_tx_macs)
                    self._rec_tx_macs.append(mac_norm)
                    self._rec_tx_link_ids.append("")
                    self._rec_tx_mac_to_id[mac_norm] = tid
                else:
                    tid = self._rec_tx_mac_to_id[mac_norm]
            else:
                tid = 0
                if not self._rec_tx_macs:
                    self._rec_tx_macs.append("tx0")
                if not self._rec_tx_link_ids:
                    self._rec_tx_link_ids.append("pico")

            if not self._rec_tx_link_ids[tid]:
                used_lids = {x for x in self._rec_tx_link_ids if x}
                resolved_lid, _ = resolve_link_identity(
                    mac=mac_norm or self._rec_tx_macs[tid],
                    slot=tid,
                    used_link_ids=used_lids,
                    explicit_link_id=lid_norm or None,
                )
                self._rec_tx_link_ids[tid] = resolved_lid

            eff_lid = self._rec_tx_link_ids[tid]
            self._rec_link_counts[eff_lid] = self._rec_link_counts.get(eff_lid, 0) + 1

            self._csi_t.append(float(t_mono))
            self._csi_amp.append(amp_52.copy())
            self._csi_phase.append(phase_52.copy())
            self._csi_rssi.append(int(rssi))
            self._csi_motion.append(float(motion))
            self._csi_tx_id.append(tid)
            if self.save_raw and raw_csi_64 is not None:
                self._csi_raw.append(raw_csi_64.astype(np.complex64, copy=True))

    def ingest_label(
        self,
        t_pi: float,
        x: Optional[float],
        y: Optional[float],
        conf: float,
        valid: bool,
        room_w: Optional[float] = None,
        room_d: Optional[float] = None,
        pi_recv_mono: Optional[float] = None,
        calib_hash: Optional[str] = None,
    ) -> None:

        recv_mono = float(pi_recv_mono) if pi_recv_mono is not None else time.monotonic()
        is_valid = bool(valid and x is not None and y is not None and math.isfinite(float(x)) and math.isfinite(float(y)))
        xf = float(x) if is_valid and x is not None else float("nan")
        yf = float(y) if is_valid and y is not None else float("nan")
        cf = float(conf) if is_valid else 0.0

        with self._lock:
            dims_changed = False
            if room_w is not None and float(room_w) > 0.1:
                if abs(float(room_w) - self._room_w) > 0.02:
                    dims_changed = True
                self._room_w = float(room_w)
            if room_d is not None and float(room_d) > 0.1:
                if abs(float(room_d) - self._room_d) > 0.02:
                    dims_changed = True
                self._room_d = float(room_d)
            if dims_changed and not self.active:
                cols, rows = compute_metric_grid_dims(self._room_w, self._room_d)
                self._cov_cols = cols
                self._cov_rows = rows
                self._coverage_grid = np.zeros((rows, cols), dtype=np.int32)
            if calib_hash:
                self._calib_hash = str(calib_hash)[:32]

            self._lbl_rate_ts.append(recv_mono)
            self._last_label_recv_mono = recv_mono
            self._latest_label = {
                "t_pi": round(float(t_pi), 4),
                "x": round(xf, 4) if is_valid else None,
                "y": round(yf, 4) if is_valid else None,
                "conf": round(cf, 4),
                "valid": is_valid,
            }

            if is_valid:
                self._recent_pts.append((float(t_pi), xf, yf))

                if len(self._recent_pts) >= 3:
                    t_now, x_now, y_now = self._recent_pts[-1]
                    ref_pt = None
                    for pt in reversed(self._recent_pts):
                        if (t_now - pt[0]) >= 0.30:
                            ref_pt = pt
                            break
                    if ref_pt is not None and 0.25 <= (t_now - ref_pt[0]) <= 1.2:
                        inst_v = math.hypot(x_now - ref_pt[1], y_now - ref_pt[2]) / (t_now - ref_pt[0])
                        self._live_speed_mps = 0.35 * min(4.5, inst_v) + 0.65 * self._live_speed_mps
                    elif (t_now - self._recent_pts[0][0]) < 0.25:
                        self._live_speed_mps *= 0.9
            else:
                self._live_speed_mps *= 0.85

            if self.active:
                self._lbl_t.append(float(t_pi))
                self._lbl_x.append(xf)
                self._lbl_y.append(yf)
                self._lbl_conf.append(cf)
                self._lbl_valid.append(is_valid)
                self._rec_labels_total += 1
                if is_valid:
                    self._rec_labels_valid += 1
                    rw = max(0.1, self._room_w)
                    rd = max(0.1, self._room_d)
                    cols = self._cov_cols
                    rows = self._cov_rows
                    cx = int(max(0, min(cols - 1, math.floor((xf / rw) * cols))))
                    cy = int(max(0, min(rows - 1, math.floor((yf / rd) * rows))))
                    self._coverage_grid[cy, cx] += 1

    def stop(self) -> Dict[str, Any]:

        stop_mono = time.monotonic()
        stop_wall = time.time()

        with self._lock:
            if not self.active or not self.session_name:
                return {"ok": False, "error": "No active recording session", "active": False}

            session = self.session_name
            empty_room = self.empty_room
            trim_ends_s = self.trim_ends_s
            start_mono = self.start_mono
            start_wall = self.start_wall
            room_w = self._room_w
            room_d = self._room_d
            calib_hash = self._calib_hash

            csi_t_list = self._csi_t
            csi_amp_list = self._csi_amp
            csi_phase_list = self._csi_phase
            csi_rssi_list = self._csi_rssi
            csi_motion_list = self._csi_motion
            csi_tx_id_list = self._csi_tx_id
            csi_raw_list = self._csi_raw
            rec_tx_macs = list(self._rec_tx_macs)
            rec_tx_link_ids = list(self._rec_tx_link_ids)

            lbl_t_list = self._lbl_t
            lbl_x_list = self._lbl_x
            lbl_y_list = self._lbl_y
            lbl_conf_list = self._lbl_conf
            lbl_valid_list = self._lbl_valid


            self.active = False
            self.session_name = None
            self.trim_ends_s = 0.0
            self._csi_t = []
            self._csi_amp = []
            self._csi_phase = []
            self._csi_rssi = []
            self._csi_motion = []
            self._csi_tx_id = []
            self._csi_raw = []
            self._rec_tx_macs = []
            self._rec_tx_link_ids = []
            self._rec_tx_mac_to_id = {}
            self._rec_link_counts = {}
            self._lbl_t = []
            self._lbl_x = []
            self._lbl_y = []
            self._lbl_conf = []
            self._lbl_valid = []

        duration_s = max(0.0, stop_mono - start_mono)
        csi_t_arr = np.asarray(csi_t_list, dtype=np.float64)
        csi_amp_arr = (
            np.asarray(csi_amp_list, dtype=np.float32)
            if len(csi_t_list) > 0
            else np.zeros((0, NUM_SUBCARRIERS), dtype=np.float32)
        )
        csi_phase_arr = (
            np.asarray(csi_phase_list, dtype=np.float32)
            if len(csi_t_list) > 0
            else np.zeros((0, NUM_SUBCARRIERS), dtype=np.float32)
        )
        csi_rssi_arr = np.asarray(csi_rssi_list, dtype=np.int16)
        csi_motion_arr = np.asarray(csi_motion_list, dtype=np.float32)
        csi_tx_id_arr = np.asarray(csi_tx_id_list, dtype=np.int8)
        csi_raw_arr = (
            np.asarray(csi_raw_list, dtype=np.complex64)
            if (self.save_raw and len(csi_raw_list) == len(csi_t_list) and len(csi_t_list) > 0)
            else None
        )

        lbl_t_arr = np.asarray(lbl_t_list, dtype=np.float64)
        lbl_x_arr = np.asarray(lbl_x_list, dtype=np.float32)
        lbl_y_arr = np.asarray(lbl_y_list, dtype=np.float32)
        lbl_conf_arr = np.asarray(lbl_conf_list, dtype=np.float32)
        lbl_valid_arr = np.asarray(lbl_valid_list, dtype=np.bool_)


        trimmed_applied = 0.0
        trim_skipped = False
        if trim_ends_s > 0.0 and len(csi_t_arr) > 0:
            t_min = float(csi_t_arr[0])
            t_max = float(csi_t_arr[-1])
            if (t_max - t_min) > (2.0 * trim_ends_s + 2.0):
                lo = t_min + trim_ends_s
                hi = t_max - trim_ends_s
                cm = (csi_t_arr >= lo) & (csi_t_arr <= hi)
                if int(np.sum(cm)) >= 10:
                    csi_t_arr = csi_t_arr[cm]
                    csi_amp_arr = csi_amp_arr[cm]
                    csi_phase_arr = csi_phase_arr[cm]
                    csi_rssi_arr = csi_rssi_arr[cm]
                    csi_motion_arr = csi_motion_arr[cm]
                    csi_tx_id_arr = csi_tx_id_arr[cm]
                    if csi_raw_arr is not None:
                        csi_raw_arr = csi_raw_arr[cm]
                    if len(lbl_t_arr) > 0:
                        lm = (lbl_t_arr >= lo) & (lbl_t_arr <= hi)
                        lbl_t_arr = lbl_t_arr[lm]
                        lbl_x_arr = lbl_x_arr[lm]
                        lbl_y_arr = lbl_y_arr[lm]
                        lbl_conf_arr = lbl_conf_arr[lm]
                        lbl_valid_arr = lbl_valid_arr[lm]
                    duration_s = max(0.0, float(csi_t_arr[-1] - csi_t_arr[0]))
                    trimmed_applied = trim_ends_s
                else:
                    trim_skipped = True
            else:
                trim_skipped = True

        n_csi = int(len(csi_t_arr))
        n_lbl = int(len(lbl_t_arr))
        n_valid = int(np.sum(lbl_valid_arr)) if n_lbl > 0 else 0
        valid_pct = round((100.0 * n_valid / n_lbl), 2) if n_lbl > 0 else 0.0
        unique_tx_ids = sorted(set(int(x) for x in csi_tx_id_arr.tolist())) if n_csi > 0 else [0]
        n_tx = max(1, len(unique_tx_ids))
        tx_frame_counts = {str(tid): int(np.sum(csi_tx_id_arr == tid)) for tid in unique_tx_ids} if n_csi > 0 else {}
        clean_tx_macs = [m if m else "tx{}".format(i) for i, m in enumerate(rec_tx_macs)]
        if not clean_tx_macs:
            clean_tx_macs = ["tx0"]


        clean_tx_links: List[str] = []
        used_lids_stop: set = set()
        for i, mac_i in enumerate(clean_tx_macs):
            explicit_i = rec_tx_link_ids[i] if (i < len(rec_tx_link_ids) and rec_tx_link_ids[i]) else None
            lid_i, _ = resolve_link_identity(mac=mac_i, slot=i, used_link_ids=used_lids_stop, explicit_link_id=explicit_i)
            used_lids_stop.add(lid_i)
            clean_tx_links.append(lid_i)


        per_link_arrays: Dict[str, Any] = {}
        link_times_map: Dict[str, np.ndarray] = {}
        link_frame_counts: Dict[str, int] = {}
        link_rates_hz: Dict[str, float] = {}
        for tid in unique_tx_ids:
            lid_t = clean_tx_links[tid] if tid < len(clean_tx_links) else "tx{}".format(tid)
            if n_csi > 0:
                m_t = csi_tx_id_arr == tid
                lt = csi_t_arr[m_t]
                la = csi_amp_arr[m_t]
                lp = csi_phase_arr[m_t]
                lr = csi_rssi_arr[m_t]
                lm = csi_motion_arr[m_t]
                if len(lt) > 1 and not bool(np.all(np.diff(lt) >= 0.0)):
                    ord_t = np.argsort(lt)
                    lt, la, lp, lr, lm = lt[ord_t], la[ord_t], lp[ord_t], lr[ord_t], lm[ord_t]
                    lraw = csi_raw_arr[m_t][ord_t] if csi_raw_arr is not None else None
                else:
                    lraw = csi_raw_arr[m_t] if csi_raw_arr is not None else None
            else:
                lt = np.zeros(0, dtype=np.float64)
                la = np.zeros((0, NUM_SUBCARRIERS), dtype=np.float32)
                lp = np.zeros((0, NUM_SUBCARRIERS), dtype=np.float32)
                lr = np.zeros(0, dtype=np.int16)
                lm = np.zeros(0, dtype=np.float32)
                lraw = None

            prefix = "link_{}_".format(lid_t)
            per_link_arrays[prefix + "t"] = lt
            per_link_arrays[prefix + "amp"] = la
            per_link_arrays[prefix + "phase"] = lp
            per_link_arrays[prefix + "rssi"] = lr
            per_link_arrays[prefix + "motion"] = lm
            if lraw is not None:
                per_link_arrays[prefix + "raw"] = lraw
            link_times_map[lid_t] = lt
            link_frame_counts[lid_t] = int(len(lt))
            link_rates_hz[lid_t] = round(float(len(lt)) / max(1e-3, duration_s), 2) if duration_s > 0.05 else 0.0


        paired_stats: Dict[str, Any] = {}
        if len(link_times_map) >= 2:
            min_rate = min(link_rates_hz.values()) if link_rates_hz else 0.0
            min_pkts_pair = 25 if min_rate >= 40.0 else 4
            _, paired_stats = pair_link_windows(
                link_times_map, window_s=1.0, stride_s=0.1, min_packets_per_link=min_pkts_pair
            )

        meta = {
            "version": 4 if n_tx > 1 else 2,
            "session": session,
            "empty_room": empty_room,
            "room_width_m": round(room_w, 4),
            "room_depth_m": round(room_d, 4),
            "calibration_hash": calib_hash,
            "n_tx": n_tx,
            "tx_macs": clean_tx_macs,
            "tx_links": clean_tx_links,
            "tx_frame_counts": tx_frame_counts,
            "link_frame_counts": link_frame_counts,
            "link_rates_hz": link_rates_hz,
            "per_link_arrays": True,
            "paired_windows_1s": int(paired_stats.get("paired_windows", 0)) if paired_stats else None,
            "trimmed_ends_s": round(trimmed_applied, 2),
            "trim_skipped": trim_skipped,
            "started_at_wall": round(start_wall, 3),
            "stopped_at_wall": round(stop_wall, 3),
            "start_mono": round(start_mono, 6),
            "duration_s": round(duration_s, 3),
            "n_csi": n_csi,
            "n_labels": n_lbl,
            "n_valid_labels": n_valid,
            "valid_pct": valid_pct,
            "save_raw": bool(csi_raw_arr is not None and n_csi > 0),
            "sim_mode": self.sim_mode,
        }

        arrays: Dict[str, Any] = {
            "csi_t": csi_t_arr,
            "csi_amp": csi_amp_arr,
            "csi_phase": csi_phase_arr,
            "csi_rssi": csi_rssi_arr,
            "csi_motion": csi_motion_arr,
            "csi_tx_id": csi_tx_id_arr,
            "lbl_t": lbl_t_arr,
            "lbl_x": lbl_x_arr,
            "lbl_y": lbl_y_arr,
            "lbl_conf": lbl_conf_arr,
            "lbl_valid": lbl_valid_arr,
            "meta_json": np.array(json.dumps(meta)),
        }
        arrays.update(per_link_arrays)
        if meta["save_raw"] and csi_raw_arr is not None:
            arrays["csi_raw"] = csi_raw_arr

        self.dataset_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.dataset_dir / "{}.npz".format(session)
        tmp_path = self.dataset_dir / ".{}.tmp.npz".format(session)
        with open(tmp_path, "wb") as fh:
            np.savez(fh, **arrays)
        os.replace(tmp_path, out_path)
        size_bytes = int(out_path.stat().st_size)

        summary = {
            "ok": True,
            "active": False,
            "session": session,
            "file": out_path.name,
            "size_bytes": size_bytes,
            "duration_s": round(duration_s, 2),
            "csi_frames": n_csi,
            "labels_total": n_lbl,
            "labels_valid": n_valid,
            "valid_pct": valid_pct,
            "empty_room": empty_room,
            "trimmed_ends_s": round(trimmed_applied, 2),
            "trim_skipped": trim_skipped,
            "calibration_hash": calib_hash,
            "n_tx": n_tx,
            "tx_macs": clean_tx_macs,
            "tx_links": clean_tx_links,
            "tx_frame_counts": tx_frame_counts,
            "link_frame_counts": link_frame_counts,
            "link_rates_hz": link_rates_hz,
            "paired_windows_1s": meta["paired_windows_1s"],
            "save_raw": meta["save_raw"],
        }
        with self._lock:
            self._last_saved = summary
        return summary

    def get_session_path(self, session_name: Optional[str]) -> Optional[Path]:
        if not session_name:
            return None
        safe = sanitize_session_name(session_name)
        candidate = (self.dataset_dir / "{}.npz".format(safe)).resolve()
        base = self.dataset_dir.resolve()
        if not str(candidate).startswith(str(base)) or not candidate.is_file():
            return None
        return candidate

    def _scan_saved_sessions_cached(
        self, room_w: float, room_d: float, cols: int, rows: int, calib_hash: Optional[str]
    ) -> Dict[str, Any]:

        if not self.dataset_dir.is_dir():
            return {
                "sessions": [],
                "saved_grid": np.zeros((rows, cols), dtype=np.int32),
                "matched_sessions": 0,
                "saved_duration_s": 0.0,
                "saved_valid_labels": 0,
                "room_w": room_w,
                "room_d": room_d,
            }
        files = [
            p
            for p in sorted(self.dataset_dir.glob("*.npz"), key=lambda f: f.stat().st_mtime, reverse=True)
            if not p.name.startswith(".")
        ]
        file_sig = tuple((p.name, int(p.stat().st_size), int(p.stat().st_mtime_ns)) for p in files)
        sig = (file_sig, round(room_w, 2), round(room_d, 2), cols, rows, calib_hash or "")
        if self._saved_cache_sig == sig and self._saved_cache_data:
            return self._saved_cache_data

        items: List[Dict[str, Any]] = []
        saved_grid = np.zeros((rows, cols), dtype=np.int32)
        matched_sessions = 0
        saved_dur = 0.0
        saved_valid = 0
        rw = max(0.2, float(room_w))
        rd = max(0.2, float(room_d))

        for p in files:
            st = p.stat()
            entry: Dict[str, Any] = {
                "name": p.stem,
                "file": p.name,
                "size_bytes": int(st.st_size),
                "modified": round(st.st_mtime, 1),
            }
            try:
                with np.load(p, allow_pickle=False) as d:
                    meta = json.loads(str(d["meta_json"])) if "meta_json" in d.files else {}
                    is_empty = bool(meta.get("empty_room", False)) or p.stem.lower().startswith("empty")
                    s_rw = float(meta.get("room_width_m", rw))
                    s_rd = float(meta.get("room_depth_m", rd))
                    s_hash = meta.get("calibration_hash")
                    s_dur = float(meta.get("duration_s", 0.0))
                    s_val_pct = float(meta.get("valid_pct", 0.0))
                    entry["empty_room"] = is_empty
                    entry["duration_s"] = round(s_dur, 1)
                    entry["valid_pct"] = round(s_val_pct, 1)
                    entry["room_width_m"] = round(s_rw, 2)
                    entry["room_depth_m"] = round(s_rd, 2)
                    entry["calibration_hash"] = s_hash

                    dims_ok = abs(s_rw - rw) <= 0.15 and abs(s_rd - rd) <= 0.15
                    hash_ok = (not calib_hash) or (not s_hash) or (str(s_hash) == str(calib_hash))
                    if (not is_empty) and dims_ok and hash_ok and "lbl_x" in d.files and "lbl_y" in d.files and "lbl_valid" in d.files:
                        lv = np.asarray(d["lbl_valid"], dtype=np.bool_)
                        lx = np.asarray(d["lbl_x"], dtype=np.float64)
                        ly = np.asarray(d["lbl_y"], dtype=np.float64)
                        ok = lv & np.isfinite(lx) & np.isfinite(ly)
                        if np.any(ok):
                            vx = np.clip(lx[ok], 0.0, rw)
                            vy = np.clip(ly[ok], 0.0, rd)
                            cx = np.clip(np.floor((vx / rw) * cols).astype(np.int32), 0, cols - 1)
                            cy = np.clip(np.floor((vy / rd) * rows).astype(np.int32), 0, rows - 1)
                            np.add.at(saved_grid, (cy, cx), 1)
                            matched_sessions += 1
                            saved_dur += s_dur
                            saved_valid += int(len(vx))
            except Exception:
                pass
            items.append(entry)

        cache_obj = {
            "sessions": items,
            "saved_grid": saved_grid,
            "matched_sessions": matched_sessions,
            "saved_duration_s": round(saved_dur, 1),
            "saved_valid_labels": saved_valid,
            "room_w": rw,
            "room_d": rd,
        }
        self._saved_cache_sig = sig
        self._saved_cache_data = cache_obj
        return cache_obj

    def list_sessions(self) -> List[Dict[str, Any]]:
        with self._lock:
            rw, rd = self._room_w, self._room_d
            cols, rows = self._cov_cols, self._cov_rows
            ch = self._calib_hash
        return list(self._scan_saved_sessions_cached(rw, rd, cols, rows, ch).get("sessions", []))

    def get_inferred_floor_map(
        self, room_w: Optional[float] = None, room_d: Optional[float] = None, calib_hash: Optional[str] = None
    ) -> Dict[str, Any]:

        with self._lock:
            rw = float(room_w) if (room_w is not None and float(room_w) > 0.1) else self._room_w
            rd = float(room_d) if (room_d is not None and float(room_d) > 0.1) else self._room_d
            ch = calib_hash if calib_hash is not None else self._calib_hash
            live_grid = self._coverage_grid.copy()
            live_same = abs(rw - self._room_w) <= 0.15 and abs(rd - self._room_d) <= 0.15
        cols, rows = compute_metric_grid_dims(rw, rd)
        agg = self._scan_saved_sessions_cached(rw, rd, cols, rows, ch)
        comb = agg["saved_grid"].copy()
        if live_same and live_grid.shape == comb.shape:
            comb = comb + live_grid
        obstacles = infer_obstacles_from_grid(comb, rw, rd)
        dx = rw / float(cols)
        dy = rd / float(rows)
        walked_pct = round(100.0 * float(np.mean(comb > 3)), 1) if comb.size > 0 else 0.0
        return {
            "cols": cols,
            "rows": rows,
            "room_width_m": round(rw, 4),
            "room_depth_m": round(rd, 4),
            "cell_size_m": round(0.5 * (dx + dy), 4),
            "dx_m": round(dx, 4),
            "dy_m": round(dy, 4),
            "occupancy": comb.tolist(),
            "obstacles": obstacles,
            "walkable_pct": walked_pct,
            "total_valid_labels": int(np.sum(comb)),
            "matched_sessions": int(agg.get("matched_sessions", 0)),
            "source": "saved_sessions",
        }

    def get_status(self, include_grid: bool = True, include_sessions: bool = True) -> Dict[str, Any]:
        now_mono = time.monotonic()
        with self._lock:
            while self._lbl_rate_ts and (now_mono - self._lbl_rate_ts[0]) > 1.0:
                self._lbl_rate_ts.popleft()
            label_rate = len(self._lbl_rate_ts)

            lbl_age = (now_mono - self._last_label_recv_mono) if self._last_label_recv_mono > 0.0 else 999.0
            camera_connected = lbl_age < 1.5
            latest_lbl = dict(self._latest_label) if self._latest_label is not None else None
            if latest_lbl is not None:
                latest_lbl["age_s"] = round(lbl_age, 3)

            n_csi = len(self._csi_t)
            n_lbl = self._rec_labels_total
            n_val = self._rec_labels_valid
            valid_pct = round((100.0 * n_val / n_lbl), 1) if n_lbl > 0 else 0.0
            duration_s = round(max(0.0, now_mono - self.start_mono), 1) if self.active else 0.0
            sync_age = round(now_mono - self._last_sync_mono, 1) if self._last_sync_mono > 0.0 else None
            live_speed = round(self._live_speed_mps, 2) if camera_connected else 0.0
            rw = self._room_w
            rd = self._room_d
            cols = self._cov_cols
            rows = self._cov_rows
            ch = self._calib_hash
            live_grid = self._coverage_grid.copy() if include_grid else None
            trail_pts = [[round(pt[1], 3), round(pt[2], 3)] for pt in self._recent_pts] if include_grid else []

            res: Dict[str, Any] = {
                "active": self.active,
                "session": self.session_name,
                "empty_room": self.empty_room,
                "duration_s": duration_s,
                "csi_frames": n_csi,
                "link_frames": dict(self._rec_link_counts),
                "labels_total": n_lbl,
                "labels_valid": n_val,
                "valid_pct": valid_pct,
                "label_rate_hz": label_rate,
                "live_speed_mps": live_speed,
                "camera_connected": camera_connected,
                "latest_label": latest_lbl if camera_connected else None,
                "room_width_m": round(rw, 3),
                "room_depth_m": round(rd, 3),
                "calibration_hash": ch,
                "trim_ends_s": round(self.trim_ends_s, 1),
                "sync_pings": self._sync_pings,
                "last_sync_age_s": sync_age,
                "save_raw": self.save_raw,
                "last_saved": self._last_saved,
            }
            if include_grid and live_grid is not None:
                res["coverage_cols"] = cols
                res["coverage_rows"] = rows
                res["cell_size_m"] = round(0.5 * (rw / float(cols) + rd / float(rows)), 3)
                res["coverage_grid"] = live_grid.tolist()
                res["live_trail"] = trail_pts
        if include_grid or include_sessions:
            agg = self._scan_saved_sessions_cached(rw, rd, cols, rows, ch)
            if include_grid and live_grid is not None:
                comb = agg["saved_grid"] + live_grid
                res["combined_grid"] = comb.tolist()
                res["saved_sessions_matched"] = int(agg.get("matched_sessions", 0))
                res["saved_duration_s"] = float(agg.get("saved_duration_s", 0.0))
                res["inferred_obstacles"] = infer_obstacles_from_grid(comb, rw, rd)
            if include_sessions:
                res["sessions"] = list(agg.get("sessions", []))
        return res


class LabelReceiver:


    def __init__(
        self,
        recorder: SessionRecorder,
        host: str = "0.0.0.0",
        port: int = DEFAULT_LABEL_PORT,
    ) -> None:
        self.recorder = recorder
        self.host = host
        self.port = int(port)
        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self.bound_port: int = self.port

    def start(self) -> None:
        if self._thread is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.settimeout(0.5)
        self._sock = sock
        self.bound_port = int(sock.getsockname()[1])
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="label-udp-rx", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def _run(self) -> None:
        sock = self._sock
        if sock is None:
            return
        while not self._stop_event.is_set():
            try:
                raw, addr = sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                if self._stop_event.is_set():
                    break
                time.sleep(0.05)
                continue

            t_recv = time.monotonic()
            try:
                msg = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                continue
            if not isinstance(msg, dict):
                continue

            mtype = msg.get("type", "label")
            if mtype == "sync_ping":

                t_send = time.monotonic()
                pong = json.dumps(
                    {
                        "type": "sync_pong",
                        "seq": msg.get("seq", 0),
                        "t1": msg.get("t1", 0.0),
                        "t2": t_recv,
                        "t3": t_send,
                    },
                    separators=(",", ":"),
                ).encode("utf-8")
                try:
                    sock.sendto(pong, addr)
                except OSError:
                    pass
                self.recorder.note_sync_ping(t_recv)
                continue

            if mtype == "label" or ("t_mac" in msg and "valid" in msg):
                t_mac = msg.get("t_mac")
                offset = msg.get("clock_offset")
                if t_mac is not None and offset is not None:
                    try:
                        t_pi = float(t_mac) + float(offset)

                        if not math.isfinite(t_pi) or abs(t_pi - t_recv) > 2.0:
                            t_pi = t_recv
                    except (TypeError, ValueError):
                        t_pi = t_recv
                else:
                    t_pi = t_recv

                self.recorder.ingest_label(
                    t_pi=t_pi,
                    x=msg.get("x"),
                    y=msg.get("y"),
                    conf=float(msg.get("conf", 0.0) or 0.0),
                    valid=bool(msg.get("valid", False)),
                    room_w=msg.get("room_w"),
                    room_d=msg.get("room_d"),
                    pi_recv_mono=t_recv,
                    calib_hash=msg.get("calib_hash"),
                )


class CSIPositionRegressor:


    DEFAULT_INFER_HZ = 15.0
    MAX_WALK_SPEED_MPS = 2.0

    def __init__(
        self,
        model_path: Optional[Path] = None,
        infer_hz: float = DEFAULT_INFER_HZ,
        max_speed_mps: float = MAX_WALK_SPEED_MPS,
    ) -> None:
        self._lock = threading.Lock()
        self.model_path: Optional[Path] = Path(model_path) if model_path is not None else None
        self.min_infer_interval = 1.0 / max(1.0, float(infer_hz))
        self.max_speed_mps = max(0.2, float(max_speed_mps))


        self.ready: bool = False
        self.model_type: Optional[str] = None
        self.feature_mode: str = "v1_48sc"
        self.n_tx: int = 1
        self.tx_macs: List[str] = []
        self.tx_links: List[str] = ["pico"]
        self._fallback_models: Dict[str, Dict[str, Any]] = {}
        self.dropout_timeout_s: float = 1.5
        self.active_mode: str = "single"
        self.fallback_active: bool = False
        self.active_link_ids: List[str] = []
        self.room_w: float = 4.0
        self.room_d: float = 3.0
        self.window_s: float = 1.0
        self.use_std: bool = True
        self.cnn_steps: int = 20
        self.has_presence_head: bool = False
        self.weights: Dict[str, np.ndarray] = {}
        self.meta: Dict[str, Any] = {}
        self.floor_map: Optional[Dict[str, Any]] = None
        self.obstacles: List[Dict[str, Any]] = []


        self._hmm_enabled: bool = False
        self._hmm_gx: Optional[np.ndarray] = None
        self._hmm_gy: Optional[np.ndarray] = None
        self._hmm_d_grid: Optional[np.ndarray] = None
        self._hmm_belief: Optional[np.ndarray] = None
        self._hmm_last_xy: Optional[Tuple[float, float]] = None
        self._hmm_kernel_cache: Dict[int, np.ndarray] = {}
        self._hmm_sigma_mps: float = 3.0
        self._hmm_peak_radius_m: float = 0.55
        self._hmm_uniform_floor: float = 0.005
        self._hmm_temp_min: float = 0.25
        self._hmm_hold_conf: float = 0.16


        self._tx_buf_t: List[deque] = [deque(maxlen=400)]
        self._tx_buf_feat: List[deque] = [deque(maxlen=400)]
        self._tx_buf_mot: List[deque] = [deque(maxlen=400)]
        self._tx_last_summary: List[Optional[np.ndarray]] = [None]
        self._tx_last_seq: List[Optional[np.ndarray]] = [None]
        self._tx_last_mot: List[Optional[np.ndarray]] = [None]
        self._buf_t: deque = self._tx_buf_t[0]
        self._buf_feat: deque = self._tx_buf_feat[0]
        self._buf_mot: deque = self._tx_buf_mot[0]


        self._last_infer_mono: float = 0.0
        self.x: Optional[float] = None
        self.y: Optional[float] = None
        self.raw_x: Optional[float] = None
        self.raw_y: Optional[float] = None
        self.present: bool = False
        self.present_prob: float = 0.0
        self.confidence: float = 0.0
        self.last_motion: float = 0.0
        self.infer_ms: float = 0.0

        if self.model_path is not None and self.model_path.is_file():
            self.load_model(self.model_path)

    @staticmethod
    def clean_frame_96(amp_52: np.ndarray, phase_52: np.ndarray) -> np.ndarray:

        a = np.asarray(amp_52, dtype=np.float32)
        p = np.asarray(phase_52, dtype=np.float32)
        kernel = np.array([0.25, 0.50, 0.25], dtype=np.float32)
        a_l = np.convolve(np.pad(a[:24], 1, mode="edge"), kernel, mode="valid")
        a_r = np.convolve(np.pad(a[28:], 1, mode="edge"), kernel, mode="valid")
        a_clean = np.concatenate([a_l, a_r]).astype(np.float32)
        norm = float(np.linalg.norm(a_clean))
        if norm > 1e-6:
            a_clean = a_clean / norm
        p_clean = np.clip(np.concatenate([p[:24], p[28:]]).astype(np.float32), -1.0, 1.0)
        return np.concatenate([a_clean, p_clean]).astype(np.float32)

    @classmethod
    def extract_frame_features(
        cls,
        amp_52: np.ndarray,
        phase_52: np.ndarray,
        rssi: float = -52.0,
        feature_mode: str = "v2_52amp_48ph_rssi",
    ) -> np.ndarray:

        if feature_mode == "v1_48sc":
            return cls.clean_frame_96(amp_52, phase_52)
        a = np.asarray(amp_52, dtype=np.float32)
        p = np.asarray(phase_52, dtype=np.float32)
        norm = float(np.linalg.norm(a))
        a_raw = (a / norm).astype(np.float32) if norm > 1e-6 else a.astype(np.float32)
        p_clean = np.clip(np.concatenate([p[:24], p[28:]]).astype(np.float32), -1.0, 1.0)
        r_val = float(rssi) if math.isfinite(float(rssi)) else -52.0
        return np.concatenate([a_raw, p_clean, np.array([r_val], dtype=np.float32)]).astype(np.float32)

    @staticmethod
    def _summarize_window(
        clean_mat: np.ndarray, use_std: bool, cnn_steps: int, need_seq: bool
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        mean_v = np.mean(clean_mat, axis=0)
        if use_std:
            summary = np.concatenate([mean_v, np.std(clean_mat, axis=0)]).astype(np.float32)
        else:
            summary = mean_v.astype(np.float32)

        if not need_seq:
            return summary, None

        k = len(clean_mat)
        if k == cnn_steps:
            seq = clean_mat.astype(np.float32, copy=True)
        elif k > cnn_steps:
            edges = np.linspace(0, k, cnn_steps + 1, dtype=int)
            seq = np.empty((cnn_steps, clean_mat.shape[1]), dtype=np.float32)
            for b in range(cnn_steps):
                s0, s1 = int(edges[b]), max(int(edges[b]) + 1, int(edges[b + 1]))
                seq[b] = np.mean(clean_mat[s0:s1], axis=0)
        else:
            idx = np.linspace(0, k - 1, cnn_steps)
            lo = np.floor(idx).astype(int)
            hi = np.minimum(k - 1, lo + 1)
            frac = (idx - lo)[:, None].astype(np.float32)
            seq = (1.0 - frac) * clean_mat[lo] + frac * clean_mat[hi]
        return summary, seq.astype(np.float32)

    @staticmethod
    def _softmax_1d(logits: np.ndarray) -> np.ndarray:
        shifted = logits - float(np.max(logits))
        ex = np.exp(np.clip(shifted, -40.0, 0.0))
        return ex / float(np.sum(ex))

    @staticmethod
    def _conv1d_same_single(x_tc: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
        t_len, c_in = x_tc.shape
        x_pad = np.pad(x_tc, ((1, 1), (0, 0)), mode="constant")
        cols = np.concatenate([x_pad[0:t_len], x_pad[1 : t_len + 1], x_pad[2 : t_len + 2]], axis=1)
        w_mat = w.reshape(3 * c_in, w.shape[2])
        return (cols @ w_mat + b[None, :]).astype(np.float32)

    def load_model(self, path: Path) -> bool:

        p = Path(path)
        if not p.is_file():
            return False
        try:
            with np.load(p, allow_pickle=False) as d:
                weights = {k: d[k] for k in d.files}
            meta = json.loads(str(weights["meta_json"]))
            mtype = str(meta["model_type"])
            if mtype not in ("ridge", "mlp_huber", "heatmap_mlp", "cnn1d"):
                return False
        except Exception as exc:
            print("[MODEL] Failed to load {}: {}".format(p, exc), file=sys.stderr)
            return False

        with self._lock:
            self.model_path = p
            self.weights = weights
            self.meta = meta
            self.model_type = mtype
            self.feature_mode = str(meta.get("feature_mode", "v1_48sc"))
            self.n_tx = max(1, int(meta.get("n_tx", 1)))
            raw_macs = meta.get("tx_macs") if isinstance(meta.get("tx_macs"), list) else []
            self.tx_macs = [str(m).strip().lower() for m in raw_macs if str(m).strip()]
            raw_links = meta.get("tx_links") if isinstance(meta.get("tx_links"), list) else []
            resolved_links: List[str] = []
            used_lids_m: set = set()
            for slot_i in range(self.n_tx):
                explicit_i = (
                    str(raw_links[slot_i]).strip().lower()
                    if slot_i < len(raw_links) and str(raw_links[slot_i]).strip()
                    else None
                )
                mac_i = self.tx_macs[slot_i] if slot_i < len(self.tx_macs) else ""
                lid_i, _ = resolve_link_identity(mac=mac_i, slot=slot_i, used_link_ids=used_lids_m, explicit_link_id=explicit_i)
                used_lids_m.add(lid_i)
                resolved_links.append(lid_i)
            self.tx_links = resolved_links


            self._fallback_models = {}
            fb_meta_map = meta.get("fallback_models") if isinstance(meta.get("fallback_models"), dict) else {}
            for lid_fb, fb_info in fb_meta_map.items():
                if not isinstance(fb_info, dict):
                    continue
                fb_mtype = str(fb_info.get("model_type") or mtype)
                if fb_mtype not in ("ridge", "mlp_huber", "heatmap_mlp", "cnn1d"):
                    continue
                prefix = "fb_{}__".format(str(lid_fb).strip().lower())
                fb_w = {k[len(prefix) :]: v for k, v in weights.items() if k.startswith(prefix)}
                if "norm_mean" in fb_w and "norm_std" in fb_w:

                    if fb_mtype in ("heatmap_mlp", "cnn1d"):
                        if "grid_x" not in fb_w and "grid_x" in weights:
                            fb_w["grid_x"] = weights["grid_x"]
                        if "grid_y" not in fb_w and "grid_y" in weights:
                            fb_w["grid_y"] = weights["grid_y"]
                    self._fallback_models[str(lid_fb).strip().lower()] = {
                        "model_type": fb_mtype,
                        "has_presence_head": bool(fb_info.get("has_presence_head", "pres_W" in fb_w)),
                        "weights": fb_w,
                    }


            if self.n_tx > 1:
                for lid_fb in self.tx_links:
                    if lid_fb in self._fallback_models:
                        continue
                    sidecar = p.parent / "{}_{}.npz".format(p.stem, lid_fb)
                    if sidecar.is_file():
                        try:
                            with np.load(sidecar, allow_pickle=False) as sd:
                                sw = {k: sd[k] for k in sd.files}
                            smeta = json.loads(str(sw["meta_json"]))
                            smtype = str(smeta.get("model_type", ""))
                            if smtype in ("ridge", "mlp_huber", "heatmap_mlp", "cnn1d") and int(smeta.get("n_tx", 1)) == 1:
                                self._fallback_models[lid_fb] = {
                                    "model_type": smtype,
                                    "has_presence_head": bool(smeta.get("has_presence_head", "pres_W" in sw)),
                                    "weights": sw,
                                }
                        except Exception:
                            pass

            self.active_mode = "dual" if self.n_tx > 1 else "single"
            self.fallback_active = False
            self.active_link_ids = []
            self.room_w = float(meta.get("room_width_m", 4.0))
            self.room_d = float(meta.get("room_depth_m", 3.0))
            self.window_s = max(0.2, float(meta.get("window_s", 1.0)))
            self.use_std = bool(meta.get("use_std", True))
            self.cnn_steps = int(meta.get("cnn_steps", 20))
            self.has_presence_head = bool(meta.get("has_presence_head", False))
            fm = meta.get("floor_map")
            if isinstance(fm, dict) and isinstance(fm.get("obstacles"), list):
                self.floor_map = fm
                self.obstacles = list(fm.get("obstacles", []))
            else:
                self.floor_map = None
                self.obstacles = []


            self._tx_buf_t = [deque(maxlen=400) for _ in range(self.n_tx)]
            self._tx_buf_feat = [deque(maxlen=400) for _ in range(self.n_tx)]
            self._tx_buf_mot = [deque(maxlen=400) for _ in range(self.n_tx)]
            self._tx_last_summary = [None for _ in range(self.n_tx)]
            self._tx_last_seq = [None for _ in range(self.n_tx)]
            self._tx_last_mot = [None for _ in range(self.n_tx)]
            self._buf_t = self._tx_buf_t[0]
            self._buf_feat = self._tx_buf_feat[0]
            self._buf_mot = self._tx_buf_mot[0]


            hmm_cfg = meta.get("hmm") if isinstance(meta.get("hmm"), dict) else {}
            if mtype in ("heatmap_mlp", "cnn1d") and "grid_x" in weights and "grid_y" in weights:
                gx = np.asarray(weights["grid_x"], dtype=np.float32)
                gy = np.asarray(weights["grid_y"], dtype=np.float32)
                self._hmm_enabled = bool(hmm_cfg.get("enabled", True))
                self._hmm_gx = gx
                self._hmm_gy = gy
                self._hmm_d_grid = np.hypot(gx[:, None] - gx[None, :], gy[:, None] - gy[None, :]).astype(np.float32)
                self._hmm_kernel_cache = {}
                self._hmm_belief = None
                self._hmm_last_xy = None
                self._hmm_sigma_mps = float(hmm_cfg.get("sigma_mps", 3.0))
                cfg_peak_r = float(hmm_cfg.get("peak_radius_m", 0.55))
                self._hmm_peak_radius_m = self._adaptive_peak_radius(gx, gy, cfg_peak_r)
                self._hmm_uniform_floor = float(hmm_cfg.get("uniform_floor", 0.005))
                self._hmm_temp_min = min(0.30, float(hmm_cfg.get("temp_min", 0.25)))
                self._hmm_hold_conf = float(hmm_cfg.get("hold_conf", 0.16))
            else:
                self._hmm_enabled = False
                self._hmm_gx = None
                self._hmm_gy = None
                self._hmm_d_grid = None
                self._hmm_belief = None
                self._hmm_last_xy = None
                self._hmm_kernel_cache = {}

            self.ready = True
            self.x = None
            self.y = None
            self.present = True if not self.has_presence_head else False
            self.present_prob = 1.0 if not self.has_presence_head else 0.0
        print(
            "[MODEL] Loaded '{}' ({}, feat={}, n_tx={}, links={}, fallbacks={}, {:.2f}x{:.2f} m, hmm={}, presence_head={})".format(
                p.name,
                mtype,
                self.feature_mode,
                self.n_tx,
                ",".join(self.tx_links),
                ",".join(sorted(self._fallback_models.keys())) or "none",
                self.room_w,
                self.room_d,
                self._hmm_enabled,
                self.has_presence_head,
            )
        )
        return True

    @staticmethod
    def _adaptive_peak_radius(gx: np.ndarray, gy: np.ndarray, configured_r: float) -> float:

        ux = np.unique(np.round(gx.astype(np.float64), 4))
        uy = np.unique(np.round(gy.astype(np.float64), 4))
        steps = []
        dims = []
        if len(ux) >= 2:
            dx = float(np.median(np.diff(ux)))
            steps.append(dx)
            dims.append(float(ux[-1] - ux[0]) + dx)
        if len(uy) >= 2:
            dy = float(np.median(np.diff(uy)))
            steps.append(dy)
            dims.append(float(uy[-1] - uy[0]) + dy)
        cell_est = float(np.mean(steps)) if steps else 0.35
        cap = max(0.45, 1.55 * cell_est)
        if dims:
            cap = min(cap, max(0.45, 0.38 * min(dims)))
        return float(min(float(configured_r), cap))

    def _get_hmm_kernel_locked(self, sigma_m: float) -> np.ndarray:
        key = max(1, int(round(sigma_m * 100.0)))
        if key not in self._hmm_kernel_cache:
            assert self._hmm_d_grid is not None
            g_cnt = self._hmm_d_grid.shape[0]
            s = max(0.05, key / 100.0)
            w = np.exp(-0.5 * (self._hmm_d_grid * self._hmm_d_grid) / (s * s)).astype(np.float32)


            z_max = float(np.max(np.sum(w, axis=1)))
            k = w / max(z_max, 1e-12)
            np.fill_diagonal(k, 0.0)
            np.fill_diagonal(k, np.maximum(0.0, 1.0 - np.sum(k, axis=1)))
            k = (1.0 - self._hmm_uniform_floor) * k + (self._hmm_uniform_floor / float(g_cnt))
            self._hmm_kernel_cache[key] = k
        return self._hmm_kernel_cache[key]

    def _step_hmm_locked(
        self,
        probs: np.ndarray,
        conf: float,
        dt_step: float,
        reset: bool = False,
        motion_ratio: Optional[float] = None,
    ) -> Tuple[float, float]:

        assert self._hmm_gx is not None and self._hmm_gy is not None and self._hmm_d_grid is not None
        g_cnt = len(self._hmm_gx)
        if reset or self._hmm_belief is None or len(self._hmm_belief) != g_cnt or dt_step > 1.5:
            prior = np.full(g_cnt, 1.0 / float(g_cnt), dtype=np.float32)
            self._hmm_last_xy = None
        else:


            allow_hold = motion_ratio is None or float(motion_ratio) < 0.35
            if (
                self._hmm_hold_conf > 0.0
                and float(conf) < self._hmm_hold_conf
                and allow_hold
                and self._hmm_last_xy is not None
            ):
                return self._hmm_last_xy

            if motion_ratio is None:
                eff_speed = self._hmm_sigma_mps
            else:
                moving = max(0.0, min(1.0, float(motion_ratio)))
                eff_speed = self._hmm_sigma_mps * (0.45 + 0.55 * moving)
            sigma_step = max(0.06, min(0.85, eff_speed * max(0.02, dt_step)))
            prior = self._hmm_belief @ self._get_hmm_kernel_locked(sigma_step)

        p_obs = np.maximum(probs.astype(np.float32), 1e-8)
        c_norm = max(0.0, min(1.0, (float(conf) - 0.15) / 0.55))
        temp = float(self._hmm_temp_min + (1.0 - self._hmm_temp_min) * c_norm)
        like = np.power(p_obs, temp).astype(np.float32)

        post = prior * like
        ps = float(np.sum(post))
        belief = (post / ps) if ps > 1e-12 else p_obs
        self._hmm_belief = belief

        bi = int(np.argmax(belief))
        nb = self._hmm_d_grid[bi] <= self._hmm_peak_radius_m
        w = belief[nb]
        ws = float(np.sum(w))
        if ws > 1e-12:
            hx = float(np.dot(w, self._hmm_gx[nb]) / ws)
            hy = float(np.dot(w, self._hmm_gy[nb]) / ws)
        else:
            hx = float(self._hmm_gx[bi])
            hy = float(self._hmm_gy[bi])
        out_xy = (max(0.0, min(self.room_w, hx)), max(0.0, min(self.room_d, hy)))
        self._hmm_last_xy = out_xy
        return out_xy

    def _forward_with_weights(
        self,
        w: Dict[str, np.ndarray],
        mtype: Optional[str],
        has_presence: bool,
        summary: np.ndarray,
        seq: Optional[np.ndarray],
        motion_feat: np.ndarray,
    ) -> Tuple[float, float, float, float, Optional[np.ndarray]]:

        probs: Optional[np.ndarray] = None

        if mtype == "ridge":
            xn = (summary - w["norm_mean"]) / w["norm_std"]
            xy = xn @ w["W"] + w["b"]
            conf = 0.75
        elif mtype == "mlp_huber":
            xn = (summary - w["norm_mean"]) / w["norm_std"]
            a1 = np.maximum(0.0, xn @ w["W1"] + w["b1"])
            a2 = np.maximum(0.0, a1 @ w["W2"] + w["b2"])
            xy = a2 @ w["W3"] + w["b3"]
            conf = 0.80
        elif mtype == "heatmap_mlp":
            xn = (summary - w["norm_mean"]) / w["norm_std"]
            a1 = np.maximum(0.0, xn @ w["W1"] + w["b1"])
            a2 = np.maximum(0.0, a1 @ w["W2"] + w["b2"])
            logits = a2 @ w["W3"] + w["b3"]
            probs = self._softmax_1d(logits)
            gx = w["grid_x"]
            gy = w["grid_y"]
            xy = np.array([float(np.dot(probs, gx)), float(np.dot(probs, gy))], dtype=np.float32)
            ent = -float(np.sum(probs * np.log(np.maximum(probs, 1e-8))))
            conf = max(0.0, min(1.0, 1.0 - ent / max(1e-6, math.log(float(len(gx))))))
        elif mtype == "cnn1d":
            assert seq is not None
            xn = (seq - w["norm_mean"][None, :]) / w["norm_std"][None, :]
            a1 = np.maximum(0.0, self._conv1d_same_single(xn, w["conv1_W"], w["conv1_b"]))
            a2 = np.maximum(0.0, self._conv1d_same_single(a1, w["conv2_W"], w["conv2_b"]))
            pooled = np.concatenate([np.mean(a2, axis=0), np.max(a2, axis=0)])
            h = np.maximum(0.0, pooled @ w["fc1_W"] + w["fc1_b"])
            logits = h @ w["fc2_W"] + w["fc2_b"]
            probs = self._softmax_1d(logits)
            gx = w["grid_x"]
            gy = w["grid_y"]
            xy = np.array([float(np.dot(probs, gx)), float(np.dot(probs, gy))], dtype=np.float32)
            ent = -float(np.sum(probs * np.log(np.maximum(probs, 1e-8))))
            conf = max(0.0, min(1.0, 1.0 - ent / max(1e-6, math.log(float(len(gx))))))
        else:
            return 0.0, 0.0, 0.0, 0.0, None

        rx = max(0.0, min(self.room_w, float(xy[0])))
        ry = max(0.0, min(self.room_d, float(xy[1])))

        if has_presence and "pres_W" in w and "pres_b" in w and "pres_mean" in w and "pres_std" in w:
            xp = np.concatenate([summary, motion_feat]).astype(np.float32)
            xpn = (xp - w["pres_mean"]) / w["pres_std"]
            z = float(np.clip(float(np.dot(xpn, w["pres_W"].ravel()) + w["pres_b"].ravel()[0]), -30.0, 30.0))
            p_pres = 1.0 / (1.0 + math.exp(-z))
        else:
            p_pres = 1.0
        return rx, ry, float(conf), float(p_pres), probs

    def _forward_single(
        self, summary: np.ndarray, seq: Optional[np.ndarray], motion_feat: np.ndarray
    ) -> Tuple[float, float, float, float, Optional[np.ndarray]]:

        return self._forward_with_weights(
            self.weights, self.model_type, self.has_presence_head, summary, seq, motion_feat
        )

    def _resolve_tx_slot_locked(self, tx_id: int, tx_mac: str, link_id: str = "") -> Optional[int]:
        mac_norm = (tx_mac or "").strip().lower()
        lid_norm = (link_id or "").strip().lower()
        if self.n_tx <= 1:

            has_real_mac = bool(self.tx_macs and ":" in self.tx_macs[0])
            if has_real_mac and mac_norm:
                return 0 if mac_norm == self.tx_macs[0] else None
            if lid_norm and self.tx_links and lid_norm != self.tx_links[0]:
                return None
            return 0 if int(tx_id) == 0 else None

        real_macs = [m for m in self.tx_macs[: self.n_tx] if ":" in m]
        if mac_norm and real_macs:
            for idx, m in enumerate(self.tx_macs[: self.n_tx]):
                if m == mac_norm:
                    return idx
            if len(real_macs) >= self.n_tx:
                return None
        if lid_norm and self.tx_links:
            for idx, lid in enumerate(self.tx_links[: self.n_tx]):
                if lid == lid_norm:
                    return idx
        if 0 <= int(tx_id) < self.n_tx:
            return int(tx_id)
        return None

    def _assemble_multitx_locked(
        self,
        per_tx_mats: List[Optional[np.ndarray]],
        per_tx_mots: List[Optional[np.ndarray]],
        need_seq: bool,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:

        frame_dim = 96 if self.feature_mode == "v1_48sc" else 101
        sum_dim = frame_dim * (2 if self.use_std else 1)
        norm_mean = self.weights.get("norm_mean")

        sum_parts: List[np.ndarray] = []
        seq_parts: List[np.ndarray] = []
        mot_parts: List[np.ndarray] = []

        for k in range(self.n_tx):
            mat_k = per_tx_mats[k]
            mot_k = per_tx_mots[k]
            if mat_k is not None and len(mat_k) > 0:
                s_k, q_k = self._summarize_window(mat_k, self.use_std, self.cnn_steps, need_seq=need_seq)
                self._tx_last_summary[k] = s_k
                if q_k is not None:
                    self._tx_last_seq[k] = q_k
            else:
                if self._tx_last_summary[k] is not None:
                    s_k = self._tx_last_summary[k]
                elif norm_mean is not None and len(norm_mean) == self.n_tx * sum_dim:
                    s_k = norm_mean[k * sum_dim : (k + 1) * sum_dim].astype(np.float32)
                else:
                    s_k = np.zeros(sum_dim, dtype=np.float32)
                if need_seq:
                    if self._tx_last_seq[k] is not None:
                        q_k = self._tx_last_seq[k]
                    elif norm_mean is not None and len(norm_mean) == self.n_tx * frame_dim:
                        q_k = np.broadcast_to(
                            norm_mean[k * frame_dim : (k + 1) * frame_dim][None, :], (self.cnn_steps, frame_dim)
                        ).astype(np.float32)
                    else:
                        q_k = np.zeros((self.cnn_steps, frame_dim), dtype=np.float32)
                else:
                    q_k = None

            if mot_k is not None and len(mot_k) > 0:
                m_k = np.array([float(np.mean(mot_k)), float(np.std(mot_k))], dtype=np.float32)
                self._tx_last_mot[k] = m_k
            elif self._tx_last_mot[k] is not None:
                m_k = self._tx_last_mot[k]
            else:
                m_k = np.zeros(2, dtype=np.float32)

            assert s_k is not None and m_k is not None
            sum_parts.append(s_k)
            mot_parts.append(m_k)
            if need_seq and q_k is not None:
                seq_parts.append(q_k)

        summary = np.concatenate(sum_parts, axis=0).astype(np.float32)
        seq = np.concatenate(seq_parts, axis=1).astype(np.float32) if (need_seq and seq_parts) else None
        m_feat = np.concatenate(mot_parts, axis=0).astype(np.float32)
        return summary, seq, m_feat

    def predict_window_arrays(
        self,
        amp_win: np.ndarray,
        phase_win: np.ndarray,
        motion_win: Optional[np.ndarray] = None,
        rssi_win: Optional[np.ndarray] = None,
        tx_id_win: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:

        with self._lock:
            if not self.ready:
                raise RuntimeError("CSIPositionRegressor has no loaded model.")
            if rssi_win is not None and len(rssi_win) == len(amp_win):
                feats = [
                    self.extract_frame_features(a, p, float(r), self.feature_mode)
                    for a, p, r in zip(amp_win, phase_win, rssi_win)
                ]
            else:
                feats = [
                    self.extract_frame_features(a, p, -52.0, self.feature_mode)
                    for a, p in zip(amp_win, phase_win)
                ]
            clean_mat = np.asarray(feats, dtype=np.float32)
            need_seq = self.model_type == "cnn1d"
            if self.n_tx <= 1:
                summary, seq = self._summarize_window(clean_mat, self.use_std, self.cnn_steps, need_seq=need_seq)
                if motion_win is not None and len(motion_win) > 0:
                    m_feat = np.array([float(np.mean(motion_win)), float(np.std(motion_win))], dtype=np.float32)
                else:
                    m_feat = np.zeros(2, dtype=np.float32)
            else:
                tids = (
                    np.asarray(tx_id_win, dtype=np.int32)
                    if tx_id_win is not None and len(tx_id_win) == len(clean_mat)
                    else np.zeros(len(clean_mat), dtype=np.int32)
                )
                mot_arr = (
                    np.asarray(motion_win, dtype=np.float32)
                    if motion_win is not None and len(motion_win) == len(clean_mat)
                    else np.zeros(len(clean_mat), dtype=np.float32)
                )
                per_mats: List[Optional[np.ndarray]] = []
                per_mots: List[Optional[np.ndarray]] = []
                for k in range(self.n_tx):
                    mk = tids == k
                    per_mats.append(clean_mat[mk] if np.any(mk) else None)
                    per_mots.append(mot_arr[mk] if np.any(mk) else None)
                summary, seq, m_feat = self._assemble_multitx_locked(per_mats, per_mots, need_seq=need_seq)

            rx, ry, conf, p_pres, probs = self._forward_single(summary, seq, m_feat)
            out: Dict[str, Any] = {"x": rx, "y": ry, "confidence": conf, "present_prob": p_pres}
            if probs is not None:
                out["heatmap"] = probs
            return out

    def update(
        self,
        t_mono: float,
        amp_52: np.ndarray,
        phase_52: np.ndarray,
        motion: float,
        motion_ratio: float,
        rssi: float = -52.0,
        tx_id: int = 0,
        tx_mac: str = "",
        link_id: str = "",
    ) -> None:

        if not self.ready:
            return
        clean = self.extract_frame_features(amp_52, phase_52, rssi=rssi, feature_mode=self.feature_mode)

        with self._lock:
            if not self.ready:
                return
            slot = self._resolve_tx_slot_locked(tx_id, tx_mac, link_id=link_id)
            if slot is None:
                return

            self._tx_buf_t[slot].append(float(t_mono))
            self._tx_buf_feat[slot].append(clean)
            self._tx_buf_mot[slot].append(float(motion))
            self.last_motion = float(motion)


            cutoff = float(t_mono) - self.window_s
            dropout_s = max(self.dropout_timeout_s, 1.5 * self.window_s)
            for k in range(self.n_tx):
                bt = self._tx_buf_t[k]
                bf = self._tx_buf_feat[k]
                bm = self._tx_buf_mot[k]
                min_keep = 8 if self.n_tx == 1 else 2
                while len(bt) > min_keep and bt[0] < cutoff:
                    bt.popleft()
                    bf.popleft()
                    bm.popleft()

                if self.n_tx > 1 and bt and (float(t_mono) - bt[-1]) > dropout_s:
                    bt.clear()
                    bf.clear()
                    bm.clear()
                    self._tx_last_summary[k] = None
                    self._tx_last_seq[k] = None
                    self._tx_last_mot[k] = None

            if self.n_tx == 1:
                if len(self._tx_buf_feat[0]) < 8:
                    return
            else:
                max_len = max(len(bf) for bf in self._tx_buf_feat)
                if max_len < 6:
                    return

            dt_inf = float(t_mono) - self._last_infer_mono
            if self._last_infer_mono > 0.0 and dt_inf < self.min_infer_interval:
                return

            t0 = time.perf_counter()
            need_seq = self.model_type == "cnn1d"
            if self.n_tx == 1:
                clean_mat = np.asarray(self._tx_buf_feat[0], dtype=np.float32)
                mot_arr = np.asarray(self._tx_buf_mot[0], dtype=np.float32)
                summary, seq = self._summarize_window(clean_mat, self.use_std, self.cnn_steps, need_seq=need_seq)
                m_feat = np.array([float(np.mean(mot_arr)), float(np.std(mot_arr))], dtype=np.float32)
                self.active_mode = "single"
                self.fallback_active = False
                self.active_link_ids = list(self.tx_links[:1])
                rx, ry, conf, p_pres, probs = self._forward_single(summary, seq, m_feat)
            else:
                live_slots = [
                    k
                    for k in range(self.n_tx)
                    if len(self._tx_buf_t[k]) >= 2 and (float(t_mono) - self._tx_buf_t[k][-1]) <= dropout_s
                ]
                self.active_link_ids = [
                    self.tx_links[k] if k < len(self.tx_links) else "tx{}".format(k) for k in live_slots
                ]

                if len(live_slots) == 1:
                    surv_k = live_slots[0]
                    surv_lid = self.tx_links[surv_k] if surv_k < len(self.tx_links) else "tx{}".format(surv_k)
                    if len(self._tx_buf_feat[surv_k]) < 6:
                        return
                    fb_entry = self._fallback_models.get(surv_lid)
                    if fb_entry is not None:
                        fb_mtype = str(fb_entry["model_type"])
                        fb_need_seq = fb_mtype == "cnn1d"
                        clean_mat = np.asarray(self._tx_buf_feat[surv_k], dtype=np.float32)
                        mot_arr = np.asarray(self._tx_buf_mot[surv_k], dtype=np.float32)
                        fb_sum, fb_seq = self._summarize_window(
                            clean_mat, self.use_std, self.cnn_steps, need_seq=fb_need_seq
                        )
                        fb_mot = np.array([float(np.mean(mot_arr)), float(np.std(mot_arr))], dtype=np.float32)
                        self.active_mode = "fallback_{}".format(surv_lid)
                        self.fallback_active = True
                        rx, ry, conf, p_pres, probs = self._forward_with_weights(
                            fb_entry["weights"],
                            fb_mtype,
                            bool(fb_entry["has_presence_head"]),
                            fb_sum,
                            fb_seq,
                            fb_mot,
                        )
                    else:

                        per_mats_live = [
                            np.asarray(bf, dtype=np.float32) if k == surv_k else None
                            for k, bf in enumerate(self._tx_buf_feat)
                        ]
                        per_mots_live = [
                            np.asarray(bm, dtype=np.float32) if k == surv_k else None
                            for k, bm in enumerate(self._tx_buf_mot)
                        ]
                        summary, seq, m_feat = self._assemble_multitx_locked(
                            per_mats_live, per_mots_live, need_seq=need_seq
                        )
                        self.active_mode = "degraded_{}".format(surv_lid)
                        self.fallback_active = True
                        rx, ry, conf, p_pres, probs = self._forward_single(summary, seq, m_feat)
                elif len(live_slots) >= 2:
                    per_mats_live = [
                        np.asarray(bf, dtype=np.float32) if len(bf) >= 2 else None for bf in self._tx_buf_feat
                    ]
                    per_mots_live = [
                        np.asarray(bm, dtype=np.float32) if len(bm) >= 2 else None for bm in self._tx_buf_mot
                    ]
                    summary, seq, m_feat = self._assemble_multitx_locked(
                        per_mats_live, per_mots_live, need_seq=need_seq
                    )
                    self.active_mode = "dual"
                    self.fallback_active = False
                    rx, ry, conf, p_pres, probs = self._forward_single(summary, seq, m_feat)
                else:
                    return

            dt_step = min(2.0, max(0.02, dt_inf)) if self._last_infer_mono > 0.0 else self.min_infer_interval
            self._last_infer_mono = float(t_mono)


            moving = max(0.0, min(1.0, float(motion_ratio)))


            if self._hmm_enabled and probs is not None:
                target_x, target_y = self._step_hmm_locked(
                    probs, conf, dt_step, reset=(self.x is None or self.y is None), motion_ratio=moving
                )
            else:
                target_x, target_y = rx, ry

            self.infer_ms = (time.perf_counter() - t0) * 1000.0
            self.raw_x = target_x
            self.raw_y = target_y


            alpha_p = 1.0 - math.exp(-min(0.5, dt_step) / 0.45)
            self.present_prob = alpha_p * p_pres + (1.0 - alpha_p) * self.present_prob
            if not self.has_presence_head:
                self.present = True
            elif self.present and self.present_prob < 0.40:
                self.present = False
            elif not self.present and self.present_prob > 0.55:
                self.present = True

            self.confidence = 0.25 * conf + 0.75 * self.confidence if self.confidence > 0.0 else conf

            if self.x is None or self.y is None:
                self.x = target_x
                self.y = target_y
            else:
                if self._hmm_enabled and probs is not None:


                    tau = 0.28 - 0.20 * moving
                else:
                    tau = 0.55 - 0.41 * moving
                alpha = 1.0 - math.exp(-min(0.5, dt_step) / tau)
                cand_x = self.x + alpha * (target_x - self.x)
                cand_y = self.y + alpha * (target_y - self.y)

                dx = cand_x - self.x
                dy = cand_y - self.y
                dist = math.hypot(dx, dy)
                max_step = self.max_speed_mps * min(0.5, dt_step)
                if dist > max_step and dist > 1e-6:
                    scale = max_step / dist
                    cand_x = self.x + dx * scale
                    cand_y = self.y + dy * scale

                self.x = max(0.0, min(self.room_w, cand_x))
                self.y = max(0.0, min(self.room_d, cand_y))

    def get_status(self, signal_active: bool) -> Dict[str, Any]:
        with self._lock:
            active_ok = bool(self.ready and signal_active and self.x is not None and self.y is not None)
            return {
                "ready": self.ready,
                "model_type": self.model_type,
                "feature_mode": self.feature_mode,
                "tracker": "hmm_2d" if self._hmm_enabled else "ema",
                "x": round(self.x, 4) if (active_ok and self.present and self.x is not None) else None,
                "y": round(self.y, 4) if (active_ok and self.present and self.y is not None) else None,
                "raw_x": round(self.raw_x, 4) if (active_ok and self.raw_x is not None) else None,
                "raw_y": round(self.raw_y, 4) if (active_ok and self.raw_y is not None) else None,
                "present": bool(self.present) if active_ok else False,
                "present_prob": round(self.present_prob, 4) if active_ok else 0.0,
                "confidence": round(self.confidence, 4) if active_ok else 0.0,
                "motion": round(self.last_motion, 4) if signal_active else 0.0,
                "room_w": round(self.room_w, 3),
                "room_d": round(self.room_d, 3),
                "has_presence_head": self.has_presence_head,
                "n_tx": self.n_tx,
                "tx_macs": list(self.tx_macs),
                "tx_links": list(self.tx_links),
                "active_mode": self.active_mode,
                "fallback_active": self.fallback_active,
                "active_links": list(self.active_link_ids),
                "fallback_links": sorted(self._fallback_models.keys()),
                "obstacles_count": len(self.obstacles),
                "infer_ms": round(self.infer_ms, 2),
            }

    def get_floor_map(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            return dict(self.floor_map) if self.floor_map is not None else None



def _perimeter_candidates(room_w: float, room_d: float, step: float = 0.25) -> np.ndarray:

    rw = max(0.4, float(room_w))
    rd = max(0.4, float(room_d))
    nx = max(3, int(round(rw / max(0.15, float(step)))) + 1)
    ny = max(3, int(round(rd / max(0.15, float(step)))) + 1)
    xs = np.linspace(0.0, rw, nx, dtype=np.float64)
    ys = np.linspace(0.0, rd, ny, dtype=np.float64)
    pts: List[Tuple[float, float]] = []
    for x in xs:
        pts.append((float(x), 0.0))
        pts.append((float(x), rd))
    for y in ys[1:-1]:
        pts.append((0.0, float(y)))
        pts.append((rw, float(y)))
    dedup: List[Tuple[float, float]] = []
    for p in pts:
        if all(math.hypot(p[0] - q[0], p[1] - q[1]) > 0.08 for q in dedup):
            dedup.append(p)
    return np.asarray(dedup, dtype=np.float64)


def _seg_dist_vec(
    gx: np.ndarray, gy: np.ndarray, ax: float, ay: float, bx: float, by: float
) -> np.ndarray:
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-6:
        return np.hypot(gx - ax, gy - ay)
    t = np.clip(((gx - ax) * dx + (gy - ay) * dy) / l2, 0.0, 1.0)
    return np.hypot(gx - (ax + t * dx), gy - (ay + t * dy))


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    am = a - float(np.mean(a))
    bm = b - float(np.mean(b))
    den = float(np.linalg.norm(am) * np.linalg.norm(bm))
    if den < 1e-9:
        return 0.0
    return float(np.dot(am, bm) / den)


def estimate_device_layout_from_sessions(
    session_paths: List[Path],
    room_w: Optional[float] = None,
    room_d: Optional[float] = None,
    calib_hash: Optional[str] = None,
    allowed_links: Optional[Sequence[str]] = None,
) -> Optional[Dict[str, Any]]:

    if not session_paths:
        return None

    rw_eff: Optional[float] = float(room_w) if room_w is not None and float(room_w) > 0.2 else None
    rd_eff: Optional[float] = float(room_d) if room_d is not None and float(room_d) > 0.2 else None
    link_samples: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    used_sessions: List[str] = []

    for sp in session_paths:
        p = Path(sp)
        if not p.is_file():
            continue
        try:
            with np.load(p, allow_pickle=False) as d:
                meta = json.loads(str(d["meta_json"])) if "meta_json" in d.files else {}
                if bool(meta.get("empty_room", False)) or p.stem.lower().startswith("empty"):
                    continue
                s_rw = float(meta.get("room_width_m", 4.0))
                s_rd = float(meta.get("room_depth_m", 3.0))
                s_hash = meta.get("calibration_hash")
                if rw_eff is not None and rd_eff is not None:
                    if abs(s_rw - rw_eff) > 0.18 or abs(s_rd - rd_eff) > 0.18:
                        continue
                else:
                    rw_eff, rd_eff = s_rw, s_rd
                if calib_hash and s_hash and str(s_hash) != str(calib_hash):
                    continue
                if "lbl_t" not in d.files or "lbl_x" not in d.files or "lbl_y" not in d.files or "lbl_valid" not in d.files:
                    continue
                lv = np.asarray(d["lbl_valid"], dtype=np.bool_)
                lx = np.asarray(d["lbl_x"], dtype=np.float64)
                ly = np.asarray(d["lbl_y"], dtype=np.float64)
                lt = np.asarray(d["lbl_t"], dtype=np.float64)
                ok_l = lv & np.isfinite(lx) & np.isfinite(ly) & np.isfinite(lt)
                if int(np.sum(ok_l)) < 20:
                    continue
                vt, vx, vy = lt[ok_l], lx[ok_l], ly[ok_l]

                allowed_set = (
                    {str(s).strip().lower() for s in allowed_links if str(s).strip()}
                    if allowed_links
                    else None
                )
                lids: List[str] = []
                for lid in ("pico", "esp32"):
                    if allowed_set is not None and lid not in allowed_set:
                        continue
                    if "link_{}_t".format(lid) in d.files and len(d["link_{}_t".format(lid)]) >= 30:
                        lids.append(lid)
                if not lids and "csi_t" in d.files and len(d["csi_t"]) >= 30:
                    if allowed_set is None or "pico" in allowed_set:
                        lids = ["pico"]

                session_contributed = False
                for lid in lids:
                    t_key = "link_{}_t".format(lid)
                    if t_key in d.files:
                        ct = np.asarray(d[t_key], dtype=np.float64)
                        ca = np.asarray(d["link_{}_amp".format(lid)], dtype=np.float64)
                        cr = np.asarray(d["link_{}_rssi".format(lid)], dtype=np.float64)
                    else:
                        ct = np.asarray(d["csi_t"], dtype=np.float64)
                        ca = np.asarray(d["csi_amp"], dtype=np.float64)
                        cr = np.asarray(d["csi_rssi"], dtype=np.float64)

                    idx = np.searchsorted(vt, ct)
                    valid = (idx > 0) & (idx < len(vt))
                    idx_c = np.clip(idx, 1, len(vt) - 1)
                    gap = vt[idx_c] - vt[idx_c - 1]
                    valid &= gap <= 0.18
                    if int(np.sum(valid)) < 30:
                        continue
                    w = (ct[valid] - vt[idx_c[valid] - 1]) / np.maximum(1e-6, gap[valid])
                    px = np.clip((1.0 - w) * vx[idx_c[valid] - 1] + w * vx[idx_c[valid]], 0.0, rw_eff)
                    py = np.clip((1.0 - w) * vy[idx_c[valid] - 1] + w * vy[idx_c[valid]], 0.0, rd_eff)
                    link_samples.setdefault(lid, []).append((px, py, cr[valid], ca[valid]))
                    session_contributed = True
                if session_contributed:
                    used_sessions.append(p.stem)
        except Exception:
            continue

    if not link_samples or rw_eff is None or rd_eff is None:
        return None

    rw = float(rw_eff)
    rd = float(rd_eff)
    cell = max(0.22, min(0.32, max(rw, rd) / 14.0))
    nx = max(4, int(round(rw / cell)))
    ny = max(4, int(round(rd / cell)))
    gx_c = (np.arange(nx, dtype=np.float64) + 0.5) * (rw / float(nx))
    gy_c = (np.arange(ny, dtype=np.float64) + 0.5) * (rd / float(ny))
    GX, GY = np.meshgrid(gx_c, gy_c)

    link_maps: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    link_rssi_p85: Dict[str, float] = {}
    export_heatmaps: Dict[str, List[float]] = {}

    for lid, chunks in link_samples.items():
        px = np.concatenate([c[0] for c in chunks])
        py = np.concatenate([c[1] for c in chunks])
        r = np.concatenate([c[2] for c in chunks])
        a = np.concatenate([c[3] for c in chunks], axis=0)
        if len(r) < 30:
            continue
        r_p85 = float(np.percentile(r, 85))
        r_drop = np.maximum(0.0, r_p85 - r)
        a_med = np.median(a, axis=0)
        csi_dev = np.linalg.norm(a - a_med[None, :], axis=1)

        s_drop = np.full((ny, nx), np.nan, dtype=np.float64)
        s_dev = np.full((ny, nx), np.nan, dtype=np.float64)
        ix = np.clip((px / rw * float(nx)).astype(int), 0, nx - 1)
        iy = np.clip((py / rd * float(ny)).astype(int), 0, ny - 1)
        for j in range(ny):
            for i in range(nx):
                sel = (ix == i) & (iy == j)
                if int(np.sum(sel)) >= 4:
                    s_drop[j, i] = float(np.mean(r_drop[sel]))
                    s_dev[j, i] = float(np.mean(csi_dev[sel]))

        vis = np.isfinite(s_drop)
        if int(np.sum(vis)) < 6:
            continue
        d_scale = max(1.5, float(np.percentile(s_drop[vis], 95)))
        c_scale = max(0.015, float(np.percentile(s_dev[vis], 95)))
        rssi_span = float(np.percentile(s_drop[vis], 95) - np.percentile(s_drop[vis], 15))
        w_r = 0.72 if rssi_span >= 2.0 else 0.35
        S = w_r * np.clip(s_drop / d_scale, 0.0, 1.4) + (1.0 - w_r) * np.clip(s_dev / c_scale, 0.0, 1.4)
        link_maps[lid] = (S, vis)
        link_rssi_p85[lid] = r_p85

        s_vis_max = max(0.2, float(np.percentile(S[vis], 98)))
        hm_flat: List[float] = []
        for j in range(ny):
            for i in range(nx):
                hm_flat.append(round(float(np.clip(S[j, i] / s_vis_max, 0.0, 1.0)), 3) if vis[j, i] else -1.0)
        export_heatmaps[lid] = hm_flat

    if not link_maps:
        return None

    cands = _perimeter_candidates(rw, rd, step=max(0.22, min(0.35, max(rw, rd) / 10.0)))
    nc = len(cands)
    sigma = max(0.28, min(0.45, 0.25 * min(rw, rd) + 0.15))
    min_link_len = max(0.40, 0.22 * min(rw, rd))

    score_mats: Dict[str, np.ndarray] = {}
    for lid, (S, vis) in link_maps.items():
        vx = GX[vis]
        vy = GY[vis]
        vs = S[vis]
        M = np.full((nc, nc), -2.0, dtype=np.float64)
        for i in range(nc):
            ax, ay = float(cands[i, 0]), float(cands[i, 1])
            for j in range(i + 1, nc):
                bx, by = float(cands[j, 0]), float(cands[j, 1])
                if math.hypot(bx - ax, by - ay) < min_link_len:
                    continue
                K = np.exp(-0.5 * (_seg_dist_vec(vx, vy, ax, ay, bx, by) / sigma) ** 2)
                c = _pearson_corr(K, vs)
                M[i, j] = c
                M[j, i] = c
        score_mats[lid] = M


    rx_joint_bonus = np.zeros(nc, dtype=np.float64)
    if "pico" in link_maps and "esp32" in link_maps:
        S0, v0 = link_maps["pico"]
        S1, v1 = link_maps["esp32"]
        vb = v0 & v1
        if int(np.sum(vb)) >= 4:
            jbx, jby = GX[vb], GY[vb]
            jbv = np.sqrt(np.maximum(0.0, S0[vb] * S1[vb]))
            for i in range(nc):
                d2 = (jbx - cands[i, 0]) ** 2 + (jby - cands[i, 1]) ** 2
                wt = np.exp(-0.5 * d2 / 0.20)
                rx_joint_bonus[i] = float(np.sum(wt * jbv) / max(1e-6, float(np.sum(wt))))

    if "pico" in score_mats and "esp32" in score_mats:
        M_p = score_mats["pico"]
        M_e = score_mats["esp32"]
        rssi_diff_adj = (link_rssi_p85["esp32"] - 7.0) - link_rssi_p85["pico"]
        min_tx_sep = max(0.32, 0.18 * min(rw, rd))
        best = (-1e9, 0, 1, 2, 0.0, 0.0)
        for r_i in range(nc):
            p_order = np.argsort(M_p[r_i])[::-1][:8]
            e_order = np.argsort(M_e[r_i])[::-1][:8]
            for p_i in p_order:
                pi = int(p_i)
                if M_p[r_i, pi] < -1.0:
                    continue
                dp = math.hypot(cands[pi, 0] - cands[r_i, 0], cands[pi, 1] - cands[r_i, 1])
                for e_i in e_order:
                    ei = int(e_i)
                    if ei == pi or M_e[r_i, ei] < -1.0:
                        continue
                    if math.hypot(cands[pi, 0] - cands[ei, 0], cands[pi, 1] - cands[ei, 1]) < min_tx_sep:
                        continue
                    de = math.hypot(cands[ei, 0] - cands[r_i, 0], cands[ei, 1] - cands[r_i, 1])
                    exp_log_ratio = rssi_diff_adj / 24.0
                    act_log_ratio = math.log10(max(0.2, dp) / max(0.2, de))
                    rssi_pen = -0.06 * min(1.5, abs(act_log_ratio - exp_log_ratio))
                    tot = float(M_p[r_i, pi] + M_e[r_i, ei] + 0.18 * rx_joint_bonus[r_i] + rssi_pen)
                    if tot > best[0]:
                        best = (tot, r_i, pi, ei, float(M_p[r_i, pi]), float(M_e[r_i, ei]))
        _, r_i, p_i, e_i, cp, ce = best
        rx_xy = (round(float(cands[r_i, 0]), 2), round(float(cands[r_i, 1]), 2))
        pico_xy = (round(float(cands[p_i, 0]), 2), round(float(cands[p_i, 1]), 2))
        esp_xy = (round(float(cands[e_i, 0]), 2), round(float(cands[e_i, 1]), 2))
        conf = max(0.0, min(1.0, 0.5 * (max(0.0, cp) + max(0.0, ce))))
        return {
            "room_w": round(rw, 2),
            "room_d": round(rd, 2),
            "source": "tomography",
            "rx_disambiguated": True,
            "n_tx_used": 2,
            "confidence": round(conf, 3),
            "note": "Auto-placed via 2-TX Fresnel shadowing tomography (Pico + ESP32 intersection uniquely locates Pi 4B).",
            "devices": {
                "rx": {"id": "rx", "name": "Pi 4B (RX)", "x": rx_xy[0], "y": rx_xy[1], "z": 0.44},
                "pico": {"id": "pico", "name": "Pico 2 W (TX1)", "x": pico_xy[0], "y": pico_xy[1], "z": 0.44},
                "esp32": {"id": "esp32", "name": "ESP32 (TX2)", "x": esp_xy[0], "y": esp_xy[1], "z": 0.44},
            },
            "metrics": {
                "corr_pico": round(cp, 3),
                "corr_esp32": round(ce, 3),
                "rx_joint_score": round(float(rx_joint_bonus[r_i]), 3),
                "rssi_p85_pico": round(link_rssi_p85["pico"], 1),
                "rssi_p85_esp32": round(link_rssi_p85["esp32"], 1),
                "sessions_used": len(used_sessions),
                "session_names": used_sessions[:8],
            },
            "heatmaps": {"cols": nx, "rows": ny, "links": export_heatmaps},
        }


    only_lid = next(iter(score_mats.keys()))
    M = score_mats[only_lid]
    flat_idx = int(np.argmax(M))
    i_best, j_best = divmod(flat_idx, nc)
    c_best = float(M[i_best, j_best])
    p_a = (float(cands[i_best, 0]), float(cands[i_best, 1]))
    p_b = (float(cands[j_best, 0]), float(cands[j_best, 1]))

    if (p_b[0] > p_a[0] + 0.05) or (abs(p_b[0] - p_a[0]) <= 0.05 and p_b[1] < p_a[1]):
        rx_xy, tx_xy = p_b, p_a
    else:
        rx_xy, tx_xy = p_a, p_b
    other_tx_xy = (round(rw * 0.5, 2), 0.15)
    conf = max(0.0, min(1.0, 0.70 * max(0.0, c_best)))
    devs: Dict[str, Dict[str, Any]] = {
        "rx": {"id": "rx", "name": "Pi 4B (RX)", "x": round(rx_xy[0], 2), "y": round(rx_xy[1], 2), "z": 0.44},
        "pico": {
            "id": "pico",
            "name": "Pico 2 W (TX1)",
            "x": round(tx_xy[0] if only_lid == "pico" else other_tx_xy[0], 2),
            "y": round(tx_xy[1] if only_lid == "pico" else other_tx_xy[1], 2),
            "z": 0.44,
        },
        "esp32": {
            "id": "esp32",
            "name": "ESP32 (TX2)",
            "x": round(tx_xy[0] if only_lid == "esp32" else other_tx_xy[0], 2),
            "y": round(tx_xy[1] if only_lid == "esp32" else other_tx_xy[1], 2),
            "z": 0.44,
        },
    }
    return {
        "room_w": round(rw, 2),
        "room_d": round(rd, 2),
        "source": "tomography",
        "rx_disambiguated": False,
        "n_tx_used": 1,
        "confidence": round(conf, 3),
        "note": "Auto-placed via 1-TX Fresnel ridge (symmetric TX/RX — add ESP32 or click Swap TX/RX to disambiguate).",
        "devices": devs,
        "metrics": {
            "corr_pico": round(c_best, 3) if only_lid == "pico" else None,
            "corr_esp32": round(c_best, 3) if only_lid == "esp32" else None,
            "rx_joint_score": 0.0,
            "rssi_p85_pico": round(link_rssi_p85["pico"], 1) if "pico" in link_rssi_p85 else None,
            "rssi_p85_esp32": round(link_rssi_p85["esp32"], 1) if "esp32" in link_rssi_p85 else None,
            "sessions_used": len(used_sessions),
            "session_names": used_sessions[:8],
        },
        "heatmaps": {"cols": nx, "rows": ny, "links": export_heatmaps},
    }


class DeviceLayoutManager:


    REF_RSSI_1M: Dict[str, float] = {"pico": -44.0, "esp32": -36.0}
    PATH_LOSS_N: float = 2.4

    def __init__(self, layout_path: Path = DEFAULT_LAYOUT_FILE) -> None:
        self._lock = threading.Lock()
        self.layout_path = Path(layout_path)


        self._rssi_hist: Dict[str, deque] = {}
        self._mot_bins: Dict[str, deque] = {}
        self._mot_cur_bin: Dict[str, int] = {}
        self._mot_cur_sum: Dict[str, float] = {}
        self._mot_cur_cnt: Dict[str, int] = {}
        self._last_rx_mono: Dict[str, float] = {}
        self._last_live_metrics_mono: float = 0.0
        self._live_metrics: Dict[str, Any] = {
            "est_dist_pico_m": None,
            "est_dist_esp32_m": None,
            "rssi_p85_pico": None,
            "rssi_p85_esp32": None,
            "cross_link_corr": None,
            "est_angle_deg": 90.0,
            "angle_observed": False,
        }

        self._layout: Dict[str, Any] = self._default_layout(4.0, 3.0)
        self._heatmaps: Optional[Dict[str, Any]] = None
        self._load_disk_locked()

    @staticmethod
    def _default_layout(room_w: float, room_d: float) -> Dict[str, Any]:
        rw = max(0.5, float(room_w))
        rd = max(0.5, float(room_d))
        return {
            "room_w": round(rw, 2),
            "room_d": round(rd, 2),
            "source": "default",
            "rx_disambiguated": False,
            "n_tx_used": 0,
            "confidence": 0.0,
            "updated_at": round(time.time(), 1),
            "note": "Default reference placement — click Auto-Place or drag devices to match your room.",
            "devices": {
                "rx": {"id": "rx", "name": "Pi 4B (RX)", "x": round(max(0.1, rw - 0.18), 2), "y": round(rd * 0.5, 2), "z": 0.44},
                "pico": {"id": "pico", "name": "Pico 2 W (TX1)", "x": round(min(rw - 0.1, 0.18), 2), "y": round(rd * 0.5, 2), "z": 0.44},
                "esp32": {"id": "esp32", "name": "ESP32 (TX2)", "x": round(rw * 0.5, 2), "y": round(min(rd - 0.1, 0.18), 2), "z": 0.44},
            },
            "metrics": {},
        }

    def _load_disk_locked(self) -> bool:
        if not self.layout_path.is_file():
            return False
        try:
            raw = json.loads(self.layout_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("devices"), dict) and "rx" in raw["devices"]:
                self._heatmaps = raw.pop("heatmaps", None)
                self._layout = raw
                return True
        except Exception:
            pass
        return False

    def _save_disk_locked(self) -> None:
        try:
            payload = dict(self._layout)
            if self._heatmaps is not None:
                payload["heatmaps"] = self._heatmaps
            tmp = self.layout_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp.replace(self.layout_path)
        except Exception:
            pass

    def adopt_model_layout_if_default(self, model_layout: Optional[Dict[str, Any]]) -> None:

        if not isinstance(model_layout, dict) or not isinstance(model_layout.get("devices"), dict):
            return
        with self._lock:
            if self._layout.get("source") != "default":
                return
            copied = dict(model_layout)
            self._heatmaps = copied.pop("heatmaps", None)
            copied.setdefault("updated_at", round(time.time(), 1))
            self._layout = copied

    def observe_packet(
        self, t_mono: float, link_id: str, rssi: int, motion: float, motion_thr: float
    ) -> None:

        lid = (link_id or "pico").strip().lower()
        t_val = float(t_mono)
        with self._lock:
            self._last_rx_mono[lid] = t_val
            if rssi != 0:
                dq = self._rssi_hist.setdefault(lid, deque(maxlen=400))
                dq.append((t_val, float(rssi)))


            b_idx = int(math.floor(t_val * 2.0))
            cur = self._mot_cur_bin.get(lid)
            if cur is None:
                self._mot_cur_bin[lid] = b_idx
                self._mot_cur_sum[lid] = float(motion)
                self._mot_cur_cnt[lid] = 1
            elif b_idx == cur:
                self._mot_cur_sum[lid] = self._mot_cur_sum.get(lid, 0.0) + float(motion)
                self._mot_cur_cnt[lid] = self._mot_cur_cnt.get(lid, 0) + 1
            elif b_idx > cur:
                avg_m = self._mot_cur_sum.get(lid, 0.0) / float(max(1, self._mot_cur_cnt.get(lid, 1)))
                mb = self._mot_bins.setdefault(lid, deque(maxlen=60))
                mb.append((cur, avg_m))
                self._mot_cur_bin[lid] = b_idx
                self._mot_cur_sum[lid] = float(motion)
                self._mot_cur_cnt[lid] = 1

            if (t_val - self._last_live_metrics_mono) >= 0.5:
                self._last_live_metrics_mono = t_val
                self._recompute_live_metrics_locked(t_val, float(motion_thr))

    def _recompute_live_metrics_locked(self, now_mono: float, motion_thr: float) -> None:
        m: Dict[str, Any] = {
            "est_dist_pico_m": None,
            "est_dist_esp32_m": None,
            "rssi_p85_pico": None,
            "rssi_p85_esp32": None,
            "cross_link_corr": None,
            "est_angle_deg": 90.0,
            "angle_observed": False,
        }
        for lid in ("pico", "esp32"):
            dq = self._rssi_hist.get(lid)
            if not dq or (now_mono - self._last_rx_mono.get(lid, 0.0)) > 3.0:
                continue
            recent = [rv for (ts, rv) in dq if (now_mono - ts) <= 20.0]
            if len(recent) >= 5:
                r85 = float(np.percentile(np.asarray(recent, dtype=np.float64), 85))
                ref_p0 = self.REF_RSSI_1M.get(lid, -42.0)
                d_est = 10.0 ** ((ref_p0 - r85) / (10.0 * self.PATH_LOSS_N))
                d_est = max(0.45, min(6.0, d_est))
                m["rssi_p85_{}".format(lid)] = round(r85, 1)
                m["est_dist_{}_m".format(lid)] = round(d_est, 2)


        bp = self._mot_bins.get("pico")
        be = self._mot_bins.get("esp32")
        if bp and be:
            map_p = {k: v for (k, v) in bp}
            map_e = {k: v for (k, v) in be}
            common = sorted(set(map_p.keys()) & set(map_e.keys()))
            if len(common) >= 8:
                vp = np.asarray([map_p[k] for k in common], dtype=np.float64)
                ve = np.asarray([map_e[k] for k in common], dtype=np.float64)

                act_thr = max(1.2, 0.55 * float(motion_thr))
                active_bins = int(np.sum((vp > act_thr) | (ve > act_thr)))
                if active_bins >= 4 and (float(np.std(vp)) > 0.25 or float(np.std(ve)) > 0.25):
                    corr = _pearson_corr(vp, ve)
                    m["cross_link_corr"] = round(corr, 3)
                    c_clamped = max(0.0, min(1.0, corr))
                    m["est_angle_deg"] = round(115.0 - 90.0 * c_clamped, 1)
                    m["angle_observed"] = True
        self._live_metrics = m

    def auto_place(
        self,
        mode: str = "auto",
        dataset_dir: Optional[Path] = None,
        room_w: float = 4.0,
        room_d: float = 3.0,
        calib_hash: Optional[str] = None,
        persist: bool = True,
        allowed_links: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:

        rw = max(0.5, float(room_w))
        rd = max(0.5, float(room_d))

        if mode in ("auto", "tomography") and dataset_dir is not None and Path(dataset_dir).is_dir():
            npz_files = [
                p
                for p in sorted(Path(dataset_dir).glob("*.npz"), key=lambda f: f.stat().st_mtime, reverse=True)
                if not p.name.startswith(".")
            ]
            est = estimate_device_layout_from_sessions(
                npz_files, room_w=rw, room_d=rd, calib_hash=calib_hash, allowed_links=allowed_links
            )
            if est is None and calib_hash:

                est = estimate_device_layout_from_sessions(
                    npz_files, room_w=rw, room_d=rd, calib_hash=None, allowed_links=allowed_links
                )
            if est is not None:
                with self._lock:
                    est["updated_at"] = round(time.time(), 1)
                    self._heatmaps = est.pop("heatmaps", None)
                    self._layout = est
                    if persist:
                        self._save_disk_locked()
                return self.get_layout(include_heatmaps=True, room_w=rw, room_d=rd)


        with self._lock:
            lm = dict(self._live_metrics)
            cur_devs = self._layout.get("devices", {})
            rx_cur = cur_devs.get("rx", {"x": max(0.1, rw - 0.18), "y": rd * 0.5})

            rx_x = max(0.0, min(rw, float(rx_cur.get("x", rw - 0.18))))
            rx_y = max(0.0, min(rd, float(rx_cur.get("y", rd * 0.5))))
            if self._layout.get("source") == "default" or abs(self._layout.get("room_w", rw) - rw) > 0.2:
                rx_x = round(max(0.1, rw - 0.12), 2)
                rx_y = round(rd * 0.5, 2)

            allowed_set = (
                {str(s).strip().lower() for s in allowed_links if str(s).strip()}
                if allowed_links
                else None
            )
            d_pico = lm.get("est_dist_pico_m") if (allowed_set is None or "pico" in allowed_set) else None
            d_esp = lm.get("est_dist_esp32_m") if (allowed_set is None or "esp32" in allowed_set) else None
            angle_deg = float(lm.get("est_angle_deg", 90.0) or 90.0)
            angle_obs = bool(lm.get("angle_observed", False))


            cx, cy = rw * 0.5, rd * 0.5
            inward_ang = math.atan2(cy - rx_y, cx - rx_x)
            if math.hypot(cx - rx_x, cy - rx_y) < 0.15:
                inward_ang = math.pi
            diag = math.hypot(rw, rd)

            dp = min(diag * 0.90, float(d_pico)) if d_pico is not None else min(rw * 0.85, 2.2)
            de = min(diag * 0.90, float(d_esp)) if d_esp is not None else min(rd * 0.70, 1.4)

            half_rad = math.radians(max(20.0, min(145.0, angle_deg))) * 0.5
            ang_p = inward_ang - half_rad
            ang_e = inward_ang + half_rad
            p_x = max(0.05, min(rw - 0.05, rx_x + dp * math.cos(ang_p)))
            p_y = max(0.05, min(rd - 0.05, rx_y + dp * math.sin(ang_p)))
            e_x = max(0.05, min(rw - 0.05, rx_x + de * math.cos(ang_e)))
            e_y = max(0.05, min(rd - 0.05, rx_y + de * math.sin(ang_e)))

            n_live = int(d_pico is not None) + int(d_esp is not None)
            conf = 0.55 if (n_live >= 2 and angle_obs) else (0.38 if n_live >= 2 else (0.25 if n_live == 1 else 0.10))
            if n_live >= 2:
                ang_txt = "angle ~{:.0f}° from motion corr".format(angle_deg) if angle_obs else "walk across room to refine angle"
                note = "Live 2-TX RF estimate (Pico ~{:.1f} m, ESP32 ~{:.1f} m; {}).".format(dp, de, ang_txt)
            elif n_live == 1:
                note = "Live 1-TX RF range estimate only (distance ring; drag angle or record a walk for tomography)."
            else:
                note = "No live packets or sessions yet — placed default reference layout."

            self._layout = {
                "room_w": round(rw, 2),
                "room_d": round(rd, 2),
                "source": "live_rf" if n_live > 0 else "default",
                "rx_disambiguated": False,
                "n_tx_used": n_live,
                "confidence": round(conf, 3),
                "updated_at": round(time.time(), 1),
                "note": note,
                "devices": {
                    "rx": {"id": "rx", "name": "Pi 4B (RX)", "x": round(rx_x, 2), "y": round(rx_y, 2), "z": 0.44},
                    "pico": {"id": "pico", "name": "Pico 2 W (TX1)", "x": round(p_x, 2), "y": round(p_y, 2), "z": 0.44},
                    "esp32": {"id": "esp32", "name": "ESP32 (TX2)", "x": round(e_x, 2), "y": round(e_y, 2), "z": 0.44},
                },
                "metrics": lm,
            }
            self._heatmaps = None
            if persist and n_live > 0:
                self._save_disk_locked()
        return self.get_layout(include_heatmaps=True, room_w=rw, room_d=rd)

    def set_manual_layout(
        self, devices: Dict[str, Any], room_w: float, room_d: float
    ) -> Dict[str, Any]:
        rw = max(0.5, float(room_w))
        rd = max(0.5, float(room_d))
        with self._lock:
            cur = dict(self._layout.get("devices", {}))
            defaults = self._default_layout(rw, rd)["devices"]
            for key in ("rx", "pico", "esp32"):
                base_entry = dict(cur.get(key) or defaults[key])
                upd = devices.get(key)
                if isinstance(upd, dict):
                    if "x" in upd and upd["x"] is not None:
                        base_entry["x"] = round(max(0.0, min(rw, float(upd["x"]))), 2)
                    if "y" in upd and upd["y"] is not None:
                        base_entry["y"] = round(max(0.0, min(rd, float(upd["y"]))), 2)
                    if "z" in upd and upd["z"] is not None:
                        base_entry["z"] = round(max(0.05, min(2.2, float(upd["z"]))), 2)
                else:
                    base_entry["x"] = round(max(0.0, min(rw, float(base_entry.get("x", defaults[key]["x"])))), 2)
                    base_entry["y"] = round(max(0.0, min(rd, float(base_entry.get("y", defaults[key]["y"])))), 2)
                cur[key] = base_entry

            self._layout = {
                "room_w": round(rw, 2),
                "room_d": round(rd, 2),
                "source": "manual",
                "rx_disambiguated": True,
                "n_tx_used": 2,
                "confidence": 1.0,
                "updated_at": round(time.time(), 1),
                "note": "Custom device positions saved to device_layout.json.",
                "devices": cur,
                "metrics": dict(self._layout.get("metrics") or {}),
            }
            self._save_disk_locked()
        return self.get_layout(include_heatmaps=True, room_w=rw, room_d=rd)

    def swap_tx_rx(self, tx_link_id: str = "pico") -> Dict[str, Any]:

        tx_key = "esp32" if str(tx_link_id or "").strip().lower() == "esp32" else "pico"
        with self._lock:
            devs = dict(self._layout.get("devices", {}))
            if "rx" in devs and tx_key in devs:
                rx_x, rx_y = devs["rx"]["x"], devs["rx"]["y"]
                devs["rx"] = dict(devs["rx"], x=devs[tx_key]["x"], y=devs[tx_key]["y"])
                devs[tx_key] = dict(devs[tx_key], x=rx_x, y=rx_y)
                self._layout = dict(self._layout, devices=devs, updated_at=round(time.time(), 1))
                self._save_disk_locked()
        return self.get_layout(include_heatmaps=True)

    def reset(self, room_w: float = 4.0, room_d: float = 3.0) -> Dict[str, Any]:
        with self._lock:
            self._layout = self._default_layout(room_w, room_d)
            self._heatmaps = None
            try:
                if self.layout_path.is_file():
                    self.layout_path.unlink()
            except OSError:
                pass
        return self.get_layout(include_heatmaps=True, room_w=room_w, room_d=room_d)

    def get_layout(
        self,
        include_heatmaps: bool = False,
        room_w: Optional[float] = None,
        room_d: Optional[float] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            out = dict(self._layout)
            devs = {k: dict(v) for k, v in (self._layout.get("devices") or {}).items()}
            src_rw = max(0.5, float(out.get("room_w", 4.0)))
            src_rd = max(0.5, float(out.get("room_d", 3.0)))
            tgt_rw = max(0.5, float(room_w)) if room_w is not None and float(room_w) > 0.2 else src_rw
            tgt_rd = max(0.5, float(room_d)) if room_d is not None and float(room_d) > 0.2 else src_rd


            if abs(src_rw - tgt_rw) > 0.05 or abs(src_rd - tgt_rd) > 0.05:
                sx = tgt_rw / src_rw
                sy = tgt_rd / src_rd
                for k, v in devs.items():
                    v["x"] = round(max(0.0, min(tgt_rw, float(v["x"]) * sx)), 2)
                    v["y"] = round(max(0.0, min(tgt_rd, float(v["y"]) * sy)), 2)
                out["room_w"] = round(tgt_rw, 2)
                out["room_d"] = round(tgt_rd, 2)

            out["devices"] = devs
            out["live_rf"] = dict(self._live_metrics)
            out["has_heatmaps"] = self._heatmaps is not None
            if include_heatmaps and self._heatmaps is not None:
                out["heatmaps"] = self._heatmaps
            return out


class _TXChannelState:


    def __init__(
        self,
        slot: int,
        mac: str,
        link_id: str,
        name: str,
        window_size: int = 30,
    ) -> None:
        self.slot: int = int(slot)
        self.mac: str = mac
        self.link_id: str = link_id
        self.name: str = name

        self.amp_window: deque = deque(maxlen=window_size)
        self.pkt_timestamps: deque = deque(maxlen=500)
        self.ema_amp: Optional[np.ndarray] = None
        self.ema_phase: Optional[np.ndarray] = None
        self.slow_amp: Optional[np.ndarray] = None
        self.bg_mean: Optional[np.ndarray] = None
        self.bg_var: Optional[np.ndarray] = None

        self.calibrated: bool = False
        self.cal_amps: List[np.ndarray] = []
        self.cal_mean: Optional[np.ndarray] = None
        self.cal_std: Optional[np.ndarray] = None
        self.cal_motion_mean: float = 0.95
        self.cal_motion_std: float = 0.22

        self.total_packets: int = 0
        self.last_packet_time: float = 0.0
        self.last_rssi: int = 0
        self.rssi_ema: float = 0.0
        self.last_seq: int = 0
        self.last_seq_num: Optional[int] = None
        self.seq_drops: int = 0
        self.seq_dups: int = 0
        self.motion_ema: float = 0.0
        self.peak_motion: float = 0.0

        self._last_clean_amp: Optional[np.ndarray] = None
        self._pending_glitch_amp: Optional[np.ndarray] = None
        self._glitch_streak: int = 0
        self.dropped_glitches: int = 0


class CSIProcessor:


    def __init__(
        self,
        window_size: int = 30,
        sim_mode: bool = False,
        recorder: Optional[SessionRecorder] = None,
        regressor: Optional[CSIPositionRegressor] = None,
        enable_zones: bool = True,
        tx_macs: Optional[Sequence[str]] = None,
    ) -> None:
        self.lock = threading.Lock()
        self.sim_mode = sim_mode
        self.window_size = window_size
        self.recorder = recorder
        self.regressor = regressor
        self.enable_zones = bool(enable_zones)


        self._tx_channels: Dict[str, _TXChannelState] = {}
        self._tx_by_link_id: Dict[str, _TXChannelState] = {}
        self._tx_order: List[_TXChannelState] = []
        self._allowed_macs: Optional[set] = None
        self._explicit_tx_filter: bool = False
        self.ignored_mac_packets: int = 0

        init_specs: List[Tuple[str, Optional[str]]] = parse_tx_mac_specs(tx_macs)
        if init_specs:
            self._allowed_macs = {m for m, _ in init_specs}
            self._explicit_tx_filter = True
        elif regressor is not None and regressor.ready and regressor.tx_macs:
            init_specs = parse_tx_mac_specs(
                [m for m in regressor.tx_macs if ":" in str(m)]
            )

        for cm, explicit_lid in init_specs:
            self._register_tx_channel_locked(cm, explicit_link_id=explicit_lid)


        self.amp_window: deque = deque(maxlen=window_size)
        self.pkt_timestamps: deque = deque(maxlen=500)
        self.ema_amp: Optional[np.ndarray] = None
        self.ema_phase: Optional[np.ndarray] = None
        self.slow_amp: Optional[np.ndarray] = None
        self.ema_alpha: float = 0.40


        self.detect_mode: str = "motion"


        self.bg_mean: Optional[np.ndarray] = None
        self.bg_var: Optional[np.ndarray] = None


        self.calibrated: bool = False
        self.calibrating: bool = False
        self.cal_duration: float = 3.0
        self.cal_start_time: float = 0.0
        self.cal_amps: List[np.ndarray] = []
        self.cal_motions: List[float] = []

        self.cal_mean: Optional[np.ndarray] = None
        self.cal_std: Optional[np.ndarray] = None
        self.cal_motion_mean: float = 0.95
        self.cal_motion_std: float = 0.22


        self.sensitivity_sigma: float = 3.5
        self.manual_threshold: Optional[float] = None


        self.total_packets: int = 0
        self.last_packet_time: float = 0.0
        self.last_rssi: int = 0
        self.last_mac: str = ""
        self.last_seq: int = 0
        self.motion_ema: float = 0.0
        self.peak_motion: float = 0.0
        self.last_motion_time: float = 0.0
        self.dropped_glitches: int = 0


        self.sim_burst_until: float = 0.0
        self.sim_zone: str = "auto"


        self.locator = CSIZoneLocator()

        self.device_layout = DeviceLayoutManager()
        if self.regressor is not None and self.regressor.ready:
            self.device_layout.adopt_model_layout_if_default(self.regressor.meta.get("device_layout"))
        if self.device_layout.get_layout().get("source") == "default" and self.recorder is not None:
            rw0, rd0, ch0 = self._current_room_context()
            allowed_lids0 = [ch.link_id for ch in self._tx_order] if self._explicit_tx_filter else None

            if self.recorder.dataset_dir.is_dir() and any(self.recorder.dataset_dir.glob("*.npz")):
                self.device_layout.auto_place(
                    mode="tomography",
                    dataset_dir=self.recorder.dataset_dir,
                    room_w=rw0,
                    room_d=rd0,
                    calib_hash=ch0,
                    persist=False,
                    allowed_links=allowed_lids0,
                )

    def _current_room_context(self) -> Tuple[float, float, Optional[str]]:
        if self.regressor is not None and self.regressor.ready:
            return (
                float(self.regressor.room_w),
                float(self.regressor.room_d),
                self.regressor.meta.get("calibration_hash"),
            )
        if self.recorder is not None:
            with self.recorder._lock:
                return (
                    float(self.recorder._room_w),
                    float(self.recorder._room_d),
                    self.recorder._calib_hash,
                )
        return (4.0, 3.0, None)

    def get_configured_link_ids(self) -> List[str]:
        with self.lock:
            return [ch.link_id for ch in self._tx_order]

    def get_device_layout(self, include_heatmaps: bool = False) -> Dict[str, Any]:
        rw, rd, _ = self._current_room_context()
        out = self.device_layout.get_layout(include_heatmaps=include_heatmaps, room_w=rw, room_d=rd)
        cfg_lids = self.get_configured_link_ids()
        out["configured_links"] = cfg_lids
        out["explicit_tx_filter"] = self._explicit_tx_filter
        if self._explicit_tx_filter and cfg_lids and isinstance(out.get("heatmaps"), dict):
            hm = dict(out["heatmaps"])
            links_hm = hm.get("links")
            if isinstance(links_hm, dict):
                hm["links"] = {k: v for k, v in links_hm.items() if k in cfg_lids}
                out["heatmaps"] = hm
        return out

    def auto_place_devices(self, mode: str = "auto") -> Dict[str, Any]:
        rw, rd, ch = self._current_room_context()
        ds_dir = self.recorder.dataset_dir if self.recorder is not None else None
        allowed_lids = self.get_configured_link_ids() if self._explicit_tx_filter else None
        self.device_layout.auto_place(
            mode=mode,
            dataset_dir=ds_dir,
            room_w=rw,
            room_d=rd,
            calib_hash=ch,
            persist=True,
            allowed_links=allowed_lids,
        )
        return self.get_device_layout(include_heatmaps=True)

    def swap_tx_rx_devices(self) -> Dict[str, Any]:
        cfg_lids = self.get_configured_link_ids()
        tx_lid = cfg_lids[0] if (len(cfg_lids) == 1 and cfg_lids[0] in ("pico", "esp32")) else "pico"
        self.device_layout.swap_tx_rx(tx_link_id=tx_lid)
        return self.get_device_layout(include_heatmaps=True)

    def set_manual_device_layout(self, devices: Dict[str, Any], room_w: Optional[float] = None, room_d: Optional[float] = None) -> Dict[str, Any]:
        cur_rw, cur_rd, _ = self._current_room_context()
        rw = float(room_w) if room_w is not None and float(room_w) > 0.2 else cur_rw
        rd = float(room_d) if room_d is not None and float(room_d) > 0.2 else cur_rd
        return self.device_layout.set_manual_layout(devices, room_w=rw, room_d=rd)

    def reset_device_layout(self) -> Dict[str, Any]:
        rw, rd, _ = self._current_room_context()
        return self.device_layout.reset(room_w=rw, room_d=rd)

    def set_sim_zone(self, zone_id: str) -> None:
        with self.lock:
            self.sim_zone = zone_id

    def start_zone_record(
        self, zone_id: str, countdown: float = 5.0, duration: float = 4.0, append: bool = True
    ) -> bool:
        with self.lock:
            return self.locator.start_record(
                zone_id, countdown=countdown, duration=duration, append=append
            )

    def cancel_zone_record(self) -> None:
        with self.lock:
            self.locator.cancel_record()

    def clear_zone_map(self, zone_id: Optional[str] = None) -> None:
        with self.lock:
            self.locator.clear_zone(zone_id=zone_id)

    def export_locator_dataset(self) -> Dict[str, Any]:
        with self.lock:
            return self.locator.export_dataset()

    def trigger_sim_burst(self, duration: float = 2.2) -> None:
        with self.lock:
            self.sim_burst_until = time.time() + duration

    def start_calibration(self, duration: float = 3.0) -> None:
        with self.lock:
            self.calibrating = True
            self.cal_duration = max(1.0, min(10.0, float(duration)))
            self.cal_start_time = time.time()
            self.cal_amps = []
            self.cal_motions = []
            for ch in self._tx_order:
                ch.cal_amps = []

    def reset_calibration(self) -> None:
        with self.lock:
            self.calibrated = False
            self.calibrating = False
            self.cal_mean = None
            self.cal_std = None
            self.cal_motion_mean = 0.95
            self.cal_motion_std = 0.22
            self.manual_threshold = None
            self.peak_motion = 0.0
            for ch in self._tx_order:
                ch.calibrated = False
                ch.cal_amps = []
                ch.cal_mean = None
                ch.cal_std = None
                ch.cal_motion_mean = 0.95
                ch.cal_motion_std = 0.22
                ch.peak_motion = 0.0

    def update_settings(
        self,
        sensitivity_sigma: Optional[float] = None,
        ema_alpha: Optional[float] = None,
        manual_threshold: Optional[float] = None,
        clear_manual_threshold: bool = False,
        detect_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self.lock:
            if sensitivity_sigma is not None:
                self.sensitivity_sigma = max(1.5, min(12.0, float(sensitivity_sigma)))
                self.manual_threshold = None
            if ema_alpha is not None:
                self.ema_alpha = max(0.10, min(1.0, float(ema_alpha)))
            if detect_mode in ("motion", "presence"):
                self.detect_mode = detect_mode
                self.peak_motion = 0.0
            if clear_manual_threshold:
                self.manual_threshold = None
            elif manual_threshold is not None:
                self.manual_threshold = max(0.004, min(0.20, float(manual_threshold)))
            return self._settings_dict_locked()

    def _current_threshold_locked(self) -> float:
        if self.manual_threshold is not None:
            return self.manual_threshold
        noise_floor = max(self.cal_motion_std, 0.20)
        adaptive = self.cal_motion_mean + self.sensitivity_sigma * noise_floor
        return max(1.4, min(20.0, adaptive))

    def _register_tx_channel_locked(
        self,
        mac_key: str,
        explicit_link_id: Optional[str] = None,
    ) -> _TXChannelState:
        slot = len(self._tx_order)
        lid, name = resolve_link_identity(
            mac=mac_key,
            slot=slot,
            used_link_ids=set(self._tx_by_link_id.keys()),
            explicit_link_id=explicit_link_id,
        )
        ch = _TXChannelState(
            slot=slot,
            mac=mac_key,
            link_id=lid,
            name=name,
            window_size=self.window_size,
        )
        self._tx_channels[mac_key] = ch
        self._tx_by_link_id[lid] = ch
        self._tx_order.append(ch)
        return ch

    def _get_tx_channel_locked(self, src_mac: str) -> Optional[_TXChannelState]:
        mac_key = (src_mac or "default").strip().lower()
        if self._allowed_macs is not None and not self.sim_mode and mac_key not in self._allowed_macs:
            self.ignored_mac_packets += 1
            return None
        ch = self._tx_channels.get(mac_key)
        if ch is None:
            ch = self._register_tx_channel_locked(mac_key)
        return ch

    def _get_primary_active_channel_locked(self, now: float) -> Optional[_TXChannelState]:

        if not self._tx_order:
            return None
        pico_ch = self._tx_by_link_id.get("pico")
        if pico_ch is not None and pico_ch.last_packet_time > 0.0 and (now - pico_ch.last_packet_time) < 2.0:
            return pico_ch
        slot0 = self._tx_order[0]
        if slot0.last_packet_time > 0.0 and (now - slot0.last_packet_time) < 2.0:
            return slot0
        for cand in self._tx_order:
            if cand.last_packet_time > 0.0 and (now - cand.last_packet_time) < 2.0:
                return cand
        for cand in self._tx_order:
            if cand.ema_amp is not None:
                return cand
        return slot0

    def get_configured_links(self) -> List[Tuple[str, str]]:
        with self.lock:
            return [(ch.link_id, ch.mac) for ch in self._tx_order]

    def _get_channel_reference_locked(self, ch: _TXChannelState) -> Tuple[np.ndarray, np.ndarray]:
        if ch.calibrated and ch.cal_std is not None:
            ref_std = np.maximum(ch.cal_std, 0.0015)
        elif ch.bg_var is not None:
            ref_std = np.maximum(np.sqrt(ch.bg_var), 0.0018)
        else:
            ref_std = np.full(NUM_SUBCARRIERS, 0.003, dtype=np.float32)

        if self.detect_mode == "motion" and ch.slow_amp is not None:
            return ch.slow_amp, ref_std
        if ch.calibrated and ch.cal_mean is not None:
            return ch.cal_mean, ref_std
        if ch.bg_mean is not None:
            return ch.bg_mean, ref_std
        return np.zeros(NUM_SUBCARRIERS, dtype=np.float32), ref_std

    def _get_reference_locked(self, now: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray]:
        t_now = float(now) if now is not None else time.time()
        primary = self._get_primary_active_channel_locked(t_now)
        if primary is not None:
            return self._get_channel_reference_locked(primary)

        return np.zeros(NUM_SUBCARRIERS, dtype=np.float32), np.full(NUM_SUBCARRIERS, 0.003, dtype=np.float32)

    @staticmethod
    def _compute_activity_score(
        amp_vec: np.ndarray,
        amp_window: deque,
        ref_mean: np.ndarray,
        ref_std: np.ndarray,
    ) -> float:


        z_dev = np.abs(amp_vec - ref_mean) / ref_std
        top_dev = float(np.mean(np.partition(z_dev, -16)[-16:]))

        top_dyn = 0.0
        if len(amp_window) >= 6:
            mat = np.asarray(amp_window, dtype=np.float32)
            z_dyn = np.std(mat, axis=0) / ref_std
            top_dyn = float(np.mean(np.partition(z_dyn, -16)[-16:]))


        score = 0.65 * top_dev + 0.35 * top_dyn
        return min(35.0, max(0.0, score))

    def _settings_dict_locked(self) -> Dict[str, Any]:
        return {
            "sensitivity_sigma": round(self.sensitivity_sigma, 2),
            "ema_alpha": round(self.ema_alpha, 2),
            "detect_mode": self.detect_mode,
            "threshold": round(self._current_threshold_locked(), 5),
            "calibrated": self.calibrated,
            "calibrating": self.calibrating,
            "sim_mode": self.sim_mode,
        }

    def ingest_csi(
        self,
        csi_complex_64: np.ndarray,
        rssi: int = 0,
        src_mac: str = "",
        seq: int = 0,
    ) -> None:

        shifted = np.fft.fftshift(csi_complex_64)
        csi_active = shifted[ACTIVE_INDICES]
        amp_raw = np.abs(csi_active).astype(np.float32)


        norm = float(np.linalg.norm(amp_raw))
        if not math.isfinite(norm) or norm < 1e-6:
            return
        amp_norm = amp_raw / norm
        phase_san = extract_sanitized_phase(csi_active)

        now = time.time()
        now_mono = time.monotonic()

        with self.lock:
            ch = self._get_tx_channel_locked(src_mac)
            if ch is None:
                return

            prev_ch_time = ch.last_packet_time
            prev_seq_raw = ch.last_seq
            seq_int = int(seq)
            seq_num = (seq_int >> 4) & 0x0FFF
            if ch.last_seq_num is not None and prev_ch_time > 0.0 and (now - prev_ch_time) < 1.0:
                seq_delta = (seq_num - ch.last_seq_num) & 0x0FFF
                if seq_delta == 0 and seq_int == prev_seq_raw:
                    ch.seq_dups += 1
                elif 2 <= seq_delta <= 64:
                    ch.seq_drops += int(seq_delta - 1)
            ch.last_seq_num = seq_num

            ch.total_packets += 1
            ch.last_packet_time = now
            ch.last_rssi = int(rssi)
            ch.rssi_ema = float(rssi) if ch.total_packets == 1 else (0.20 * float(rssi) + 0.80 * ch.rssi_ema)
            ch.last_seq = seq_int
            ch.pkt_timestamps.append(now)

            self.total_packets += 1
            self.last_packet_time = now
            primary_active = self._get_primary_active_channel_locked(now)
            if primary_active is ch or self.last_mac == "":
                self.last_rssi = int(rssi)
                self.last_mac = ch.mac
                self.last_seq = seq_int
            self.pkt_timestamps.append(now)


            if ch._last_clean_amp is not None and prev_ch_time > 0.0 and (now - prev_ch_time) < 0.15:
                d_clean = float(np.linalg.norm(amp_norm - ch._last_clean_amp))
                dc_m = float(np.mean(amp_norm[24:28]))
                fl_m = 0.5 * (float(np.mean(amp_norm[20:24])) + float(np.mean(amp_norm[28:32])))
                dc_r = dc_m / max(fl_m, 1e-6)
                lc_dc_m = float(np.mean(ch._last_clean_amp[24:28]))
                lc_fl_m = 0.5 * (
                    float(np.mean(ch._last_clean_amp[20:24])) + float(np.mean(ch._last_clean_amp[28:32]))
                )
                lc_dc_r = lc_dc_m / max(lc_fl_m, 1e-6)
                is_dc_glitch = (dc_r < 0.72 and lc_dc_r > 0.80) or (dc_r > 1.55 and lc_dc_r < 1.30)
                is_l2_jump = d_clean > 0.055
                if is_dc_glitch or is_l2_jump:
                    confirmed_shift = (
                        ch._pending_glitch_amp is not None
                        and not is_dc_glitch
                        and float(np.linalg.norm(amp_norm - ch._pending_glitch_amp)) < 0.055
                    )
                    if not confirmed_shift and ch._glitch_streak < 2:
                        ch._glitch_streak += 1
                        ch._pending_glitch_amp = amp_norm.copy()
                        ch.dropped_glitches += 1
                        self.dropped_glitches = sum(c.dropped_glitches for c in self._tx_order)
                        return
                    ch._glitch_streak = 0
                    ch._pending_glitch_amp = None
                else:
                    ch._glitch_streak = 0
                    ch._pending_glitch_amp = None
            else:
                ch._glitch_streak = 0
                ch._pending_glitch_amp = None
            ch._last_clean_amp = amp_norm.copy()


            if ch.ema_amp is None or ch.ema_phase is None:
                ch.ema_amp = amp_norm.copy()
                ch.ema_phase = phase_san.copy()
                ch.slow_amp = amp_norm.copy()
            else:
                a = self.ema_alpha
                ch.ema_amp = a * amp_norm + (1.0 - a) * ch.ema_amp
                ch.ema_phase = a * phase_san + (1.0 - a) * ch.ema_phase
                dt_pkt = min(0.25, max(0.005, now - prev_ch_time)) if prev_ch_time > 0 else 0.02
                slow_alpha = 1.0 - math.exp(-dt_pkt / 0.85)
                ch.slow_amp = slow_alpha * amp_norm + (1.0 - slow_alpha) * ch.slow_amp

            ch.amp_window.append(amp_norm)


            if ch.bg_mean is None:
                ch.bg_mean = amp_norm.copy()
                ch.bg_var = np.full(NUM_SUBCARRIERS, 0.000016, dtype=np.float32)
            elif not ch.calibrated:
                diff = amp_norm - ch.bg_mean
                if ch.total_packets < 35:
                    lr = 0.08
                    ch.bg_mean += lr * diff
                    ch.bg_var = (1.0 - lr) * ch.bg_var + lr * (diff * diff)
                else:
                    lr = 0.008
                    cur_std = np.maximum(np.sqrt(ch.bg_var), 0.0015)
                    clipped = np.clip(diff, -2.0 * cur_std, 2.0 * cur_std)
                    ch.bg_mean += lr * clipped
                    ch.bg_var = (1.0 - lr) * ch.bg_var + lr * (clipped * clipped)


            ref_mean, ref_std = self._get_channel_reference_locked(ch)
            ch_motion = self._compute_activity_score(ch.ema_amp, ch.amp_window, ref_mean, ref_std)
            ch.motion_ema = 0.45 * ch_motion + 0.55 * ch.motion_ema
            if ch.motion_ema > ch.peak_motion:
                ch.peak_motion = ch.motion_ema


            if self.calibrating:
                ch.cal_amps.append(amp_norm.copy())
                if now - self.cal_start_time >= self.cal_duration:
                    cal_means: List[float] = []
                    cal_stds: List[float] = []
                    any_ok = False
                    for c_item in self._tx_order:
                        if len(c_item.cal_amps) >= 8:
                            cal_mat = np.asarray(c_item.cal_amps, dtype=np.float32)
                            c_item.cal_mean = np.mean(cal_mat, axis=0)
                            c_item.cal_std = np.maximum(np.std(cal_mat, axis=0), 0.0015)
                            c_scores: List[float] = []
                            win_tmp: deque = deque(maxlen=self.window_size)
                            for row in cal_mat:
                                win_tmp.append(row)
                                if len(win_tmp) >= 6:
                                    c_scores.append(
                                        self._compute_activity_score(row, win_tmp, c_item.cal_mean, c_item.cal_std)
                                    )
                            if len(c_scores) >= 3:
                                c_item.cal_motion_mean = float(np.mean(c_scores))
                                c_item.cal_motion_std = float(np.std(c_scores))
                            else:
                                c_item.cal_motion_mean = 1.35
                                c_item.cal_motion_std = 0.25
                            c_item.calibrated = True
                            c_item.motion_ema = c_item.cal_motion_mean
                            cal_means.append(c_item.cal_motion_mean)
                            cal_stds.append(c_item.cal_motion_std)
                            any_ok = True
                    if any_ok:
                        self.calibrated = True
                        self.cal_motion_mean = float(np.mean(cal_means))
                        self.cal_motion_std = float(np.max(cal_stds))
                        self.peak_motion = 0.0
                        self.motion_ema = self.cal_motion_mean
                    self.calibrating = False


            active_mots = [
                c_item.motion_ema
                for c_item in self._tx_order
                if c_item.total_packets > 0 and (now - c_item.last_packet_time) < 2.0
            ]
            if len(active_mots) <= 1:
                self.motion_ema = ch.motion_ema
            else:
                self.motion_ema = 0.65 * max(active_mots) + 0.35 * (sum(active_mots) / float(len(active_mots)))


            if primary_active is ch or self.ema_amp is None:
                self.ema_amp = ch.ema_amp
                self.ema_phase = ch.ema_phase
                self.slow_amp = ch.slow_amp
                self.bg_mean = ch.bg_mean
                self.bg_var = ch.bg_var
                self.cal_mean = ch.cal_mean
                self.cal_std = ch.cal_std
                self.amp_window = ch.amp_window

            thr = self._current_threshold_locked()

            motion_ratio = max(0.0, min(1.0, (self.motion_ema - 0.65 * thr) / max(0.6, 0.75 * thr)))


            if self.enable_zones and primary_active is ch and ch.ema_amp is not None and ch.ema_phase is not None:
                self.locator.update(ch.ema_amp, ch.ema_phase, motion_ratio, now)

            if self.motion_ema > thr and not self.calibrating:
                self.last_motion_time = now
            if self.motion_ema > self.peak_motion:
                self.peak_motion = self.motion_ema
            ch_motion_snapshot = float(ch.motion_ema)
            thr_snapshot = float(thr)
            tx_slot = ch.slot
            tx_mac_str = ch.mac
            tx_link_id = ch.link_id

        self.device_layout.observe_packet(
            t_mono=now_mono,
            link_id=tx_link_id,
            rssi=rssi,
            motion=ch_motion_snapshot,
            motion_thr=thr_snapshot,
        )


        if self.recorder is not None and self.recorder.active:
            self.recorder.record_csi(
                t_mono=now_mono,
                amp_52=amp_norm,
                phase_52=phase_san,
                rssi=rssi,
                motion=ch_motion_snapshot,
                raw_csi_64=csi_complex_64 if self.recorder.save_raw else None,
                tx_id=tx_slot,
                tx_mac=tx_mac_str,
                link_id=tx_link_id,
            )
        if self.regressor is not None and self.regressor.ready:
            self.regressor.update(
                t_mono=now_mono,
                amp_52=amp_norm,
                phase_52=phase_san,
                motion=ch_motion_snapshot,
                motion_ratio=motion_ratio,
                rssi=float(rssi),
                tx_id=tx_slot,
                tx_mac=tx_mac_str,
                link_id=tx_link_id,
            )

    def get_snapshot(self) -> Dict[str, Any]:

        now = time.time()
        with self.lock:
            age = now - self.last_packet_time if self.last_packet_time > 0 else 999.0
            signal_active = age < 2.0


            while self.pkt_timestamps and now - self.pkt_timestamps[0] > 1.0:
                self.pkt_timestamps.popleft()
            pkt_rate = len(self.pkt_timestamps)

            thr = self._current_threshold_locked()
            strong_thr = thr * 1.85


            ref_mean, ref_std = self._get_reference_locked(now=now)
            primary_snap = self._get_primary_active_channel_locked(now)
            primary_amp = primary_snap.ema_amp if (primary_snap is not None and primary_snap.ema_amp is not None) else self.ema_amp

            if primary_amp is not None and signal_active:
                amp_list = [round(float(v), 5) for v in primary_amp]

                z_vec = np.abs(primary_amp - ref_mean) / ref_std

                delta_norm = np.tanh(z_vec / 3.8)
                delta_list = [round(float(v), 4) for v in delta_norm]
                base_list = [round(float(v), 5) for v in ref_mean]
            else:
                amp_list = [0.0] * NUM_SUBCARRIERS
                delta_list = [0.0] * NUM_SUBCARRIERS
                base_list = [round(float(v), 5) for v in ref_mean]

            cal_progress = 0.0
            if self.calibrating:
                cal_progress = min(1.0, max(0.0, (now - self.cal_start_time) / self.cal_duration))

            if not signal_active:
                state = "no_signal"
            elif self.calibrating:
                state = "calibrating"
            elif self.motion_ema >= strong_thr:
                state = "strong_motion"
            elif self.motion_ema >= thr:
                state = "motion"
            else:
                state = "calm"

            tx_list: List[Dict[str, Any]] = []
            links_map: Dict[str, Dict[str, Any]] = {}
            active_links: List[str] = []
            for ch in self._tx_order:
                while ch.pkt_timestamps and now - ch.pkt_timestamps[0] > 1.0:
                    ch.pkt_timestamps.popleft()
                ch_active = ch.last_packet_time > 0.0 and (now - ch.last_packet_time) < 2.0
                if ch_active:
                    active_links.append(ch.link_id)
                entry = {
                    "id": ch.slot,
                    "link_id": ch.link_id,
                    "mac": ch.mac,
                    "name": ch.name,
                    "active": ch_active,
                    "pkt_rate": len(ch.pkt_timestamps),
                    "rssi": ch.last_rssi if ch_active else 0,
                    "rssi_ema": round(ch.rssi_ema, 1) if ch_active else 0.0,
                    "motion": round(ch.motion_ema if ch_active else 0.0, 3),
                    "peak_motion": round(ch.peak_motion, 3),
                    "calibrated": ch.calibrated,
                    "dropped_glitches": ch.dropped_glitches,
                    "seq_drops": ch.seq_drops,
                    "seq_dups": ch.seq_dups,
                    "total_packets": ch.total_packets,
                }
                tx_list.append(entry)
                links_map[ch.link_id] = entry

            snap_rssi = primary_snap.last_rssi if (primary_snap is not None and signal_active and primary_snap.total_packets > 0) else self.last_rssi
            snap_mac = primary_snap.mac if (primary_snap is not None and primary_snap.total_packets > 0) else self.last_mac

            snap = {
                "t": round(now, 3),
                "state": state,
                "signal_active": signal_active,
                "pkt_rate": pkt_rate,
                "total_packets": self.total_packets,
                "dropped_glitches": self.dropped_glitches,
                "ignored_mac_packets": self.ignored_mac_packets,
                "rssi": snap_rssi,
                "mac": snap_mac,
                "transmitters": tx_list,
                "links": links_map,
                "configured_links": [ch.link_id for ch in self._tx_order],
                "explicit_tx_filter": self._explicit_tx_filter,
                "active_links": active_links,
                "n_active_links": len(active_links),
                "motion": round(self.motion_ema if signal_active else 0.0, 5),
                "peak_motion": round(self.peak_motion, 5),
                "threshold": round(thr, 5),
                "strong_threshold": round(strong_thr, 5),
                "calibrated": self.calibrated,
                "calibrating": self.calibrating,
                "cal_progress": round(cal_progress, 3),
                "sensitivity_sigma": round(self.sensitivity_sigma, 2),
                "ema_alpha": round(self.ema_alpha, 2),
                "detect_mode": self.detect_mode,
                "sim_mode": self.sim_mode,
                "amp": amp_list,
                "base": base_list,
                "delta": delta_list,
                "locator": self.locator.get_status(now, signal_active),
                "sim_zone": self.sim_zone if self.sim_mode else None,
            }
        if self.recorder is not None:
            snap["dataset"] = self.recorder.get_status(include_grid=False, include_sessions=False)
        if self.regressor is not None:
            snap["position"] = self.regressor.get_status(signal_active)
        else:
            snap["position"] = {
                "ready": False,
                "model_type": None,
                "x": None,
                "y": None,
                "present": False,
                "present_prob": 0.0,
                "confidence": 0.0,
                "motion": snap["motion"],
                "room_w": 4.0,
                "room_d": 3.0,
            }
        snap["devices"] = self.get_device_layout(include_heatmaps=False)
        return snap


def parse_nexmon_frame(raw: bytes, udp_port: int = 5500) -> Optional[Tuple[np.ndarray, int, str, int]]:

    if len(raw) < 42 + 18 + 256:
        return None


    if struct.unpack("!H", raw[12:14])[0] != 0x0800:
        return None


    if raw[23] != 17:
        return None

    ihl = (raw[14] & 0x0F) * 4
    udp_off = 14 + ihl
    if len(raw) < udp_off + 8 + 18 + 256:
        return None

    dst_port = struct.unpack("!H", raw[udp_off + 2 : udp_off + 4])[0]
    if dst_port != udp_port:
        return None

    payload = raw[udp_off + 8 :]

    if struct.unpack("<H", payload[0:2])[0] != 0x1111:
        return None

    rssi = struct.unpack("<b", payload[2:3])[0]
    src_mac = ":".join("{:02x}".format(b) for b in payload[4:10])
    seq = struct.unpack("<H", payload[10:12])[0]


    iq = np.frombuffer(payload[18 : 18 + 256], dtype="<i2")
    csi = iq[0::2].astype(np.float32) + 1j * iq[1::2].astype(np.float32)
    return csi, rssi, src_mac, seq


def capture_loop_nexmon(
    processor: CSIProcessor,
    iface: str,
    udp_port: int,
    stop_event: threading.Event,
) -> None:

    try:
        sock = socket.socket(socket.AF_PACKET, socket.SOCK_RAW, socket.ntohs(0x0003))
        sock.bind((iface, 0))
        sock.settimeout(0.5)
    except PermissionError:
        print(
            "\n[ERROR] Missing permissions to open raw AF_PACKET socket.\n"
            "Run the script with sudo:\n"
            "    sudo python3 csi_server.py --iface {} --port 8080\n".format(iface),
            file=sys.stderr,
        )
        os._exit(1)
    except OSError as exc:
        print(
            "\n[ERROR] Failed to bind to interface '{}': {}\n"
            "Check that the interface is up (sudo ifconfig {} up).\n".format(iface, exc, iface),
            file=sys.stderr,
        )
        os._exit(1)

    print("[CSI] Listening for Nexmon CSI on interface '{}' (UDP port {})...".format(iface, udp_port))
    while not stop_event.is_set():
        try:
            raw = sock.recv(4096)
        except socket.timeout:
            continue
        except OSError:
            time.sleep(0.1)
            continue

        parsed = parse_nexmon_frame(raw, udp_port=udp_port)
        if parsed is not None:
            csi, rssi, mac, seq = parsed
            processor.ingest_csi(csi, rssi=rssi, src_mac=mac, seq=seq)

    sock.close()


class SimRoomWalker:


    ROOM_W = 4.0
    ROOM_D = 3.0
    TX_POS = (0.25, 1.50)
    RX_POS = (3.75, 1.50)

    WALL_SCATTERERS = (
        (1.10, 0.05, 0.28),
        (3.05, 2.95, 0.24),
        (0.15, 2.75, 0.19),
        (3.85, 0.35, 0.21),
    )

    def __init__(self, seed: int = 42, tx_pos: Optional[Tuple[float, float]] = None) -> None:
        self.rng = np.random.default_rng(seed)
        self.tx_pos: Tuple[float, float] = tx_pos if tx_pos is not None else self.TX_POS

        k_signed = np.arange(-32, 32, dtype=np.float64)
        self.f_hz = 2.437e9 + k_signed * 312500.0
        self.c_light = 299792458.0
        self.k_idx = np.arange(64, dtype=np.float64)


        self.waypoints: List[Tuple[float, float, float]] = [
            (0.45, 0.45, 1.5),
            (3.55, 0.45, 1.2),
            (3.55, 1.15, 1.5),
            (0.45, 1.15, 1.0),
            (0.45, 1.85, 1.5),
            (3.55, 1.85, 1.2),
            (3.55, 2.55, 1.5),
            (0.45, 2.55, 1.2),
            (2.00, 1.50, 2.0),
            (3.20, 0.80, 1.5),
            (0.90, 2.30, 1.5),
        ]
        self.wp_idx = 0
        self.x = self.waypoints[0][0]
        self.y = self.waypoints[0][1]
        self.pause_until = 0.0
        self.walk_speed = 0.85


        d_los = math.hypot(self.RX_POS[0] - self.tx_pos[0], self.RX_POS[1] - self.tx_pos[1])
        h_static = 1.0 * np.exp(-1j * 2.0 * math.pi * self.f_hz * (d_los / self.c_light))
        for wx, wy, gain in self.WALL_SCATTERERS:
            d_w = math.hypot(wx - self.tx_pos[0], wy - self.tx_pos[1]) + math.hypot(
                self.RX_POS[0] - wx, self.RX_POS[1] - wy
            )
            h_static = h_static + gain * np.exp(-1j * 2.0 * math.pi * self.f_hz * (d_w / self.c_light))
        self.h_static = h_static

    def step_position(self, dt: float, now_s: float) -> Tuple[float, float, float]:

        if now_s < self.pause_until:
            return self.x, self.y, 0.0

        tx, ty, dwell = self.waypoints[self.wp_idx]
        dx = tx - self.x
        dy = ty - self.y
        dist = math.hypot(dx, dy)
        step = self.walk_speed * dt
        if dist <= step or dist < 1e-4:
            self.x = tx
            self.y = ty
            self.pause_until = now_s + dwell
            self.wp_idx = (self.wp_idx + 1) % len(self.waypoints)
            return self.x, self.y, 0.0

        self.x += (dx / dist) * step
        self.y += (dy / dist) * step
        return self.x, self.y, self.walk_speed

    def synthesize_csi(
        self,
        x: Optional[float],
        y: Optional[float],
        speed: float,
        burst_intensity: float = 0.0,
    ) -> Tuple[np.ndarray, int]:

        h = self.h_static.copy()
        base_rssi = -48.0

        if x is not None and y is not None:

            tx_x, tx_y = self.tx_pos
            rx_x, rx_y = self.RX_POS
            d_tx = math.hypot(x - tx_x, y - tx_y)
            d_rx = math.hypot(rx_x - x, rx_y - y)
            d_body = d_tx + d_rx

            body_gain = 0.42 / (1.0 + 0.25 * max(0.0, d_body - 3.5))

            tau_body = (d_body * 4.5) / self.c_light
            h = h + body_gain * np.exp(-1j * 2.0 * math.pi * self.f_hz * tau_body)


            d_north = math.hypot(x - tx_x, (0.0 - y) - tx_y) + d_rx
            tau_north = (d_north * 5.2) / self.c_light
            h = h + (0.24 * body_gain) * np.exp(-1j * 2.0 * math.pi * self.f_hz * tau_north)


            seg_dx = rx_x - tx_x
            seg_dy = rx_y - tx_y
            seg_l2 = max(1e-6, seg_dx * seg_dx + seg_dy * seg_dy)
            t_seg = max(0.0, min(1.0, ((x - tx_x) * seg_dx + (y - tx_y) * seg_dy) / seg_l2))
            dist_los = math.hypot(x - (tx_x + t_seg * seg_dx), y - (tx_y + t_seg * seg_dy))
            shadow = 1.0 - 0.22 * math.exp(-((dist_los / 0.42) ** 2))
            h = h * shadow
            d_link = max(0.5, math.sqrt(seg_l2))
            r_los_base = -41.0 - 18.0 * math.log10(d_link)
            base_rssi = (
                r_los_base
                - 7.5 * math.exp(-((dist_los / 0.42) ** 2))
                - 1.8 * math.exp(-((d_rx / 0.45) ** 2))
                - 1.2 * math.exp(-((d_tx / 0.45) ** 2))
            )


            u_sc = (self.k_idx - 32.0) / 32.0
            tilt = 1.0 + 0.16 * ((x / self.ROOM_W) - 0.5) * u_sc + 0.14 * ((y / self.ROOM_D) - 0.5) * (u_sc * u_sc - 0.3)
            h = h * tilt


        dyn = min(1.5, speed * 0.45 + burst_intensity * 1.1)
        noise_scale = 0.022 + 0.055 * dyn
        noise = self.rng.normal(0.0, noise_scale, size=64) + 1j * self.rng.normal(0.0, noise_scale, size=64)
        h = (h + noise) * (185.0 * float(self.rng.uniform(0.78, 1.28)))


        cfo = float(self.rng.uniform(-math.pi, math.pi))
        sfo = float(self.rng.uniform(-0.18, 0.18))
        h = h * np.exp(1j * (cfo + sfo * self.k_idx))

        h[0:6] = 0.0
        h[32] = 0.0
        h[59:64] = 0.0
        csi_unshifted = np.fft.ifftshift(h).astype(np.complex64)
        rssi = int(round(base_rssi + float(self.rng.normal(0.0, 1.0))))
        return csi_unshifted, rssi


def capture_loop_simulator(
    processor: CSIProcessor, stop_event: threading.Event, sim_tx_count: int = 1
) -> None:

    rng = np.random.default_rng(42)
    n_tx_sim = max(1, min(2, int(sim_tx_count)))
    walker = SimRoomWalker(seed=42, tx_pos=(0.25, 1.50))
    walker_tx2 = SimRoomWalker(seed=108, tx_pos=(2.00, 0.20)) if n_tx_sim >= 2 else None
    k = np.arange(64, dtype=np.float32)


    zone_profiles = {
        "empty": (
            180.0
            + 42.0 * np.sin(2.0 * math.pi * k / 29.0 + 0.4)
            + 22.0 * np.cos(2.0 * math.pi * k / 14.0 - 0.8),
            -47,
        ),
        "z1": (
            175.0
            + 52.0 * np.sin(2.0 * math.pi * k / 22.0 + 1.5)
            + 30.0 * np.cos(2.0 * math.pi * k / 11.0 + 0.3),
            -53,
        ),
        "z2": (
            165.0
            + 48.0 * np.cos(2.0 * math.pi * k / 18.0 - 0.5)
            + 36.0 * np.sin(2.0 * math.pi * k / 9.0 + 1.1),
            -58,
        ),
        "z3": (
            178.0
            + 50.0 * np.sin(2.0 * math.pi * k / 25.0 - 1.3)
            + 28.0 * np.cos(2.0 * math.pi * k / 13.0 + 1.9),
            -52,
        ),
        "z4": (
            184.0
            + 38.0 * np.cos(2.0 * math.pi * k / 31.0 + 0.9)
            + 32.0 * np.sin(2.0 * math.pi * k / 16.0 - 1.2),
            -49,
        ),
    }

    zone_phase_nl = {
        "empty": 0.45 * np.sin(k / 7.5),
        "z1": 0.75 * np.sin(k / 6.0 + 0.9) + 0.25 * np.cos(k / 3.8),
        "z2": -0.65 * np.cos(k / 5.5 - 0.4) + 0.30 * np.sin(k / 4.2),
        "z3": 0.70 * np.cos(k / 6.8 + 1.4) - 0.35 * np.sin(k / 4.5),
        "z4": -0.60 * np.sin(k / 5.0 + 2.1) + 0.35 * np.cos(k / 3.5),
    }

    cur_mag = zone_profiles["empty"][0].copy()
    cur_phase_nl = zone_phase_nl["empty"].copy()
    seq = 0
    t0 = time.time()
    last_step_mono = time.monotonic()
    last_label_mono = 0.0

    print("[SIM] Running in Wi-Fi CSI simulator mode (100 Hz + 30 Hz simulated camera)...")
    while not stop_event.is_set():
        now = time.time()
        now_mono = time.monotonic()
        dt = min(0.05, max(0.002, now_mono - last_step_mono))
        last_step_mono = now_mono
        elapsed = now - t0

        sim_z = processor.sim_zone
        manual_wave = 1.0 if now < processor.sim_burst_until else 0.0

        if sim_z in zone_profiles:
            target_mag, base_rssi = zone_profiles[sim_z]
            target_pnl = zone_phase_nl[sim_z]
            cur_mag = 0.14 * target_mag + 0.86 * cur_mag
            cur_phase_nl = 0.14 * target_pnl + 0.86 * cur_phase_nl
            intensity = manual_wave * 1.35
            doppler_ripple = intensity * (
                58.0 * np.sin(2.0 * math.pi * (elapsed * 3.1 + k / 22.0))
                + 34.0 * np.cos(2.0 * math.pi * (elapsed * 5.4 - k / 11.0))
            )
            noise = rng.normal(0.0, 3.8 + intensity * 14.0, size=64).astype(np.float32)
            mag = np.maximum(15.0, cur_mag + doppler_ripple + noise) * float(rng.uniform(0.75, 1.35))
            cfo_offset = float(rng.uniform(-math.pi, math.pi))
            sfo_slope = float(rng.uniform(-0.18, 0.18))
            phase = cfo_offset + sfo_slope * k + cur_phase_nl + rng.normal(0.0, 0.07, size=64)
            csi_shifted = mag * np.exp(1j * phase)
            csi_shifted[0:6] = 0.0
            csi_shifted[32] = 0.0
            csi_shifted[59:64] = 0.0
            csi_unshifted = np.fft.ifftshift(csi_shifted).astype(np.complex64)
            rssi = int(base_rssi - intensity * 4 + rng.normal(0, 1))
        else:

            rec = processor.recorder
            is_empty_sim = (sim_z == "empty_walk") or (rec is not None and rec.active and rec.empty_room)
            if is_empty_sim:
                px, py, speed = None, None, 0.0
            else:
                px, py, speed = walker.step_position(dt, now_mono)

            csi_unshifted, rssi = walker.synthesize_csi(px, py, speed, burst_intensity=manual_wave)


            if rec is not None and (now_mono - last_label_mono) >= (1.0 / 30.0):
                last_label_mono = now_mono
                if is_empty_sim or px is None or py is None:
                    rec.ingest_label(
                        t_pi=now_mono,
                        x=None,
                        y=None,
                        conf=0.0,
                        valid=False,
                        room_w=walker.ROOM_W,
                        room_d=walker.ROOM_D,
                        pi_recv_mono=now_mono,
                    )
                else:

                    occluded = float(rng.random()) < 0.03
                    if occluded:
                        rec.ingest_label(
                            t_pi=now_mono,
                            x=None,
                            y=None,
                            conf=0.0,
                            valid=False,
                            room_w=walker.ROOM_W,
                            room_d=walker.ROOM_D,
                            pi_recv_mono=now_mono,
                        )
                    else:
                        lx = max(0.0, min(walker.ROOM_W, px + float(rng.normal(0.0, 0.025))))
                        ly = max(0.0, min(walker.ROOM_D, py + float(rng.normal(0.0, 0.025))))
                        rec.ingest_label(
                            t_pi=now_mono,
                            x=lx,
                            y=ly,
                            conf=float(rng.uniform(0.84, 0.98)),
                            valid=True,
                            room_w=walker.ROOM_W,
                            room_d=walker.ROOM_D,
                            pi_recv_mono=now_mono,
                        )

        processor.ingest_csi(csi_unshifted, rssi=rssi, src_mac="88:a2:9e:ec:4c:40", seq=seq)
        if walker_tx2 is not None and sim_z not in zone_profiles and (seq % 6 != 5):

            csi_tx2, rssi_tx2 = walker_tx2.synthesize_csi(px, py, speed, burst_intensity=manual_wave)
            processor.ingest_csi(csi_tx2, rssi=rssi_tx2, src_mac="aa:bb:cc:dd:ee:02", seq=seq)
        seq = (seq + 1) & 0xFFFF
        time.sleep(0.01)


class Broadcaster:


    def __init__(self, processor: CSIProcessor, hz: float = 20.0) -> None:
        self.processor = processor
        self.interval = 1.0 / hz
        self.lock = threading.Lock()
        self.clients: List[queue.Queue] = []

    def subscribe(self) -> queue.Queue:
        q: queue.Queue = queue.Queue(maxsize=4)
        with self.lock:
            self.clients.append(q)
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.lock:
            if q in self.clients:
                self.clients.remove(q)

    def run(self, stop_event: threading.Event) -> None:
        while not stop_event.is_set():
            snap = self.processor.get_snapshot()
            payload = ("data: " + json.dumps(snap, separators=(",", ":")) + "\n\n").encode("utf-8")
            with self.lock:
                clients_copy = list(self.clients)
            for q in clients_copy:
                try:
                    q.put_nowait(payload)
                except queue.Full:

                    try:
                        q.get_nowait()
                    except queue.Empty:
                        pass
                    try:
                        q.put_nowait(payload)
                    except queue.Full:
                        pass
            time.sleep(self.interval)


def make_handler(processor: CSIProcessor, broadcaster: Broadcaster):
    class RadarHTTPHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:

            pass

        def _send_json(self, data: Dict[str, Any], status: int = 200) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _serve_static(self, rel_path: str) -> None:
            clean = rel_path.lstrip("/") or "index.html"
            target = (STATIC_DIR / clean).resolve()
            if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
                self.send_error(404, "Not Found")
                return
            ctype, _ = mimetypes.guess_type(str(target))
            if ctype is None:
                ctype = "application/octet-stream"
            if ctype.startswith("text/") or ctype == "application/javascript":
                ctype += "; charset=utf-8"
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)

            if path == "/events":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self.send_header("X-Accel-Buffering", "no")
                self.end_headers()

                q = broadcaster.subscribe()
                try:

                    init_snap = processor.get_snapshot()
                    self.wfile.write(
                        ("data: " + json.dumps(init_snap, separators=(",", ":")) + "\n\n").encode("utf-8")
                    )
                    self.wfile.flush()
                    while True:
                        try:
                            chunk = q.get(timeout=5.0)
                            self.wfile.write(chunk)
                            self.wfile.flush()
                        except queue.Empty:

                            self.wfile.write(b": keepalive\n\n")
                            self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    broadcaster.unsubscribe(q)
                return

            if path == "/api/status":
                self._send_json(processor.get_snapshot())
                return

            if path == "/api/floor-map":
                fm: Optional[Dict[str, Any]] = None
                if processor.regressor is not None and processor.regressor.ready:
                    fm = processor.regressor.get_floor_map()
                if fm is None and processor.recorder is not None:
                    rw_m = processor.regressor.room_w if (processor.regressor and processor.regressor.ready) else None
                    rd_m = processor.regressor.room_d if (processor.regressor and processor.regressor.ready) else None
                    ch_m = (
                        processor.regressor.meta.get("calibration_hash")
                        if (processor.regressor and processor.regressor.ready)
                        else None
                    )
                    fm = processor.recorder.get_inferred_floor_map(room_w=rw_m, room_d=rd_m, calib_hash=ch_m)
                if fm is None:
                    fm = {"cols": 0, "rows": 0, "occupancy": [], "obstacles": [], "walkable_pct": 0.0, "source": "none"}
                self._send_json(fm)
                return

            if path == "/api/devices":
                self._send_json(processor.get_device_layout(include_heatmaps=True))
                return

            if path == "/api/dataset/status":
                if processor.recorder is None:
                    self._send_json({"ok": False, "error": "Recorder unavailable"}, status=503)
                else:
                    self._send_json(processor.recorder.get_status(include_grid=True, include_sessions=True))
                return

            if path == "/api/dataset/download":
                if processor.recorder is None:
                    self._send_json({"ok": False, "error": "Recorder unavailable"}, status=503)
                    return
                session_param = (query.get("session") or [""])[0]
                file_path = processor.recorder.get_session_path(session_param)
                if file_path is None:
                    self._send_json({"ok": False, "error": "Session file not found"}, status=404)
                    return
                data_bytes = file_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header(
                    "Content-Disposition",
                    'attachment; filename="{}"'.format(file_path.name),
                )
                self.send_header("Content-Length", str(len(data_bytes)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data_bytes)
                return

            if path == "/api/locator/export":
                data = processor.export_locator_dataset()
                body = json.dumps(data, indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="wifi_csi_dataset.json"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if path == "/" or path == "/index.html":
                self._serve_static("index.html")
                return

            self._serve_static(path)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)
            length = int(self.headers.get("Content-Length", "0") or "0")
            body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(body.decode("utf-8") or "{}")
            except ValueError:
                payload = {}

            if path == "/api/dataset/start":
                if processor.recorder is None:
                    self._send_json({"ok": False, "error": "Recorder unavailable"}, status=503)
                    return
                q_session = (query.get("session") or [None])[0]
                session_name = q_session if q_session is not None else payload.get("session")
                empty_param = (query.get("empty") or [None])[0]
                if empty_param is not None:
                    empty_room: Optional[bool] = str(empty_param).lower() in ("1", "true", "yes")
                elif "empty" in payload:
                    empty_room = bool(payload.get("empty"))
                else:
                    empty_room = None
                trim_param = (query.get("trim") or [None])[0]
                if trim_param is not None:
                    try:
                        trim_ends_s = float(trim_param)
                    except ValueError:
                        trim_ends_s = 0.0
                else:
                    trim_ends_s = float(payload.get("trim_ends_s", 0.0) or 0.0)
                res = processor.recorder.start(
                    session_name=session_name,
                    empty_room=empty_room,
                    trim_ends_s=trim_ends_s,
                )
                self._send_json(res, status=200 if res.get("ok") else 409)
                return

            if path == "/api/dataset/stop":
                if processor.recorder is None:
                    self._send_json({"ok": False, "error": "Recorder unavailable"}, status=503)
                    return
                res = processor.recorder.stop()
                if res.get("ok") and processor.device_layout.get_layout().get("source") != "manual":
                    processor.auto_place_devices(mode="tomography")
                self._send_json(res, status=200 if res.get("ok") else 400)
                return

            if path == "/api/model/reload":
                if processor.regressor is None:
                    self._send_json({"ok": False, "error": "Regressor unavailable"}, status=503)
                    return
                req_path = payload.get("path")
                target_p = Path(req_path) if req_path else (processor.regressor.model_path or DEFAULT_MODEL_FILE)
                ok = processor.regressor.load_model(target_p)
                if ok:
                    processor.device_layout.adopt_model_layout_if_default(processor.regressor.meta.get("device_layout"))
                self._send_json(
                    {"ok": ok, "position": processor.regressor.get_status(True)},
                    status=200 if ok else 404,
                )
                return

            if path == "/api/calibrate":
                duration = float(payload.get("duration", 3.0))
                processor.start_calibration(duration=duration)
                self._send_json({"ok": True, "calibrating": True, "duration": duration})
                return

            if path == "/api/reset":
                processor.reset_calibration()
                self._send_json({"ok": True, "calibrated": False})
                return

            if path == "/api/settings":
                updated = processor.update_settings(
                    sensitivity_sigma=payload.get("sensitivity_sigma"),
                    ema_alpha=payload.get("ema_alpha"),
                    manual_threshold=payload.get("manual_threshold"),
                    clear_manual_threshold=bool(payload.get("clear_manual_threshold", False)),
                    detect_mode=payload.get("detect_mode"),
                )
                self._send_json({"ok": True, **updated})
                return

            if path == "/api/locator/record":
                zone_id = str(payload.get("zone_id", ""))
                countdown = float(payload.get("countdown", 5.0))
                duration = float(payload.get("duration", 4.0))
                append = bool(payload.get("append", True))
                ok = processor.start_zone_record(
                    zone_id, countdown=countdown, duration=duration, append=append
                )
                self._send_json({"ok": ok, "zone_id": zone_id}, status=200 if ok else 400)
                return

            if path == "/api/locator/cancel":
                processor.cancel_zone_record()
                self._send_json({"ok": True})
                return

            if path == "/api/locator/clear":
                zone_id = payload.get("zone_id")
                processor.clear_zone_map(zone_id=zone_id)
                self._send_json({"ok": True})
                return

            if path == "/api/devices/auto":
                mode = str(payload.get("mode", "auto") or "auto").strip().lower()
                if mode not in ("auto", "tomography", "live_rf"):
                    mode = "auto"
                layout = processor.auto_place_devices(mode=mode)
                self._send_json({"ok": True, "layout": layout})
                return

            if path == "/api/devices/layout":
                devs = payload.get("devices") if isinstance(payload.get("devices"), dict) else payload
                layout = processor.set_manual_device_layout(
                    devs,
                    room_w=payload.get("room_w"),
                    room_d=payload.get("room_d"),
                )
                self._send_json({"ok": True, "layout": layout})
                return

            if path == "/api/devices/swap":
                layout = processor.swap_tx_rx_devices()
                self._send_json({"ok": True, "layout": layout})
                return

            if path == "/api/devices/reset":
                layout = processor.reset_device_layout()
                self._send_json({"ok": True, "layout": layout})
                return

            if path == "/api/sim-wave" and processor.sim_mode:
                processor.trigger_sim_burst(duration=2.4)
                self._send_json({"ok": True})
                return

            if path == "/api/sim-zone" and processor.sim_mode:
                z = str(payload.get("zone_id", "auto"))
                processor.set_sim_zone(z)
                self._send_json({"ok": True, "sim_zone": z})
                return

            self.send_error(404, "Not Found")

    return RadarHTTPHandler


class ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def get_local_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except OSError:
        return "127.0.0.1"


def main() -> None:
    parser = argparse.ArgumentParser(description="Wi-Fi CSI Radar real-time server")
    parser.add_argument("--iface", default="wlan0", help="Wi-Fi interface with Nexmon CSI (default: wlan0)")
    parser.add_argument("--udp-port", type=int, default=5500, help="Nexmon CSI UDP port (default: 5500)")
    parser.add_argument("--label-port", type=int, default=DEFAULT_LABEL_PORT, help="UDP port for camera labels & clock sync (default: 5600, 0 disables)")
    parser.add_argument("--dataset-dir", default=str(DEFAULT_DATASET_DIR), help="Directory for recorded .npz dataset sessions")
    parser.add_argument("--save-raw", action="store_true", help="Also store raw 64-bin complex64 CSI inside recorded .npz files")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_FILE), help="Path to exported NumPy model.npz for continuous (x, y) inference")
    parser.add_argument("--disable-zones", action="store_true", help="Disable legacy 4-zone fallback classifier")
    parser.add_argument("--host", default="0.0.0.0", help="HTTP bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="HTTP dashboard port (default: 8080)")
    parser.add_argument("--window", type=int, default=30, help="Motion sliding window in packets (default: 30)")
    parser.add_argument(
        "--tx-macs",
        default="",
        help="Optional comma-separated transmitter MACs in deterministic slot order (e.g. pico_mac,esp32_mac)",
    )
    parser.add_argument("--sim", action="store_true", help="Run built-in 100 Hz CSI + camera walker simulator instead of wlan0")
    parser.add_argument("--sim-tx", type=int, default=1, help="Number of simulated transmitters in --sim mode (1 or 2, default: 1)")
    args = parser.parse_args()

    tx_mac_list = [m.strip().lower() for m in str(args.tx_macs or "").split(",") if m.strip() and m.strip().lower() != "all"]

    recorder = SessionRecorder(
        dataset_dir=Path(args.dataset_dir),
        save_raw=args.save_raw,
        sim_mode=args.sim,
    )
    model_path = Path(args.model) if args.model else None
    regressor = CSIPositionRegressor(model_path=model_path)
    processor = CSIProcessor(
        window_size=args.window,
        sim_mode=args.sim,
        recorder=recorder,
        regressor=regressor,
        enable_zones=not args.disable_zones,
        tx_macs=tx_mac_list if tx_mac_list else None,
    )
    broadcaster = Broadcaster(processor, hz=20.0)
    stop_event = threading.Event()

    label_rx: Optional[LabelReceiver] = None
    if args.label_port > 0:
        label_rx = LabelReceiver(recorder=recorder, host="0.0.0.0", port=args.label_port)
        label_rx.start()

    if args.sim:
        cap_thread = threading.Thread(
            target=capture_loop_simulator, args=(processor, stop_event, args.sim_tx), daemon=True
        )
    else:
        cap_thread = threading.Thread(
            target=capture_loop_nexmon,
            args=(processor, args.iface, args.udp_port, stop_event),
            daemon=True,
        )
    cap_thread.start()

    bcast_thread = threading.Thread(target=broadcaster.run, args=(stop_event,), daemon=True)
    bcast_thread.start()

    server = ReusableThreadingHTTPServer((args.host, args.port), make_handler(processor, broadcaster))
    local_ip = get_local_ip()

    print("=" * 56)
    print("  Wi-Fi CSI Radar started!")
    print("  Open in browser:     http://{}:{}".format(local_ip, args.port))
    print("  Local URL:           http://localhost:{}".format(args.port))
    if label_rx is not None:
        print("  UDP labels & sync:   port {}".format(label_rx.bound_port))
    print("  Dataset directory:   {}".format(recorder.dataset_dir))
    cfg_links = processor.get_configured_links()
    if cfg_links:
        link_desc = ", ".join("{}={}".format(lid, mac) for lid, mac in cfg_links)
        print("  MAC link filter:     {}".format(link_desc))
    else:
        print("  MAC link filter:     auto (all sources)")
    print("  Press Ctrl+C to stop.")
    print("=" * 56)

    def handle_sig(signum: int, frame: Any) -> None:
        stop_event.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    try:
        server.serve_forever()
    finally:
        stop_event.set()
        if recorder.active:
            recorder.stop()
        if label_rx is not None:
            label_rx.stop()
        server.server_close()
        print("\nServer stopped.")


if __name__ == "__main__":
    main()
