#!/usr/bin/env python3


from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


os.environ.setdefault("MPLBACKEND", "Agg")
if "MPLCONFIGDIR" not in os.environ:
    os.environ["MPLCONFIGDIR"] = "/tmp/wifi_csi_mpl"

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "datasets"
DEFAULT_OUT_DIR = PROJECT_ROOT / "training_output"
DEFAULT_MODEL_OUT = PROJECT_ROOT / "model.npz"


KEEP_SUBCARRIER_INDICES: Tuple[int, ...] = tuple(list(range(0, 24)) + list(range(28, 52)))
NUM_CLEAN_SC = len(KEEP_SUBCARRIER_INDICES)
FEAT_DIM_FRAME = NUM_CLEAN_SC * 2
FEATURE_MODE_V1 = "v1_48sc"
FEATURE_MODE_V2 = "v2_52amp_48ph_rssi"
DEFAULT_FEATURE_MODE = FEATURE_MODE_V2
DEFAULT_WINDOW_S = 1.0
DEFAULT_STRIDE_S = 0.1
DEFAULT_MAX_LABEL_GAP_S = 0.10
DEFAULT_CNN_STEPS = 20
DEFAULT_CELL_SIZE_M = 0.35
DEFAULT_MAX_LABEL_SPEED_MPS = 4.0
DEFAULT_MAX_LABEL_STEP_M = 0.35
DEFAULT_MIN_CSI_RATE_HZ = 25.0
DEFAULT_EDGE_CLAMP_MAX_FRAC = 0.50


DEFAULT_HMM_SIGMA_MPS = 3.0
DEFAULT_HMM_PEAK_RADIUS_M = 0.55
DEFAULT_HMM_UNIFORM_FLOOR = 0.005
DEFAULT_HMM_TEMP_MIN = 0.25
DEFAULT_HMM_HOLD_CONF = 0.16

KNOWN_TX_LINK_BY_MAC: Dict[str, str] = {
    "88:a2:9e:ec:4c:40": "pico",
    "94:51:dc:4c:8f:d0": "esp32",
    "aa:bb:cc:dd:ee:02": "esp32",
}
CANONICAL_LINK_ORDER: Tuple[str, ...] = ("pico", "esp32")


def clean_csi_frames(amp_52: np.ndarray, phase_52: np.ndarray) -> np.ndarray:

    amp = np.asarray(amp_52, dtype=np.float32)
    ph = np.asarray(phase_52, dtype=np.float32)
    if amp.ndim == 1:
        amp = amp[None, :]
        ph = ph[None, :]

    def _smooth_half(arr: np.ndarray) -> np.ndarray:

        pad = np.pad(arr, ((0, 0), (1, 1)), mode="edge")
        return 0.25 * pad[:, :-2] + 0.50 * pad[:, 1:-1] + 0.25 * pad[:, 2:]

    a_left = _smooth_half(amp[:, :24])
    a_right = _smooth_half(amp[:, 28:])
    a_clean = np.concatenate([a_left, a_right], axis=1)
    norms = np.linalg.norm(a_clean, axis=1, keepdims=True)
    a_clean = np.divide(a_clean, np.maximum(norms, 1e-6))

    p_clean = np.concatenate([ph[:, :24], ph[:, 28:]], axis=1)
    p_clean = np.clip(p_clean, -1.0, 1.0)
    return np.concatenate([a_clean, p_clean], axis=1).astype(np.float32)


def extract_csi_features(
    amp_52: np.ndarray,
    phase_52: np.ndarray,
    rssi: Optional[np.ndarray] = None,
    feature_mode: str = DEFAULT_FEATURE_MODE,
) -> np.ndarray:

    if feature_mode == FEATURE_MODE_V1:
        return clean_csi_frames(amp_52, phase_52)
    if feature_mode != FEATURE_MODE_V2:
        raise ValueError(f"Unsupported feature_mode: {feature_mode}")

    amp = np.asarray(amp_52, dtype=np.float32)
    ph = np.asarray(phase_52, dtype=np.float32)
    if amp.ndim == 1:
        amp = amp[None, :]
        ph = ph[None, :]

    norms = np.linalg.norm(amp, axis=1, keepdims=True)
    a_raw = np.divide(amp, np.maximum(norms, 1e-6))

    p_clean = np.concatenate([ph[:, :24], ph[:, 28:]], axis=1)
    p_clean = np.clip(p_clean, -1.0, 1.0)

    if rssi is None:
        r_col = np.full((len(a_raw), 1), -52.0, dtype=np.float32)
    else:
        r_arr = np.asarray(rssi, dtype=np.float32).reshape(-1, 1)
        if len(r_arr) != len(a_raw):
            r_arr = np.broadcast_to(r_arr[:1], (len(a_raw), 1)).copy()
        r_col = np.where(np.isfinite(r_arr), r_arr, -52.0).astype(np.float32)

    return np.concatenate([a_raw, p_clean, r_col], axis=1).astype(np.float32)


def validate_session_calibrations(
    session_paths: Sequence[Path],
    dim_tol_m: float = 0.05,
) -> Tuple[float, float, Optional[str]]:

    records: List[Dict[str, Any]] = []
    for p in session_paths:
        with np.load(p, allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"])) if "meta_json" in d.files else {}
            n_lbl = int(len(d["lbl_t"])) if "lbl_t" in d.files else 0
        sname = str(meta.get("session") or p.stem)
        is_empty = bool(meta.get("empty_room", False)) or sname.lower().startswith("empty")
        rw = float(meta.get("room_width_m", 4.0))
        rd = float(meta.get("room_depth_m", 3.0))
        ch = meta.get("calibration_hash")
        ch_str = str(ch) if ch else None
        records.append(
            {
                "file": p.name,
                "session": sname,
                "empty": is_empty,
                "room_w": rw,
                "room_d": rd,
                "calib_hash": ch_str,
                "n_labels": n_lbl,
            }
        )


    checked = [r for r in records if (not r["empty"]) or r["calib_hash"] is not None or r["n_labels"] > 0]
    if not checked:
        checked = records

    ref = checked[0]
    dim_mismatch = [
        r
        for r in checked[1:]
        if abs(r["room_w"] - ref["room_w"]) > dim_tol_m or abs(r["room_d"] - ref["room_d"]) > dim_tol_m
    ]
    hashes = sorted({r["calib_hash"] for r in checked if r["calib_hash"]})
    hash_mismatch = len(hashes) > 1

    if dim_mismatch or hash_mismatch:
        details = "\n".join(
            f"  - {r['file']}: room={r['room_w']:.2f}x{r['room_d']:.2f}m, "
            f"calib_hash={r['calib_hash'] or 'none'}, empty={r['empty']}"
            for r in records
        )
        raise ValueError(
            "Calibration mismatch detected across training sessions! Refusing to mix incompatible "
            "coordinate frames (move old-calibration .npz files to an archive folder or pass "
            "--allow-mixed-calibrations to override):\n" + details
        )

    return ref["room_w"], ref["room_d"], (hashes[0] if hashes else None)


def align_labels_to_csi(
    csi_t: np.ndarray,
    lbl_t: np.ndarray,
    lbl_x: np.ndarray,
    lbl_y: np.ndarray,
    lbl_valid: np.ndarray,
    max_gap_s: float = DEFAULT_MAX_LABEL_GAP_S,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

    n_csi = len(csi_t)
    out_x = np.full(n_csi, np.nan, dtype=np.float32)
    out_y = np.full(n_csi, np.nan, dtype=np.float32)
    mask = np.zeros(n_csi, dtype=np.bool_)

    if n_csi == 0 or len(lbl_t) == 0:
        return out_x, out_y, mask

    valid_mask = (
        np.asarray(lbl_valid, dtype=np.bool_)
        & np.isfinite(lbl_t)
        & np.isfinite(lbl_x)
        & np.isfinite(lbl_y)
    )
    vt = np.asarray(lbl_t[valid_mask], dtype=np.float64)
    vx = np.asarray(lbl_x[valid_mask], dtype=np.float64)
    vy = np.asarray(lbl_y[valid_mask], dtype=np.float64)
    if len(vt) == 0:
        return out_x, out_y, mask

    order = np.argsort(vt)
    vt, vx, vy = vt[order], vx[order], vy[order]

    uniq_mask = np.concatenate(([True], np.diff(vt) > 1e-6))
    vt, vx, vy = vt[uniq_mask], vx[uniq_mask], vy[uniq_mask]

    ct = np.asarray(csi_t, dtype=np.float64)
    idx = np.searchsorted(vt, ct)
    idx_l = np.clip(idx - 1, 0, len(vt) - 1)
    idx_r = np.clip(idx, 0, len(vt) - 1)

    dt_l = np.abs(ct - vt[idx_l])
    dt_r = np.abs(vt[idx_r] - ct)
    nearest_dt = np.minimum(dt_l, dt_r)


    within_gap = nearest_dt <= float(max_gap_s)
    if not np.any(within_gap):
        return out_x, out_y, mask

    ix = np.interp(ct[within_gap], vt, vx).astype(np.float32)
    iy = np.interp(ct[within_gap], vt, vy).astype(np.float32)

    out_x[within_gap] = ix
    out_y[within_gap] = iy
    mask[within_gap] = True
    return out_x, out_y, mask


@dataclass
class WindowDataset:


    X_summary: np.ndarray
    X_seq: np.ndarray
    motion_feat: np.ndarray
    y_xy: np.ndarray
    y_present: np.ndarray
    t_center: np.ndarray
    session_id: np.ndarray
    session_names: List[str]
    room_w: float
    room_d: float
    window_s: float
    use_std: bool
    cnn_steps: int
    feature_mode: str = DEFAULT_FEATURE_MODE
    calibration_hash: Optional[str] = None
    qc_stats: Optional[Dict[str, int]] = None
    n_tx: int = 1
    tx_macs: Optional[List[str]] = None
    tx_links: Optional[List[str]] = None


def summarize_window_frames(
    clean_96: np.ndarray,
    use_std: bool = True,
    cnn_steps: int = DEFAULT_CNN_STEPS,
) -> Tuple[np.ndarray, np.ndarray]:

    mean_v = np.mean(clean_96, axis=0)
    if use_std:
        std_v = np.std(clean_96, axis=0)
        summary = np.concatenate([mean_v, std_v]).astype(np.float32)
    else:
        summary = mean_v.astype(np.float32)


    k = len(clean_96)
    if k == cnn_steps:
        seq = clean_96.astype(np.float32, copy=True)
    elif k > cnn_steps:
        edges = np.linspace(0, k, cnn_steps + 1, dtype=int)
        seq = np.empty((cnn_steps, clean_96.shape[1]), dtype=np.float32)
        for b in range(cnn_steps):
            s0, s1 = int(edges[b]), max(int(edges[b]) + 1, int(edges[b + 1]))
            seq[b] = np.mean(clean_96[s0:s1], axis=0)
    else:
        idx = np.linspace(0, k - 1, cnn_steps)
        lo = np.floor(idx).astype(int)
        hi = np.minimum(k - 1, lo + 1)
        frac = (idx - lo)[:, None].astype(np.float32)
        seq = (1.0 - frac) * clean_96[lo] + frac * clean_96[hi]
    return summary, seq.astype(np.float32)


def summarize_multitx_window(
    frame_feats: np.ndarray,
    frame_mots: np.ndarray,
    frame_tx_ids: np.ndarray,
    n_tx: int,
    use_std: bool = True,
    cnn_steps: int = DEFAULT_CNN_STEPS,
    min_frames_per_tx: int = 4,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:

    if n_tx <= 1:
        w_sum, w_seq = summarize_window_frames(frame_feats, use_std=use_std, cnn_steps=cnn_steps)
        w_mot = np.array([float(np.mean(frame_mots)), float(np.std(frame_mots))], dtype=np.float32)
        return w_sum, w_seq, w_mot

    sum_parts: List[np.ndarray] = []
    seq_parts: List[np.ndarray] = []
    mot_parts: List[np.ndarray] = []
    for k in range(n_tx):
        mk = frame_tx_ids == k
        if int(np.sum(mk)) < min_frames_per_tx:
            return None
        s_k, q_k = summarize_window_frames(frame_feats[mk], use_std=use_std, cnn_steps=cnn_steps)
        m_k = frame_mots[mk]
        sum_parts.append(s_k)
        seq_parts.append(q_k)
        mot_parts.append(np.array([float(np.mean(m_k)), float(np.std(m_k))], dtype=np.float32))
    return (
        np.concatenate(sum_parts, axis=0).astype(np.float32),
        np.concatenate(seq_parts, axis=1).astype(np.float32),
        np.concatenate(mot_parts, axis=0).astype(np.float32),
    )


def _resolve_session_link_id(mac: str, slot: int, used: set, explicit: Optional[str] = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip().lower()
    mac_norm = (mac or "").strip().lower()
    if mac_norm in KNOWN_TX_LINK_BY_MAC and KNOWN_TX_LINK_BY_MAC[mac_norm] not in used:
        return KNOWN_TX_LINK_BY_MAC[mac_norm]
    if slot < len(CANONICAL_LINK_ORDER) and CANONICAL_LINK_ORDER[slot] not in used:
        return CANONICAL_LINK_ORDER[slot]
    idx = slot + 1
    while f"tx{idx}" in used:
        idx += 1
    return f"tx{idx}"


def _extract_session_link_arrays(
    d: Any, meta: Dict[str, Any]
) -> Dict[str, Dict[str, Any]]:

    raw_macs = [str(m).strip().lower() for m in (meta.get("tx_macs") or []) if str(m).strip()]
    raw_links = [str(x).strip().lower() for x in (meta.get("tx_links") or []) if str(x).strip()]


    explicit_lids: List[str] = []
    for k in d.files:
        if k.startswith("link_") and k.endswith("_t"):
            lid = k[len("link_") : -len("_t")]
            if lid and f"link_{lid}_amp" in d.files:
                explicit_lids.append(lid)

    out: Dict[str, Dict[str, Any]] = {}
    if explicit_lids:

        ordered_lids = [l for l in raw_links if l in explicit_lids]
        for l in CANONICAL_LINK_ORDER:
            if l in explicit_lids and l not in ordered_lids:
                ordered_lids.append(l)
        for l in sorted(explicit_lids):
            if l not in ordered_lids:
                ordered_lids.append(l)

        for idx, lid in enumerate(ordered_lids):
            p = f"link_{lid}_"
            lt = np.asarray(d[p + "t"], dtype=np.float64)
            la = np.asarray(d[p + "amp"], dtype=np.float32)
            lp = np.asarray(d[p + "phase"], dtype=np.float32) if (p + "phase") in d.files else np.zeros_like(la)
            lr = (
                np.asarray(d[p + "rssi"], dtype=np.float32)
                if (p + "rssi") in d.files
                else np.full(len(lt), -52.0, dtype=np.float32)
            )
            lm = (
                np.asarray(d[p + "motion"], dtype=np.float32)
                if (p + "motion") in d.files
                else np.zeros(len(lt), dtype=np.float32)
            )
            if len(lt) > 1 and not bool(np.all(np.diff(lt) >= 0.0)):
                ord_i = np.argsort(lt)
                lt, la, lp, lr, lm = lt[ord_i], la[ord_i], lp[ord_i], lr[ord_i], lm[ord_i]
            mac_val = raw_macs[idx] if idx < len(raw_macs) else lid
            if lid in raw_links:
                li_pos = raw_links.index(lid)
                if li_pos < len(raw_macs):
                    mac_val = raw_macs[li_pos]
            out[lid] = {"mac": mac_val, "t": lt, "amp": la, "phase": lp, "rssi": lr, "motion": lm}
        return out


    csi_t = np.asarray(d["csi_t"], dtype=np.float64)
    csi_amp = np.asarray(d["csi_amp"], dtype=np.float32)
    csi_phase = np.asarray(d["csi_phase"], dtype=np.float32)
    csi_rssi = (
        np.asarray(d["csi_rssi"], dtype=np.float32)
        if "csi_rssi" in d.files
        else np.full(len(csi_t), -52.0, dtype=np.float32)
    )
    csi_motion = (
        np.asarray(d["csi_motion"], dtype=np.float32)
        if "csi_motion" in d.files
        else np.zeros(len(csi_t), dtype=np.float32)
    )
    raw_tx_id = (
        np.asarray(d["csi_tx_id"], dtype=np.int32)
        if "csi_tx_id" in d.files
        else np.zeros(len(csi_t), dtype=np.int32)
    )
    uniq_tids = sorted(set(int(x) for x in raw_tx_id.tolist())) if len(csi_t) > 0 else [0]
    used: set = set()
    for tid in uniq_tids:
        mac_t = raw_macs[tid] if tid < len(raw_macs) else f"tx{tid}"
        exp_lid = raw_links[tid] if tid < len(raw_links) else None
        lid = _resolve_session_link_id(mac_t, tid, used, explicit=exp_lid)
        used.add(lid)
        m = raw_tx_id == tid
        lt = csi_t[m]
        la = csi_amp[m]
        lp = csi_phase[m]
        lr = csi_rssi[m]
        lm = csi_motion[m]
        if len(lt) > 1 and not bool(np.all(np.diff(lt) >= 0.0)):
            ord_i = np.argsort(lt)
            lt, la, lp, lr, lm = lt[ord_i], la[ord_i], lp[ord_i], lr[ord_i], lm[ord_i]
        out[lid] = {"mac": mac_t, "t": lt, "amp": la, "phase": lp, "rssi": lr, "motion": lm}
    return out


def _discover_canonical_links(
    session_paths: Sequence[Path],
    links: str = "both",
) -> Tuple[List[str], List[str]]:

    link_to_mac: Dict[str, str] = {}
    all_seen_links: List[str] = []
    for p in session_paths:
        with np.load(p, allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"])) if "meta_json" in d.files else {}
            s_links = _extract_session_link_arrays(d, meta)
        for lid, info in s_links.items():
            if len(info["t"]) == 0:
                continue
            if lid not in all_seen_links:
                all_seen_links.append(lid)
            if lid not in link_to_mac or (":" in str(info["mac"]) and ":" not in link_to_mac[lid]):
                link_to_mac[lid] = str(info["mac"])


    ordered_avail = [l for l in CANONICAL_LINK_ORDER if l in all_seen_links]
    for l in all_seen_links:
        if l not in ordered_avail:
            ordered_avail.append(l)

    req = (links or "both").strip().lower()
    if req == "both":
        selected = ordered_avail[:2] if len(ordered_avail) >= 2 else (ordered_avail[:1] or ["pico"])
    elif req in ("pico", "esp32"):
        if req not in ordered_avail:
            raise ValueError(
                f"Requested --links {req}, but available links across sessions are: {ordered_avail or ['none']}"
            )
        selected = [req]
    else:
        raise ValueError(f"Unsupported links selector: {links!r} (expected 'pico', 'esp32', or 'both')")

    selected_macs = [link_to_mac.get(l, l) for l in selected]
    return selected, selected_macs


def load_sessions_to_windows(
    session_paths: Sequence[Path],
    window_s: float = DEFAULT_WINDOW_S,
    stride_s: float = DEFAULT_STRIDE_S,
    max_label_gap_s: float = DEFAULT_MAX_LABEL_GAP_S,
    use_std: bool = True,
    cnn_steps: int = DEFAULT_CNN_STEPS,
    min_frames_per_window: int = 8,
    feature_mode: str = DEFAULT_FEATURE_MODE,
    allow_mixed_calibrations: bool = False,
    quality_filters: bool = True,
    max_label_speed_mps: float = DEFAULT_MAX_LABEL_SPEED_MPS,
    max_label_step_m: float = DEFAULT_MAX_LABEL_STEP_M,
    min_csi_rate_hz: float = DEFAULT_MIN_CSI_RATE_HZ,
    edge_clamp_max_frac: float = DEFAULT_EDGE_CLAMP_MAX_FRAC,
    links: str = "both",
) -> WindowDataset:

    if not session_paths:
        raise ValueError("No .npz session files provided.")

    calib_hash_ref: Optional[str] = None
    if not allow_mixed_calibrations:
        room_w_ref, room_d_ref, calib_hash_ref = validate_session_calibrations(session_paths)
        room_w: Optional[float] = room_w_ref
        room_d: Optional[float] = room_d_ref
    else:
        room_w = None
        room_d = None

    selected_links, canonical_tx_macs = _discover_canonical_links(session_paths, links=links)
    n_tx_global = len(selected_links)

    X_sum_list: List[np.ndarray] = []
    X_seq_list: List[np.ndarray] = []
    mot_list: List[np.ndarray] = []
    y_xy_list: List[np.ndarray] = []
    y_pres_list: List[int] = []
    t_list: List[float] = []
    sid_list: List[int] = []
    session_names: List[str] = []

    qc_dropped_low_csi = 0
    qc_dropped_unpaired = 0
    qc_dropped_jump = 0
    qc_dropped_edge = 0

    for s_idx, path in enumerate(session_paths):
        with np.load(path, allow_pickle=False) as d:
            meta = json.loads(str(d["meta_json"])) if "meta_json" in d.files else {}
            sess_links = _extract_session_link_arrays(d, meta)
            lbl_t = np.asarray(d["lbl_t"], dtype=np.float64) if "lbl_t" in d.files else np.zeros(0)
            lbl_x = np.asarray(d["lbl_x"], dtype=np.float32) if "lbl_x" in d.files else np.zeros(0)
            lbl_y = np.asarray(d["lbl_y"], dtype=np.float32) if "lbl_y" in d.files else np.zeros(0)
            lbl_valid = np.asarray(d["lbl_valid"], dtype=np.bool_) if "lbl_valid" in d.files else np.zeros(0, dtype=np.bool_)

        sname = str(meta.get("session") or path.stem)
        session_names.append(sname)
        is_empty = bool(meta.get("empty_room", False)) or sname.lower().startswith("empty")

        rw = float(meta.get("room_width_m", 4.0))
        rd = float(meta.get("room_depth_m", 3.0))
        if room_w is None:
            room_w, room_d = rw, rd
        elif allow_mixed_calibrations:
            room_w = max(room_w, rw)
            room_d = max(room_d, rd)


        if any(lid not in sess_links or len(sess_links[lid]["t"]) < min_frames_per_window for lid in selected_links):
            continue


        per_link_t: List[np.ndarray] = []
        per_link_feats: List[np.ndarray] = []
        per_link_mot: List[np.ndarray] = []
        per_link_hz: List[float] = []
        for lid in selected_links:
            ld = sess_links[lid]
            lt = ld["t"]
            per_link_t.append(lt)
            per_link_feats.append(
                extract_csi_features(ld["amp"], ld["phase"], rssi=ld["rssi"], feature_mode=feature_mode)
            )
            per_link_mot.append(ld["motion"])
            med_dt = float(np.median(np.diff(lt))) if len(lt) > 1 else 0.02
            per_link_hz.append(1.0 / max(1e-4, med_dt))


        eff_min_per_link: List[int] = []
        for hz_k in per_link_hz:
            base_min = max(4, min_frames_per_window // 2) if n_tx_global > 1 else min_frames_per_window
            if quality_filters and hz_k >= 40.0:
                base_min = max(base_min, int(round(min_csi_rate_hz * window_s)))
            eff_min_per_link.append(base_min)

        t_ov_start = max(float(lt[0]) for lt in per_link_t)
        t_ov_end = min(float(lt[-1]) for lt in per_link_t)
        if (t_ov_end - t_ov_start) < window_s:
            continue

        if is_empty:
            t_cur = t_ov_start + window_s
            while t_cur <= t_ov_end + 1e-6:
                t_lo = t_cur - window_s
                slices_ok = True
                sum_parts: List[np.ndarray] = []
                seq_parts: List[np.ndarray] = []
                mot_parts: List[np.ndarray] = []
                for k in range(n_tx_global):
                    i0 = int(np.searchsorted(per_link_t[k], t_lo, side="left"))
                    i1 = int(np.searchsorted(per_link_t[k], t_cur, side="right"))
                    if (i1 - i0) < eff_min_per_link[k]:
                        slices_ok = False
                        break
                    s_k, q_k = summarize_window_frames(
                        per_link_feats[k][i0:i1], use_std=use_std, cnn_steps=cnn_steps
                    )
                    mk = per_link_mot[k][i0:i1]
                    sum_parts.append(s_k)
                    seq_parts.append(q_k)
                    mot_parts.append(np.array([float(np.mean(mk)), float(np.std(mk))], dtype=np.float32))
                if not slices_ok:
                    qc_dropped_low_csi += 1
                    if n_tx_global > 1:
                        qc_dropped_unpaired += 1
                else:
                    X_sum_list.append(np.concatenate(sum_parts, axis=0).astype(np.float32))
                    X_seq_list.append(np.concatenate(seq_parts, axis=1).astype(np.float32))
                    mot_list.append(np.concatenate(mot_parts, axis=0).astype(np.float32))
                    y_xy_list.append(np.array([np.nan, np.nan], dtype=np.float32))
                    y_pres_list.append(0)
                    t_list.append(t_cur - 0.5 * window_s)
                    sid_list.append(s_idx)
                t_cur += stride_s
        else:

            bad_jump_times = np.zeros(0, dtype=np.float64)
            if quality_filters and len(lbl_t) > 2:
                v_m = lbl_valid & np.isfinite(lbl_t) & np.isfinite(lbl_x) & np.isfinite(lbl_y)
                vt, vx, vy = lbl_t[v_m], lbl_x[v_m], lbl_y[v_m]
                if len(vt) > 2:
                    l_ord = np.argsort(vt)
                    vt, vx, vy = vt[l_ord], vx[l_ord], vy[l_ord]
                    dt_l = np.diff(vt)
                    dist_l = np.hypot(np.diff(vx), np.diff(vy))
                    contig = (dt_l > 1e-4) & (dt_l <= 0.10)
                    bad_step = contig & (dist_l > max_label_step_m)
                    bad_ts: List[np.ndarray] = []
                    if np.any(bad_step):
                        bad_ts.append(0.5 * (vt[:-1][bad_step] + vt[1:][bad_step]))
                    if len(vt) > 5:
                        k_span = 4
                        dt_k = vt[k_span:] - vt[:-k_span]
                        dist_k = np.hypot(vx[k_span:] - vx[:-k_span], vy[k_span:] - vy[:-k_span])
                        contig_k = (dt_k >= 0.08) & (dt_k <= 0.25)
                        bad_spd = contig_k & ((dist_k / np.maximum(dt_k, 1e-4)) > max_label_speed_mps)
                        if np.any(bad_spd):
                            bad_ts.append(0.5 * (vt[:-k_span][bad_spd] + vt[k_span:][bad_spd]))
                    if bad_ts:
                        bad_jump_times = np.sort(np.concatenate(bad_ts))


            per_link_ix: List[np.ndarray] = []
            per_link_iy: List[np.ndarray] = []
            per_link_ok: List[np.ndarray] = []
            any_link_empty = False
            for k in range(n_tx_global):
                ix_k, iy_k, ok_k = align_labels_to_csi(
                    per_link_t[k], lbl_t, lbl_x, lbl_y, lbl_valid, max_gap_s=max_label_gap_s
                )
                if int(np.sum(ok_k)) < eff_min_per_link[k]:
                    any_link_empty = True
                    break
                per_link_ix.append(ix_k)
                per_link_iy.append(iy_k)
                per_link_ok.append(ok_k)
            if any_link_empty:
                continue

            t_cur = t_ov_start + window_s
            while t_cur <= t_ov_end + 1e-6:
                t_lo = t_cur - window_s
                raw_counts: List[int] = []
                valid_slices: List[Tuple[int, int, np.ndarray]] = []
                low_raw = False
                for k in range(n_tx_global):
                    i0 = int(np.searchsorted(per_link_t[k], t_lo, side="left"))
                    i1 = int(np.searchsorted(per_link_t[k], t_cur, side="right"))
                    cnt = i1 - i0
                    raw_counts.append(cnt)
                    if cnt < eff_min_per_link[k]:
                        low_raw = True
                    valid_slices.append((i0, i1, per_link_ok[k][i0:i1]))

                if low_raw:
                    if sum(raw_counts) >= min_frames_per_window:
                        qc_dropped_low_csi += 1
                        if n_tx_global > 1:
                            qc_dropped_unpaired += 1
                    t_cur += stride_s
                    continue


                labels_ok_all = True
                for k in range(n_tx_global):
                    i0, i1, m_ok_k = valid_slices[k]
                    n_ok_k = int(np.sum(m_ok_k))
                    if n_ok_k < max(eff_min_per_link[k], int(0.6 * (i1 - i0))):
                        labels_ok_all = False
                        break
                if not labels_ok_all:
                    if n_tx_global > 1:
                        qc_dropped_unpaired += 1
                    t_cur += stride_s
                    continue


                if quality_filters and len(bad_jump_times) > 0:
                    j_idx = int(np.searchsorted(bad_jump_times, t_lo, side="left"))
                    if j_idx < len(bad_jump_times) and bad_jump_times[j_idx] <= t_cur:
                        qc_dropped_jump += 1
                        t_cur += stride_s
                        continue

                w_x_parts = [per_link_ix[k][i0:i1][m_ok_k] for k, (i0, i1, m_ok_k) in enumerate(valid_slices)]
                w_y_parts = [per_link_iy[k][i0:i1][m_ok_k] for k, (i0, i1, m_ok_k) in enumerate(valid_slices)]
                w_x = np.concatenate(w_x_parts)
                w_y = np.concatenate(w_y_parts)


                if quality_filters and rw > 1.0 and rd > 1.0:
                    clamped = (w_x <= 0.01) | (w_x >= rw - 0.01) | (w_y <= 0.01) | (w_y >= rd - 0.01)
                    if float(np.mean(clamped)) > edge_clamp_max_frac:
                        qc_dropped_edge += 1
                        t_cur += stride_s
                        continue

                sum_parts = []
                seq_parts = []
                mot_parts = []
                for k, (i0, i1, m_ok_k) in enumerate(valid_slices):
                    s_k, q_k = summarize_window_frames(
                        per_link_feats[k][i0:i1][m_ok_k], use_std=use_std, cnn_steps=cnn_steps
                    )
                    mk = per_link_mot[k][i0:i1][m_ok_k]
                    sum_parts.append(s_k)
                    seq_parts.append(q_k)
                    mot_parts.append(np.array([float(np.mean(mk)), float(np.std(mk))], dtype=np.float32))

                X_sum_list.append(np.concatenate(sum_parts, axis=0).astype(np.float32))
                X_seq_list.append(np.concatenate(seq_parts, axis=1).astype(np.float32))
                mot_list.append(np.concatenate(mot_parts, axis=0).astype(np.float32))
                y_xy_list.append(np.array([float(np.mean(w_x)), float(np.mean(w_y))], dtype=np.float32))
                y_pres_list.append(1)
                t_list.append(t_cur - 0.5 * window_s)
                sid_list.append(s_idx)
                t_cur += stride_s

    if not X_sum_list:
        raise ValueError("No valid training windows could be extracted from the provided sessions.")

    qc_stats = {
        "dropped_low_csi": qc_dropped_low_csi,
        "dropped_unpaired": qc_dropped_unpaired,
        "dropped_jump": qc_dropped_jump,
        "dropped_edge_clamped": qc_dropped_edge,
    }
    if quality_filters and sum(qc_stats.values()) > 0:
        unpair_tag = f", {qc_dropped_unpaired} unpaired dual-link" if n_tx_global > 1 else ""
        print(
            f"[QC] Filtered windows: {qc_dropped_jump} label-jump (>{max_label_speed_mps:.1f}m/s or >{max_label_step_m:.2f}m), "
            f"{qc_dropped_edge} edge-clamped, {qc_dropped_low_csi} CSI-stall (<{min_csi_rate_hz:.0f}Hz){unpair_tag}"
        )

    return WindowDataset(
        X_summary=np.asarray(X_sum_list, dtype=np.float32),
        X_seq=np.asarray(X_seq_list, dtype=np.float32),
        motion_feat=np.asarray(mot_list, dtype=np.float32),
        y_xy=np.asarray(y_xy_list, dtype=np.float32),
        y_present=np.asarray(y_pres_list, dtype=np.int32),
        t_center=np.asarray(t_list, dtype=np.float64),
        session_id=np.asarray(sid_list, dtype=np.int32),
        session_names=session_names,
        room_w=float(room_w or 4.0),
        room_d=float(room_d or 3.0),
        window_s=float(window_s),
        use_std=bool(use_std),
        cnn_steps=int(cnn_steps),
        feature_mode=feature_mode,
        calibration_hash=calib_hash_ref,
        qc_stats=qc_stats,
        n_tx=n_tx_global,
        tx_macs=canonical_tx_macs,
        tx_links=selected_links,
    )


def make_leakage_free_splits(
    ds: WindowDataset,
    present_only: bool = True,
    val_fraction: float = 0.25,
    guard_gap_s: float = 2.0,
) -> Tuple[str, List[Tuple[np.ndarray, np.ndarray, str]]]:

    base_idx = np.where(ds.y_present == 1)[0] if present_only else np.arange(len(ds.y_present))
    unique_sids = sorted(set(int(s) for s in ds.session_id[base_idx]))

    if len(unique_sids) >= 3:
        folds: List[Tuple[np.ndarray, np.ndarray, str]] = []
        for hold_sid in unique_sids:
            te = base_idx[ds.session_id[base_idx] == hold_sid]
            tr = base_idx[ds.session_id[base_idx] != hold_sid]
            if len(tr) > 0 and len(te) > 0:
                folds.append((tr, te, ds.session_names[hold_sid]))
        return "LOSO", folds


    tr_parts: List[np.ndarray] = []
    te_parts: List[np.ndarray] = []
    for sid in unique_sids:
        s_idx = base_idx[ds.session_id[base_idx] == sid]
        s_idx = s_idx[np.argsort(ds.t_center[s_idx])]
        n = len(s_idx)
        if n < 10:
            continue
        split_pos = max(4, int(round(n * (1.0 - val_fraction))))
        t_cut = float(ds.t_center[s_idx[split_pos - 1]])
        tr_s = s_idx[:split_pos]
        te_s = s_idx[ds.t_center[s_idx] >= (t_cut + guard_gap_s)]
        if len(te_s) == 0:

            te_s = s_idx[ds.t_center[s_idx] >= (t_cut + ds.window_s)]
        if len(tr_s) > 0 and len(te_s) > 0:
            tr_parts.append(tr_s)
            te_parts.append(te_s)

    if not tr_parts or not te_parts:
        raise ValueError("Sessions too short to create a leakage-free chronological split.")
    return "chronological_block", [(np.concatenate(tr_parts), np.concatenate(te_parts), "chrono_tail")]


def augment_csi_summary_batch(
    X_norm: np.ndarray,
    rng: np.random.Generator,
    noise_std: float = 0.08,
    scale_std: float = 0.05,
    subcarrier_drop_prob: float = 0.06,
) -> np.ndarray:

    out = X_norm.copy()
    bsz, dim = out.shape
    if scale_std > 0.0:
        scales = rng.normal(1.0, scale_std, size=(bsz, 1)).astype(np.float32)
        out *= scales
    if noise_std > 0.0:
        out += rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    if subcarrier_drop_prob > 0.0:
        if dim > 0 and (dim % 101 == 0):


            for half_start in range(0, dim, 101):
                drop_a = rng.random((bsz, 52)) < subcarrier_drop_prob
                drop_p = np.concatenate([drop_a[:, :24], drop_a[:, 28:]], axis=1)
                out[:, half_start : half_start + 52][drop_a] = 0.0
                out[:, half_start + 52 : half_start + 100][drop_p] = 0.0
        else:

            drop_sc = rng.random((bsz, NUM_CLEAN_SC)) < subcarrier_drop_prob
            for block_start in range(0, dim, NUM_CLEAN_SC):
                block_end = min(dim, block_start + NUM_CLEAN_SC)
                w = block_end - block_start
                out[:, block_start:block_end][drop_sc[:, :w]] = 0.0
    return out


def augment_csi_seq_batch(
    X_seq_norm: np.ndarray,
    rng: np.random.Generator,
    noise_std: float = 0.08,
    scale_std: float = 0.05,
    subcarrier_drop_prob: float = 0.06,
) -> np.ndarray:

    out = X_seq_norm.copy()
    bsz, _t, c_dim = out.shape
    if scale_std > 0.0:
        out *= rng.normal(1.0, scale_std, size=(bsz, 1, 1)).astype(np.float32)
    if noise_std > 0.0:
        out += rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    if subcarrier_drop_prob > 0.0:
        if c_dim > 0 and (c_dim % 101 == 0):
            for ch_start in range(0, c_dim, 101):
                drop_a = rng.random((bsz, 1, 52)) < subcarrier_drop_prob
                drop_p = np.concatenate([drop_a[:, :, :24], drop_a[:, :, 28:]], axis=2)
                out[:, :, ch_start : ch_start + 52][np.broadcast_to(drop_a, (bsz, _t, 52))] = 0.0
                out[:, :, ch_start + 52 : ch_start + 100][np.broadcast_to(drop_p, (bsz, _t, 48))] = 0.0
        else:
            for ch_start in range(0, c_dim, 96):
                span = min(96, c_dim - ch_start)
                drop_sc = rng.random((bsz, 1, NUM_CLEAN_SC)) < subcarrier_drop_prob
                drop_96 = np.concatenate([drop_sc, drop_sc], axis=2)[:, :, :span]
                out[:, :, ch_start : ch_start + span][np.broadcast_to(drop_96, (bsz, _t, span))] = 0.0
    return out


def build_floor_grid(room_w: float, room_d: float, cell_size_m: float = DEFAULT_CELL_SIZE_M) -> Tuple[np.ndarray, np.ndarray, int, int]:

    cols = max(3, int(round(room_w / max(0.10, cell_size_m))))
    rows = max(3, int(round(room_d / max(0.10, cell_size_m))))
    xs = np.linspace(0.5 * room_w / cols, room_w * (1.0 - 0.5 / cols), cols, dtype=np.float32)
    ys = np.linspace(0.5 * room_d / rows, room_d * (1.0 - 0.5 / rows), rows, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    return gx.ravel().astype(np.float32), gy.ravel().astype(np.float32), cols, rows


def build_gaussian_heatmaps(
    y_xy: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    sigma_m: float,
) -> np.ndarray:

    dx = y_xy[:, 0:1] - grid_x[None, :]
    dy = y_xy[:, 1:2] - grid_y[None, :]
    dist2 = dx * dx + dy * dy
    logits = -0.5 * dist2 / max(1e-4, sigma_m * sigma_m)
    logits -= np.max(logits, axis=1, keepdims=True)
    p = np.exp(logits)
    p /= np.sum(p, axis=1, keepdims=True)
    return p.astype(np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(np.clip(shifted, -40.0, 0.0))
    return ex / np.sum(ex, axis=1, keepdims=True)


class _AdamState:
    def __init__(self, params: Dict[str, np.ndarray]) -> None:
        self.m = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}
        self.v = {k: np.zeros_like(v, dtype=np.float32) for k, v in params.items()}
        self.t = 0

    def step(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray],
        lr: float,
        weight_decay: float = 1e-4,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.t += 1
        bc1 = 1.0 - beta1 ** self.t
        bc2 = 1.0 - beta2 ** self.t
        for k, p in params.items():
            g = grads[k]
            if weight_decay > 0.0 and k.startswith(("W", "conv", "fc")) and not k.endswith("b"):
                g = g + weight_decay * p
            self.m[k] = beta1 * self.m[k] + (1.0 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1.0 - beta2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            p -= (lr * m_hat / (np.sqrt(v_hat) + eps)).astype(np.float32)


def _init_mlp_params(
    in_dim: int, h1: int, h2: int, out_dim: int, rng: np.random.Generator
) -> Dict[str, np.ndarray]:
    return {
        "W1": (rng.normal(0.0, math.sqrt(2.0 / in_dim), size=(in_dim, h1))).astype(np.float32),
        "b1": np.zeros(h1, dtype=np.float32),
        "W2": (rng.normal(0.0, math.sqrt(2.0 / h1), size=(h1, h2))).astype(np.float32),
        "b2": np.zeros(h2, dtype=np.float32),
        "W3": (rng.normal(0.0, math.sqrt(1.0 / h2), size=(h2, out_dim))).astype(np.float32),
        "b3": np.zeros(out_dim, dtype=np.float32),
    }


def _mlp_forward(X: np.ndarray, params: Dict[str, np.ndarray]) -> Tuple[np.ndarray, Tuple[np.ndarray, ...]]:
    z1 = X @ params["W1"] + params["b1"]
    a1 = np.maximum(0.0, z1)
    z2 = a1 @ params["W2"] + params["b2"]
    a2 = np.maximum(0.0, z2)
    out = a2 @ params["W3"] + params["b3"]
    return out, (X, z1, a1, z2, a2)


def _mlp_backward(d_out: np.ndarray, cache: Tuple[np.ndarray, ...], params: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    X, z1, a1, z2, a2 = cache
    grads: Dict[str, np.ndarray] = {}
    grads["W3"] = a2.T @ d_out
    grads["b3"] = np.sum(d_out, axis=0)
    da2 = d_out @ params["W3"].T
    dz2 = da2 * (z2 > 0.0)
    grads["W2"] = a1.T @ dz2
    grads["b2"] = np.sum(dz2, axis=0)
    da1 = dz2 @ params["W2"].T
    dz1 = da1 * (z1 > 0.0)
    grads["W1"] = X.T @ dz1
    grads["b1"] = np.sum(dz1, axis=0)
    return grads


def train_mlp_huber(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    epochs: int = 90,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    huber_delta: float = 0.35,
    h1: int = 128,
    h2: int = 64,
    seed: int = 42,
) -> Dict[str, np.ndarray]:

    rng = np.random.default_rng(seed)
    params = _init_mlp_params(X_tr.shape[1], h1, h2, 2, rng)
    opt = _AdamState(params)
    n = len(X_tr)

    for ep in range(epochs):
        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs)))
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            xb = augment_csi_summary_batch(X_tr[idx], rng)
            yb = y_tr[idx]
            pred, cache = _mlp_forward(xb, params)
            err = pred - yb
            abs_e = np.abs(err)

            d_out = np.where(abs_e <= huber_delta, err, huber_delta * np.sign(err)) / float(len(idx))
            grads = _mlp_backward(d_out.astype(np.float32), cache, params)
            opt.step(params, grads, lr=cur_lr, weight_decay=2e-4)
    return params


def train_heatmap_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    cell_size_m: float,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 3.0e-3,
    h1: int = 128,
    h2: int = 64,
    seed: int = 43,
) -> Dict[str, np.ndarray]:

    rng = np.random.default_rng(seed)
    n_cells = len(grid_x)
    params = _init_mlp_params(X_tr.shape[1], h1, h2, n_cells, rng)
    opt = _AdamState(params)
    n = len(X_tr)
    target_probs = build_gaussian_heatmaps(y_tr, grid_x, grid_y, sigma_m=max(0.18, 1.15 * cell_size_m))

    for ep in range(epochs):
        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs)))
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            xb = augment_csi_summary_batch(X_tr[idx], rng)
            pb_target = target_probs[idx]
            logits, cache = _mlp_forward(xb, params)
            probs = _softmax(logits)

            d_logits = (probs - pb_target) / float(len(idx))
            grads = _mlp_backward(d_logits.astype(np.float32), cache, params)
            opt.step(params, grads, lr=cur_lr, weight_decay=2e-4)

    params["grid_x"] = grid_x.astype(np.float32)
    params["grid_y"] = grid_y.astype(np.float32)
    return params


def _conv1d_forward_same(X: np.ndarray, W: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:

    B, T, C_in = X.shape
    X_pad = np.pad(X, ((0, 0), (1, 1), (0, 0)), mode="constant")
    X_cols = np.concatenate([X_pad[:, 0:T, :], X_pad[:, 1 : T + 1, :], X_pad[:, 2 : T + 2, :]], axis=2)
    W_mat = W.reshape(3 * C_in, W.shape[2])
    Y = np.einsum("btk,ko->bto", X_cols, W_mat, optimize=True) + b[None, None, :]
    return Y.astype(np.float32), X_cols.astype(np.float32)


def _conv1d_backward_same(
    dY: np.ndarray, X_cols: np.ndarray, W: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

    B, T, C_out = dY.shape
    _, C_in, _ = W.shape
    dW_mat = np.einsum("btk,bto->ko", X_cols, dY, optimize=True)
    dW = dW_mat.reshape(3, C_in, C_out).astype(np.float32)
    db = np.sum(dY, axis=(0, 1)).astype(np.float32)

    W_mat = W.reshape(3 * C_in, C_out)
    dX_cols = np.einsum("bto,ko->btk", dY, W_mat, optimize=True)
    dX = np.zeros((B, T + 2, C_in), dtype=np.float32)
    dX[:, 0:T, :] += dX_cols[:, :, 0:C_in]
    dX[:, 1 : T + 1, :] += dX_cols[:, :, C_in : 2 * C_in]
    dX[:, 2 : T + 2, :] += dX_cols[:, :, 2 * C_in : 3 * C_in]
    return dX[:, 1 : T + 1, :], dW, db


def train_cnn1d_heatmap(
    X_seq_tr: np.ndarray,
    y_tr: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    cell_size_m: float,
    epochs: int = 55,
    batch_size: int = 64,
    lr: float = 2.5e-3,
    c1: int = 32,
    c2: int = 32,
    seed: int = 44,
) -> Dict[str, np.ndarray]:

    rng = np.random.default_rng(seed)
    c_in = X_seq_tr.shape[2]
    n_cells = len(grid_x)
    params = {
        "conv1_W": rng.normal(0.0, math.sqrt(2.0 / (3 * c_in)), size=(3, c_in, c1)).astype(np.float32),
        "conv1_b": np.zeros(c1, dtype=np.float32),
        "conv2_W": rng.normal(0.0, math.sqrt(2.0 / (3 * c1)), size=(3, c1, c2)).astype(np.float32),
        "conv2_b": np.zeros(c2, dtype=np.float32),
        "fc1_W": rng.normal(0.0, math.sqrt(2.0 / (2 * c2)), size=(2 * c2, 64)).astype(np.float32),
        "fc1_b": np.zeros(64, dtype=np.float32),
        "fc2_W": rng.normal(0.0, math.sqrt(1.0 / 64), size=(64, n_cells)).astype(np.float32),
        "fc2_b": np.zeros(n_cells, dtype=np.float32),
    }
    opt = _AdamState(params)
    n = len(X_seq_tr)
    target_probs = build_gaussian_heatmaps(y_tr, grid_x, grid_y, sigma_m=max(0.18, 1.15 * cell_size_m))

    for ep in range(epochs):
        cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, epochs)))
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            xb = augment_csi_seq_batch(X_seq_tr[idx], rng)
            pb_target = target_probs[idx]
            B, T, _ = xb.shape


            z1, cols1 = _conv1d_forward_same(xb, params["conv1_W"], params["conv1_b"])
            a1 = np.maximum(0.0, z1)
            z2, cols2 = _conv1d_forward_same(a1, params["conv2_W"], params["conv2_b"])
            a2 = np.maximum(0.0, z2)

            p_avg = np.mean(a2, axis=1)
            max_idx = np.argmax(a2, axis=1)
            p_max = np.take_along_axis(a2, max_idx[:, None, :], axis=1)[:, 0, :]
            pooled = np.concatenate([p_avg, p_max], axis=1)

            h = pooled @ params["fc1_W"] + params["fc1_b"]
            ha = np.maximum(0.0, h)
            logits = ha @ params["fc2_W"] + params["fc2_b"]
            probs = _softmax(logits)


            d_logits = ((probs - pb_target) / float(B)).astype(np.float32)
            grads: Dict[str, np.ndarray] = {}
            grads["fc2_W"] = ha.T @ d_logits
            grads["fc2_b"] = np.sum(d_logits, axis=0)
            dha = d_logits @ params["fc2_W"].T
            dh = dha * (h > 0.0)
            grads["fc1_W"] = pooled.T @ dh
            grads["fc1_b"] = np.sum(dh, axis=0)

            d_pooled = dh @ params["fc1_W"].T
            d_avg = d_pooled[:, :c2]
            d_max = d_pooled[:, c2:]

            da2 = np.repeat((d_avg / float(T))[:, None, :], T, axis=1)
            b_idx = np.arange(B)[:, None]
            c_idx = np.arange(c2)[None, :]
            da2[b_idx, max_idx, c_idx] += d_max

            dz2 = da2 * (z2 > 0.0)
            da1, grads["conv2_W"], grads["conv2_b"] = _conv1d_backward_same(dz2, cols2, params["conv2_W"])
            dz1 = da1 * (z1 > 0.0)
            _dx, grads["conv1_W"], grads["conv1_b"] = _conv1d_backward_same(dz1, cols1, params["conv1_W"])

            opt.step(params, grads, lr=cur_lr, weight_decay=2e-4)

    params["grid_x"] = grid_x.astype(np.float32)
    params["grid_y"] = grid_y.astype(np.float32)
    return params


def eval_old_4zone_baseline(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    room_w: float,
    room_d: float,
) -> np.ndarray:


    qx_tr = (y_tr[:, 0] >= 0.5 * room_w).astype(np.int32)
    qy_tr = (y_tr[:, 1] >= 0.5 * room_d).astype(np.int32)
    z_tr = qy_tr * 2 + qx_tr

    zone_centers = np.array(
        [
            [0.25 * room_w, 0.25 * room_d],
            [0.75 * room_w, 0.25 * room_d],
            [0.25 * room_w, 0.75 * room_d],
            [0.75 * room_w, 0.75 * room_d],
        ],
        dtype=np.float32,
    )

    present_zones = [z for z in range(4) if int(np.sum(z_tr == z)) >= 3]
    if len(present_zones) < 2:

        return np.tile(np.mean(y_tr, axis=0, keepdims=True), (len(X_te), 1)).astype(np.float32)


    mean_dim = X_tr.shape[1] // 2 if X_tr.shape[1] >= 192 else X_tr.shape[1]
    F_tr = X_tr[:, :mean_dim]
    F_te = X_te[:, :mean_dim]

    Y_oh = np.zeros((len(F_tr), len(present_zones)), dtype=np.float32)
    sw = np.zeros(len(F_tr), dtype=np.float32)
    centroids = []
    for ci, z in enumerate(present_zones):
        m = z_tr == z
        Y_oh[m, ci] = 1.0
        sw[m] = 1.0 / float(np.sum(m))
        centroids.append(np.mean(F_tr[m], axis=0))

    mu = np.sum(sw[:, None] * F_tr, axis=0) / np.sum(sw)
    Fc = F_tr - mu
    A = (Fc.T * sw) @ Fc + 0.02 * np.eye(Fc.shape[1], dtype=np.float32)
    B = (Fc.T * sw) @ Y_oh
    W = np.linalg.solve(A, B)
    b = np.sum(sw[:, None] * Y_oh, axis=0) / np.sum(sw)

    r_scores = (F_te - mu) @ W + b
    scores = np.empty_like(r_scores)
    for ci, cent in enumerate(centroids):
        d_l2 = np.linalg.norm(F_te - cent[None, :], axis=1)
        scores[:, ci] = r_scores[:, ci] - 0.15 * d_l2
    pred_ci = np.argmax(scores, axis=1)
    pred_z = np.array([present_zones[i] for i in pred_ci], dtype=np.int32)
    return zone_centers[pred_z]


def predict_from_npz_dict(
    model_dict: Dict[str, Any],
    X_summary: np.ndarray,
    X_seq: Optional[np.ndarray] = None,
    motion_feat: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:

    meta = json.loads(str(model_dict["meta_json"]))
    mtype = str(meta["model_type"])
    rw = float(meta["room_width_m"])
    rd = float(meta["room_depth_m"])

    n = len(X_summary)
    res: Dict[str, np.ndarray] = {}

    if mtype == "ridge":
        Xn = (X_summary - model_dict["norm_mean"]) / model_dict["norm_std"]
        xy = Xn @ model_dict["W"] + model_dict["b"]
        conf = np.full(n, 0.75, dtype=np.float32)
    elif mtype == "mlp_huber":
        Xn = (X_summary - model_dict["norm_mean"]) / model_dict["norm_std"]
        xy, _ = _mlp_forward(Xn, model_dict)
        conf = np.full(n, 0.80, dtype=np.float32)
    elif mtype == "heatmap_mlp":
        Xn = (X_summary - model_dict["norm_mean"]) / model_dict["norm_std"]
        logits, _ = _mlp_forward(Xn, model_dict)
        probs = _softmax(logits)
        gx = model_dict["grid_x"]
        gy = model_dict["grid_y"]
        px = probs @ gx
        py = probs @ gy
        xy = np.stack([px, py], axis=1)

        ent = -np.sum(probs * np.log(np.maximum(probs, 1e-8)), axis=1)
        max_ent = math.log(float(len(gx)))
        conf = np.clip(1.0 - ent / max(1e-6, max_ent), 0.0, 1.0).astype(np.float32)
        res["heatmap"] = probs.astype(np.float32)
    elif mtype == "cnn1d":
        if X_seq is None:
            raise ValueError("cnn1d model requires X_seq input of shape (N, T, 96).")
        Xn = (X_seq - model_dict["norm_mean"][None, None, :]) / model_dict["norm_std"][None, None, :]
        z1, _ = _conv1d_forward_same(Xn, model_dict["conv1_W"], model_dict["conv1_b"])
        a1 = np.maximum(0.0, z1)
        z2, _ = _conv1d_forward_same(a1, model_dict["conv2_W"], model_dict["conv2_b"])
        a2 = np.maximum(0.0, z2)
        pooled = np.concatenate([np.mean(a2, axis=1), np.max(a2, axis=1)], axis=1)
        h = np.maximum(0.0, pooled @ model_dict["fc1_W"] + model_dict["fc1_b"])
        logits = h @ model_dict["fc2_W"] + model_dict["fc2_b"]
        probs = _softmax(logits)
        gx = model_dict["grid_x"]
        gy = model_dict["grid_y"]
        xy = np.stack([probs @ gx, probs @ gy], axis=1)
        ent = -np.sum(probs * np.log(np.maximum(probs, 1e-8)), axis=1)
        conf = np.clip(1.0 - ent / max(1e-6, math.log(float(len(gx)))), 0.0, 1.0).astype(np.float32)
        res["heatmap"] = probs.astype(np.float32)
    else:
        raise ValueError(f"Unsupported exported model_type: {mtype}")

    xy = np.column_stack(
        [np.clip(xy[:, 0], 0.0, rw), np.clip(xy[:, 1], 0.0, rd)]
    ).astype(np.float32)
    res["xy"] = xy
    res["confidence"] = conf

    if bool(meta.get("has_presence_head", False)):
        mf = motion_feat if motion_feat is not None else np.zeros((n, 2), dtype=np.float32)
        Xp = np.hstack([X_summary, mf]).astype(np.float32)
        Xpn = (Xp - model_dict["pres_mean"]) / model_dict["pres_std"]
        z = np.clip(Xpn @ model_dict["pres_W"] + model_dict["pres_b"], -30.0, 30.0)
        res["present_prob"] = (1.0 / (1.0 + np.exp(-z))).ravel().astype(np.float32)
    else:
        res["present_prob"] = np.ones(n, dtype=np.float32)
    return res


def export_model_npz(out_path: Path, model_dict: Dict[str, Any]) -> None:

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.parent / f".{out_path.name}.tmp.npz"
    with open(tmp_path, "wb") as fh:
        np.savez(fh, **model_dict)
    os.replace(tmp_path, out_path)


def load_model_npz(path: Path) -> Dict[str, Any]:
    with np.load(path, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def _adaptive_hmm_peak_radius(gx: np.ndarray, gy: np.ndarray, configured_r: float) -> float:

    ux = np.unique(np.round(gx.astype(np.float64), 4))
    uy = np.unique(np.round(gy.astype(np.float64), 4))
    steps: List[float] = []
    dims: List[float] = []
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


def decode_heatmap_sequence_hmm(
    probs_seq: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    t_centers: np.ndarray,
    session_ids: Optional[np.ndarray] = None,
    sigma_mps: float = DEFAULT_HMM_SIGMA_MPS,
    peak_radius_m: float = DEFAULT_HMM_PEAK_RADIUS_M,
    uniform_floor: float = DEFAULT_HMM_UNIFORM_FLOOR,
    temp_min: float = DEFAULT_HMM_TEMP_MIN,
    hold_conf: float = DEFAULT_HMM_HOLD_CONF,
) -> np.ndarray:

    n, g_cnt = probs_seq.shape
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)

    gx = np.asarray(grid_x, dtype=np.float32)
    gy = np.asarray(grid_y, dtype=np.float32)
    eff_peak_r = _adaptive_hmm_peak_radius(gx, gy, peak_radius_m)
    d_grid = np.hypot(gx[:, None] - gx[None, :], gy[:, None] - gy[None, :]).astype(np.float32)
    max_ent = max(1e-6, math.log(float(g_cnt)))


    kernel_cache: Dict[int, np.ndarray] = {}

    def _get_kernel(sigma_m: float) -> np.ndarray:
        key = max(1, int(round(sigma_m * 100.0)))
        if key not in kernel_cache:
            s = max(0.05, key / 100.0)
            w = np.exp(-0.5 * (d_grid * d_grid) / (s * s)).astype(np.float32)
            z_max = float(np.max(np.sum(w, axis=1)))
            k = w / max(z_max, 1e-12)
            np.fill_diagonal(k, 0.0)
            np.fill_diagonal(k, np.maximum(0.0, 1.0 - np.sum(k, axis=1)))
            k = (1.0 - uniform_floor) * k + (uniform_floor / float(g_cnt))
            kernel_cache[key] = k
        return kernel_cache[key]

    out_xy = np.empty((n, 2), dtype=np.float32)
    belief = np.full(g_cnt, 1.0 / float(g_cnt), dtype=np.float32)
    last_xy: Optional[Tuple[float, float]] = None
    prev_sid = -999
    prev_t = -1e12

    for i in range(n):
        sid = int(session_ids[i]) if session_ids is not None else 0
        tc = float(t_centers[i])
        dt = tc - prev_t
        p_obs = np.maximum(probs_seq[i].astype(np.float32), 1e-8)
        ent = -float(np.sum(p_obs * np.log(p_obs)))
        conf = max(0.0, min(1.0, 1.0 - ent / max_ent))

        if sid != prev_sid or dt > 1.5 or dt < 0.0:
            prior = np.full(g_cnt, 1.0 / float(g_cnt), dtype=np.float32)
            last_xy = None
        else:
            if hold_conf > 0.0 and conf < hold_conf and last_xy is not None:
                out_xy[i, 0] = last_xy[0]
                out_xy[i, 1] = last_xy[1]
                prev_sid = sid
                prev_t = tc
                continue
            sigma_step = max(0.06, min(0.85, sigma_mps * max(0.02, dt)))
            prior = belief @ _get_kernel(sigma_step)


        c_norm = max(0.0, min(1.0, (conf - 0.15) / 0.55))
        temp = float(temp_min + (1.0 - temp_min) * c_norm)
        like = np.power(p_obs, temp).astype(np.float32)

        post = prior * like
        ps = float(np.sum(post))
        belief = (post / ps) if ps > 1e-12 else p_obs

        bi = int(np.argmax(belief))
        nb = d_grid[bi] <= eff_peak_r
        w = belief[nb]
        ws = float(np.sum(w))
        if ws > 1e-12:
            hx = float(np.dot(w, gx[nb]) / ws)
            hy = float(np.dot(w, gy[nb]) / ws)
        else:
            hx = float(gx[bi])
            hy = float(gy[bi])
        out_xy[i, 0] = hx
        out_xy[i, 1] = hy
        last_xy = (hx, hy)

        prev_sid = sid
        prev_t = tc

    return out_xy


def compute_floor_map_and_obstacles(
    session_paths: Sequence[Path],
    room_w: float,
    room_d: float,
    cell_size_m: float = 0.30,
    min_visits: int = 3,
    min_total_labels: int = 200,
) -> Dict[str, Any]:

    rw = max(0.2, float(room_w))
    rd = max(0.2, float(room_d))
    cols = max(4, min(20, int(round(rw / max(0.15, float(cell_size_m))))))
    rows = max(4, min(24, int(round(rd / max(0.15, float(cell_size_m))))))
    dx = rw / float(cols)
    dy = rd / float(rows)
    occ = np.zeros((rows, cols), dtype=np.int32)
    total_valid = 0

    for p in session_paths:
        try:
            with np.load(p, allow_pickle=False) as d:
                meta = json.loads(str(d["meta_json"])) if "meta_json" in d.files else {}
                if bool(meta.get("empty_room", False)) or p.stem.lower().startswith("empty"):
                    continue
                if "lbl_x" not in d.files or "lbl_y" not in d.files or "lbl_valid" not in d.files:
                    continue
                lv = np.asarray(d["lbl_valid"], dtype=np.bool_)
                lx = np.asarray(d["lbl_x"], dtype=np.float64)
                ly = np.asarray(d["lbl_y"], dtype=np.float64)
                ok = lv & np.isfinite(lx) & np.isfinite(ly)
                if not np.any(ok):
                    continue
                vx = np.clip(lx[ok], 0.0, rw)
                vy = np.clip(ly[ok], 0.0, rd)
                cx = np.clip(np.floor((vx / rw) * cols).astype(np.int32), 0, cols - 1)
                cy = np.clip(np.floor((vy / rd) * rows).astype(np.int32), 0, rows - 1)
                np.add.at(occ, (cy, cx), 1)
                total_valid += int(len(vx))
        except Exception:
            continue

    visited = occ > int(min_visits)
    walked_frac = float(np.mean(visited)) if occ.size > 0 else 0.0
    obstacles: List[Dict[str, Any]] = []
    if total_valid >= int(min_total_labels) and walked_frac >= 0.35:
        unvis = ~visited
        seen = np.zeros_like(unvis, dtype=np.bool_)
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

    return {
        "cols": cols,
        "rows": rows,
        "room_width_m": round(rw, 4),
        "room_depth_m": round(rd, 4),
        "cell_size_m": round(0.5 * (dx + dy), 4),
        "dx_m": round(dx, 4),
        "dy_m": round(dy, 4),
        "occupancy": occ.tolist(),
        "obstacles": obstacles,
        "walkable_pct": round(100.0 * walked_frac, 1),
        "total_valid_labels": total_valid,
        "source": "model_training",
    }


def compute_error_metrics(pred_xy: np.ndarray, true_xy: np.ndarray) -> Dict[str, float]:
    errs = np.linalg.norm(pred_xy - true_xy, axis=1)
    return {
        "mean_m": float(np.mean(errs)),
        "median_m": float(np.median(errs)),
        "p90_m": float(np.percentile(errs, 90)),
        "p95_m": float(np.percentile(errs, 95)),
        "n": int(len(errs)),
    }


def _detect_heatmap_peaks_2d(
    probs_2d: np.ndarray,
    grid_x_2d: np.ndarray,
    grid_y_2d: np.ndarray,
    min_sep_m: float = 1.0,
    min_rel_height: float = 0.25,
) -> List[Tuple[float, float, float]]:

    pad = np.pad(probs_2d, 1, mode="constant", constant_values=-1.0)
    nbr_max = np.maximum.reduce(
        [
            pad[0:-2, 0:-2], pad[0:-2, 1:-1], pad[0:-2, 2:],
            pad[1:-1, 0:-2], pad[1:-1, 1:-1], pad[1:-1, 2:],
            pad[2:, 0:-2],   pad[2:, 1:-1],   pad[2:, 2:],
        ]
    )
    local_max = (probs_2d == nbr_max) & (probs_2d > 0.0)
    rc = np.argwhere(local_max)
    if len(rc) == 0:
        r, c = np.unravel_index(int(np.argmax(probs_2d)), probs_2d.shape)
        return [(float(grid_x_2d[r, c]), float(grid_y_2d[r, c]), float(probs_2d[r, c]))]

    vals = probs_2d[rc[:, 0], rc[:, 1]]
    order = np.argsort(vals)[::-1]
    peak_max = float(vals[order[0]])
    thresh = peak_max * float(min_rel_height)

    kept: List[Tuple[float, float, float]] = []
    for k in order:
        h = float(vals[k])
        if h < thresh and len(kept) >= 1:
            break
        r, c = int(rc[k, 0]), int(rc[k, 1])
        px, py = float(grid_x_2d[r, c]), float(grid_y_2d[r, c])
        if all(math.hypot(px - kx, py - ky) >= min_sep_m for kx, ky, _ in kept):
            kept.append((px, py, h))
    return kept


def compute_multimodal_rate(
    hm_probs: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    grid_rows: int,
    grid_cols: int,
    min_sep_m: float = 1.0,
    min_rel_height: float = 0.25,
) -> Dict[str, float]:

    n = int(len(hm_probs))
    if n == 0:
        return {"multimodal_pct": 0.0, "n_multimodal": 0, "median_peak_sep_m": float("nan")}
    gx_2d = grid_x.reshape(grid_rows, grid_cols)
    gy_2d = grid_y.reshape(grid_rows, grid_cols)
    n_mm = 0
    seps: List[float] = []
    for i in range(n):
        pks = _detect_heatmap_peaks_2d(
            hm_probs[i].reshape(grid_rows, grid_cols),
            gx_2d,
            gy_2d,
            min_sep_m=min_sep_m,
            min_rel_height=min_rel_height,
        )
        if len(pks) >= 2:
            n_mm += 1
            seps.append(math.hypot(pks[1][0] - pks[0][0], pks[1][1] - pks[0][1]))
    return {
        "multimodal_pct": float(100.0 * n_mm / n),
        "n_multimodal": int(n_mm),
        "median_peak_sep_m": float(np.median(seps)) if seps else float("nan"),
    }


def compute_far_pair_aliasing(
    X_summary: np.ndarray,
    y_xy: np.ndarray,
    t_center: np.ndarray,
    session_id: np.ndarray,
    min_gap_s: float = 1.0,
    near_m: float = 0.5,
    far_m: float = 1.5,
) -> Dict[str, Any]:

    keep: List[int] = []
    for sid in sorted(set(int(s) for s in session_id)):
        idx_s = np.where(session_id == sid)[0]
        idx_s = idx_s[np.argsort(t_center[idx_s])]
        last_t = -1e9
        for k in idx_s:
            if float(t_center[k]) - last_t >= min_gap_s - 1e-6:
                keep.append(int(k))
                last_t = float(t_center[k])
    if len(keep) < 6:
        return {
            "far_aliasing_pct": float("nan"),
            "nn_far_err_pct": float("nan"),
            "n_sub_windows": int(len(keep)),
            "pair_scope": "insufficient",
        }

    idx_sub = np.asarray(keep, dtype=np.int32)
    X_raw = X_summary[idx_sub].astype(np.float64)
    mu = np.mean(X_raw, axis=0)
    sd = np.maximum(np.std(X_raw, axis=0), 1e-3)
    X_std = (X_raw - mu) / sd
    xy_sub = y_xy[idx_sub].astype(np.float64)
    sid_sub = session_id[idx_sub]


    d_phys = np.sqrt(np.maximum(0.0, np.sum((xy_sub[:, None, :] - xy_sub[None, :, :]) ** 2, axis=2)))
    x_sq = np.sum(X_std * X_std, axis=1)
    d_csi = np.sqrt(np.maximum(0.0, x_sq[:, None] + x_sq[None, :] - 2.0 * (X_std @ X_std.T)))

    tri_i, tri_j = np.triu_indices(len(idx_sub), k=1)
    p_all = d_phys[tri_i, tri_j]
    f_all = d_csi[tri_i, tri_j]
    cross = sid_sub[tri_i] != sid_sub[tri_j]

    if int(np.sum(cross & (p_all < near_m))) >= 5 and int(np.sum(cross & (p_all > far_m))) >= 5:
        p_use = p_all[cross]
        f_use = f_all[cross]
        scope = "cross_session"
    else:
        p_use = p_all
        f_use = f_all
        scope = "all_1s"

    near_m_mask = p_use < near_m
    far_m_mask = p_use > far_m
    if not np.any(near_m_mask) or not np.any(far_m_mask):
        far_alias = float("nan")
    else:
        near_med = float(np.median(f_use[near_m_mask]))
        far_alias = float(100.0 * np.mean(f_use[far_m_mask] <= near_med))


    nn_dists: List[float] = []
    n_sub = len(idx_sub)
    has_cross = len(set(int(s) for s in sid_sub)) >= 2
    for i in range(n_sub):
        other = np.where(sid_sub != sid_sub[i])[0] if has_cross else np.where(np.arange(n_sub) != i)[0]
        if len(other) == 0:
            continue
        j_best = other[int(np.argmin(d_csi[i, other]))]
        nn_dists.append(float(d_phys[i, j_best]))
    nn_far_pct = float(100.0 * np.mean(np.asarray(nn_dists) > far_m)) if nn_dists else float("nan")

    return {
        "far_aliasing_pct": far_alias,
        "nn_far_err_pct": nn_far_pct,
        "n_sub_windows": int(n_sub),
        "pair_scope": scope,
    }


def _refit_export_weights(
    model_name: str,
    X_all_raw: np.ndarray,
    seq_all: np.ndarray,
    y_all: np.ndarray,
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    cell_size_m: float,
    epochs: int,
    seed: int,
) -> Dict[str, np.ndarray]:

    out: Dict[str, np.ndarray] = {}
    if model_name == "ridge":
        mu = np.mean(X_all_raw, axis=0).astype(np.float32)
        sd = np.maximum(np.std(X_all_raw, axis=0), 1e-3).astype(np.float32)
        reg = Ridge(alpha=25.0).fit((X_all_raw - mu) / sd, y_all)
        out["norm_mean"] = mu
        out["norm_std"] = sd
        out["W"] = reg.coef_.T.astype(np.float32)
        out["b"] = reg.intercept_.astype(np.float32)
    elif model_name == "mlp_huber":
        mu = np.mean(X_all_raw, axis=0).astype(np.float32)
        sd = np.maximum(np.std(X_all_raw, axis=0), 1e-3).astype(np.float32)
        params = train_mlp_huber((X_all_raw - mu) / sd, y_all, epochs=epochs, seed=seed)
        out["norm_mean"] = mu
        out["norm_std"] = sd
        out.update(params)
    elif model_name == "heatmap_mlp":
        mu = np.mean(X_all_raw, axis=0).astype(np.float32)
        sd = np.maximum(np.std(X_all_raw, axis=0), 1e-3).astype(np.float32)
        params = train_heatmap_mlp((X_all_raw - mu) / sd, y_all, grid_x, grid_y, cell_size_m, epochs=epochs, seed=seed)
        out["norm_mean"] = mu
        out["norm_std"] = sd
        out.update(params)
    elif model_name == "cnn1d":
        s_mu = np.mean(seq_all, axis=(0, 1)).astype(np.float32)
        s_sd = np.maximum(np.std(seq_all, axis=(0, 1)), 1e-3).astype(np.float32)
        params = train_cnn1d_heatmap(
            (seq_all - s_mu[None, None, :]) / s_sd[None, None, :],
            y_all,
            grid_x,
            grid_y,
            cell_size_m,
            epochs=max(40, epochs // 2),
            seed=seed,
        )
        out["norm_mean"] = s_mu
        out["norm_std"] = s_sd
        out.update(params)
    else:
        raise ValueError(f"Unsupported exportable model: {model_name}")
    return out


def run_paired_link_comparison(
    ds: WindowDataset,
    folds: List[Tuple[np.ndarray, np.ndarray, str]],
    grid_x: np.ndarray,
    grid_y: np.ndarray,
    grid_rows: int,
    grid_cols: int,
    cell_size_m: float,
    epochs: int,
    seed: int,
    dual_oof_hm_probs: Optional[np.ndarray] = None,
    dual_hm_metrics: Optional[Dict[str, float]] = None,
    dual_hmm_metrics: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:

    if ds.n_tx < 2:
        return {}

    link_names = list(ds.tx_links or [f"tx{i}" for i in range(ds.n_tx)])
    d_sum_per_tx = ds.X_summary.shape[1] // ds.n_tx
    occ_idx = np.where(ds.y_present == 1)[0]


    configs: List[Tuple[str, slice]] = [
        (link_names[k], slice(k * d_sum_per_tx, (k + 1) * d_sum_per_tx)) for k in range(ds.n_tx)
    ]
    configs.append(("both", slice(0, ds.X_summary.shape[1])))

    rows_out: List[Dict[str, Any]] = []
    by_link: Dict[str, Dict[str, Any]] = {}

    for cfg_idx, (cfg_name, f_slice) in enumerate(configs):
        X_cfg = ds.X_summary[:, f_slice]
        alias_info = compute_far_pair_aliasing(
            X_cfg[occ_idx], ds.y_xy[occ_idx], ds.t_center[occ_idx], ds.session_id[occ_idx]
        )

        if cfg_name == "both" and dual_oof_hm_probs is not None and dual_hm_metrics is not None and dual_hmm_metrics is not None:
            hm_probs_all = dual_oof_hm_probs
            hm_m = dual_hm_metrics
            hmm_m = dual_hmm_metrics
        else:
            oof_probs: List[np.ndarray] = []
            oof_true: List[np.ndarray] = []
            oof_t: List[np.ndarray] = []
            oof_sid: List[np.ndarray] = []
            for f_idx, (tr_idx, te_idx, _) in enumerate(folds):
                X_tr_r, y_tr = X_cfg[tr_idx], ds.y_xy[tr_idx]
                X_te_r, y_te = X_cfg[te_idx], ds.y_xy[te_idx]
                mu = np.mean(X_tr_r, axis=0).astype(np.float32)
                sd = np.maximum(np.std(X_tr_r, axis=0), 1e-3).astype(np.float32)
                hm_p = train_heatmap_mlp(
                    (X_tr_r - mu) / sd,
                    y_tr,
                    grid_x,
                    grid_y,
                    cell_size_m,
                    epochs=epochs,
                    seed=seed + 1 + f_idx * 10 + cfg_idx * 1000,
                )
                logits, _ = _mlp_forward((X_te_r - mu) / sd, hm_p)
                oof_probs.append(_softmax(logits).astype(np.float32))
                oof_true.append(y_te)
                oof_t.append(ds.t_center[te_idx])
                oof_sid.append(ds.session_id[te_idx])

            hm_probs_all = np.vstack(oof_probs)
            y_eval = np.vstack(oof_true)
            t_eval = np.concatenate(oof_t)
            sid_eval = np.concatenate(oof_sid)
            pred_ev = np.stack([hm_probs_all @ grid_x, hm_probs_all @ grid_y], axis=1).astype(np.float32)
            pred_hmm = decode_heatmap_sequence_hmm(hm_probs_all, grid_x, grid_y, t_eval, sid_eval)
            hm_m = compute_error_metrics(pred_ev, y_eval)
            hmm_m = compute_error_metrics(pred_hmm, y_eval)

        mm_info = compute_multimodal_rate(hm_probs_all, grid_x, grid_y, grid_rows, grid_cols)
        by_link[cfg_name] = {
            "heatmap_mlp": hm_m,
            "heatmap_mlp+HMM": hmm_m,
            "multimodal_pct": mm_info["multimodal_pct"],
            "median_peak_sep_m": mm_info["median_peak_sep_m"],
            "far_aliasing_pct": alias_info["far_aliasing_pct"],
            "nn_far_err_pct": alias_info["nn_far_err_pct"],
            "pair_scope": alias_info["pair_scope"],
            "n_eval": int(hm_m["n"]),
        }
        rows_out.append(
            {
                "links": cfg_name,
                "model": "heatmap_mlp",
                "mean_m": hm_m["mean_m"],
                "median_m": hm_m["median_m"],
                "p90_m": hm_m["p90_m"],
                "multimodal_pct": mm_info["multimodal_pct"],
                "far_aliasing_pct": alias_info["far_aliasing_pct"],
                "n": int(hm_m["n"]),
            }
        )
        rows_out.append(
            {
                "links": cfg_name,
                "model": "heatmap_mlp+HMM",
                "mean_m": hmm_m["mean_m"],
                "median_m": hmm_m["median_m"],
                "p90_m": hmm_m["p90_m"],
                "multimodal_pct": mm_info["multimodal_pct"],
                "far_aliasing_pct": alias_info["far_aliasing_pct"],
                "n": int(hmm_m["n"]),
            }
        )

    print("\n=== Single vs Dual Link Comparison (Paired Windows, Held-Out) ===")
    print(
        f"{'Links':8s} | {'Model':15s} | {'Mean (m)':>8s} | {'Med (m)':>8s} | {'P90 (m)':>8s} | "
        f"{'Multimodal %':>12s} | {'Far Alias %':>11s} | {'N_win':>6s}"
    )
    print("-" * 94)
    for r in rows_out:
        fa_str = f"{r['far_aliasing_pct']:10.1f}%" if math.isfinite(r["far_aliasing_pct"]) else f"{'n/a':>11s}"
        print(
            f"{r['links']:8s} | {r['model']:15s} | {r['mean_m']:8.3f} | {r['median_m']:8.3f} | "
            f"{r['p90_m']:8.3f} | {r['multimodal_pct']:11.1f}% | {fa_str} | {r['n']:6d}"
        )


    single_keys = [k for k in by_link if k != "both"]
    if single_keys and "both" in by_link:
        best_single = min(single_keys, key=lambda k: by_link[k]["heatmap_mlp+HMM"]["median_m"])
        bs = by_link[best_single]
        du = by_link["both"]
        d_med = du["heatmap_mlp+HMM"]["median_m"] - bs["heatmap_mlp+HMM"]["median_m"]
        d_p90 = du["heatmap_mlp+HMM"]["p90_m"] - bs["heatmap_mlp+HMM"]["p90_m"]
        d_mm = du["multimodal_pct"] - bs["multimodal_pct"]
        d_fa = du["far_aliasing_pct"] - bs["far_aliasing_pct"]
        fa_delta_txt = f", far_alias {d_fa:+.1f} pp" if (math.isfinite(d_fa)) else ""
        print(
            f"[DELTA both vs best single '{best_single}' (+HMM)]: "
            f"med {d_med:+.3f} m, P90 {d_p90:+.3f} m, multimodal {d_mm:+.1f} pp{fa_delta_txt}"
        )

    return {"rows": rows_out, "by_link": by_link}


def _fit_presence_head(
    X_sum: np.ndarray,
    motion_feat: np.ndarray,
    y_present: np.ndarray,
) -> Optional[Dict[str, np.ndarray]]:

    if len(set(int(v) for v in y_present)) < 2:
        return None
    Xp = np.hstack([X_sum, motion_feat]).astype(np.float32)
    p_mean = np.mean(Xp, axis=0).astype(np.float32)
    p_std = np.maximum(np.std(Xp, axis=0), 1e-3).astype(np.float32)
    Xpn = (Xp - p_mean) / p_std
    clf = LogisticRegression(C=0.5, max_iter=500, class_weight="balanced")
    clf.fit(Xpn, y_present)
    return {
        "pres_mean": p_mean,
        "pres_std": p_std,
        "pres_W": clf.coef_.T.astype(np.float32),
        "pres_b": clf.intercept_.astype(np.float32),
    }


def plot_evaluation_figures(
    out_dir: Path,
    all_errors: Dict[str, np.ndarray],
    best_name: str,
    best_pred: np.ndarray,
    true_xy: np.ndarray,
    room_w: float,
    room_d: float,
    split_label: str,
) -> Tuple[Path, Path]:

    out_dir.mkdir(parents=True, exist_ok=True)
    cdf_path = out_dir / "eval_cdf.png"
    scatter_path = out_dir / "eval_scatter.png"


    fig, ax = plt.subplots(figsize=(7.4, 4.6), dpi=150)
    palette = {
        "old_4zone": "#94a3b8",
        "knn": "#64748b",
        "ridge": "#0284c7",
        "mlp_huber": "#d97706",
        "heatmap_mlp": "#059669",
        "heatmap_mlp+HMM": "#047857",
        "cnn1d": "#7c3aed",
        "cnn1d+HMM": "#5b21b6",
    }
    for name, errs in all_errors.items():
        s = np.sort(errs)
        y = np.linspace(0.0, 1.0, len(s))
        lw = 2.4 if name == best_name else 1.5
        ls = "--" if name == "old_4zone" else "-"
        ax.plot(
            s,
            y,
            label=f"{name} (med={np.median(s):.2f}m, p90={np.percentile(s, 90):.2f}m)",
            color=palette.get(name, "#334155"),
            linewidth=lw,
            linestyle=ls,
        )
    ax.axhline(0.5, color="#cbd5e1", linestyle=":", linewidth=1)
    ax.axhline(0.9, color="#cbd5e1", linestyle=":", linewidth=1)
    ax.set_xlabel("Localization Error (meters)")
    ax.set_ylabel("Cumulative Probability (CDF)")
    ax.set_title(f"Wi-Fi CSI Position Localization Error CDF ({split_label})")
    ax.set_xlim(left=0.0)
    ax.set_ylim(0.0, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.92)
    fig.tight_layout()
    fig.savefig(cdf_path)
    plt.close(fig)


    fig, ax = plt.subplots(figsize=(7.2, 5.4), dpi=150)
    errs = np.linalg.norm(best_pred - true_xy, axis=1)

    stride_vis = max(1, len(true_xy) // 300)
    for i in range(0, len(true_xy), stride_vis):
        ax.plot(
            [true_xy[i, 0], best_pred[i, 0]],
            [true_xy[i, 1], best_pred[i, 1]],
            color="#94a3b8",
            alpha=0.32,
            linewidth=0.8,
            zorder=1,
        )
    ax.scatter(
        true_xy[::stride_vis, 0],
        true_xy[::stride_vis, 1],
        s=22,
        c="#0f172a",
        alpha=0.55,
        label="Camera ground truth",
        zorder=2,
    )
    sc = ax.scatter(
        best_pred[::stride_vis, 0],
        best_pred[::stride_vis, 1],
        s=26,
        c=errs[::stride_vis],
        cmap="viridis_r",
        vmin=0.0,
        vmax=max(0.5, float(np.percentile(errs, 95))),
        alpha=0.88,
        label=f"{best_name} prediction",
        zorder=3,
    )
    cbar = fig.colorbar(sc, ax=ax, shrink=0.85)
    cbar.set_label("Error (m)")
    ax.set_xlim(-0.1, room_w + 0.1)
    ax.set_ylim(room_d + 0.1, -0.1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Room X (meters)")
    ax.set_ylabel("Room Y (meters)")
    ax.set_title(
        f"Top-Down Predictions vs. Ground Truth — {best_name}\n"
        f"mean={np.mean(errs):.2f}m, median={np.median(errs):.2f}m, p90={np.percentile(errs, 90):.2f}m"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(scatter_path)
    plt.close(fig)
    return cdf_path, scatter_path


def run_training_pipeline(
    session_paths: Sequence[Path],
    out_dir: Path,
    model_out: Path,
    window_s: float = DEFAULT_WINDOW_S,
    stride_s: float = DEFAULT_STRIDE_S,
    cell_size_m: float = DEFAULT_CELL_SIZE_M,
    use_std: bool = True,
    with_cnn: bool = False,
    select_model: str = "auto",
    epochs: int = 85,
    guard_gap_s: float = 2.0,
    seed: int = 42,
    feature_mode: str = DEFAULT_FEATURE_MODE,
    allow_mixed_calibrations: bool = False,
    quality_filters: bool = True,
    links: str = "both",
    compare_links: Optional[bool] = None,
) -> Dict[str, Any]:

    ds = load_sessions_to_windows(
        session_paths=session_paths,
        window_s=window_s,
        stride_s=stride_s,
        use_std=use_std,
        feature_mode=feature_mode,
        allow_mixed_calibrations=allow_mixed_calibrations,
        quality_filters=quality_filters,
        links=links,
    )

    n_occ = int(np.sum(ds.y_present == 1))
    n_emp = int(np.sum(ds.y_present == 0))
    split_mode, folds = make_leakage_free_splits(ds, present_only=True, guard_gap_s=guard_gap_s)
    grid_x, grid_y, grid_cols, grid_rows = build_floor_grid(ds.room_w, ds.room_d, cell_size_m)

    links_str = ",".join(ds.tx_links or [])
    tx_tag = f"links={links_str or links} n_tx={ds.n_tx}" + (f" ({', '.join(ds.tx_macs)})" if ds.tx_macs else "")
    print(
        f"[DATA] Loaded {len(session_paths)} session(s): {n_occ} occupied windows, "
        f"{n_emp} empty-room windows | room={ds.room_w:.2f}x{ds.room_d:.2f}m | {tx_tag} | "
        f"features={ds.feature_mode} ({ds.X_summary.shape[1]}d) | "
        f"grid={grid_cols}x{grid_rows} ({len(grid_x)} cells, {cell_size_m*100:.0f}cm)"
    )
    print(f"[SPLIT] Mode: {split_mode} ({len(folds)} fold(s)) — zero adjacent-frame leakage")

    model_names = ["old_4zone", "knn", "ridge", "mlp_huber", "heatmap_mlp"]
    if with_cnn:
        model_names.append("cnn1d")

    oof_preds: Dict[str, List[np.ndarray]] = {m: [] for m in model_names}
    oof_hm_probs: List[np.ndarray] = []
    oof_cnn_probs: List[np.ndarray] = []
    oof_true: List[np.ndarray] = []
    oof_t: List[np.ndarray] = []
    oof_sid: List[np.ndarray] = []

    for f_idx, (tr_idx, te_idx, fold_label) in enumerate(folds):
        X_tr_raw, y_tr = ds.X_summary[tr_idx], ds.y_xy[tr_idx]
        X_te_raw, y_te = ds.X_summary[te_idx], ds.y_xy[te_idx]


        mu = np.mean(X_tr_raw, axis=0).astype(np.float32)
        sd = np.maximum(np.std(X_tr_raw, axis=0), 1e-3).astype(np.float32)
        X_tr = (X_tr_raw - mu) / sd
        X_te = (X_te_raw - mu) / sd

        oof_true.append(y_te)
        oof_t.append(ds.t_center[te_idx])
        oof_sid.append(ds.session_id[te_idx])


        oof_preds["old_4zone"].append(eval_old_4zone_baseline(X_tr, y_tr, X_te, ds.room_w, ds.room_d))


        k_eff = min(11, max(3, len(X_tr) // 10))
        knn = KNeighborsRegressor(n_neighbors=k_eff, weights="distance")
        knn.fit(X_tr, y_tr)
        oof_preds["knn"].append(knn.predict(X_te).astype(np.float32))


        ridge = Ridge(alpha=25.0)
        ridge.fit(X_tr, y_tr)
        oof_preds["ridge"].append(
            np.column_stack(
                [
                    np.clip(ridge.predict(X_te)[:, 0], 0.0, ds.room_w),
                    np.clip(ridge.predict(X_te)[:, 1], 0.0, ds.room_d),
                ]
            ).astype(np.float32)
        )


        mlp_p = train_mlp_huber(X_tr, y_tr, epochs=epochs, seed=seed + f_idx * 10)
        mlp_out, _ = _mlp_forward(X_te, mlp_p)
        oof_preds["mlp_huber"].append(
            np.column_stack(
                [np.clip(mlp_out[:, 0], 0.0, ds.room_w), np.clip(mlp_out[:, 1], 0.0, ds.room_d)]
            ).astype(np.float32)
        )


        hm_p = train_heatmap_mlp(X_tr, y_tr, grid_x, grid_y, cell_size_m, epochs=epochs, seed=seed + 1 + f_idx * 10)
        hm_logits, _ = _mlp_forward(X_te, hm_p)
        hm_probs = _softmax(hm_logits)
        oof_preds["heatmap_mlp"].append(np.stack([hm_probs @ grid_x, hm_probs @ grid_y], axis=1).astype(np.float32))
        oof_hm_probs.append(hm_probs.astype(np.float32))


        if with_cnn:
            seq_tr_raw = ds.X_seq[tr_idx]
            seq_te_raw = ds.X_seq[te_idx]
            s_mu = np.mean(seq_tr_raw, axis=(0, 1)).astype(np.float32)
            s_sd = np.maximum(np.std(seq_tr_raw, axis=(0, 1)), 1e-3).astype(np.float32)
            seq_tr = (seq_tr_raw - s_mu[None, None, :]) / s_sd[None, None, :]
            cnn_p = train_cnn1d_heatmap(
                seq_tr, y_tr, grid_x, grid_y, cell_size_m, epochs=max(35, epochs // 2), seed=seed + 2 + f_idx * 10
            )
            cnn_pack = dict(cnn_p)
            cnn_pack["norm_mean"] = s_mu
            cnn_pack["norm_std"] = s_sd
            cnn_pack["meta_json"] = np.array(
                json.dumps({"model_type": "cnn1d", "room_width_m": ds.room_w, "room_depth_m": ds.room_d, "has_presence_head": False})
            )
            cnn_res = predict_from_npz_dict(cnn_pack, X_te_raw, X_seq=seq_te_raw)
            oof_preds["cnn1d"].append(cnn_res["xy"])
            oof_cnn_probs.append(cnn_res["heatmap"])

        print(f"  Fold {f_idx + 1}/{len(folds)} ({fold_label}): train={len(tr_idx)}, test={len(te_idx)}")

    y_eval = np.vstack(oof_true)
    t_eval = np.concatenate(oof_t)
    sid_eval = np.concatenate(oof_sid)
    metrics_by_model: Dict[str, Dict[str, float]] = {}
    errors_by_model: Dict[str, np.ndarray] = {}


    hmm_preds: Dict[str, np.ndarray] = {}
    hmm_metrics: Dict[str, Dict[str, float]] = {}
    if oof_hm_probs:
        hm_hmm_xy = decode_heatmap_sequence_hmm(np.vstack(oof_hm_probs), grid_x, grid_y, t_eval, sid_eval)
        hmm_preds["heatmap_mlp"] = hm_hmm_xy
        hmm_metrics["heatmap_mlp+HMM"] = compute_error_metrics(hm_hmm_xy, y_eval)
    if with_cnn and oof_cnn_probs:
        cnn_hmm_xy = decode_heatmap_sequence_hmm(np.vstack(oof_cnn_probs), grid_x, grid_y, t_eval, sid_eval)
        hmm_preds["cnn1d"] = cnn_hmm_xy
        hmm_metrics["cnn1d+HMM"] = compute_error_metrics(cnn_hmm_xy, y_eval)

    print("\n=== Held-Out Localization Results ===")
    print(f"{'Model':17s} | {'Mean (m)':>9s} | {'Median (m)':>10s} | {'P90 (m)':>9s} | {'P95 (m)':>9s}")
    print("-" * 66)
    for name in model_names:
        pred = np.vstack(oof_preds[name])
        m = compute_error_metrics(pred, y_eval)
        metrics_by_model[name] = m
        errors_by_model[name] = np.linalg.norm(pred - y_eval, axis=1)
        print(f"{name:17s} | {m['mean_m']:9.3f} | {m['median_m']:10.3f} | {m['p90_m']:9.3f} | {m['p95_m']:9.3f}")
    for hname, hm_m in hmm_metrics.items():
        base_m = hname.split("+")[0]
        errors_by_model[hname] = np.linalg.norm(hmm_preds[base_m] - y_eval, axis=1)
        print(f"{hname:17s} | {hm_m['mean_m']:9.3f} | {hm_m['median_m']:10.3f} | {hm_m['p90_m']:9.3f} | {hm_m['p95_m']:9.3f}")


    occ_idx_all = np.where(ds.y_present == 1)[0]
    alias_diag = compute_far_pair_aliasing(
        ds.X_summary[occ_idx_all], ds.y_xy[occ_idx_all], ds.t_center[occ_idx_all], ds.session_id[occ_idx_all]
    )
    mm_diag = (
        compute_multimodal_rate(np.vstack(oof_hm_probs), grid_x, grid_y, grid_rows, grid_cols)
        if oof_hm_probs
        else {"multimodal_pct": float("nan"), "n_multimodal": 0, "median_peak_sep_m": float("nan")}
    )
    fa_s = f"{alias_diag['far_aliasing_pct']:.1f}%" if math.isfinite(alias_diag["far_aliasing_pct"]) else "n/a"
    print(
        f"[GEOMETRY] Multimodal heatmaps (>=2 peaks @25%, >=1m): {mm_diag['multimodal_pct']:.1f}% | "
        f"Far-pair (>1.5m) aliasing: {fa_s} ({alias_diag['pair_scope']})"
    )

    do_compare = (ds.n_tx >= 2) if compare_links is None else bool(compare_links and ds.n_tx >= 2)
    link_comparison: Dict[str, Any] = {}
    if do_compare:
        link_comparison = run_paired_link_comparison(
            ds=ds,
            folds=folds,
            grid_x=grid_x,
            grid_y=grid_y,
            grid_rows=grid_rows,
            grid_cols=grid_cols,
            cell_size_m=cell_size_m,
            epochs=epochs,
            seed=seed,
            dual_oof_hm_probs=np.vstack(oof_hm_probs) if oof_hm_probs else None,
            dual_hm_metrics=metrics_by_model.get("heatmap_mlp"),
            dual_hmm_metrics=hmm_metrics.get("heatmap_mlp+HMM"),
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "link_comparison.json").write_text(
            json.dumps(link_comparison, indent=2), encoding="utf-8"
        )


    presence_acc: Optional[float] = None
    if n_emp >= 5 and n_occ >= 5:
        emp_idx = np.where(ds.y_present == 0)[0]
        emp_sids = sorted(set(int(s) for s in ds.session_id[emp_idx]))
        if len(emp_sids) >= 2:
            emp_folds = [
                (emp_idx[ds.session_id[emp_idx] != sid], emp_idx[ds.session_id[emp_idx] == sid])
                for sid in emp_sids
            ]
        else:
            e_sorted = emp_idx[np.argsort(ds.t_center[emp_idx])]
            e_cut = max(3, int(round(len(e_sorted) * 0.70)))
            t_cut = float(ds.t_center[e_sorted[e_cut - 1]])
            e_te = e_sorted[ds.t_center[e_sorted] >= (t_cut + guard_gap_s)]
            if len(e_te) == 0:
                e_te = e_sorted[ds.t_center[e_sorted] >= (t_cut + ds.window_s)]
            emp_folds = [(e_sorted[:e_cut], e_te)]

        pres_preds_all: List[np.ndarray] = []
        pres_true_all: List[np.ndarray] = []
        for f_i, (occ_tr, occ_te, _) in enumerate(folds):
            e_tr, e_te = emp_folds[f_i % len(emp_folds)]
            if len(e_tr) == 0 or len(e_te) == 0:
                continue
            tr_i = np.concatenate([occ_tr, e_tr])
            te_i = np.concatenate([occ_te, e_te])
            ph = _fit_presence_head(ds.X_summary[tr_i], ds.motion_feat[tr_i], ds.y_present[tr_i])
            if ph is None:
                continue
            Xp_te = np.hstack([ds.X_summary[te_i], ds.motion_feat[te_i]]).astype(np.float32)
            Xpn = (Xp_te - ph["pres_mean"]) / ph["pres_std"]
            z = np.clip(Xpn @ ph["pres_W"] + ph["pres_b"], -30.0, 30.0)
            probs = (1.0 / (1.0 + np.exp(-z))).ravel()
            pres_preds_all.append((probs >= 0.5).astype(np.int32))
            pres_true_all.append(ds.y_present[te_i])
        if pres_preds_all:
            pt = np.concatenate(pres_true_all)
            pp = np.concatenate(pres_preds_all)
            occ_acc = float(np.mean(pp[pt == 1] == 1)) if np.any(pt == 1) else 0.0
            emp_acc = float(np.mean(pp[pt == 0] == 0)) if np.any(pt == 0) else 0.0
            presence_acc = 0.5 * (occ_acc + emp_acc)
            print(
                f"\n[PRESENCE] Held-out balanced accuracy: {presence_acc * 100.0:.2f}% "
                f"(occupied={occ_acc * 100.0:.1f}%, empty={emp_acc * 100.0:.1f}%)"
            )


    exportable = [m for m in ("heatmap_mlp", "mlp_huber", "cnn1d", "ridge") if m in metrics_by_model]
    if select_model != "auto" and select_model in exportable:
        best_name = select_model
    else:
        best_name = min(exportable, key=lambda m: (metrics_by_model[m]["median_m"], metrics_by_model[m]["p90_m"]))

    print(f"\n[EXPORT] Selected best exportable model: '{best_name}' (median={metrics_by_model[best_name]['median_m']:.3f} m)")


    best_eval_pred = hmm_preds[best_name] if best_name in hmm_preds else np.vstack(oof_preds[best_name])
    best_plot_label = f"{best_name}+HMM" if best_name in hmm_preds else best_name
    cdf_path, scatter_path = plot_evaluation_figures(
        out_dir=out_dir,
        all_errors=errors_by_model,
        best_name=best_plot_label,
        best_pred=best_eval_pred,
        true_xy=y_eval,
        room_w=ds.room_w,
        room_d=ds.room_d,
        split_label=split_mode,
    )
    print(f"[PLOTS] Saved {cdf_path} and {scatter_path}")


    occ_idx = np.where(ds.y_present == 1)[0]
    X_all_raw = ds.X_summary[occ_idx]
    y_all = ds.y_xy[occ_idx]
    pres_head = _fit_presence_head(ds.X_summary, ds.motion_feat, ds.y_present)


    floor_map = compute_floor_map_and_obstacles(session_paths, ds.room_w, ds.room_d, cell_size_m=0.30)
    obs_total_area = sum(float(o.get("area_m2", 0.0)) for o in floor_map["obstacles"])
    print(
        f"[FLOOR MAP] Walked {floor_map['walkable_pct']:.1f}% of {ds.room_w:.2f}x{ds.room_d:.2f} m "
        f"({floor_map['cols']}x{floor_map['rows']} cells) -> inferred {len(floor_map['obstacles'])} "
        f"unwalked obstacle zone(s) ({obs_total_area:.2f} m²)"
    )


    device_layout = None
    try:
        sys.path.insert(0, str(PROJECT_ROOT))
        import csi_server as _cs_dev

        device_layout = _cs_dev.estimate_device_layout_from_sessions(
            session_paths, room_w=ds.room_w, room_d=ds.room_d, calib_hash=ds.calibration_hash
        )
        if device_layout is not None:
            devs = device_layout.get("devices", {})
            rx_d = devs.get("rx", {})
            p_d = devs.get("pico", {})
            e_d = devs.get("esp32", {})
            print(
                f"[DEVICES] Auto-placed via {device_layout['n_tx_used']}-TX Fresnel tomography "
                f"(conf={device_layout['confidence']:.2f}, disamb={device_layout['rx_disambiguated']}): "
                f"RX=({rx_d.get('x')},{rx_d.get('y')})m, Pico=({p_d.get('x')},{p_d.get('y')})m, "
                f"ESP32=({e_d.get('x')},{e_d.get('y')})m"
            )
    except Exception as _dev_exc:
        print(f"[DEVICES] Skipping auto device placement: {_dev_exc}")

    all_metrics_out = dict(metrics_by_model)
    all_metrics_out.update(hmm_metrics)
    tx_links_list = list(ds.tx_links or [f"tx{i}" for i in range(ds.n_tx)])


    primary_weights = _refit_export_weights(
        model_name=best_name,
        X_all_raw=X_all_raw,
        seq_all=ds.X_seq[occ_idx],
        y_all=y_all,
        grid_x=grid_x,
        grid_y=grid_y,
        cell_size_m=cell_size_m,
        epochs=epochs,
        seed=seed + 100,
    )


    fallback_meta: Dict[str, Any] = {}
    fallback_arrays: Dict[str, np.ndarray] = {}
    if ds.n_tx >= 2:
        d_sum_k = ds.X_summary.shape[1] // ds.n_tx
        d_seq_k = ds.X_seq.shape[2] // ds.n_tx
        d_mot_k = ds.motion_feat.shape[1] // ds.n_tx
        for k, lid_fb in enumerate(tx_links_list[: ds.n_tx]):
            Xk_all = ds.X_summary[:, k * d_sum_k : (k + 1) * d_sum_k]
            Seqk_all = ds.X_seq[:, :, k * d_seq_k : (k + 1) * d_seq_k]
            Motk_all = ds.motion_feat[:, k * d_mot_k : (k + 1) * d_mot_k]
            fb_w = _refit_export_weights(
                model_name=best_name,
                X_all_raw=Xk_all[occ_idx],
                seq_all=Seqk_all[occ_idx],
                y_all=y_all,
                grid_x=grid_x,
                grid_y=grid_y,
                cell_size_m=cell_size_m,
                epochs=epochs,
                seed=seed + 200 + k * 37,
            )
            fb_pres = _fit_presence_head(Xk_all, Motk_all, ds.y_present)
            if fb_pres is not None:
                fb_w.update(fb_pres)
            prefix = f"fb_{lid_fb}__"
            for wk, wv in fb_w.items():
                if wk in ("grid_x", "grid_y"):
                    continue
                fallback_arrays[prefix + wk] = wv
            fallback_meta[lid_fb] = {
                "model_type": best_name,
                "has_presence_head": fb_pres is not None,
                "slot": k,
                "mac": (ds.tx_macs[k] if ds.tx_macs and k < len(ds.tx_macs) else lid_fb),
            }
        print(f"[FALLBACK] Embedded single-link fallback models inside {model_out.name}: {', '.join(fallback_meta.keys())}")

    meta_out: Dict[str, Any] = {
        "version": 4 if ds.n_tx > 1 else 2,
        "model_type": best_name,
        "feature_mode": ds.feature_mode,
        "n_tx": ds.n_tx,
        "tx_macs": ds.tx_macs or [],
        "tx_links": tx_links_list,
        "fallback_models": fallback_meta,
        "calibration_hash": ds.calibration_hash,
        "sessions": ds.session_names,
        "qc_stats": ds.qc_stats,
        "room_width_m": round(ds.room_w, 4),
        "room_depth_m": round(ds.room_d, 4),
        "window_s": round(ds.window_s, 3),
        "use_std": ds.use_std,
        "cnn_steps": ds.cnn_steps,
        "keep_subcarriers": list(KEEP_SUBCARRIER_INDICES),
        "cell_size_m": round(cell_size_m, 4),
        "grid_cols": grid_cols,
        "grid_rows": grid_rows,
        "floor_map": floor_map,
        "device_layout": device_layout,
        "hmm": {
            "enabled": best_name in ("heatmap_mlp", "cnn1d"),
            "sigma_mps": DEFAULT_HMM_SIGMA_MPS,
            "peak_radius_m": DEFAULT_HMM_PEAK_RADIUS_M,
            "uniform_floor": DEFAULT_HMM_UNIFORM_FLOOR,
            "temp_min": DEFAULT_HMM_TEMP_MIN,
            "hold_conf": DEFAULT_HMM_HOLD_CONF,
        },
        "has_presence_head": pres_head is not None,
        "presence_acc": round(presence_acc, 4) if presence_acc is not None else None,
        "split_mode": split_mode,
        "metrics": metrics_by_model[best_name],
        "hmm_metrics": hmm_metrics.get(f"{best_name}+HMM"),
        "all_metrics": all_metrics_out,
        "multimodal_pct": round(mm_diag["multimodal_pct"], 2) if math.isfinite(mm_diag["multimodal_pct"]) else None,
        "far_aliasing_pct": round(alias_diag["far_aliasing_pct"], 2) if math.isfinite(alias_diag["far_aliasing_pct"]) else None,
        "trained_at": round(time.time(), 2),
    }

    export_dict: Dict[str, Any] = {"meta_json": np.array(json.dumps(meta_out))}
    export_dict.update(primary_weights)
    export_dict.update(fallback_arrays)
    if pres_head is not None:
        export_dict.update(pres_head)

    export_model_npz(model_out, export_dict)
    print(f"[SAVED] Plain-NumPy model exported to {model_out} ({model_out.stat().st_size / 1024.0:.1f} KB)")

    return {
        "best_model": best_name,
        "split_mode": split_mode,
        "metrics": metrics_by_model,
        "hmm_metrics": hmm_metrics,
        "multimodal_pct": mm_diag["multimodal_pct"],
        "far_aliasing_pct": alias_diag["far_aliasing_pct"],
        "link_comparison": link_comparison,
        "presence_acc": presence_acc,
        "model_path": str(model_out),
        "cdf_plot": str(cdf_path),
        "scatter_plot": str(scatter_path),
    }


def generate_simulated_sessions(
    out_dir: Path,
    n_walk_sessions: int = 3,
    walk_duration_s: float = 35.0,
    empty_duration_s: float = 15.0,
    csi_hz: float = 50.0,
    lbl_hz: float = 30.0,
    n_tx: int = 1,
) -> List[Path]:

    sys.path.insert(0, str(PROJECT_ROOT))
    import csi_server as cs

    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[Path] = []
    n_tx_eff = max(1, min(2, int(n_tx)))
    tx_macs_sim = ["88:a2:9e:ec:4c:40", "aa:bb:cc:dd:ee:02"][:n_tx_eff]

    def _sim_one(name: str, dur_s: float, empty: bool, seed: int) -> Path:
        walker = cs.SimRoomWalker(seed=seed, tx_pos=(0.25, 1.50))
        walker_tx2 = cs.SimRoomWalker(seed=seed + 500, tx_pos=(2.00, 0.20)) if n_tx_eff >= 2 else None

        walker.wp_idx = seed % len(walker.waypoints)
        walker.x, walker.y, _ = walker.waypoints[walker.wp_idx]
        walker.walk_speed = 0.70 + 0.12 * (seed % 3)

        n_steps = int(dur_s * csi_hz)
        dt_csi = 1.0 / csi_hz
        dt_lbl = 1.0 / lbl_hz
        csi_t_l: List[float] = []
        csi_amp_l: List[np.ndarray] = []
        csi_phase_l: List[np.ndarray] = []
        csi_rssi_l: List[int] = []
        csi_motion_l: List[float] = []
        csi_tx_id_l: List[int] = []

        lbl_t_l: List[float] = []
        lbl_x_l: List[float] = []
        lbl_y_l: List[float] = []
        lbl_c_l: List[float] = []
        lbl_v_l: List[bool] = []

        t_now = 1000.0 + seed * 100.0
        next_lbl_t = t_now
        prev_amp: List[Optional[np.ndarray]] = [None, None]

        for i in range(n_steps):
            if empty:
                px, py, spd = None, None, 0.0
            else:
                px, py, spd = walker.step_position(dt_csi, t_now)


            raw_c, rssi = walker.synthesize_csi(px, py, spd)
            shifted = np.fft.fftshift(raw_c)
            active = shifted[cs.ACTIVE_INDICES]
            amp_raw = np.abs(active).astype(np.float32)
            amp_norm = amp_raw / max(1e-6, float(np.linalg.norm(amp_raw)))
            ph_san = cs.extract_sanitized_phase(active)
            mot = float(np.linalg.norm(amp_norm - prev_amp[0]) * 45.0) if prev_amp[0] is not None else 0.8
            prev_amp[0] = amp_norm

            csi_t_l.append(t_now)
            csi_amp_l.append(amp_norm)
            csi_phase_l.append(ph_san)
            csi_rssi_l.append(rssi)
            csi_motion_l.append(mot)
            csi_tx_id_l.append(0)


            if walker_tx2 is not None:
                raw_c2, rssi2 = walker_tx2.synthesize_csi(px, py, spd)
                shifted2 = np.fft.fftshift(raw_c2)
                active2 = shifted2[cs.ACTIVE_INDICES]
                amp_raw2 = np.abs(active2).astype(np.float32)
                amp_norm2 = amp_raw2 / max(1e-6, float(np.linalg.norm(amp_raw2)))
                ph_san2 = cs.extract_sanitized_phase(active2)
                mot2 = float(np.linalg.norm(amp_norm2 - prev_amp[1]) * 45.0) if prev_amp[1] is not None else 0.8
                prev_amp[1] = amp_norm2

                csi_t_l.append(t_now + 0.5 * dt_csi)
                csi_amp_l.append(amp_norm2)
                csi_phase_l.append(ph_san2)
                csi_rssi_l.append(rssi2)
                csi_motion_l.append(mot2)
                csi_tx_id_l.append(1)

            if t_now >= next_lbl_t:
                next_lbl_t += dt_lbl
                lbl_t_l.append(t_now)
                if empty or px is None or py is None or float(walker.rng.random()) < 0.03:
                    lbl_x_l.append(float("nan"))
                    lbl_y_l.append(float("nan"))
                    lbl_c_l.append(0.0)
                    lbl_v_l.append(False)
                else:
                    lbl_x_l.append(max(0.0, min(walker.ROOM_W, px + float(walker.rng.normal(0, 0.025)))))
                    lbl_y_l.append(max(0.0, min(walker.ROOM_D, py + float(walker.rng.normal(0, 0.025)))))
                    lbl_c_l.append(0.92)
                    lbl_v_l.append(True)
            t_now += dt_csi

        tx_links_sim = ["pico", "esp32"][:n_tx_eff]
        csi_t_arr = np.asarray(csi_t_l, dtype=np.float64)
        csi_amp_arr = np.asarray(csi_amp_l, dtype=np.float32)
        csi_phase_arr = np.asarray(csi_phase_l, dtype=np.float32)
        csi_rssi_arr = np.asarray(csi_rssi_l, dtype=np.int16)
        csi_motion_arr = np.asarray(csi_motion_l, dtype=np.float32)
        csi_tx_id_arr = np.asarray(csi_tx_id_l, dtype=np.int8)

        meta = {
            "version": 4 if n_tx_eff > 1 else 2,
            "session": name,
            "empty_room": empty,
            "room_width_m": walker.ROOM_W,
            "room_depth_m": walker.ROOM_D,
            "n_tx": n_tx_eff,
            "tx_macs": tx_macs_sim,
            "tx_links": tx_links_sim,
            "per_link_arrays": True,
            "duration_s": dur_s,
            "sim_mode": True,
        }
        save_dict: Dict[str, Any] = {
            "csi_t": csi_t_arr,
            "csi_amp": csi_amp_arr,
            "csi_phase": csi_phase_arr,
            "csi_rssi": csi_rssi_arr,
            "csi_motion": csi_motion_arr,
            "csi_tx_id": csi_tx_id_arr,
            "lbl_t": np.asarray(lbl_t_l, dtype=np.float64),
            "lbl_x": np.asarray(lbl_x_l, dtype=np.float32),
            "lbl_y": np.asarray(lbl_y_l, dtype=np.float32),
            "lbl_conf": np.asarray(lbl_c_l, dtype=np.float32),
            "lbl_valid": np.asarray(lbl_v_l, dtype=np.bool_),
            "meta_json": np.array(json.dumps(meta)),
        }
        for tid_k, lid_k in enumerate(tx_links_sim):
            m_k = csi_tx_id_arr == tid_k
            save_dict[f"link_{lid_k}_t"] = csi_t_arr[m_k]
            save_dict[f"link_{lid_k}_amp"] = csi_amp_arr[m_k]
            save_dict[f"link_{lid_k}_phase"] = csi_phase_arr[m_k]
            save_dict[f"link_{lid_k}_rssi"] = csi_rssi_arr[m_k]
            save_dict[f"link_{lid_k}_motion"] = csi_motion_arr[m_k]

        p = out_dir / f"{name}.npz"
        np.savez(p, **save_dict)
        return p

    for s in range(n_walk_sessions):
        paths.append(_sim_one(f"sim_walk_{s + 1:02d}", walk_duration_s, empty=False, seed=10 + s))
    paths.append(_sim_one("empty_room_01", empty_duration_s, empty=True, seed=99))
    return paths


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train continuous Wi-Fi CSI -> (x, y) localization + presence models and export model.npz"
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory with recorded .npz sessions")
    parser.add_argument("--sessions", type=Path, nargs="*", default=None, help="Explicit list of .npz session paths")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Directory for evaluation plots and reports")
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_OUT, help="Path for exported plain-NumPy model.npz")
    parser.add_argument("--window-s", type=float, default=DEFAULT_WINDOW_S, help="Sliding window length in seconds (default: 1.0)")
    parser.add_argument("--stride-s", type=float, default=DEFAULT_STRIDE_S, help="Sliding window stride in seconds (default: 0.1)")
    parser.add_argument("--cell-size", type=float, default=DEFAULT_CELL_SIZE_M, help="Heatmap grid cell size in meters (default: 0.35)")
    parser.add_argument(
        "--feature-mode",
        choices=(FEATURE_MODE_V2, FEATURE_MODE_V1),
        default=DEFAULT_FEATURE_MODE,
        help="Frame feature extractor (default: v2_52amp_48ph_rssi = 52 raw amp + 48 clean phase + RSSI)",
    )
    parser.add_argument(
        "--allow-mixed-calibrations",
        action="store_true",
        help="Override safety check that rejects mixing sessions from different floor calibrations",
    )
    parser.add_argument(
        "--no-quality-filters",
        action="store_true",
        help="Disable label-jump (>2.5 m/s), edge-clamp, and CSI-stall quality filtering",
    )
    parser.add_argument("--no-std", action="store_true", help="Use window mean features only (disable per-window std)")
    parser.add_argument("--with-cnn", action="store_true", help="Also train & evaluate temporal 1D-CNN model")
    parser.add_argument(
        "--select-model",
        choices=("auto", "heatmap_mlp", "mlp_huber", "ridge", "cnn1d"),
        default="auto",
        help="Which model to export to model.npz (default: auto = lowest held-out median error)",
    )
    parser.add_argument("--epochs", type=int, default=85, help="Neural training epochs (default: 85)")
    parser.add_argument("--gap-s", type=float, default=2.0, help="Guard gap (s) for chronological splits (default: 2.0)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--sim-test",
        action="store_true",
        help="Generate 3 simulated walk sessions + 1 empty session and run the full pipeline end-to-end",
    )
    parser.add_argument(
        "--links",
        choices=("both", "pico", "esp32"),
        default="both",
        help="Which transmitter link(s) to train on: 'pico', 'esp32', or 'both' (default: both)",
    )
    parser.add_argument(
        "--no-compare-links",
        action="store_true",
        help="Skip the paired single-vs-dual comparison table when training with --links both",
    )
    parser.add_argument(
        "--sim-tx",
        type=int,
        default=1,
        help="Number of simulated transmitters for --sim-test (1 or 2, default: 1)",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    if args.sim_test:
        sim_dir = args.out_dir / "sim_sessions"
        print(f"[SIM] Generating synthetic multi-session dataset ({args.sim_tx} TX) in {sim_dir}...")
        session_paths = generate_simulated_sessions(sim_dir, n_tx=args.sim_tx)
    elif args.sessions:
        session_paths = list(args.sessions)
    else:
        if not args.data_dir.is_dir():
            print(f"[ERROR] Data directory not found: {args.data_dir}", file=sys.stderr)
            return 1
        session_paths = sorted(p for p in args.data_dir.glob("*.npz") if not p.name.startswith("."))

    if not session_paths:
        print("[ERROR] No .npz session files found. Pass --sessions, --data-dir, or --sim-test.", file=sys.stderr)
        return 1

    run_training_pipeline(
        session_paths=session_paths,
        out_dir=args.out_dir,
        model_out=args.model_out,
        window_s=args.window_s,
        stride_s=args.stride_s,
        cell_size_m=args.cell_size,
        use_std=not args.no_std,
        with_cnn=args.with_cnn,
        select_model=args.select_model,
        epochs=args.epochs,
        guard_gap_s=args.gap_s,
        seed=args.seed,
        feature_mode=args.feature_mode,
        allow_mixed_calibrations=args.allow_mixed_calibrations,
        quality_filters=not args.no_quality_filters,
        links=args.links,
        compare_links=(not args.no_compare_links),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
