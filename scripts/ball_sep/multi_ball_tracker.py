# -*- coding: utf-8 -*-
"""Lightweight multi-ball motion tracker for SoccerNet (supports 0, 1, or multiple simultaneous balls).

Key properties:
- No OSNet / appearance features (balls are 10-25px low-res objects).
- Unique track IDs starting at start_id (default 90001) to avoid collision with person IDs.
- Reuses per-frame ECC camera motion matrices from the person branch (zero extra ECC compute),
  converting scaled translation back to full-res image coordinates so camera pan/rotation is
  removed before pitch-relative velocity prediction and gating.
- Tightened distance gate: min(200, 40 + 35 * dt) (dt=1 allows 75 px after ECC; tunable on val_sub).
- Geometric size/aspect-ratio filter + Hungarian (linear_sum_assignment) matching +
  short-term lifecycle management (max_age=20).
- Optional conservative within-track linear interpolation (disabled by default until verified on val_sub).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment


def scale_ecc_to_fullres(H: np.ndarray, ecc_scale: float = 0.75) -> np.ndarray:
    """Convert ECC Euclidean matrix estimated on resized frames back to full-res pixel coordinates."""
    Hf = np.array(H, dtype=np.float64, copy=True)
    if ecc_scale > 0.0 and ecc_scale != 1.0:
        Hf[0, 2] /= ecc_scale
        Hf[1, 2] /= ecc_scale
    return Hf


def warp_point(pt: np.ndarray, H: np.ndarray) -> np.ndarray:
    p = np.array([pt[0], pt[1], 1.0], dtype=np.float64)
    return (H @ p)[:2]


@dataclass
class BallTrack:
    track_id: int
    bbox: Tuple[float, float, float, float]  # (x1, y1, x2, y2)
    center: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    hits: int = 1
    time_since_update: int = 0
    confirmed: bool = False
    history: Dict[int, Tuple[float, float, float, float]] = field(default_factory=dict)

    def apply_camera_motion(self, H_full: np.ndarray):
        """Warp last observed center (and rotate velocity) into current frame's camera coordinates."""
        self.center = warp_point(self.center, H_full)
        self.vel = H_full[:2, :2] @ self.vel

    def predict_center(self) -> np.ndarray:
        dt = self.time_since_update + 1
        return self.center + self.vel * min(dt, 3)

    def update(self, frame_idx: int, bbox: Tuple[float, float, float, float], conf: float,
               min_hits: int, init_conf: float):
        dt = self.time_since_update + 1
        new_c = np.array([(bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5], dtype=np.float64)
        if dt <= 3:
            # Because self.center was already ECC-warped to frame_idx, this is pitch-relative velocity
            self.vel = 0.6 * self.vel + 0.4 * ((new_c - self.center) / float(dt))
        else:
            self.vel = np.zeros(2, dtype=np.float64)
        self.bbox = bbox
        self.center = new_c
        self.hits += 1
        self.time_since_update = 0
        self.history[frame_idx] = bbox
        if self.hits >= min_hits or conf >= init_conf:
            self.confirmed = True


def filter_ball_candidates(
    cands: List[Tuple[float, float, float, float, float]],
    det_conf: float = 0.15,
    min_wh: float = 3.0,
    max_wh: float = 70.0,
    min_ar: float = 0.4,
    max_ar: float = 2.5,
    max_area: float = 3000.0,
) -> List[Tuple[float, float, float, float, float]]:
    good = []
    for x1, y1, x2, y2, conf in cands:
        if conf < det_conf:
            continue
        w, h = x2 - x1, y2 - y1
        if w < min_wh or h < min_wh or w > max_wh or h > max_wh:
            continue
        ar = w / max(h, 1e-6)
        if ar < min_ar or ar > max_ar or (w * h) > max_area:
            continue
        good.append((float(x1), float(y1), float(x2), float(y2), float(conf)))
    return good


def track_balls_multi(
    ball_cands_by_frame: Dict[int, List[Tuple[float, float, float, float, float]]],
    n_frames: int,
    ecc_matrices: Optional[Dict[int, np.ndarray]] = None,
    ecc_scale: float = 0.75,
    start_id: int = 90001,
    det_conf: float = 0.15,
    spawn_conf: float = 0.20,
    init_conf: float = 0.35,
    min_hits: int = 2,
    max_age: int = 20,
    base_gate: float = 40.0,
    speed_per_frame: float = 35.0,
    max_gate: float = 200.0,
    max_interp_gap: int = 0,
    max_interp_dist: float = 120.0,
) -> List[Tuple[int, int, float, float, float, float]]:
    """Track 0, 1, or multiple balls across a sequence with optional ECC camera motion compensation.

    Returns MOT-format tuples: (frame, track_id, x, y, w, h).
    """
    next_id = start_id
    active: List[BallTrack] = []
    finished: List[BallTrack] = []
    BIG = 1e6

    for f in range(1, n_frames + 1):
        # 1. Apply camera motion compensation (reused from PersonBranchTracker._ecc_H)
        if ecc_matrices is not None and f in ecc_matrices:
            H_raw = ecc_matrices[f]
            if H_raw is not None and not np.allclose(H_raw, np.eye(3)):
                H_full = scale_ecc_to_fullres(H_raw, ecc_scale=ecc_scale)
                for trk in active:
                    trk.apply_camera_motion(H_full)

        dets = filter_ball_candidates(ball_cands_by_frame.get(f, []), det_conf=det_conf)

        matched_t = set()
        matched_d = set()

        if active and dets:
            cost = np.full((len(active), len(dets)), BIG, dtype=np.float64)
            for ti, trk in enumerate(active):
                dt = trk.time_since_update + 1
                gate = min(max_gate, base_gate + speed_per_frame * dt)
                pred_c = trk.predict_center()
                for di, (x1, y1, x2, y2, conf) in enumerate(dets):
                    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                    d_pred = float(np.hypot(cx - pred_c[0], cy - pred_c[1]))
                    d_last = float(np.hypot(cx - trk.center[0], cy - trk.center[1]))
                    d = min(d_pred, d_last)
                    if d <= gate:
                        # Slight preference for higher-confidence detections at equal distance
                        cost[ti, di] = d - 10.0 * conf

            row_ind, col_ind = linear_sum_assignment(cost)
            for ti, di in zip(row_ind, col_ind):
                if cost[ti, di] < BIG * 0.5:
                    x1, y1, x2, y2, conf = dets[di]
                    active[ti].update(f, (x1, y1, x2, y2), conf, min_hits=min_hits, init_conf=init_conf)
                    matched_t.add(ti)
                    matched_d.add(di)

        still_active: List[BallTrack] = []
        for ti, trk in enumerate(active):
            if ti not in matched_t:
                trk.time_since_update += 1
            if trk.time_since_update > max_age:
                finished.append(trk)
            else:
                still_active.append(trk)
        active = still_active

        for di, (x1, y1, x2, y2, conf) in enumerate(dets):
            if di in matched_d or conf < spawn_conf:
                continue
            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            trk = BallTrack(
                track_id=next_id,
                bbox=(x1, y1, x2, y2),
                center=np.array([cx, cy], dtype=np.float64),
                hits=1,
                time_since_update=0,
                confirmed=(conf >= init_conf or min_hits <= 1),
                history={f: (x1, y1, x2, y2)},
            )
            next_id += 1
            active.append(trk)

    all_tracks = finished + active
    rows: List[Tuple[int, int, float, float, float, float]] = []

    for trk in all_tracks:
        if not trk.confirmed:
            continue
        frames_sorted = sorted(trk.history.keys())
        frame_boxes = dict(trk.history)

        if max_interp_gap > 1 and len(frames_sorted) >= 2:
            for f1, f2 in zip(frames_sorted, frames_sorted[1:]):
                gap = f2 - f1
                if 1 < gap <= max_interp_gap:
                    b1, b2 = trk.history[f1], trk.history[f2]
                    c1 = ((b1[0] + b1[2]) * 0.5, (b1[1] + b1[3]) * 0.5)
                    c2 = ((b2[0] + b2[2]) * 0.5, (b2[1] + b2[3]) * 0.5)
                    if np.hypot(c2[0] - c1[0], c2[1] - c1[1]) <= max_interp_dist:
                        for fm in range(f1 + 1, f2):
                            a = (fm - f1) / float(gap)
                            frame_boxes[fm] = (
                                (1.0 - a) * b1[0] + a * b2[0],
                                (1.0 - a) * b1[1] + a * b2[1],
                                (1.0 - a) * b1[2] + a * b2[2],
                                (1.0 - a) * b1[3] + a * b2[3],
                            )

        for f, (x1, y1, x2, y2) in sorted(frame_boxes.items()):
            rows.append((f, trk.track_id, x1, y1, x2 - x1, y2 - y1))

    rows.sort(key=lambda r: (r[0], r[1]))
    return rows
