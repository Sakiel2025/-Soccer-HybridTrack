# -*- coding: utf-8 -*-
"""ByteTrack-style Dual-Threshold Multi-Ball Motion Tracker with Full-Res ECC Compensation.

Stage 1 (High-conf dets >= tau_high):
  - Match against all active tracks (Hungarian distance gating after ECC).
  - ONLY unmatched high-conf dets can spawn new ball tracks.
Stage 2 (Low-conf dets: tau_low <= conf < tau_high):
  - Match ONLY against already-CONFIRMED unmatched active tracks inside a tighter gate.
  - NEVER spawn new tracks!
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy.optimize import linear_sum_assignment


def scale_ecc_to_fullres(H: np.ndarray, ecc_scale: float = 0.75) -> np.ndarray:
    Hf = np.array(H, dtype=np.float64, copy=True)
    if ecc_scale > 0.0 and ecc_scale != 1.0:
        Hf[0, 2] /= ecc_scale
        Hf[1, 2] /= ecc_scale
    return Hf


@dataclass
class DualBallTrack:
    track_id: int
    bbox: Tuple[float, float, float, float]
    center: np.ndarray
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float64))
    hits: int = 1
    time_since_update: int = 0
    confirmed: bool = False
    max_conf: float = 0.0
    history: Dict[int, Tuple[float, float, float, float]] = field(default_factory=dict)

    def apply_camera_motion(self, Hf: np.ndarray):
        p = np.array([self.center[0], self.center[1], 1.0], dtype=np.float64)
        self.center = (Hf @ p)[:2]
        self.vel = Hf[:2, :2] @ self.vel

    def predict_center(self) -> np.ndarray:
        dt = self.time_since_update + 1
        return self.center + self.vel * min(dt, 3)

    def update(self, f: int, bbox: Tuple[float, float, float, float], conf: float, min_hits: int, init_conf: float):
        dt = self.time_since_update + 1
        new_c = np.array([(bbox[0] + bbox[2]) * 0.5, (bbox[1] + bbox[3]) * 0.5], dtype=np.float64)
        if dt <= 3:
            self.vel = 0.6 * self.vel + 0.4 * ((new_c - self.center) / float(dt))
        else:
            self.vel = np.zeros(2, dtype=np.float64)
        self.bbox = bbox
        self.center = new_c
        self.hits += 1
        self.time_since_update = 0
        self.max_conf = max(self.max_conf, conf)
        self.history[f] = bbox
        if self.hits >= min_hits or conf >= init_conf:
            self.confirmed = True


def filter_cands(cands, tau_low: float):
    good = []
    for x1, y1, x2, y2, conf in cands:
        if conf < tau_low:
            continue
        w, h = x2 - x1, y2 - y1
        if w < 3 or h < 3 or w > 70 or h > 70:
            continue
        ar = w / max(h, 1e-6)
        if ar < 0.4 or ar > 2.5 or (w * h) > 3000:
            continue
        good.append((float(x1), float(y1), float(x2), float(y2), float(conf)))
    return good


def _match_stage(tracks: List[DualBallTrack], dets, base_gate: float, speed: float, max_gate: float):
    if not tracks or not dets:
        return [], set(range(len(tracks))), set(range(len(dets)))
    BIG = 1e6
    cost = np.full((len(tracks), len(dets)), BIG, dtype=np.float64)
    for ti, trk in enumerate(tracks):
        dt = trk.time_since_update + 1
        gate = min(max_gate, base_gate + speed * dt)
        pred_c = trk.predict_center()
        for di, (x1, y1, x2, y2, conf) in enumerate(dets):
            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            d = min(float(np.hypot(cx - pred_c[0], cy - pred_c[1])),
                    float(np.hypot(cx - trk.center[0], cy - trk.center[1])))
            if d <= gate:
                cost[ti, di] = d - 10.0 * conf
    ri, ci = linear_sum_assignment(cost)
    matches, mt, md = [], set(), set()
    for t_i, d_i in zip(ri, ci):
        if cost[t_i, d_i] < BIG * 0.5:
            matches.append((t_i, d_i))
            mt.add(t_i)
            md.add(d_i)
    unm_t = set(range(len(tracks))) - mt
    unm_d = set(range(len(dets))) - md
    return matches, unm_t, unm_d


def track_balls_dual_thresh(
    ball_cands_by_frame: Dict[int, List[Tuple[float, float, float, float, float]]],
    n_frames: int,
    ecc_matrices: Optional[Dict[int, np.ndarray]] = None,
    ecc_scale: float = 0.75,
    start_id: int = 90001,
    tau_high: float = 0.40,
    tau_low: float = 0.15,
    init_conf: float = 0.50,
    min_hits: int = 2,
    max_age: int = 20,
    base_gate: float = 30.0,
    speed_per_frame: float = 25.0,
    max_gate: float = 150.0,
    low_base_gate: float = 25.0,
    low_speed: float = 20.0,
    low_max_gate: float = 100.0,
) -> List[Tuple[int, int, float, float, float, float]]:
    next_id = start_id
    active: List[DualBallTrack] = []
    finished: List[DualBallTrack] = []

    for f in range(1, n_frames + 1):
        if ecc_matrices is not None and f in ecc_matrices:
            H_raw = ecc_matrices[f]
            if H_raw is not None and not np.allclose(H_raw, np.eye(3)):
                Hf = scale_ecc_to_fullres(H_raw, ecc_scale=ecc_scale)
                for trk in active:
                    trk.apply_camera_motion(Hf)

        all_dets = filter_cands(ball_cands_by_frame.get(f, []), tau_low=tau_low)
        high_dets = [d for d in all_dets if d[4] >= tau_high]
        low_dets = [d for d in all_dets if d[4] < tau_high]

        # Stage 1: match high-conf dets against ALL active tracks
        m1, unm_t1, unm_h1 = _match_stage(active, high_dets, base_gate, speed_per_frame, max_gate)
        matched_t = set()
        for ti, di in m1:
            x1, y1, x2, y2, conf = high_dets[di]
            active[ti].update(f, (x1, y1, x2, y2), conf, min_hits=min_hits, init_conf=init_conf)
            matched_t.add(ti)

        # Stage 2: match low-conf dets ONLY against already-CONFIRMED unmatched tracks
        rem_conf_idx = [ti for ti in unm_t1 if active[ti].confirmed]
        if rem_conf_idx and low_dets:
            rem_tracks = [active[ti] for ti in rem_conf_idx]
            m2, _, _ = _match_stage(rem_tracks, low_dets, low_base_gate, low_speed, low_max_gate)
            for local_ti, di in m2:
                ti = rem_conf_idx[local_ti]
                x1, y1, x2, y2, conf = low_dets[di]
                active[ti].update(f, (x1, y1, x2, y2), conf, min_hits=min_hits, init_conf=init_conf)
                matched_t.add(ti)

        # Age unmatched tracks
        still_active = []
        for ti, trk in enumerate(active):
            if ti not in matched_t:
                trk.time_since_update += 1
            if trk.time_since_update > max_age:
                finished.append(trk)
            else:
                still_active.append(trk)
        active = still_active

        # ONLY unmatched HIGH-conf detections spawn new tracks
        for di in unm_h1:
            x1, y1, x2, y2, conf = high_dets[di]
            trk = DualBallTrack(
                track_id=next_id,
                bbox=(x1, y1, x2, y2),
                center=np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float64),
                hits=1,
                time_since_update=0,
                confirmed=(conf >= init_conf or min_hits <= 1),
                max_conf=conf,
                history={f: (x1, y1, x2, y2)},
            )
            next_id += 1
            active.append(trk)

    rows = []
    for trk in finished + active:
        if not trk.confirmed:
            continue
        for f, (x1, y1, x2, y2) in sorted(trk.history.items()):
            rows.append((f, trk.track_id, x1, y1, x2 - x1, y2 - y1))
    rows.sort(key=lambda r: (r[0], r[1]))
    return rows
