# -*- coding: utf-8 -*-
"""Stage 2: Split-aware, experiment-isolated tracking runner.

Supports:
- --split val_sub (6 held-out train seqs) | test (49 test seqs)
- --exp <name>  -> isolates ALL outputs under work/ball_sep/runs/<exp>/<split>/
- --ball-mode:
    * p2           : person from YOLOv8m-2cls -> PersonBranchTracker; ball from YOLOv8s-P2 -> multi-ball tracker
    * 2cls_sep     : person & ball from YOLOv8m-2cls -> separated branches
    * unified_2cls : person & ball from YOLOv8m-2cls -> single unified PersonBranchTracker (Ablation Step 2)
    * unified_p2   : person from YOLOv8m-2cls + ball from YOLOv8s-P2 -> single unified tracker (Ablation Step 3)
- --osnet old | pure | <path>
- --fix-ecc-scale (default False, matches repo ecc.py; set True to restore 1/scale translation)
"""
from __future__ import annotations
import argparse, json, os, sys, time
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from eval_split import get_split_config
from multi_ball_tracker import track_balls_multi

ROOT = Path('D:/Fussball')
HYBRID_ROOT = ROOT / 'new_direction' / 'work' / 'hybrid'
WORK = ROOT / 'new_direction' / 'work' / 'ball_sep'

YOLO_2CLS = WORK / 'weights' / 'yolov8m_2cls_best.pt'
YOLO_BALL_P2 = WORK / 'weights' / 'yolov8s_p2_ball_best.pt'
OSNET_OLD = ROOT / 'best_config_pack' / 'weights' / 'osnet_x075_soccernet_best.pth'
OSNET_PURE_51 = WORK / 'weights' / 'osnet_x075_person_only_51seq_best.pth'
OSNET_PURE_57 = WORK / 'weights' / 'osnet_x075_person_only_57seq_best.pth'

sys.path.insert(0, str(HYBRID_ROOT))
sys.path.insert(0, str(HYBRID_ROOT / 'scripts'))

from fussball.adaptive_deepsort import AdaptiveDeepSORT
from fussball.detection import Detection
from fussball.ecc import ECCMotionCompensation
from fussball.track import Track, TrackState


class PersonBranchTracker(AdaptiveDeepSORT):
    """Exact repo TrackerPostAFLink (AdaptiveDeepSORT + ECC + EIoU + OSNet-x0.75) taking pre-filtered boxes."""

    def __init__(self, use_ecc=True, ecc_scale=0.75, fix_ecc_scale=False, use_eiou=True, **kwargs):
        super().__init__(use_eiou=use_eiou, **kwargs)
        self.use_ecc = use_ecc
        self.ecc_scale = ecc_scale
        self.fix_ecc_scale = fix_ecc_scale
        self.ecc = ECCMotionCompensation(scale=ecc_scale) if use_ecc else None
        self.prev_frame = None
        self._ecc_H = np.eye(3)

    def reset(self):
        super().reset()
        Track._id_counter = 0
        if self.ecc:
            self.ecc.reset()
        self.prev_frame = None
        self._ecc_H = np.eye(3)

    def update_with_boxes(self, frame_bgr, boxes, confs):
        self.frame_id += 1
        curr_frame = frame_bgr.copy()

        if self.use_ecc and self.ecc is not None and self.prev_frame is not None:
            self._ecc_H = self.ecc.compensate(curr_frame)
        else:
            self._ecc_H = np.eye(3)
        self.prev_frame = curr_frame

        if len(boxes) > 0:
            features = self.appearance.extract(frame_bgr, boxes)
            detections = [
                Detection(b, float(c), 0, features[i] if features.shape[0] > i else None)
                for i, (b, c) in enumerate(zip(boxes, confs))
            ]
        else:
            detections = []

        if self.use_ecc and not np.allclose(self._ecc_H, np.eye(3)):
            if self.fix_ecc_scale and self.ecc_scale > 0.0 and self.ecc_scale != 1.0:
                H_apply = np.array(self._ecc_H, dtype=np.float64, copy=True)
                H_apply[0, 2] /= self.ecc_scale
                H_apply[1, 2] /= self.ecc_scale
            else:
                H_apply = self._ecc_H
        else:
            H_apply = None

        for track in self.tracks:
            track.predict(self.kf)
            if H_apply is not None:
                xy = track.mean[:2].reshape(1, 2)
                pts_h = np.hstack([xy, np.ones((1, 1))])
                track.mean[:2] = (pts_h @ H_apply.T)[0, :2]

        confirmed = [t for t in self.tracks if t.state in (TrackState.CONFIRMED, TrackState.OCCLUDED)]
        tentative = [t for t in self.tracks if t.state == TrackState.TENTATIVE]

        matches1, unm_trk1, unm_det1 = self._associate(confirmed, detections)
        remaining = [detections[i] for i in unm_det1]
        matches2, unm_trk2, unm_det2 = self._associate_iou(tentative, remaining)

        for ti, di in matches1:
            confirmed[ti].update(self.kf, detections[di], self.frame_id)
        for ti, di in matches2:
            tentative[ti].update(self.kf, remaining[di], self.frame_id)
        for ti in unm_trk1:
            confirmed[ti].mark_missed()
        for ti in unm_trk2:
            tentative[ti].mark_missed()

        for di in unm_det2:
            self._init_track(remaining[di])

        self.tracks = [t for t in self.tracks if not t.is_deleted]

        out = []
        for t in self.tracks:
            if t.state == TrackState.CONFIRMED and t.time_since_update == 0:
                x1, y1, x2, y2 = t.to_tlbr()
                out.append((self.frame_id, t.track_id, x1, y1, x2 - x1, y2 - y1))
        return out


def write_mot(rows, path: Path):
    rows_sorted = sorted(rows, key=lambda r: (r[0], r[1]))
    with open(path, 'w', encoding='utf-8') as fh:
        for f, tid, x, y, w, h in rows_sorted:
            fh.write(f'{int(f)},{int(tid)},{x:.2f},{y:.2f},{w:.2f},{h:.2f},1.00,-1,-1,-1\n')


def resolve_osnet(arg: str, split: str) -> Path:
    if arg == 'old':
        path = OSNET_OLD
    elif arg == 'pure':
        path = OSNET_PURE_51 if split == 'val_sub' else OSNET_PURE_57
    elif arg == 'pure51':
        path = OSNET_PURE_51
    elif arg == 'pure57':
        path = OSNET_PURE_57
    else:
        path = Path(arg)
    if split == 'val_sub' and ('57seq' in path.name or path.name == 'osnet_x075_person_only_best.pth'):
        raise ValueError(f'DATA LEAKAGE BLOCKED: refusing to use {path.name} on val_sub! Use 51seq weights.')
    return path


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', required=True, help='Experiment name (isolated under runs/<exp>/<split>/)')
    ap.add_argument('--split', default='val_sub', choices=['val_sub', 'test'])
    ap.add_argument('--ball-mode', default='p2', choices=['p2', '2cls_sep', 'unified_2cls', 'unified_p2'])
    ap.add_argument('--osnet', default='pure', help='"old", "pure", or explicit .pth path')
    ap.add_argument('--fix-ecc-scale', action='store_true', help='Restore 1/ecc_scale translation on person branch')
    ap.add_argument('--ball-conf-raw', type=float, default=0.10)
    ap.add_argument('--ball-det-conf', type=float, default=0.15)
    ap.add_argument('--ball-spawn-conf', type=float, default=0.20)
    ap.add_argument('--ball-init-conf', type=float, default=0.35)
    ap.add_argument('--ball-max-age', type=int, default=20)
    ap.add_argument('--ball-base-gate', type=float, default=40.0)
    ap.add_argument('--ball-speed', type=float, default=35.0)
    ap.add_argument('--ball-max-gate', type=float, default=200.0)
    ap.add_argument('--ball-max-interp-gap', type=int, default=0)
    ap.add_argument('--shard-idx', type=int, default=0)
    ap.add_argument('--shard-num', type=int, default=1)
    return ap.parse_args()


def main():
    args = parse_args()
    gt_dir, seqs = get_split_config(args.split)
    exp_dir = WORK / 'runs' / args.exp / args.split
    for sub in ['mot_person_raw', 'mot_ball', 'mot_raw_merged']:
        (exp_dir / sub).mkdir(parents=True, exist_ok=True)

    osnet_path = resolve_osnet(args.osnet, args.split)
    assert YOLO_2CLS.exists(), f'Missing {YOLO_2CLS}'
    assert osnet_path.exists(), f'Missing {osnet_path}'
    use_p2 = args.ball_mode in ('p2', 'unified_p2')
    if use_p2:
        assert YOLO_BALL_P2.exists(), f'Missing {YOLO_BALL_P2}'

    if args.shard_idx == 0:
        meta = vars(args).copy()
        meta['osnet_path'] = str(osnet_path)
        meta['yolo_2cls'] = str(YOLO_2CLS)
        meta['yolo_ball_p2'] = str(YOLO_BALL_P2) if use_p2 else None
        (exp_dir / 'run_meta.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding='utf-8')

    my_seqs = seqs[args.shard_idx::args.shard_num]
    t0 = time.time()
    ball_detector = YOLO(str(YOLO_BALL_P2)) if use_p2 else None
    tracker = PersonBranchTracker(
        yolo_model_path=str(YOLO_2CLS),
        appearance_model='osnet',
        appearance_weights=str(osnet_path),
        conf_threshold=0.25,
        iou_nms=0.5,
        imgsz=1280,
        max_age=60,
        use_ecc=True,
        ecc_scale=0.75,
        fix_ecc_scale=args.fix_ecc_scale,
        use_eiou=True,
    )

    unified = args.ball_mode in ('unified_2cls', 'unified_p2')
    for idx, seq in enumerate(my_seqs, 1):
        p_out = exp_dir / 'mot_person_raw' / f'{seq}.txt'
        b_out = exp_dir / 'mot_ball' / f'{seq}.txt'
        m_out = exp_dir / 'mot_raw_merged' / f'{seq}.txt'
        if p_out.exists() and b_out.exists() and m_out.exists():
            continue

        ts = time.time()
        tracker.reset()
        imgs = sorted((gt_dir / seq / 'img1').glob('*.jpg'))
        person_rows = []
        ball_cands = {}
        ecc_mats = {}

        for f_idx, img_p in enumerate(imgs, 1):
            frame = cv2.imread(str(img_p))
            res_p = tracker.detector(frame, imgsz=1280, conf=0.25, iou=0.5, verbose=False)[0]
            p_boxes, p_confs = [], []
            b_list = []
            if res_p.boxes is not None and len(res_p.boxes) > 0:
                xyxy = res_p.boxes.xyxy.cpu().numpy()
                confs = res_p.boxes.conf.cpu().numpy()
                clss = res_p.boxes.cls.cpu().numpy().astype(int)
                for box, conf, cls_id in zip(xyxy, confs, clss):
                    if cls_id == 0 and conf >= 0.25:
                        p_boxes.append(box.tolist())
                        p_confs.append(float(conf))
                    elif cls_id == 1 and args.ball_mode in ('2cls_sep', 'unified_2cls'):
                        if unified and conf >= 0.25:
                            p_boxes.append(box.tolist())
                            p_confs.append(float(conf))
                        elif not unified:
                            b_list.append((float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(conf)))

            if use_p2:
                det_conf_thr = 0.25 if unified else args.ball_conf_raw
                res_b = ball_detector(frame, imgsz=1280, conf=det_conf_thr, iou=0.5, verbose=False)[0]
                if res_b.boxes is not None and len(res_b.boxes) > 0:
                    xyxy = res_b.boxes.xyxy.cpu().numpy()
                    confs = res_b.boxes.conf.cpu().numpy()
                    for box, conf in zip(xyxy, confs):
                        if unified:
                            p_boxes.append(box.tolist())
                            p_confs.append(float(conf))
                        else:
                            b_list.append((float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(conf)))

            ball_cands[f_idx] = b_list
            person_rows.extend(tracker.update_with_boxes(frame, p_boxes, p_confs))
            ecc_mats[f_idx] = tracker._ecc_H.copy()

        if unified:
            ball_rows = []
        else:
            ball_rows = track_balls_multi(
                ball_cands, len(imgs),
                ecc_matrices=ecc_mats, ecc_scale=0.75,
                start_id=90001,
                det_conf=args.ball_det_conf,
                spawn_conf=args.ball_spawn_conf,
                init_conf=args.ball_init_conf,
                max_age=args.ball_max_age,
                base_gate=args.ball_base_gate,
                speed_per_frame=args.ball_speed,
                max_gate=args.ball_max_gate,
                max_interp_gap=args.ball_max_interp_gap,
            )

        write_mot(person_rows, p_out)
        write_mot(ball_rows, b_out)
        write_mot(person_rows + ball_rows, m_out)
        print(
            f'  [{args.exp}/{args.split} w{args.shard_idx} {idx:02d}/{len(my_seqs)}] {seq}: '
            f'main={len(person_rows)} ball={len(ball_rows)} dt={time.time()-ts:.1f}s (tot {time.time()-t0:.1f}s)',
            flush=True,
        )

    print(f'TRACK_DONE:{args.exp}:{args.split}:w{args.shard_idx}', flush=True)


if __name__ == '__main__':
    main()
