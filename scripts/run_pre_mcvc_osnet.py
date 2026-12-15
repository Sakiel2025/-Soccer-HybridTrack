#!/usr/bin/env python3
"""Pre-MCVC OSNet appearance re-ranking and veto on top of Config J (MCVC).

Extends ``appendix/config_j_mcvc/code/aflink_hybrid_eval_v4.py`` without altering
the frozen Config J paper anchor (64.306 HOTA). Given the same 250-frame /
450-pixel candidate window and team-color veto (``kit_veto='any'``), this script
injects L2-normalized OSNet-x0.75 cosine distance ``d = 1 - f_u @ f_v`` right
before greedy matching:

  - Optional distance veto: reject candidates with ``d >= osnet_veto`` (e.g. 0.45)
  - Appearance-aware ranking: ``score = (1 - w) * rule_score + w * (1 - d)`` (e.g. w = 0.5)

Default ``mix45`` (w=0.5, veto=0.45) reaches 65.805 HOTA (+1.499 over Config J)
on the 49 SoccerNet Tracking test sequences.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import runpy
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
CODE_DIR = REPO_ROOT / 'appendix' / 'config_j_mcvc' / 'code'
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import aflink_hybrid_eval_v4 as m  # noqa: E402


class PreOSNetHybridAFLink(m.HybridAFLink):
    """Config J HybridAFLink with pre-merge OSNet re-ranking and distance veto."""

    def __init__(
        self,
        *args,
        osnet_weight: float = 0.5,
        osnet_veto: Optional[float] = 0.45,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.osnet_weight = float(osnet_weight)
        self.osnet_veto = None if osnet_veto is None else float(osnet_veto)
        self.track_features: Dict[int, np.ndarray] = {}
        self.osnet_vetoed: int = 0
        self.picked_links: Dict[int, int] = {}

    def _greedy_match(self, candidates, *args, **kwargs):
        w = self.osnet_weight
        th = self.osnet_veto
        filtered = []
        self.osnet_vetoed = 0

        for cand in candidates:
            u, v = cand.src_id, cand.dst_id
            if u in self.track_features and v in self.track_features:
                d = float(1.0 - self.track_features[u] @ self.track_features[v])
            else:
                d = None

            if d is not None and th is not None and d >= th:
                self.osnet_vetoed += 1
                continue

            if w > 0.0 and d is not None:
                cand = replace(cand, rule_score=(1.0 - w) * cand.rule_score + w * (1.0 - d))
            filtered.append(cand)

        self.picked_links = super()._greedy_match(filtered, *args, **kwargs)
        return self.picked_links.copy()


def extract_track_osnet_features(
    mot_dir: Path,
    gt_root: Path,
    weights_path: Path,
    out_feat_dir: Path,
    seqs: list[str],
    max_crops_per_track: int = 8,
    batch_size: int = 128,
) -> None:
    """Extract per-track L2-normalized OSNet-x0.75 embeddings (up to 8 uniform crops/track)."""
    import torch
    from PIL import Image
    from torch.nn.functional import normalize

    out_feat_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    osnet_py = Path(importlib.util.find_spec('torchreid').origin).parent / 'reid' / 'models' / 'osnet.py'
    factory = runpy.run_path(str(osnet_py))['osnet_x0_75']
    state = torch.load(weights_path, weights_only=True, map_location='cpu')
    model = factory(num_classes=1, pretrained=False)
    model.classifier = torch.nn.Identity()
    model.load_state_dict({k: v for k, v in state.items() if not k.startswith('classifier.')}, strict=True)
    model = model.eval().to(device)

    mu = torch.tensor([0.485, 0.456, 0.406], device=device)
    sd = torch.tensor([0.229, 0.224, 0.225], device=device)

    with torch.inference_mode():
        for seq in seqs:
            npz_path = out_feat_dir / f'{seq}.npz'
            if npz_path.exists():
                continue
            arr = np.loadtxt(mot_dir / f'{seq}.txt', delimiter=',')
            if arr.ndim == 1:
                arr = arr[None, :]
            ids = np.unique(arr[:, 1]).astype(int)
            req = defaultdict(list)
            img_dir = gt_root / seq / 'img1'

            for idx, tid in enumerate(ids):
                sub = arr[arr[:, 1] == tid]
                valid = []
                for frame, _, x, y, w, h in sub[:, :6]:
                    box = (max(0, int(x)), max(0, int(y)), min(1920, int(x + w)), min(1080, int(y + h)))
                    if box[2] > box[0] and box[3] > box[1]:
                        valid.append((int(frame), box))
                if valid:
                    picks = np.linspace(0, len(valid) - 1, min(len(valid), max_crops_per_track)).round().astype(int)
                    for j in picks:
                        frame, box = valid[j]
                        req[frame].append((idx, box))

            imgs, owners = [], []
            for frame, items in sorted(req.items()):
                im = cv2.imread(str(img_dir / f'{frame:06d}.jpg'))
                if im is None:
                    raise FileNotFoundError(f'Missing image: {img_dir / f"{frame:06d}.jpg"}')
                im_rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
                for idx, (x1, y1, x2, y2) in items:
                    crop = Image.fromarray(im_rgb[y1:y2, x1:x2]).resize((128, 256), Image.Resampling.BILINEAR)
                    imgs.append(np.asarray(crop))
                    owners.append(idx)

            owners_arr = np.asarray(owners, dtype=np.int32)
            imgs_arr = np.stack(imgs)
            counts = np.bincount(owners_arr, minlength=len(ids))

            vs = []
            for start in range(0, len(owners_arr), batch_size):
                x = torch.from_numpy(imgs_arr[start:start + batch_size]).to(device)
                x = ((x.float() / 255.0 - mu) / sd).permute(0, 3, 1, 2)
                v = model(x)
                vs.append(normalize(v.float(), dim=1).cpu().numpy())

            feats = np.zeros((len(ids), 512), dtype=np.float32)
            np.add.at(feats, owners_arr, np.concatenate(vs, axis=0))
            norms = np.linalg.norm(feats, axis=1, keepdims=True)
            feats = feats / np.maximum(norms, 1e-10)
            np.savez(npz_path, ids=ids, counts=counts, soccer=feats)
            print(f'[extract] {seq}: tracks={len(ids)} crops={len(owners_arr)}', flush=True)


def load_kit_lookup_json(kit_labels_path: Path, preds: dict) -> dict:
    raw = json.loads(kit_labels_path.read_text(encoding='utf-8'))
    return {id(preds[seq]): {int(k): v for k, v in raw.get(seq, {}).items()} for seq in preds}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results_dir', type=Path, required=True, help='Input frozen MOT predictions directory')
    ap.add_argument('--gt_root', type=Path, required=True, help='SoccerNet GT root (<gt_root>/SNMOT-*/gt/gt.txt)')
    ap.add_argument('--kit_labels', type=Path, required=True, help='Team color labels JSON from _probe_color_team.py')
    ap.add_argument('--feat_dir', type=Path, required=True, help='Directory of per-sequence OSNet .npz features')
    ap.add_argument('--out_dir', type=Path, required=True, help='Output directory for linked MOT predictions')
    ap.add_argument('--weights', type=Path, default=None, help='OSNet-x0.75 checkpoint (needed with --extract_features)')
    ap.add_argument('--extract_features', action='store_true', help='Extract .npz features before linking')
    ap.add_argument('--osnet_weight', type=float, default=0.5, help='Weight on (1 - d) in ranking score (default: 0.5)')
    ap.add_argument('--osnet_veto', type=float, default=0.45, help='Cosine distance veto threshold; <0 disables veto')
    ap.add_argument('--max_gap', type=int, default=250, help='Config J temporal window (default: 250)')
    ap.add_argument('--dist_thresh', type=float, default=450.0, help='Config J spatial window (default: 450)')
    args = ap.parse_args()

    seqs = sorted(d.name for d in args.gt_root.glob('SNMOT-*'))
    if args.extract_features:
        if args.weights is None:
            raise ValueError('--weights is required when --extract_features is set')
        extract_track_osnet_features(args.results_dir, args.gt_root, args.weights, args.feat_dir, seqs)

    preds = m.load_mot_predictions(args.results_dir, seqs)
    kit_lookup = load_kit_lookup_json(args.kit_labels, preds)
    veto = None if args.osnet_veto < 0 else args.osnet_veto

    linker = PreOSNetHybridAFLink(
        mode='rule',
        max_gap=args.max_gap,
        dist_thresh=args.dist_thresh,
        rule_variant='baseline',
        gate_score_norm='nominal',
        kit_veto='any',
        kit_lookup=kit_lookup,
        osnet_weight=args.osnet_weight,
        osnet_veto=veto,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for seq in seqs:
        with np.load(args.feat_dir / f'{seq}.npz') as z:
            key = 'soccer' if 'soccer' in z else 'feats'
            linker.track_features = {
                int(tid): vec.astype(float)
                for tid, vec, cnt in zip(z['ids'], z[key], z['counts'])
                if cnt > 0
            }
        linker.current_seq = seq
        links, stats = linker.link_sequence(preds[seq])
        merged, _ = m.merge_tracks(preds[seq], links)
        m.write_predictions_to_dir({seq: merged}, args.out_dir)
        summary_rows.append([
            seq, len(preds[seq]), stats.get('kit_candidates', 0),
            stats.get('kit_vetoed', 0), linker.osnet_vetoed, len(linker.picked_links), len(merged),
        ])

    with open(args.out_dir / 'link_stats.csv', 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['sequence', 'tracks_in', 'kit_candidates', 'kit_vetoed', 'osnet_vetoed', 'selected_links', 'tracks_out'])
        w.writerows(summary_rows)

    print(f'Done: {len(seqs)} sequences written to {args.out_dir}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
