# -*- coding: utf-8 -*-
"""Stage 3 & 4: Experiment-isolated linking & TrackEval evaluation (supports val_sub & test).

Every experiment reads & writes ONLY under:
    D:/Fussball/new_direction/work/ball_sep/runs/<exp>/<split>/
so color caches, OSNet feature caches, linked tracks, and eval caches NEVER cross-contaminate.
"""
from __future__ import annotations
import os
for k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '1'
import argparse, sys, time, csv, json, pickle, importlib.util, runpy
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn.functional import normalize
from scipy.optimize import linear_sum_assignment

cv2.setNumThreads(1)

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import eval_split as E

ROOT = Path('D:/Fussball')
NEW_DIR = ROOT / 'new_direction'
PREJ_DIR = NEW_DIR / 'work' / 'preJ'
WORK = NEW_DIR / 'work' / 'ball_sep'
OSNET_OLD = ROOT / 'best_config_pack' / 'weights' / 'osnet_x075_soccernet_best.pth'
OSNET_PURE_51 = WORK / 'weights' / 'osnet_x075_person_only_51seq_best.pth'
OSNET_PURE_57 = WORK / 'weights' / 'osnet_x075_person_only_57seq_best.pth'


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


def extract_person_osnet(exp_dir: Path, gt_dir: Path, seqs: list[str], osnet_weights: Path):
    """Extract up to 8 uniform crops/track into exp_dir/person_osnet/{seq}.npz."""
    cache_dir = exp_dir / 'person_osnet'
    todo = [s for s in seqs if not (cache_dir / f'{s}.npz').exists()]
    if not todo:
        return
    print(f'[1/4] Extracting OSNet ({osnet_weights.name}) for {len(todo)} seqs into {cache_dir}...', flush=True)
    fn = Path(importlib.util.find_spec('torchreid').origin).parent / 'reid/models/osnet.py'
    factory = runpy.run_path(str(fn))['osnet_x0_75']
    st = torch.load(osnet_weights, weights_only=True, map_location='cpu')
    net = factory(num_classes=1, pretrained=False)
    net.classifier = torch.nn.Identity()
    net.load_state_dict({a: b for a, b in st.items() if not a.startswith('classifier.')}, strict=True)
    net = net.eval().cuda().to(memory_format=torch.channels_last)
    mu = torch.tensor([0.485, 0.456, 0.406], device='cuda').view(1, 3, 1, 1)
    sd = torch.tensor([0.229, 0.224, 0.225], device='cuda').view(1, 3, 1, 1)

    def load_crops(seq):
        a = np.loadtxt(exp_dir / 'mot_person_raw' / f'{seq}.txt', delimiter=',')
        if a.ndim == 1:
            a = a[None, :]
        ids = np.unique(a[:, 1]).astype(int)
        req = defaultdict(list)
        for i, tid in enumerate(ids):
            b = a[a[:, 1] == tid]
            valid = []
            for frame, _, x, y, w, h in b[:, :6]:
                bxy = (max(0, int(x)), max(0, int(y)), min(1920, int(x + w)), min(1080, int(y + h)))
                if bxy[2] > bxy[0] and bxy[3] > bxy[1]:
                    valid.append((int(frame), bxy))
            if valid:
                for j in np.linspace(0, len(valid) - 1, min(len(valid), 8)).round().astype(int):
                    frame, box = valid[j]
                    req[frame].append((i, box))
        imgs, idx = [], []
        for frame, rr in sorted(req.items()):
            im = cv2.imread(str(gt_dir / seq / 'img1' / f'{frame:06d}.jpg'))
            im_rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            for i, (x1, y1, x2, y2) in rr:
                imgs.append(cv2.resize(im_rgb[y1:y2, x1:x2], (128, 256), interpolation=cv2.INTER_LINEAR))
                idx.append(i)
        return ids, np.asarray(idx, dtype=np.int32), np.stack(imgs)

    t0 = time.time()
    with torch.inference_mode(), ThreadPoolExecutor(4) as pool:
        futs = {}
        for j, s in enumerate(todo):
            for v in todo[j:j + 4]:
                if v not in futs:
                    futs[v] = pool.submit(load_crops, v)
            ids, idx, imgs = futs.pop(s).result()
            counts = np.bincount(idx, minlength=len(ids))
            vs = []
            for part in range(0, len(idx), 128):
                xx = torch.from_numpy(imgs[part:part + 128]).cuda(non_blocking=True)
                xx = ((xx.permute(0, 3, 1, 2).float() / 255.0) - mu) / sd
                with torch.autocast('cuda', dtype=torch.float16):
                    v = net(xx)
                vs.append(normalize(v.float(), dim=1).cpu().numpy())
            f = np.zeros((len(ids), 512), dtype=np.float32)
            np.add.at(f, idx, np.concatenate(vs, axis=0))
            norm = np.linalg.norm(f, axis=1, keepdims=True)
            f = f / np.maximum(norm, 1e-10)
            np.savez(cache_dir / f'{s}.npz', ids=ids, counts=counts, soccer=f)
            del imgs
        print(f'  OSNet done in {time.time()-t0:.1f}s', flush=True)
    del net
    torch.cuda.empty_cache()


def build_person_color_labels(exp_dir: Path, gt_dir: Path, seqs: list[str], preds):
    """Run exact repo pixel color extraction & abL team lookup isolated to exp_dir/color_cache."""
    prev_cwd = os.getcwd()
    try:
        os.chdir(str(PREJ_DIR))
        if str(PREJ_DIR) not in sys.path:
            sys.path.insert(0, str(PREJ_DIR))
        import init_lab

        init_lab.seq_image_spec = lambda s: (gt_dir / s / 'img1', '.jpg')
        desc = {}
        for s in seqs:
            cp = exp_dir / 'color_cache' / f'{s}_k8.json'
            if cp.exists():
                desc[s] = {int(i): v for i, v in json.loads(cp.read_text()).items()}
            else:
                res = init_lab.extract_seq(s, preds[s], 8)
                cp.write_text(json.dumps({str(k): v for k, v in res.items()}))
                desc[s] = res

        pix = init_lab.pixel_predict(desc, seqs, 'abL', 0.25, 2)
        lab = init_lab.common.build_pixel_lookup(
            preds, seqs, desc, 0.25, 0.30,
            feature='abL', pix=pix, veto_outliers=True,
            trim_frac=0.25, max_trim=2, out_conf=None,
            out_unlab=True, out_strict=True,
        )
        return lab
    finally:
        os.chdir(prev_cwd)


def merge_person_and_ball(person_mot: Path, ball_mot: Path, out_mot: Path):
    lines = []
    if person_mot.exists():
        lines.extend([l.strip() for l in person_mot.read_text(encoding='utf-8').splitlines() if l.strip()])
    if ball_mot.exists():
        lines.extend([l.strip() for l in ball_mot.read_text(encoding='utf-8').splitlines() if l.strip()])
    lines.sort(key=lambda l: (int(float(l.split(',')[0])), int(float(l.split(',')[1]))))
    out_mot.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')


def eval_pair(args):
    gt_dir, seq, folder = args
    return seq, E.eval_mot_file(gt_dir, seq, folder / f'{seq}.txt')[1]


def check_class_recall(gt_dir: Path, seqs: list[str], mot_dir: Path):
    def iou_mat(g, p):
        gx1, gy1, gx2, gy2 = g[:, 0:1], g[:, 1:2], (g[:, 0] + g[:, 2])[:, None], (g[:, 1] + g[:, 3])[:, None]
        px1, py1, px2, py2 = p[None, :, 0], p[None, :, 1], (p[:, 0] + p[:, 2])[None, :], (p[:, 1] + p[:, 3])[None, :]
        ix1, iy1 = np.maximum(gx1, px1), np.maximum(gy1, py1)
        ix2, iy2 = np.minimum(gx2, px2), np.minimum(gy2, py2)
        inter = np.maximum(0, ix2 - ix1) * np.maximum(0, iy2 - iy1)
        ga = np.maximum(0, g[:, 2] * g[:, 3])[:, None]
        pa = np.maximum(0, p[:, 2] * p[:, 3])[None, :]
        return inter / np.maximum(ga + pa - inter, 1e-6)

    gt_c, mat_c = Counter(), Counter()
    for s in seqs:
        cmap = {}
        for line in (gt_dir / s / 'gameinfo.ini').read_text(encoding='utf8', errors='ignore').splitlines():
            if line.startswith('trackletID_'):
                k, v = line.split('=', 1)
                cmap[int(k.split('_')[1])] = 'ball' if v.strip().lower().startswith('ball') else 'person'
        gt = np.loadtxt(gt_dir / s / 'gt' / 'gt.txt', delimiter=',')
        gt = gt[gt[:, 6] != 0]
        pr_text = (mot_dir / f'{s}.txt').read_text(encoding='utf-8').strip()
        pr = np.loadtxt(mot_dir / f'{s}.txt', delimiter=',') if pr_text else np.zeros((0, 6))
        if pr.ndim == 1 and pr.size > 0:
            pr = pr[None, :]
        g_by_f, p_by_f = defaultdict(list), defaultdict(list)
        for r in gt:
            g_by_f[int(r[0])].append(r)
        for r in pr:
            p_by_f[int(r[0])].append(r)
        for f, grows in g_by_f.items():
            garr = np.array(grows)
            for r in garr:
                gt_c[cmap.get(int(r[1]), 'person')] += 1
            prows = p_by_f.get(f)
            if not prows:
                continue
            parr = np.array(prows)
            ious = iou_mat(garr[:, 2:6], parr[:, 2:6])
            ri, ci = linear_sum_assignment(-ious)
            for r_i, c_i in zip(ri, ci):
                if ious[r_i, c_i] >= 0.5:
                    mat_c[cmap.get(int(garr[r_i, 1]), 'person')] += 1
    return {k: (mat_c[k], gt_c[k], 100.0 * mat_c[k] / max(gt_c[k], 1)) for k in ('person', 'ball')}


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exp', required=True, help='Experiment name under runs/<exp>/<split>/')
    ap.add_argument('--split', default='val_sub', choices=['val_sub', 'test'])
    ap.add_argument('--osnet', default='pure', help='"old", "pure", or explicit .pth path')
    ap.add_argument('--skip-mix45', action='store_true', help='Only evaluate raw + Config J')
    return ap.parse_args()


def main():
    args = parse_args()
    gt_dir, seqs = E.get_split_config(args.split)
    exp_dir = WORK / 'runs' / args.exp / args.split
    for sub in [
        'color_cache', 'person_osnet',
        'mot_configJ_person', 'mot_configJ_merged',
        'mot_mix45_person', 'mot_mix45_merged',
        'eval_cache',
    ]:
        (exp_dir / sub).mkdir(parents=True, exist_ok=True)

    osnet_path = resolve_osnet(args.osnet, args.split)
    if not args.skip_mix45:
        extract_person_osnet(exp_dir, gt_dir, seqs, osnet_path)

    code_dir = PREJ_DIR / 'hybrid' / 'appendix' / 'config_j_mcvc' / 'code'
    sys.path.insert(0, str(code_dir.resolve()))
    import aflink_hybrid_eval_v4 as m

    print(f'[2/4] [{args.exp}/{args.split}] Loading tracks & building isolated team color lookup...', flush=True)
    preds = m.load_mot_predictions(exp_dir / 'mot_person_raw', seqs)
    lab = build_person_color_labels(exp_dir, gt_dir, seqs, preds)

    class PreOSNetLink(m.HybridAFLink):
        def _greedy_match(self, candidates, *args, **kw):
            w, th = self.cfg_wt
            new = []
            for c in candidates:
                u, v = c.src_id, c.dst_id
                d = float(1.0 - self.f[u] @ self.f[v]) if u in self.f and v in self.f else None
                if d is not None and th is not None and d >= th:
                    continue
                new.append(replace(c, rule_score=(1.0 - w) * c.rule_score + w * (1.0 - d)) if w and d is not None else c)
            return super()._greedy_match(new, *args, **kw)

    lk = PreOSNetLink(
        mode='rule', max_gap=250, dist_thresh=450,
        rule_variant='baseline', gate_score_norm='nominal',
        kit_veto='any', kit_lookup=lab,
    )

    print(f'[3/4] [{args.exp}/{args.split}] Running offline linking + merging ball branch...', flush=True)
    link_modes = [('configJ', (0.0, None), exp_dir / 'mot_configJ_person', exp_dir / 'mot_configJ_merged')]
    if not args.skip_mix45:
        link_modes.append(('mix45', (0.5, 0.45), exp_dir / 'mot_mix45_person', exp_dir / 'mot_mix45_merged'))

    for s in seqs:
        if not args.skip_mix45:
            with np.load(exp_dir / 'person_osnet' / f'{s}.npz') as z:
                lk.f = {int(i): v.astype(float) for i, v, n in zip(z['ids'], z['soccer'], z['counts']) if n > 0}
        else:
            lk.f = {}
        lk.current_seq = s

        for name, wt, p_dir, m_dir in link_modes:
            lk.cfg_wt = wt
            links, _ = lk.link_sequence(preds[s])
            merged, _ = m.merge_tracks(preds[s], links)
            m.write_predictions_to_dir({s: merged}, p_dir)
            merge_person_and_ball(p_dir / f'{s}.txt', exp_dir / 'mot_ball' / f'{s}.txt', m_dir / f'{s}.txt')

    print(f'[4/4] [{args.exp}/{args.split}] Evaluating {len(seqs)} seqs with TrackEval...', flush=True)
    eval_sets = [
        ('raw_merged', '逐帧输出（无离线重连）', exp_dir / 'mot_raw_merged'),
        ('configJ_merged', '原版 Config J (MCVC)', exp_dir / 'mot_configJ_merged'),
    ]
    if not args.skip_mix45:
        eval_sets.append(('mix45_merged', 'PreJ mix45 (合并前OSNet)', exp_dir / 'mot_mix45_merged'))
        eval_sets.append(('mix45_person_only', '仅主支路 + PreJ mix45', exp_dir / 'mot_mix45_person'))

    rows = []
    for key, label, folder in eval_sets:
        with ProcessPoolExecutor(min(4, len(seqs))) as pool:
            res = dict(pool.map(eval_pair, [(gt_dir, s, folder) for s in seqs]))
        (exp_dir / 'eval_cache' / f'{key}.pkl').write_bytes(pickle.dumps(res))
        sc = E.combine_results(res)
        rows.append((key, label, sc))
        print(
            f'=== [{args.exp}/{args.split}] {key} ({label}) ===\n'
            f'  HOTA={sc[0]:.3f} DetA={sc[1]:.3f} AssA={sc[2]:.3f} IDF1={sc[3]:.3f} '
            f'IDSW={sc[4]} FP={sc[5]} FN={sc[6]} MOTA={sc[7]:.3f}',
            flush=True,
        )

    rec_dir = exp_dir / ('mot_configJ_merged' if args.skip_mix45 else 'mot_mix45_merged')
    rec = check_class_recall(gt_dir, seqs, rec_dir)
    print(f'=== [{args.exp}/{args.split}] Per-class recall ({rec_dir.name}) ===', flush=True)
    for k, (m_n, g_n, pct) in rec.items():
        print(f'  {k:8s}: {m_n}/{g_n} ({pct:.2f}%)', flush=True)

    with open(exp_dir / 'scores.csv', 'w', encoding='utf-8-sig', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['方案', '说明', 'HOTA', 'DetA', 'AssA', 'IDF1', 'IDSW', 'FP', 'FN', 'MOTA'])
        for key, label, sc in rows:
            w.writerow([key, label, *sc])

    summary = {
        'exp': args.exp,
        'split': args.split,
        'osnet': str(osnet_path),
        'scores': {k: {'label': lbl, 'metrics': sc} for k, lbl, sc in rows},
        'recall': {k: {'matched': m_n, 'gt': g_n, 'pct': round(pct, 3)} for k, (m_n, g_n, pct) in rec.items()},
    }
    (exp_dir / 'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'EVAL_DONE:{args.exp}:{args.split}', flush=True)


if __name__ == '__main__':
    main()
