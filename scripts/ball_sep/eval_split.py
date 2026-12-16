# -*- coding: utf-8 -*-
"""Split-aware TrackEval helper for SoccerNet (supports both train/val_sub and test)."""
from __future__ import annotations
import configparser
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import trackeval as te
from trackeval.datasets._base_dataset import _BaseDataset

ROOT = Path('D:/Fussball')
TRAIN_GT_DIR = ROOT / 'tracking' / 'train' / 'train'
TEST_GT_DIR = ROOT / 'tracking' / 'test' / 'test'

VAL_SUB_SEQS = ['SNMOT-076', 'SNMOT-077', 'SNMOT-114', 'SNMOT-115', 'SNMOT-169', 'SNMOT-170']


def get_split_config(split: str) -> Tuple[Path, List[str]]:
    if split == 'val_sub':
        return TRAIN_GT_DIR, list(VAL_SUB_SEQS)
    if split == 'test':
        return TEST_GT_DIR, sorted(d.name for d in TEST_GT_DIR.glob('SNMOT-*'))
    raise ValueError(f'Unknown split: {split} (expected "val_sub" or "test")')


_CFG = {'THRESHOLD': 0.5, 'PRINT_CONFIG': False}
METRICS = [te.metrics.HOTA(), te.metrics.CLEAR(_CFG), te.metrics.Identity(_CFG)]


def load_eval_data(gt_dir: Path, seq: str, tracker_arr: np.ndarray):
    g = np.loadtxt(gt_dir / seq / 'gt' / 'gt.txt', delimiter=',')
    if g.ndim == 1:
        g = g[None, :]
    g = g[g[:, 6] != 0]
    g = g[np.argsort(g[:, 0], kind='stable')]
    c = configparser.ConfigParser()
    c.read(gt_dir / seq / 'seqinfo.ini')
    n = int(c['Sequence']['seqLength'])

    if tracker_arr.size == 0:
        a = np.zeros((0, 6), dtype=np.float64)
    else:
        a = tracker_arr[np.argsort(tracker_arr[:, 0], kind='stable')]

    d = {'num_timesteps': n}
    for name, b in [('gt', g), ('tracker', a)]:
        if len(b) == 0:
            d[name + '_ids'] = [np.zeros((0,), dtype=int) for _ in range(n)]
            d['num_' + name + '_ids'] = 0
            d['num_' + name + '_dets'] = 0
            d[name + '_dets'] = [np.zeros((0, 4), dtype=np.float64) for _ in range(n)]
        else:
            assert b[:, 0].min() >= 1 and b[:, 0].max() <= n, (seq, name, b[:, 0].min(), b[:, 0].max(), n)
            ids, ix = np.unique(b[:, 1], return_inverse=True)
            cuts = np.searchsorted(b[:, 0], np.arange(2, n + 1))
            d[name + '_ids'] = np.split(ix, cuts)
            d['num_' + name + '_ids'] = len(ids)
            d['num_' + name + '_dets'] = len(b)
            d[name + '_dets'] = np.split(b[:, 2:6], cuts)
    d['similarity_scores'] = [
        _BaseDataset._calculate_box_ious(x, y, box_format='xywh')
        for x, y in zip(d['gt_dets'], d['tracker_dets'])
    ]
    return d


def eval_mot_file(gt_dir: Path, seq: str, mot_path: Path):
    text = mot_path.read_text(encoding='utf-8').strip() if mot_path.exists() else ''
    if not text:
        arr = np.zeros((0, 6), dtype=np.float64)
    else:
        arr = np.loadtxt(mot_path, delimiter=',')
        if arr.ndim == 1:
            arr = arr[None, :]
        arr = arr[:, :6]
    d = load_eval_data(gt_dir, seq, arr)
    return seq, [m.eval_sequence(d) for m in METRICS]


def extract_scores(r):
    h, c, i = r
    return [
        float(np.mean(h['HOTA']) * 100.0),
        float(np.mean(h['DetA']) * 100.0),
        float(np.mean(h['AssA']) * 100.0),
        float(i['IDF1'] * 100.0),
        int(c['IDSW']),
        int(c['CLR_FP']),
        int(c['CLR_FN']),
        float(c['MOTA'] * 100.0),
    ]


def combine_results(res_by_seq: Dict[str, list]):
    comb = [m.combine_sequences({s: res_by_seq[s][k] for s in res_by_seq}) for k, m in enumerate(METRICS)]
    return extract_scores(comb)
