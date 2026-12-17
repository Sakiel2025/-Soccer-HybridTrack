# -*- coding: utf-8 -*-
"""WASB-3Head: 3-Frame Temporal High-Resolution Ball Detector (HRNet-W32, stride=2)
with Heatmap + Sub-pixel Center Offset + Bounding Box Size Heads.

- Input : 3 consecutive RGB frames [I_{t-1}, I_t, I_{t+1}] stacked -> (B, 9, 576, 1024)
- Output: stride=2 (288 x 512):
    1. Heatmap (1 ch) : multi-peak ball center probability (0 / 1 / many simultaneous balls)
    2. Offset  (2 ch) : sub-pixel (dx, dy) removing grid quantization error
    3. Size    (2 ch) : (w, h) in output-grid units for accurate IoU >= 0.5 bounding boxes
- Strict zero-leak 51-seq train_sub training, 6-seq val_sub validation every epoch.
"""
from __future__ import annotations
import json, math, os, random, sys, time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

IN_W, IN_H = 1024, 576
STRIDE = 2
OUT_W, OUT_H = IN_W // STRIDE, IN_H // STRIDE  # 512 x 288
SIGMA = 2.0

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def get_ball_gt_by_frame(seq_dir: Path):
    """Return dict[frame_idx -> list of (x, y, w, h)] for all ball tracklets in seq_dir."""
    ball_ids = set()
    gi = seq_dir / 'gameinfo.ini'
    if gi.exists():
        for ln in gi.read_text(encoding='utf-8', errors='ignore').splitlines():
            if ln.startswith('trackletID_'):
                k, v = ln.split('=', 1)
                if v.strip().lower().startswith('ball'):
                    ball_ids.add(int(k.split('_')[1]))
    gt = np.loadtxt(seq_dir / 'gt' / 'gt.txt', delimiter=',')
    if gt.ndim == 1:
        gt = gt[None, :]
    gt = gt[gt[:, 6] != 0]
    by_f = defaultdict(list)
    for r in gt:
        if int(r[1]) in ball_ids:
            by_f[int(r[0])].append((float(r[2]), float(r[3]), float(r[4]), float(r[5])))
    return by_f


class BallTripletDataset(Dataset):
    def __init__(self, root_dir: Path, seqs: list[str], sample_stride: int = 2, augment: bool = True):
        self.root_dir = root_dir
        self.augment = augment
        self.samples = []  # (seq_dir, f_idx, n_frames, balls_xywh)
        for seq in seqs:
            sdir = root_dir / seq
            imgs = sorted((sdir / 'img1').glob('*.jpg'))
            nf = len(imgs)
            if nf < 3:
                continue
            gt_map = get_ball_gt_by_frame(sdir)
            for f in range(1, nf + 1, sample_stride):
                self.samples.append((sdir, f, nf, gt_map.get(f, [])))

    def __len__(self):
        return len(self.samples)

    def _read_resized_rgb(self, sdir: Path, f: int):
        im = cv2.imread(str(sdir / 'img1' / f'{f:06d}.jpg'))
        orig_h, orig_w = im.shape[:2]
        im = cv2.resize(im, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return im, orig_w, orig_h

    def __getitem__(self, idx):
        sdir, f, nf, balls = self.samples[idx]
        f_prev = max(1, f - 1)
        f_next = min(nf, f + 1)

        if self.augment and random.random() < 0.5:
            f_prev, f_next = f_next, f_prev  # time-reversal augmentation

        im0, ow, oh = self._read_resized_rgb(sdir, f_prev)
        im1, _, _ = self._read_resized_rgb(sdir, f)
        im2, _, _ = self._read_resized_rgb(sdir, f_next)

        do_hflip = self.augment and (random.random() < 0.5)
        if do_hflip:
            im0 = np.ascontiguousarray(im0[:, ::-1, :])
            im1 = np.ascontiguousarray(im1[:, ::-1, :])
            im2 = np.ascontiguousarray(im2[:, ::-1, :])

        if self.augment and random.random() < 0.5:
            alpha = random.uniform(0.85, 1.15)
            beta = random.uniform(-0.08, 0.08)
            im0 = np.clip(im0 * alpha + beta, 0.0, 1.0)
            im1 = np.clip(im1 * alpha + beta, 0.0, 1.0)
            im2 = np.clip(im2 * alpha + beta, 0.0, 1.0)

        imgs = []
        for im in (im0, im1, im2):
            im = (im - MEAN) / STD
            imgs.append(im.transpose(2, 0, 1))
        x = np.concatenate(imgs, axis=0).astype(np.float32)  # (9, H, W)

        hm = np.zeros((1, OUT_H, OUT_W), dtype=np.float32)
        off = np.zeros((2, OUT_H, OUT_W), dtype=np.float32)
        wh = np.zeros((2, OUT_H, OUT_W), dtype=np.float32)
        mask = np.zeros((1, OUT_H, OUT_W), dtype=np.float32)

        sx = OUT_W / float(ow)
        sy = OUT_H / float(oh)
        rad = int(3 * SIGMA)
        yy, xx = np.ogrid[-rad:rad + 1, -rad:rad + 1]
        gauss = np.exp(-(xx * xx + yy * yy) / (2.0 * SIGMA * SIGMA)).astype(np.float32)

        for bx, by, bw, bh in balls:
            cx = bx + 0.5 * bw
            cy = by + 0.5 * bh
            if do_hflip:
                cx = ow - cx
            gx = cx * sx
            gy = cy * sy
            ix, iy = int(math.floor(gx)), int(math.floor(gy))
            if ix < 0 or ix >= OUT_W or iy < 0 or iy >= OUT_H:
                continue

            # Paste 2D Gaussian with max aggregation (handles multiple simultaneous balls!)
            x0, x1 = max(0, ix - rad), min(OUT_W, ix + rad + 1)
            y0, y1 = max(0, iy - rad), min(OUT_H, iy + rad + 1)
            gx0, gx1 = x0 - (ix - rad), x1 - (ix - rad)
            gy0, gy1 = y0 - (iy - rad), y1 - (iy - rad)
            hm[0, y0:y1, x0:x1] = np.maximum(hm[0, y0:y1, x0:x1], gauss[gy0:gy1, gx0:gx1])

            off[0, iy, ix] = gx - ix
            off[1, iy, ix] = gy - iy
            wh[0, iy, ix] = bw * sx
            wh[1, iy, ix] = bh * sy
            mask[0, iy, ix] = 1.0

        return (
            torch.from_numpy(x),
            torch.from_numpy(hm),
            torch.from_numpy(off),
            torch.from_numpy(wh),
            torch.from_numpy(mask),
        )


class ConvBNAct(nn.Module):
    def __init__(self, c_in, c_out, k=3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(c_in, c_out, k, padding=k // 2, bias=False),
            nn.BatchNorm2d(c_out),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class WASB3Head(nn.Module):
    """HRNet-W32 9-channel 3-frame backbone + stride=2 FPN decoder + 3 heads (Heatmap, Offset, Size)."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model('hrnet_w32', pretrained=pretrained, features_only=True, out_indices=(0, 1, 2, 3))
        # Adapt conv1 from 3 -> 9 channels cleanly
        old_conv = self.backbone.conv1
        new_conv = nn.Conv2d(
            9, old_conv.out_channels,
            kernel_size=old_conv.kernel_size, stride=old_conv.stride,
            padding=old_conv.padding, bias=(old_conv.bias is not None),
        )
        with torch.no_grad():
            new_conv.weight.copy_(old_conv.weight.repeat(1, 3, 1, 1) / 3.0)
            if old_conv.bias is not None:
                new_conv.bias.copy_(old_conv.bias)
        self.backbone.conv1 = new_conv

        chs = self.backbone.feature_info.channels()  # [64, 128, 256, 512]
        fpn_c = 64
        self.lat0 = nn.Conv2d(chs[0], fpn_c, 1)
        self.lat1 = nn.Conv2d(chs[1], fpn_c, 1)
        self.lat2 = nn.Conv2d(chs[2], fpn_c, 1)
        self.lat3 = nn.Conv2d(chs[3], fpn_c, 1)

        self.refine = nn.Sequential(ConvBNAct(fpn_c, fpn_c, 3), ConvBNAct(fpn_c, fpn_c, 3))

        self.hm_head = nn.Sequential(ConvBNAct(fpn_c, fpn_c, 3), nn.Conv2d(fpn_c, 1, 1))
        nn.init.constant_(self.hm_head[-1].bias, -4.6)

        self.off_head = nn.Sequential(ConvBNAct(fpn_c, fpn_c, 3), nn.Conv2d(fpn_c, 2, 1))
        self.wh_head = nn.Sequential(ConvBNAct(fpn_c, fpn_c, 3), nn.Conv2d(fpn_c, 2, 1))

    def forward(self, x):
        f0, f1, f2, f3 = self.backbone(x)  # s2, s4, s8, s16
        p3 = self.lat3(f3)
        p2 = self.lat2(f2) + F.interpolate(p3, size=f2.shape[-2:], mode='bilinear', align_corners=False)
        p1 = self.lat1(f1) + F.interpolate(p2, size=f1.shape[-2:], mode='bilinear', align_corners=False)
        p0 = self.lat0(f0) + F.interpolate(p1, size=f0.shape[-2:], mode='bilinear', align_corners=False)
        feat = self.refine(p0)  # (B, 64, 288, 512)
        return self.hm_head(feat), self.off_head(feat), F.relu(self.wh_head(feat))


def centernet_focal_loss(pred_logits, gt_hm):
    """Modified CenterNet focal loss with online hard-negative weighting."""
    pred = torch.sigmoid(pred_logits).clamp(1e-6, 1.0 - 1e-6)
    pos_mask = gt_hm.eq(1.0).float()
    neg_weights = torch.pow(1.0 - gt_hm, 4.0)

    pos_loss = -torch.log(pred) * torch.pow(1.0 - pred, 2.0) * pos_mask
    neg_loss = -torch.log(1.0 - pred) * torch.pow(pred, 2.0) * neg_weights * (1.0 - pos_mask)

    num_pos = pos_mask.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


def decode_multipeak(hm_logits, off_map, wh_map, orig_w: int, orig_h: int, conf_thr: float = 0.05, max_k: int = 10):
    """Decode multi-peak ball boxes (x1, y1, x2, y2, score) in original image coordinates."""
    hm = torch.sigmoid(hm_logits)  # (1, 1, H, W)
    hmax = F.max_pool2d(hm, kernel_size=3, stride=1, padding=1)
    keep = (hmax == hm).float()
    peaks = (hm * keep)[0, 0]  # (H, W)

    flat = peaks.reshape(-1)
    scores, inds = torch.topk(flat, k=min(max_k, flat.numel()))
    valid = scores >= conf_thr
    scores = scores[valid].cpu().numpy()
    inds = inds[valid].cpu().numpy()

    sx = orig_w / float(OUT_W)
    sy = orig_h / float(OUT_H)
    off_np = off_map[0].cpu().numpy()
    wh_np = wh_map[0].cpu().numpy()

    boxes = []
    for sc, idx in zip(scores, inds):
        iy, ix = divmod(int(idx), OUT_W)
        dx, dy = float(off_np[0, iy, ix]), float(off_np[1, iy, ix])
        bw_g, bh_g = float(wh_np[0, iy, ix]), float(wh_np[1, iy, ix])
        cx = (ix + np.clip(dx, -0.5, 1.5)) * sx
        cy = (iy + np.clip(dy, -0.5, 1.5)) * sy
        bw = max(4.0, bw_g * sx)
        bh = max(4.0, bh_g * sy)
        boxes.append((cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh, float(sc)))
    return boxes


@torch.inference_mode()
def evaluate_val_sub(model, val_root: Path, val_seqs: list[str], device, sample_stride: int = 5, conf_thr: float = 0.30):
    model.eval()
    tot_gt, tp50, ov_lt50, no_ov, err_le3 = 0, 0, 0, 0, 0
    for seq in val_seqs:
        sdir = val_root / seq
        imgs = sorted((sdir / 'img1').glob('*.jpg'))
        nf = len(imgs)
        gt_map = get_ball_gt_by_frame(sdir)
        for f in range(1, nf + 1, sample_stride):
            f0, f1, f2 = max(1, f - 1), f, min(nf, f + 1)
            ims = []
            ow, oh = 1920, 1080
            for fi in (f0, f1, f2):
                im = cv2.imread(str(sdir / 'img1' / f'{fi:06d}.jpg'))
                oh, ow = im.shape[:2]
                im = cv2.resize(im, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
                im = (cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - MEAN) / STD
                ims.append(im.transpose(2, 0, 1))
            x = torch.from_numpy(np.concatenate(ims, axis=0)[None]).to(device, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                hm_l, off_m, wh_m = model(x)
            preds = decode_multipeak(hm_l.float(), off_m.float(), wh_m.float(), ow, oh, conf_thr=conf_thr, max_k=5)
            gts = gt_map.get(f, [])
            tot_gt += len(gts)
            matched_gt = set()
            for x1, y1, x2, y2, _ in preds:
                bw, bh = x2 - x1, y2 - y1
                pcx, pcy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                best_iou, best_j, best_dist = 0.0, -1, 1e9
                for j, (gx, gy, gw, gh) in enumerate(gts):
                    ix1, iy1 = max(x1, gx), max(y1, gy)
                    ix2, iy2 = min(x2, gx + gw), min(y2, gy + gh)
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    iou = inter / max(bw * bh + gw * gh - inter, 1e-6)
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                        best_dist = math.hypot(pcx - (gx + 0.5 * gw), pcy - (gy + 0.5 * gh))
                if best_iou >= 0.5 and best_j not in matched_gt:
                    tp50 += 1
                    matched_gt.add(best_j)
                elif best_iou > 0.0:
                    ov_lt50 += 1
                    if best_dist <= 3.0:
                        err_le3 += 1
                else:
                    no_ov += 1
    tot_p = tp50 + ov_lt50 + no_ov
    prec = 100.0 * tp50 / max(tot_p, 1)
    rec = 100.0 * tp50 / max(tot_gt, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-6)
    return {'P': round(prec, 2), 'R': round(rec, 2), 'F1': round(f1, 2),
            'tp50': tp50, 'ov_lt50': ov_lt50, 'no_ov': no_ov, 'err_le3': err_le3, 'gt': tot_gt}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--train-root', default='/root/autodl-tmp/ball_sep/wasb_data/train_51')
    ap.add_argument('--val-root', default='/root/autodl-tmp/ball_sep/val_eval/data')
    ap.add_argument('--out-dir', default='/root/autodl-tmp/ball_sep/wasb_3head_s2')
    ap.add_argument('--epochs', type=int, default=25)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--sample-stride', type=int, default=2)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_root = Path(args.train_root)
    val_root = Path(args.val_root)

    val_seqs = ['SNMOT-076', 'SNMOT-077', 'SNMOT-114', 'SNMOT-115', 'SNMOT-169', 'SNMOT-170']
    train_seqs = sorted(d.name for d in train_root.glob('SNMOT-*') if d.name not in set(val_seqs))
    assert len(train_seqs) == 51, f'Expected 51 train seqs, got {len(train_seqs)}'

    ds = BallTripletDataset(train_root, train_seqs, sample_stride=args.sample_stride, augment=True)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                    pin_memory=True, drop_last=True, persistent_workers=True)
    print(f'[WASB-3Head] train_seqs={len(train_seqs)}, samples={len(ds)}, batch={args.batch_size}, steps/epoch={len(dl)}', flush=True)

    device = torch.device('cuda')
    model = WASB3Head(pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    best_f1 = -1.0
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        te0 = time.time()
        model.train()
        l_hm_s, l_off_s, l_wh_s, n_steps = 0.0, 0.0, 0.0, 0
        for x, hm, off, wh, mask in dl:
            x = x.to(device, non_blocking=True)
            hm = hm.to(device, non_blocking=True)
            off = off.to(device, non_blocking=True)
            wh = wh.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                p_hm, p_off, p_wh = model(x)
                loss_hm = centernet_focal_loss(p_hm.float(), hm)
                denom = mask.sum().clamp(min=1.0)
                loss_off = (F.smooth_l1_loss(p_off.float(), off, reduction='none') * mask).sum() / (2.0 * denom)
                loss_wh = (F.smooth_l1_loss(p_wh.float(), wh, reduction='none') * mask).sum() / (2.0 * denom)
                loss = loss_hm + 1.0 * loss_off + 0.5 * loss_wh

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            l_hm_s += loss_hm.item()
            l_off_s += loss_off.item()
            l_wh_s += loss_wh.item()
            n_steps += 1
        sched.step()
        ep_sec = time.time() - te0

        val_m = evaluate_val_sub(model, val_root, val_seqs, device, sample_stride=5, conf_thr=0.30)
        print(
            f'[Ep {ep:02d}/{args.epochs}] hm={l_hm_s/n_steps:.3f} off={l_off_s/n_steps:.3f} wh={l_wh_s/n_steps:.3f} '
            f'lr={opt.param_groups[0]["lr"]:.5f} ({ep_sec:.0f}s) | '
            f'VAL@0.30 P={val_m["P"]:.2f}% R={val_m["R"]:.2f}% F1={val_m["F1"]:.2f}% '
            f'(tp={val_m["tp50"]} ov<0.5={val_m["ov_lt50"]} no_ov={val_m["no_ov"]})',
            flush=True,
        )
        if val_m['F1'] > best_f1:
            best_f1 = val_m['F1']
            torch.save(model.state_dict(), str(out_dir / 'wasb_3head_s2_51seq_best.pth'))
            (out_dir / 'best_val_metrics.json').write_text(json.dumps({'epoch': ep, **val_m}, indent=2), encoding='utf-8')
        torch.save(model.state_dict(), str(out_dir / 'wasb_3head_s2_51seq_last.pth'))

    print(f'WASB_3HEAD_DONE best_F1={best_f1:.2f}% total={(time.time()-t0)/60:.1f}m', flush=True)


if __name__ == '__main__':
    main()
