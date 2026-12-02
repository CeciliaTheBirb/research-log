# -*- coding: utf-8 -*-
"""Import the 2026-12-02 seam-metric study into data/2026-12-02/seam-metric and docs/assets/seam-metric-20261202.

Usage: python3 scripts/import_seam_metric.py <experiment dir>
The experiment dir holds calib.json (frame-difference and block-matching ratios at known-answer boundaries),
scores-*.json (per frame pair: RAFT residual / occlusion / flow, block matching, frame difference; written by
raft_score.py), pose-0052/actions.json (recorded per-frame ego motion), and the 0052 contact sheet, slow-motion
video and frame 96->97 comparison image. Only derived numbers and viewing copies are copied into the repository."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

src = Path(sys.argv[1]).resolve()
repo = Path(__file__).resolve().parents[1]
out = repo / 'data/2026-12-02/seam-metric'
assets = repo / 'docs/assets/seam-metric-20261202'
(out / 'scores').mkdir(parents=True, exist_ok=True)
assets.mkdir(parents=True, exist_ok=True)

CH = list(range(13, 110, 12))
T = list(range(1, 121))
for f in sorted(src.glob('scores-*.json')):
    shutil.copy2(f, out / 'scores' / f.name)
shutil.copy2(src / 'pose-0052/actions.json', out / 'actions-0052.json')
S = {p.stem[len('scores-'):]: json.loads(p.read_text()) for p in (out / 'scores').glob('scores-*.json')}
calib = json.loads((src / 'calib.json').read_text())


def ratio(clip, t, key='raft_res'):
    d = S[clip]
    nb = [d[str(u)][key] for u in (t - 4, t + 4) if str(u) in d]
    return d[str(t)][key] / (sum(nb) / len(nb))


def boundary(clip, t):
    d = S[clip]
    nb = (d[str(t - 4)]['raft_res'] + d[str(t + 4)]['raft_res']) / 2
    return dict(raft=round(ratio(clip, t), 2), res=round(d[str(t)]['raft_res'], 2), neighbours=round(nb, 2),
                excess=round(d[str(t)]['raft_res'] - nb, 2), flow=round(d[str(t)]['flow'], 2))


# --------------------------------------------------------------- known-answer boundaries
# (scene/seed, variant, chunk boundary 1..9, calib key, scores key, answer, who judged)
K = [('0089/2115', 'R2 第 2000 步', 7, '0089/2115 r2_2000', '0089-r2_2000', 'jump', 'user'),
     ('0089/2115', 'R2 第 4000 步', 7, '0089/2115 r2_4000', '0089-r2_4000', 'jump', 'user'),
     ('0089/2115', '混训第 1500 步', 7, '0089/2115 mix_1500', '0089-mix_1500', 'jump', 'user'),
     ('0089/2115', 'clean 单行', 7, '0089/2115 clean', '0089-step12550_clean', 'none', 'user'),
     ('0052/2078', 'R2 第 4000 步', 8, '0052/2078 r2_4000', '0052-r2_4000', 'none', 'user'),
     ('0052/2078', 'R2 第 2000 步', 8, '0052/2078 r2_2000', '0052-r2_2000', 'unjudged', ''),
     ('0052/2078', 'clean 单行', 8, '0052/2078 clean', '0052-clean', 'none', 'user'),
     ('0151', '真实视频', 9, '0151 gt', '0151-gt', 'real', ''),
     ('0107', '真实视频', 2, '0107 gt', '0107-gt', 'real', ''),
     ('0153', '真实视频', 2, '0153 gt', '0153-gt', 'real', ''),
     ('0062', '真实视频', 8, '0062 gt', '0062-gt', 'real', ''),
     ('0008', '真实视频', 9, '0008 gt', '0008-gt', 'real', '')]
NOTE = {'0052/2078 clean': '前景行人迈腿', '0151 gt': '镜头快速移动', '0062 gt': '几乎静止',
        '0008 gt': '静止，整体亮了 0.4 个灰度级', '0153 gt': '几乎静止', '0107 gt': ''}
calibration = []
for scene, variant, b, ck, sk, answer, who in K:
    t = CH[b - 1]
    calibration.append(dict(scene=scene, variant=variant, boundary=b, frame=t, answer=answer, judged_by=who,
                            note=NOTE.get(ck, ''), fd=round(calib[ck]['fd'][b - 1], 2),
                            bm=round(calib[ck]['mc'][b - 1], 2), **boundary(sk, t)))
# boundary 6 of 0089 sits between the visible and invisible cases and has not been judged yet
pending = [dict(scene='0089/2115', variant=v, boundary=6, frame=73, answer='unjudged', **boundary(sk, 73))
           for v, sk in (('R2 第 2000 步', '0089-r2_2000'), ('混训第 1500 步', '0089-mix_1500'),
                         ('R2 第 4000 步', '0089-r2_4000'), ('clean 单行', '0089-step12550_clean'))]

# --------------------------------------------------------------- 0052 per-frame series
clips = ('gt', 'clean', 'r2_4000')
series = {k: {c: [round(S['0052-' + c][str(t)][k], 3) for t in T] for c in clips}
          for k in ('flow', 'raft_res', 'raft_occ', 'fd')}
series['ratio_r2'] = [round(ratio('0052-r2_4000', t), 3) for t in T]
yaw = json.loads((src / 'pose-0052/actions.json').read_text())['dyaw']
series['dyaw'] = [round(v, 3) for v in yaw]


def turn(lo, hi):
    seg = np.array(yaw[lo - 1:hi])
    return dict(start=lo, end=hi, degrees=round(float(abs(seg.sum())), 1),
                peak_rate=round(float(np.abs(seg).max()), 2), direction='left' if seg.sum() > 0 else 'right')


f = {c: np.array(series['flow'][c]) for c in clips}
r = {c: np.array(series['raft_res'][c]) for c in clips}
o = {c: np.array(series['raft_occ'][c]) for c in clips}


def segment(lo, hi):
    return {c: dict(flow=round(float(f[c][lo - 1:hi].mean()), 1), residual=round(float(r[c][lo - 1:hi].mean()), 2),
                    occluded=round(float(o[c][lo - 1:hi].mean()), 2)) for c in clips}


def stutter(lo, hi):
    res = {}
    for c in clips:
        x = f[c][lo - 1:hi]
        res[c] = dict(flow=round(float(x.mean()), 1),
                      jitter=round(float(np.mean(np.abs(np.diff(x))) / x.mean()), 3),
                      by_phase=[round(float(np.mean([f[c][t - 1] for t in range(lo, hi + 1) if t % 4 == k])), 1)
                                for k in range(4)])
    return res


def top(clip, n=5):
    rat = [ratio('0052-' + clip, t) for t in T]
    return [dict(frame=T[i], ratio=round(rat[i], 2), chunk_start=T[i] in CH) for i in np.argsort(rat)[::-1][:n]]


res = dict(
    scene=dict(index=52, seed=2078, frames=121, fps=20, chunk_starts=CH),
    method=dict(raft='torchvision raft_large, weights C_T_SKHT_V2 (sha256 prefix ff5fadd5), 832x480',
                occlusion='forward/backward check |b + f(p+b)|^2 > 0.01(|b|^2 + |f|^2) + 0.5',
                residual='mean |I_t - warp(I_{t-1})| over unoccluded pixels, RGB 0-255',
                ratio='boundary residual / mean(residual at t-4, t+4)',
                frame_difference='mean |RGB_t - RGB_{t-1}| at 416x240, same t-4 / t+4 reference',
                block_matching='+/-12 px search, 9x9 blocks, 416x240 RGB'),
    user_ranges=[[40, 50], [75, 85]],
    verdict=dict(frame=97, answer='none', viewed_at_fps=3),
    turns=[turn(5, 53), turn(69, 89)],
    segments={'40-50': segment(40, 50), '75-85': segment(75, 85)},
    stutter={'30-50': stutter(30, 50), '72-86': stutter(72, 86), '52-70': stutter(52, 70), '88-105': stutter(88, 105)},
    speed_vs_real={c: round(float(f[c][29:50].mean() / f['gt'][29:50].mean()), 2) for c in ('clean', 'r2_4000')},
    top_ratios={c: top(c) for c in clips},
    at_user_boundaries={str(t): dict(raft=round(ratio('0052-r2_4000', t), 2),
                                     fd=round(ratio('0052-r2_4000', t, 'fd'), 2)) for t in (49, 85)},
    calibration=calibration, pending=pending, series=series)
(out / 'results.json').write_text(json.dumps(res, ensure_ascii=False, indent=1))

# --------------------------------------------------------------- viewing copies
ff = ['ffmpeg', '-v', 'error', '-y']
subprocess.run(ff + ['-i', str(src / 'scene0052-r2-4000-slow-3fps.mp4'), '-c', 'copy', '-movflags', '+faststart',
                     str(assets / 'scene0052-r2-4000-slow-3fps.mp4')], check=True)
subprocess.run(ff + ['-ss', '31.9', '-i', str(src / 'scene0052-r2-4000-slow-3fps.mp4'), '-frames:v', '1', '-q:v', '4',
                     str(assets / 'scene0052-r2-4000-slow-3fps.jpg')], check=True)
subprocess.run(ff + ['-i', str(src / 'scene0052-r2-4000-121frames.jpg'), '-q:v', '5',
                     str(assets / 'scene0052-r2-4000-121frames.jpg')], check=True)
subprocess.run(ff + ['-i', str(src / 'scene0052-f96-97-framediff-vs-residual.png'), '-q:v', '4',
                     str(assets / 'scene0052-f96-97-framediff-vs-residual.jpg')], check=True)
print('wrote', out / 'results.json', '|', ', '.join(f'{p.name} {p.stat().st_size / 1e6:.1f} MB' for p in sorted(assets.iterdir())))
