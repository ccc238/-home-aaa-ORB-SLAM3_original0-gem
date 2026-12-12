#!/usr/bin/env python3
"""Plot measured errors/inliers and assemble unchanged debug PNGs for M3."""
import argparse
import csv
import io
import json
import zipfile
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--bonn-frame', type=int, default=200)
    parser.add_argument('--bonn-mode', choices=['bonn_box', 'bonn_balloon'], default='bonn_balloon')
    args = parser.parse_args()
    root = args.results
    fig, axis = plt.subplots(figsize=(9, 3.5))
    for name, label in [('walking_baseline', 'Native baseline'), ('walking_dynamic', 'M3, recovery ON')]:
        with zipfile.ZipFile(root / name / 'ate.zip') as archive:
            error = np.load(io.BytesIO(archive.read('error_array.npy')))
            time = np.load(io.BytesIO(archive.read('seconds_from_start.npy')))
            stats = json.loads(archive.read('stats.json'))
        axis.plot(time, error, linewidth=0.9, label=f'{label}: RMSE {stats["rmse"]:.5f} m')
    axis.set(xlabel='Sequence time (s)', ylabel='Translation APE (m)', title='walking_xyz: SE(3) aligned, fixed scale')
    axis.grid(alpha=0.25); axis.legend(); fig.tight_layout()
    fig.savefig(root / 'walking_ate.png', dpi=180); plt.close(fig)
    fig, axis = plt.subplots(figsize=(9, 3.5))
    for name, label in [('sitting_no_recovery', 'Recovery OFF'), ('sitting_recovery', 'Recovery ON')]:
        rows = list(csv.DictReader((root / name / 'frames.csv').open()))
        time = np.array([float(row['timestamp']) for row in rows]); time -= time[0]
        count = np.array([int(row['static_inliers']) for row in rows])
        axis.plot(time, count, linewidth=0.7, alpha=0.8, label=f'{label}: mean {count.mean():.1f}')
    axis.set(xlabel='Sequence time (s)', ylabel='Static pose inliers', title='sitting_static: identical ORB feature budget')
    axis.grid(alpha=0.25); axis.legend(); fig.tight_layout()
    fig.savefig(root / 'sitting_inliers.png', dpi=180); plt.close(fig)
    images = [('walking_dynamic/dynamic_0.png', 'walking_xyz: initial semantic exclusion'),
              ('sitting_no_recovery/dynamic_200.png', 'sitting_static: recovery OFF'),
              ('sitting_recovery/dynamic_200.png', 'sitting_static: recovery ON'),
              (f'{args.bonn_mode}/dynamic_{args.bonn_frame}.png', f'{args.bonn_mode}: unknown motion, frame {args.bonn_frame}')]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for axis, (path, title) in zip(axes.flat, images):
        axis.imshow(plt.imread(root / path)); axis.set_title(title, fontsize=11); axis.axis('off')
    fig.tight_layout(); fig.savefig(root / 'key_screenshots.png', dpi=150); plt.close(fig)


if __name__ == '__main__':
    main()
