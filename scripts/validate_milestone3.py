#!/usr/bin/env python3
"""Reproduce Milestone 3 runs and metric SE(3)-aligned evo ATE.
Ground truth is accessed ONLY by the offline evaluator, never by SLAM.
"""
import argparse
import csv
import json
import hashlib
import re
import statistics
import threading
import subprocess
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def settings(base, target, semantic, cluster, recovery, stride=5, grow=1):
    text = base.read_text()
    for key, value in [('EnableSemantic', semantic), ('Enable3DDepthCluster', cluster),
                       ('EnableStaticRecovery', recovery), ('SyncSemantic', 1),
                       ('RefFrameStride', stride), ('EnableDepthRegionGrow', grow)]:
        text = re.sub(r'(Dynamic\.' + key + r':)\s*\d+', r'\g<1> ' + str(value), text)
    target.write_text(text)


def evaluate(directory, sequence, evo):
    command = [str(evo), 'tum', str(sequence / 'groundtruth.txt'),
               str(directory / 'CameraTrajectory.txt'), '--align', '--t_max_diff', '0.02',
               '--save_results', str(directory / 'ate.zip'), '--no_warnings']
    (directory / 'ate.zip').unlink(missing_ok=True)
    with (directory / 'ate.log').open('w') as log:
        subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=120)
    with zipfile.ZipFile(directory / 'ate.zip') as archive:
        stats = json.loads(archive.read('stats.json'))
    rows = list(csv.DictReader((directory / 'frames.csv').open()))
    trajectory_rows = sum(bool(line.strip()) and not line.startswith('#')
                          for line in (directory / 'CameraTrajectory.txt').open())
    summary = {'ate': stats, 'frames': len(rows), 'trajectory_rows': trajectory_rows,
               'tracking_states': dict(Counter(row['tracking_state'] for row in rows))}
    for key in ['static_inliers', 'filtered_features', 'recovered_objects', 'recovered_features',
                'pose_valid', 'pose_inliers', 'seed_cells', 'unknown_clusters', 'unknown_pixels']:
        values = [float(row[key]) for row in rows]
        summary[key] = {'mean': statistics.mean(values), 'max': max(values),
                        'positive_frames': sum(value > 0 for value in values)}
    for key in ['reference_age', 'reference_dt', 'growth_pixels']:
        if key in rows[0]:
            values=[float(row[key]) for row in rows]
            summary[key]={'mean':statistics.mean(values),'max':max(values)}
    (directory / 'metrics.json').write_text(json.dumps(summary, indent=2) + '\n')
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tum', type=Path, default=Path('/home/aaa/Datasets/TUM'))
    parser.add_argument('--bonn', type=Path, default=Path('/home/aaa/Datasets/BONN'))
    parser.add_argument('--evo', type=Path, default=Path('/home/aaa/.venvs/orbslam-evo/bin/evo_ape'))
    parser.add_argument('--output', type=Path, default=ROOT / 'results/milestone3_revision')
    parser.add_argument('--modes', nargs='+', default=['walking_dynamic', 'sitting_no_recovery', 'sitting_recovery', 'bonn_box', 'bonn_balloon'])
    parser.add_argument('--evaluate-only', action='store_true')
    parser.add_argument('--stride', type=int, default=5)
    parser.add_argument('--depth-grow', type=int, choices=[0, 1], default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for file in ['orb_slam3公式.md', 'gem1.md', 'codex.md', 'weights/yolo11s-seg.onnx']:
        manifest[file] = hashlib.sha256((ROOT / file).read_bytes()).hexdigest()
    (args.output / 'input_sha256.json').write_text(json.dumps(manifest, indent=2, ensure_ascii=False)+'\n')
    summary = {}
    for name in args.modes:
        if name.startswith('walking'):
            sequence = args.tum / 'rgbd_dataset_freiburg3_walking_xyz'
        elif name.startswith('sitting'):
            sequence = args.tum / 'rgbd_dataset_freiburg3_sitting_static'
        else:
            sequence = args.bonn / ('rgbd_bonn_balloon' if name == 'bonn_balloon' else 'rgbd_bonn_moving_nonobstructing_box')
        directory = args.output / name
        directory.mkdir(parents=True, exist_ok=True)
        association = sequence / ('associations.txt' if name.startswith('bonn_') else 'associate.txt')
        if not args.evaluate_only:
            settings(ROOT / ('Examples/RGB-D/Bonn.yaml' if name.startswith('bonn_') else 'Examples/RGB-D/TUM3.yaml'),
                     directory / 'settings.yaml', int(name != 'walking_baseline'),
                     int(name != 'walking_baseline'), int(name not in ['walking_baseline', 'walking_no_recovery', 'sitting_no_recovery']),args.stride,args.depth_grow)
            command = [str(ROOT / 'Examples/Test/test_semantic_rgbd'), str(ROOT / 'Vocabulary/ORBvoc.txt'),
                       str(directory / 'settings.yaml'), str(sequence), str(association), str(directory), '0', '0']
            print('RUN', name, flush=True)
            with (directory / 'run.log').open('w') as log:
                with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                      text=True, bufsize=1) as process:
                    deadline = threading.Timer(1800, process.kill)
                    deadline.start()
                    try:
                        for line in process.stdout:
                            log.write(line)
                            log.flush()
                            if 'Processed RGB-D frames:' in line:
                                print(name, line.strip(), flush=True)
                        code = process.wait()
                        if code:
                            raise subprocess.CalledProcessError(code, command)
                    finally:
                        deadline.cancel()
                        deadline.join()
        summary[name] = evaluate(directory, sequence, args.evo)
        (args.output / 'validation.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(name, 'RMSE=', summary[name]['ate']['rmse'],
              'mean_inliers=', summary[name]['static_inliers']['mean'], flush=True)
    if 'walking_baseline' in summary and 'walking_dynamic' in summary:
        baseline = summary['walking_baseline']['ate']['rmse']
        dynamic = summary['walking_dynamic']['ate']['rmse']
        summary['walking_acceptance'] = {'reduction': 1-dynamic/baseline,
                                        'pass': dynamic < 0.025 and dynamic/baseline < 0.10}
    if 'sitting_recovery' in summary and 'sitting_no_recovery' in summary:
        recovery, deleted = summary['sitting_recovery'], summary['sitting_no_recovery']
        summary['sitting_acceptance'] = {'pass': recovery['ate']['rmse'] < 0.01 and
                                        recovery['static_inliers']['mean'] > deleted['static_inliers']['mean']}
    (args.output / 'validation.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
