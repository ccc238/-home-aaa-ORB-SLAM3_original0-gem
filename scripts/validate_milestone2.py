#!/usr/bin/env python3
"""Run the headless Milestone 2 integration checks (build first with -j1)."""
import argparse
import csv
import json
import re
import subprocess
from collections import Counter
from pathlib import Path


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('/home/aaa/Datasets/TUM/rgbd_dataset_freiburg3_walking_xyz'))
    parser.add_argument('--association', type=Path)
    parser.add_argument('--vocabulary', type=Path, default=root/'Vocabulary/ORBvoc.txt')
    parser.add_argument('--output', type=Path, default=root/'results/milestone2')
    parser.add_argument('--limit', type=int, default=0, help='0: complete sequence for sync/async; disabled check uses at most 100 frames')
    parser.add_argument('--modes', nargs='+', choices=['sync', 'async', 'disabled'], default=['sync', 'async', 'disabled'])
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    association = (args.association or dataset/'associate.txt').resolve()
    available = sum(bool(line.strip()) and not line.lstrip().startswith('#') for line in association.read_text().splitlines())
    if args.limit < 0 or not available:
        parser.error('Need a nonempty association and nonnegative limit')
    expected = min(args.limit, available) if args.limit else available
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    template = (root/'Examples/RGB-D/TUM3.yaml').read_text()
    results = {}
    for mode in args.modes:
        folder = output/mode
        folder.mkdir(exist_ok=True)
        config = template.replace('Dynamic.EnableSemantic: 0', 'Dynamic.EnableSemantic: '+str(int(mode != 'disabled')))
        config = config.replace('Dynamic.SyncSemantic: 1', 'Dynamic.SyncSemantic: '+str(int(mode != 'async')))
        config = config.replace('"weights/yolo11s-seg.onnx"', json.dumps(str(root/'weights/yolo11s-seg.onnx')))
        if mode == 'disabled':
            config = config.replace(json.dumps(str(root/'weights/yolo11s-seg.onnx')), '"/tmp/milestone2-missing-model.onnx"')
        (folder/'settings.yaml').write_text(config)
        count = min(expected, 100) if mode == 'disabled' else expected
        command = [str(root/'Examples/Test/test_semantic_rgbd'), str(args.vocabulary.resolve()),
                   str(folder/'settings.yaml'), str(dataset), str(association), str(folder), str(count), '0']
        (folder/'command.json').write_text(json.dumps(command, indent=2)+'\n')
        print(f'Running {mode}: {count} RGB-D frames', flush=True)
        with (folder/'run.log').open('w') as log:
            process = subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, timeout=1200)
        if process.returncode:
            raise RuntimeError(f'{mode} failed with exit {process.returncode}; see {folder}/run.log')
        rows = list(csv.DictReader((folder/'frames.csv').open()))
        assert len(rows) == count, (mode, len(rows), count)
        summary = (folder/'summary.txt').read_text()
        assert 'Shutdown returned; worker joined. PASS' in summary
        stats = {k:int(v) for k,v in re.findall(r'\b(submitted|processed|dropped|failed|inferences|propagations|max_pending)=(\d+)', summary)}
        keyframes = [(int(f),int(n)) for f,n in re.findall(r'\[Semantic\] keyframe input=(\d+) static_objects=(\d+)', (folder/'run.log').read_text())]
        if mode == 'sync':
            assert all(r['input_id']==r['semantic_frame_id'] for r in rows)
            inferred = [int(r['input_id']) for r in rows if r['inferred']=='1']
            assert inferred[0] == 0 and all(b-a <= 3 for a,b in zip(inferred,inferred[1:]))
            assert stats['inferences'] > 0 and stats['propagations'] > 0 and stats['dropped'] == 0
            assert keyframes and any(n>0 for _,n in keyframes), 'No static keyframe objects stored'
            assert all(rows[f+1]['inferred']=='1' for f,_ in keyframes if f+1 < count), 'Keyframe refresh missed'
        if mode == 'async':
            assert stats['max_pending']<=2 and stats['failed']==0
            assert stats['inferences']>0 and stats['propagations']>0
            for row in rows:
                if row['semantic_frame_id']:
                    source = int(row['semantic_frame_id'])
                    assert source <= int(row['input_id'])
                    assert abs(float(row['semantic_timestamp'])-float(rows[source]['timestamp'])) < 1e-6
        if mode == 'disabled':
            assert stats['submitted']==0 and not keyframes
            assert all(not r['semantic_frame_id'] for r in rows)
        results[mode] = {'frames':count, 'exit_code':process.returncode, **stats,
                         'keyframes':len(keyframes), 'annotated_keyframes':sum(n>0 for _,n in keyframes),
                         'static_objects_in_keyframes':sum(n for _,n in keyframes),
                         'tracking_state_histogram':dict(Counter(r['tracking_state'] for r in rows))}
        (output/'validation.json').write_text(json.dumps(results, indent=2)+'\n')
        print(f'{mode}: PASS {results[mode]}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
