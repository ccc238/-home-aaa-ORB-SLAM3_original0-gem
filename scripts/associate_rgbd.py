#!/usr/bin/env python3
"""TUM associate rule: greedy smallest |t_rgb-t_depth|, one-to-one, <20ms.
Reference: https://cvg.cit.tum.de/data/datasets/rgbd-dataset/tools
"""
import argparse
from pathlib import Path


def load(path):
    rows = {}
    for line in Path(path).read_text().splitlines():
        fields = line.split()
        if fields and not fields[0].startswith('#'):
            rows[float(fields[0])] = (fields[0], fields[1])
    return rows


def associate(sequence, output):
    rgb, depth = load(sequence / 'rgb.txt'), load(sequence / 'depth.txt')
    pairs = sorted((abs(a-b), a, b) for a in rgb for b in depth if abs(a-b) < 0.02)
    used_rgb, used_depth, matches = set(), set(), []
    for _, a, b in pairs:
        if a not in used_rgb and b not in used_depth:
            used_rgb.add(a)
            used_depth.add(b)
            matches.append((a, b))
    with output.open('w') as stream:
        stream.write('# RGB timestamp file depth timestamp file; offset=0 max_difference=0.02\n')
        for a, b in sorted(matches):
            stream.write(f'{rgb[a][0]} {rgb[a][1]} {depth[b][0]} {depth[b][1]}\n')
    print(f'{output}: {len(matches)} one-to-one pairs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sequence', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    associate(args.sequence, args.output)
