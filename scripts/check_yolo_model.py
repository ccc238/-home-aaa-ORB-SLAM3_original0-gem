#!/usr/bin/env python3
"""Inspect and validate the actual ONNX graph before compiling the decoder."""
import argparse
import onnx

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('model', nargs='?', default='weights/yolo11s-seg.onnx')
args = parser.parse_args()
model = onnx.load(args.model)
for label, nodes in [('IN', model.graph.input), ('OUT', model.graph.output)]:
    print(label + ':', [(node.name, [d.dim_value or d.dim_param
          for d in node.type.tensor_type.shape.dim]) for node in nodes])
print('IR:', model.ir_version, 'OPSET:', [(v.domain, v.version) for v in model.opset_import])
onnx.checker.check_model(model)
print('Model check: PASS')
