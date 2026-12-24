"""Export the trained FP32 model to ONNX and quantise it to INT8.

    python scripts/export_quantize.py

Post-training static quantisation with ONNX Runtime:
  1. export the PyTorch model to ONNX (fixed 1 x 4 x 512 x 512 input, the
     tile size used onboard),
  2. pre-process the graph (fold BatchNorm into Conv, infer shapes),
  3. run calibration tiles from the *training* split through the model to
     measure activation ranges,
  4. write INT8 weights and activations in QDQ format (per-channel weights).
The same ONNX file can later be built into a TensorRT INT8 engine for a Jetson.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from cloudscreen.data import load_split, normalise
from cloudscreen.model import build_model

INPUT_NAME = "image"


class TileReader(CalibrationDataReader):
    def __init__(self, data_dir, n_tiles, seed=0):
        images, _, ok = load_split(data_dir, "train")
        rng = np.random.default_rng(seed)
        self.idx = rng.choice(ok, size=min(n_tiles, len(ok)), replace=False)
        self.images = images
        self.it = iter(self.idx)

    def get_next(self):
        i = next(self.it, None)
        if i is None:
            return None
        return {INPUT_NAME: normalise(np.asarray(self.images[i]))[None]}

    def rewind(self):
        self.it = iter(self.idx)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data")
    p.add_argument("--checkpoint", default="checkpoints/best_fp32.pth")
    p.add_argument("--out", default="models")
    p.add_argument("--calib-tiles", type=int, default=200)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fp32, prep, int8 = out / "cloudscreen_fp32.onnx", out / "cloudscreen_fp32_prep.onnx", out / "cloudscreen_int8.onnx"

    model = build_model(pretrained_init=None)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    dummy = torch.zeros(1, 4, 512, 512)
    torch.onnx.export(model, dummy, fp32, input_names=[INPUT_NAME], output_names=["logits"],
                      opset_version=17, dynamo=False)
    print(f"exported {fp32}")

    quant_pre_process(str(fp32), str(prep))
    quantize_static(
        str(prep), str(int8),
        calibration_data_reader=TileReader(args.data, args.calib_tiles),
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
    )
    print(f"quantised {int8}")
    for f in (fp32, int8):
        print(f"{f.name}: {f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
