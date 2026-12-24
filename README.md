# nanosat-cloudscreen

Onboard cloud screening for small Earth-observation satellites: a small segmentation
model that marks clouds and cloud shadows in each image tile, compressed from FP32 to
INT8 so it fits the size, power and speed limits of an onboard AI computer.

**Why it matters.** A nanosatellite's downlink is the bottleneck: a single raw scene can
take several ground-station passes to send down, and a large part of it is often cloud.
Screening tiles on board and sending only the usable ones (or only the cloud mask) saves
most of that bandwidth. This repo shows the AI part of that pipeline working end to end on
real Sentinel-2 data, and measures what INT8 compression costs and gains.

## Results

Held-out test split, 500 tiles of 512 x 512 px. Both models run through ONNX Runtime on the
same laptop CPU (Intel Core i5-12450HX), batch size 1, median of 50 runs.

| Metric | FP32 | INT8 | Change |
|---|---:|---:|---:|
| Model size (MB) | 26.50 | 7.05 | 3.8x smaller |
| CPU time per 512x512 tile (ms) | 69.9 | 48.2 | 1.45x faster |
| mIoU (%) | 64.9 | 63.3 | -1.7 pts |
| Cloud recall (%) | 85.0 | 83.8 | -1.2 pts |
| Cloud precision (%) | 89.9 | 88.8 | -1.1 pts |
| Pixel accuracy (%) | 86.3 | 85.2 | -1.2 pts |
| IoU clear (%) | 85.3 | 83.2 | -2.1 pts |
| IoU thick cloud (%) | 79.7 | 78.2 | -1.5 pts |
| IoU thin cloud (%) | 40.5 | 39.5 | -0.9 pts |
| IoU cloud shadow (%) | 54.2 | 52.1 | -2.1 pts |

*Cloud* = thick + thin cloud, the classes the onboard decision uses. For reference, the FP32
model in PyTorch on the laptop GPU (RTX 2050) takes 21.2 ms per tile.

**Against the targets set for a flight model** (under 10 MB, at most 2 points of accuracy
lost, at most 0.1 s per tile): the INT8 model is 7.05 MB, loses 1.7 points of mIoU and
1.2 points of cloud recall, and runs in 48 ms per tile on a laptop CPU.

**Where it is weak:** thin cloud (40 % IoU) and cloud shadow (54 %) are hard classes;
thin cloud is often confused with thick cloud (second row of the figure below). For a
keep/discard decision this matters less than it looks, because both count as cloud.

Full numbers: [`results/results.json`](results/results.json); training log:
[`results/training_history.json`](results/training_history.json).

![Example tiles](results/examples.png)

*Rows: a clear tile, a cloudy tile, a mixed tile and a shadow-heavy tile from the test set.
Columns: Sentinel-2 RGB, the human label, the FP32 prediction and the INT8 prediction.
Green = clear, white = thick cloud, light blue = thin cloud, dark grey = cloud shadow.*

### Onboard decision demo

A simple rule on top of the INT8 mask: *discard a tile if 60 % or more of it is cloud*.

On the 500 test tiles it discards 121 tiles and keeps 379, cutting the raw data to send from
1,049 MB to 795 MB (24 % less) on this test set. Of the 121 discarded tiles, 107 really were
mostly cloud; 14 were usable tiles discarded by mistake. The saving depends on how cloudy the
imaged region is: globally, about two thirds of the Earth is cloud-covered at any time.
The threshold is a mission choice: lowering it saves more downlink but drops more usable tiles.
Numbers: [`results/downlink_decision.json`](results/downlink_decision.json).

![Training curve](results/training_curve.png)

## What was done

| Step | Choice | Why |
|---|---|---|
| Data | CloudSEN12+ L1C, high-quality expert labels, 896 train / 300 val / 500 test tiles of 512 x 512 px, using the dataset's own train/validation/test splits | Global, peer-reviewed cloud dataset; CC0 licence |
| Bands | B02, B03, B04, B08 (blue, green, red, near-infrared) | The bands a small-satellite multispectral imager is most likely to have |
| Classes | clear, thick cloud, thin cloud, cloud shadow | CloudSEN12 label scheme |
| Model | U-Net with a MobileNetV2 encoder (6.6 M parameters), ImageNet-initialised | Small, built from operations that quantise well |
| Training | 30 epochs, 256 px random crops with flips/rotations, AdamW + one-cycle LR, cross-entropy + Dice, mixed precision | Fits a 4 GB laptop GPU |
| Compression | ONNX export, post-training static INT8 quantisation (ONNX Runtime, QDQ, per-channel weights, 200 calibration tiles from the train split) | No retraining needed; the same ONNX file can be built into a TensorRT INT8 engine |
| Evaluation | Held-out test split, full 512 x 512 tiles; both models run through ONNX Runtime on the same CPU | Like-for-like comparison |

## Honest limits

- Timings are from a laptop CPU (and GPU for reference), **not** from flight hardware.
  On a Jetson-class board the INT8 model would be built with TensorRT and timed there.
- The training set is a subset of CloudSEN12+: 896 of the 8,490 high-quality training
  tiles (the ones that downloaded from the first 1,200 of a random selection; the rest were
  skipped after network drops). More data and longer training would raise accuracy.
- The best checkpoint was picked on the validation split (66.7 % mIoU); the test split was
  used only once, for the table above.
- Bright snow and ice can look like cloud in visible and near-infrared bands (first row of
  the figure); a shortwave-infrared band would help separate them, if the imager has one.
- Sentinel-2 is a stand-in for the satellite's own imager. A real deployment would fine-tune
  on images from that sensor (or simulated from it), with its bands and resolution.
- Post-training quantisation only. If a class lost more accuracy than allowed,
  quantisation-aware training would be the next step.

## Reproduce

Windows or Linux, Python 3.10+, an NVIDIA GPU recommended.

```bash
python -m venv .venv && . .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
pip install -e .

python scripts/download_weights.py                    # ImageNet weights for the encoder
python scripts/prepare_data.py --max-download 1200    # CloudSEN12+ subset (~7 GB)
python scripts/train.py --epochs 30 --workers 0       # FP32 model -> checkpoints/
python scripts/export_quantize.py                     # ONNX FP32 + INT8 -> models/
python scripts/benchmark.py                           # accuracy, size, speed -> results/
python scripts/make_figures.py                        # figures + downlink demo -> results/
```

## Repository layout

```
src/cloudscreen/   data loading, model, metrics
scripts/           one script per pipeline step
models/            the trained INT8 model (cloudscreen_int8.onnx, input 1 x 4 x 512 x 512,
                   reflectance 0-1 in band order B02, B03, B04, B08)
results/           tables, figures and JSON written by the scripts
```

## Data and credits

- CloudSEN12+: Aybar et al., *CloudSEN12, a global dataset for semantic understanding of
  cloud and cloud shadow in Sentinel-2*, Scientific Data 9, 782 (2022), and the CloudSEN12+
  release (CC0). Read with `tacoreader`.
- Contains modified Copernicus Sentinel-2 data.
- Model code: `segmentation-models-pytorch`; quantisation: ONNX Runtime.
