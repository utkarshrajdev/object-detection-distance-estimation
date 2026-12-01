# Object Detection + Distance Estimation for Robot Navigation

**Author:** Ansh Raj

This project detects navigation-relevant objects (**cones, barriers, stop signs**) and estimates **how far each one is from the robot**, using camera geometry (focal length, object size, camera height and pitch). It then looks at ways to make the detector **run efficiently on edge hardware**.

<p align="center"><img src="docs/images/cones_annotated.jpg" width="720" alt="Cones annotated with distances"></p>

## Index
1. [Results at a glance](#1-results-at-a-glance)
2. [Quick start](#2-quick-start)
3. [How it works](#3-how-it-works)
4. [Object detection (transfer learning)](#4-object-detection-transfer-learning)
5. [Distance estimation](#5-distance-estimation)
6. [Edge optimization](#6-edge-optimization)
7. [Extra credit](#7-extra-credit)
8. [Project structure](#8-project-structure)
9. [Reproducing every result](#9-reproducing-every-result)
10. [Limitations and next steps](#10-limitations-and-next-steps)
11. [Contact](#11-contact)

---

## 1. Results at a glance

| What | Result |
|---|---|
| Detection | YOLO11n, fine-tuned from COCO weights. Cone mAP50 **0.975** (mAP50-95 0.658) on held-out human-labelled images |
| Distance | Size cue + ground-plane cue, fused by inverse variance. Every box is labelled like `Cone, 4.5m` |
| Speed (Apple M2) | **70.6 FPS** on GPU (MPS), **28.7 FPS** on CPU for YOLO11n at 640 px |
| Quantization | Static INT8 ONNX: **3.3× smaller, 1.33× faster on CPU** (38.1 FPS), no measurable mAP loss |
| Extra credit | Bird's-eye view via homography, stereo disparity–depth derivation and code, optical-flow tracking |
| Tests | 36 unit tests on geometry, BEV and dataset converters (`pytest`) |

| Bird's-eye view (homography) | Optical-flow tracking |
|---|---|
| <img src="docs/images/bev.jpg" width="420"> | <img src="docs/images/tracking.jpg" width="420"> |

## 2. Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest -q                                            # 36 tests

# Detect and annotate distances: pretrained COCO model (stop signs only) ...
python scripts/infer.py --weights yolo11n.pt --source assets --out results/infer
# ... zero-shot cones, barriers and stop signs with YOLO-World ...
python scripts/infer.py --weights yolov8s-worldv2.pt --source assets --out results/infer_world
# ... or the fine-tuned model shipped in models/ (FP32 or INT8), on images, a video or a webcam
python scripts/infer.py --weights models/nav_yolo11n.pt --imgsz 416 --source assets
python scripts/infer.py --weights models/nav_yolo11n_int8_static.onnx --imgsz 416 --source video.mp4
```

- Weights such as `yolo11n.pt` download automatically on first use.
- Each run writes annotated images or video plus a `detections.json` holding the box, score, distance, lateral offset, uncertainty and the cues used.
- Set your camera in `configs/camera.yaml`: intrinsics (or a field of view), mounting height and pitch. `scripts/calibrate_camera.py` fills it in from chessboard photos, and `--horizon <row>` sets the pitch from a single visible horizon.

## 3. How it works

```
frame ─► YOLO detector ─► label → nav class ─► distance cues ───────────► fuse ─► "Cone, 4.5m"
          (.pt/.onnx/int8)   (objects.yaml)      • height: Z = f·H/h_px     (inverse
                                                 • width:  Z = f·W/w_px      variance)
                                                 • ground: Z = h/tan(θ+α)
```

| Module | Responsibility |
|---|---|
| `robonav/detector.py` | Wraps Ultralytics YOLO, YOLO-World and ONNX / INT8 models behind one interface |
| `robonav/classes.py` | Maps any model or dataset label (`traffic cone`, `movable_object.trafficcone`, …) to a navigation class with size priors |
| `robonav/distance.py` | Geometric distance cues, their uncertainty, and the fusion step |
| `robonav/pipeline.py` | Ties detect → classify → measure → annotate together |

Everything is configured through YAML; there are no magic numbers in the code.

## 4. Object detection (transfer learning)

### Model choice
- **YOLO11n**, starting from COCO-pretrained weights: 2.6 M parameters, real-time on CPU, and exportable to ONNX, TensorRT or TFLite.
- COCO already includes a `stop sign` class, so the pretrained backbone and features transfer directly.

### Datasets: the BDD100K gap
BDD100K's 10 detection classes (car, pedestrian, traffic sign, …) include **no cone, barrier or stop-sign class**. Stop signs are folded into the generic `traffic sign` class. The pipeline therefore supports three complementary data routes (`scripts/prepare_data.py`):

| Source | Provides | Converter |
|---|---|---|
| nuImages | `movable_object.trafficcone` → cone, `movable_object.barrier` → barrier | `nuimages` |
| COCO | `stop sign` → stop_sign, plus background negatives | `coco` |
| BDD100K | (a) driving-domain pre-training on its 10 classes, (b) **pseudo-labelled** cones, barriers and stop signs | `bdd100k`, `scripts/autolabel.py` |
| Any VOC / YOLO / Roboflow export | Class-remapped import | `voc`, `yolo` |

**Pseudo-labelling turns BDD100K into usable training data.** An open-vocabulary teacher, YOLO-World, reliably finds cones and stop signs zero-shot (it is also selectable at inference time). `autolabel.py` runs the teacher once, offline, over BDD100K frames. The small YOLO11n student is then fine-tuned on those labels. The result is a fast edge model distilled from a slow teacher model.

### Training recipe (`scripts/train.py`)
- Stage 1: train with the backbone frozen (`--freeze 10`) so only the neck and head adapt. This step is fast and safe even with little data.
- Stage 2 (optional): full fine-tune with `--freeze 0 --lr0 0.002`.
- Augmentation: no vertical flips (the scenes have a fixed up-direction) and moderate scale jitter, since cones are small objects.

### Demo fine-tune run in this repo
The full nuImages, COCO and BDD100K downloads need registration and roughly 100 GB, so the end-to-end pipeline was proven on a small public set:

| Part | Images | Labels |
|---|---|---|
| Train | 36 human-labelled cone images ([HF Traffic_Cone](https://huggingface.co/datasets/Junhan0518/Traffic_Cone)) | 167 cones |
| Train | 204 images **pseudo-labelled by YOLO-World** | 606 cones, 6 stop signs |
| Train | 128 coco128 images | 2 stop-sign images, 126 background negatives |
| Val | 12 held-out **human-labelled** images | 47 cones |

- Result: YOLO11n with a frozen backbone, 40 epochs at 416 px on an Apple M2 GPU, about 5 minutes. Cone **mAP50 0.975, mAP50-95 0.658**.
- **Run 1** (cones only, almost no negatives) reached mAP50 0.93 but fired on orange barrier panels, cars and empty road. **Run 2** added the 126 coco128 background images, which removed those false positives and raised mAP50 to 0.975. With only 8 stop-sign examples, run 2 also detects stop signs, because the frozen COCO backbone keeps its stop-sign features.

| Run 1: false positives | Run 2: with negatives |
|---|---|
| <img src="docs/images/finetuned_v1_false_positives.jpg" width="420"> | <img src="docs/images/finetuned_cones.jpg" width="420"> |
- Training curves: [docs/images/training_curves.png](docs/images/training_curves.png). Weights: `models/nav_yolo11n.pt` (5 MB) and `models/nav_yolo11n_int8_static.onnx` (3 MB).
- The val set is tiny (12 images), so the numbers carry wide error bars. They prove the pipeline works; they are not a final benchmark.

## 5. Distance estimation

Full derivations are in **[docs/GEOMETRY.md](docs/GEOMETRY.md)**. In short:

| Cue | Formula | Best when | Skipped when |
|---|---|---|---|
| Height | `Z = fy · H_real / h_px` | Always applicable, including pole-mounted signs | Box cut at top or bottom |
| Width | `Z = fx · W_real / w_px` | Rigid widths (sign, cone base) | Box cut at a side; barriers (length varies) |
| Ground contact | `Z = h_cam / tan(pitch + atan((v_bottom − cy)/fy))` | Near range, objects on the floor | Stop signs (raised); box bottom cut; rows above the horizon |

- **Fusion.** Each cue gets a 1-σ error from error propagation: box jitter, real-size spread, and pitch uncertainty. The cues are combined by inverse-variance weighting, so near objects lean on the ground cue and far objects on the size cue, without hand-tuned thresholds.
- **Output.** Distance = `hypot(lateral, depth)` with `lateral = (u − cx)·Z/fx`. The uncertainty `σ` is included in the JSON.
- **Truncation.** If no cue is valid because the object is cut off by the frame, the size value is reported as an upper bound: `Cone, <8.3m`.
- **Resolution.** Intrinsics are rescaled automatically to the frame resolution.
- **Verification.** Unit tests render boxes from known 3D positions (several depths, lateral offsets and pitches) and recover the depth exactly. Noisy boxes are tested too: the fused estimate is never worse than the worst single cue.

## 6. Edge optimization

Measured on an **Apple M2** (8-core CPU, MPS GPU), 640 px input, 60 timed iterations after 10 warm-up runs. FPS is **end-to-end**: pre-processing, inference and NMS (`scripts/benchmark.py`).

| Model | Device | Size (MB) | gzip (MB) | Inference (ms) | End-to-end (ms) | FPS |
|---|---|---:|---:|---:|---:|---:|
| yolo11n.pt (FP32 baseline) | CPU | 5.6 | 5.0 | 33.8 | 34.9 | 28.7 |
| yolo11n.pt (FP32 baseline) | **GPU (MPS)** | 5.6 | 5.0 | 12.0 | 14.2 | **70.6** |
| yolo11n.onnx (ONNX Runtime FP32) | CPU | 10.7 | 9.3 | 34.4 | 37.3 | 26.8 |
| **yolo11n INT8 static (QDQ)** | CPU | **3.3** | 2.3 | **23.5** | 26.3 | **38.1** |
| yolo11n INT8 dynamic | CPU | 3.1 | 1.9 | 40.3 | 43.2 | 23.2 |
| yolo11n 30 % L1-pruned | CPU | 5.6 | **4.3** | 30.8 | 31.8 | 31.4 |
| yolo11n 30 % L1-pruned | GPU (MPS) | 5.6 | 4.3 | 12.4 | 14.8 | 67.7 |
| yolov8n.pt (other light backbone) | CPU / GPU | 6.5 | 6.0 | 32.3 / 15.5 | 33.3 / 18.5 | 30.0 / 54.2 |
| yolo11s.pt (bigger backbone) | CPU / GPU | 19.3 | 17.7 | 66.7 / 19.2 | 67.8 / 21.2 | 14.8 / 47.1 |

**Accuracy, before vs after** (fine-tuned cone model, held-out val set, 416 px, `scripts/evaluate.py`):

| Variant | mAP50 | mAP50-95 | Precision | Recall |
|---|---:|---:|---:|---:|
| FP32 PyTorch (before) | 0.945 | 0.655 | 0.953 | 0.859 |
| FP32 ONNX | 0.950 | 0.684 | 0.977 | 0.886 |
| **INT8 static ONNX** (after) | **0.981** | 0.654 | 0.977 | 0.891 |
| INT8 dynamic ONNX | 0.946 | 0.676 | 0.976 | 0.874 |
| 30 % L1-pruned, no re-training | 0.947 | 0.659 | 0.946 | 0.894 |

With only 12 validation images (47 cones), differences of a few points are noise: quantization and pruning caused **no measurable accuracy loss** here. A larger val set is needed to resolve sub-1 % effects. This table uses `batch=1` evaluation, which is why its FP32 mAP50 (0.945) differs slightly from the training-time validation (0.975).

**Visual, before vs after** (FP32 left, static INT8 right, `scripts/compare.py`):

<img src="docs/images/compare_int8.jpg" width="860">

### Findings
- **Static INT8 is the clear winner on CPU**: 3.3× smaller and 1.33× faster, with no measurable accuracy cost on the val set.
  - Calibration uses about 100 training images.
  - The detection head's box decoding (DFL, concat, sigmoid) is deliberately kept in FP32, because quantizing it damages localization.
- **Dynamic INT8 is slower than FP32** on this CPU. Its `ConvInteger` kernels re-quantize activations on every call, which suits RNNs and transformers but not CNNs.
- **Unstructured pruning** (25 % of conv weights zeroed, head excluded) keeps mAP but **does not speed up dense runtimes**. It only shrinks the compressed file (5.0 → 4.3 MB). A real speed-up needs structured channel pruning (e.g. `torch-pruning`'s DepGraph) followed by fine-tuning, or a sparse-aware runtime.
- **Lightweight backbone.** YOLO11n beats YOLOv8n on GPU at similar CPU speed and accuracy, and is about 2× faster than YOLO11s, so it is the default.
- **The GPU gives about 2.5× over CPU** for the same model.
- Further options: FP16 on CUDA (`scripts/optimize.py fp16`), a smaller input size (e.g. 416 px, which this model was trained at, cuts compute by about 2.4×), and running the detector every N frames with optical-flow tracking in between (section 7).

## 7. Extra credit

| Topic | Where | What |
|---|---|---|
| Epipolar geometry | `docs/GEOMETRY.md §7`, `robonav/geometry/stereo.py` | Derivation from `x₂ᵀEx₁ = 0` to rectified stereo, `Z = f·B/d`, error `σ_Z = Z²σ_d/(fB)`; SGBM disparity and per-box median depth |
| Homography / BEV | `robonav/geometry/bev.py`, `scripts/bev_demo.py` | Ground-plane homography `H = K·R(θ)·A` built from calibration (no manual points), warped to a metric bird's-eye view with detections plotted. Pitch can be set from the horizon. A test proves it matches the ground cue |
| Optical flow | `robonav/tracking/flow_tracker.py`, `scripts/track_demo.py` | Pyramidal Lucas–Kanade with a forward–backward check, IoU association and stable track IDs. Shows distance and approach speed per cone, and runs the detector only every N frames |

## 8. Project structure

```
configs/          camera.yaml (intrinsics, mount, noise) · objects.yaml (classes, size priors, aliases)
robonav/          library code
  camera.py         pinhole model, FOV/scale helpers, pitch from horizon
  classes.py        label → nav-class registry
  distance.py       geometric cues + inverse-variance fusion
  detector.py       YOLO / YOLO-World / ONNX wrapper
  pipeline.py       detect → measure → annotate
  annotate.py       drawing ("Cone, 1.5m")
  data/             BDD100K, nuImages, COCO, VOC, YOLO converters
  optimize/         ONNX export, INT8 quantization, pruning, benchmarking
  geometry/         BEV homography, stereo
  tracking/         optical-flow tracker
scripts/          CLI entry points (prepare_data, autolabel, train, infer, optimize,
                  evaluate, benchmark, compare, bev_demo, track_demo, calibrate_camera)
tests/            pytest suite
docs/             GEOMETRY.md derivations, README images
assets/           sample images (credits in assets/ATTRIBUTION.md)
models/           fine-tuned weights (FP32 .pt + INT8 .onnx)
results/          benchmark / accuracy tables and annotated outputs
```

## 9. Reproducing every result

```bash
# demo dataset (cones: human + pseudo labels; coco128: stop signs + negatives)
python scripts/prepare_data.py voc --annotations datasets/raw/hf_cones/cone_dataset/annotations \
    --images datasets/raw/hf_cones/cone_dataset --out datasets/nav_demo --prefix hfcone --val-fraction 0.25
python scripts/autolabel.py --images datasets/raw/hf_cones/unlabeled --out datasets/nav_demo --teacher yolov8s-worldv2.pt
python scripts/prepare_data.py yolo --images datasets/raw/coco128/images/train2017 \
    --labels datasets/raw/coco128/labels/train2017 --out datasets/nav_demo --map 11=stop_sign --prefix coco128

# train, then optimize
python scripts/train.py --data datasets/nav_demo/data.yaml --weights yolo11n.pt --epochs 40 --imgsz 416 --freeze 10
python scripts/optimize.py export   --weights best.pt --imgsz 416
python scripts/optimize.py quantize --onnx best.onnx --mode static --imgsz 416 --calib datasets/nav_demo/images/train
python scripts/optimize.py quantize --onnx best.onnx --mode dynamic
python scripts/optimize.py prune    --weights best.pt --amount 0.3

# measure
python scripts/evaluate.py  --data datasets/nav_demo/data.yaml --imgsz 416 --models best.pt best.onnx best_int8_static.onnx
python scripts/benchmark.py --models yolo11n.pt yolo11n.onnx yolo11n_int8_static.onnx --images assets
python scripts/compare.py   --before best.onnx --after best_int8_static.onnx --images assets

# extra credit
python scripts/bev_demo.py --image assets/dashcam_stop_sign.jpg --weights yolov8s-worldv2.pt --horizon 585
python scripts/make_synthetic_approach.py --image assets/cones_roadside.jpg --out results/approach.mp4
python scripts/track_demo.py --video results/approach.mp4 --weights yolov8s-worldv2.pt --detect-every 3
```

Full-scale training uses the same commands with the nuImages, COCO and BDD100K converters (examples are at the top of `scripts/prepare_data.py`).

## 10. Limitations and next steps

- **Data scale.** The demo model was trained on about 370 images and has no barrier examples. Next step: nuImages cones and barriers, COCO stop signs, and BDD100K pseudo-labels from a larger teacher (`yolov8x-worldv2`).
- **Distance accuracy depends on calibration.** The sample photos come from unknown cameras, so their distances are illustrative. On a real robot, calibrate (`calibrate_camera.py`) and set the mounting height and pitch. Then validate with a tape measure at 1–10 m.
- **Size priors** assume standard 0.70 m road cones. Small robotics cones (0.3–0.45 m) need `height_m` changed in `objects.yaml`.
- **Flat-ground assumption** for the ground cue. Fusion down-weights it at range, but slopes still bias it.
- **Structured pruning** plus fine-tuning, and TensorRT or OpenVINO INT8 deployment on the actual target board (Jetson or Raspberry Pi), are the next optimization steps.

## 11. Contact

| | |
|---|---|
| **Name** | Ansh Raj |
| **Phone** | +91 6200560676 |
| **Email** | [anshraj432k@gmail.com](mailto:anshraj432k@gmail.com) |
| **GitHub** | [anshraj6200](https://github.com/anshraj6200) |
