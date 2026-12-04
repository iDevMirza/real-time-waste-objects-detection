# Real-Time Waste Detection for Environmental Sustainability

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![YOLO11](https://img.shields.io/badge/YOLO11n-Object%20Detection-2563eb) ![MobileNetV3](https://img.shields.io/badge/MobileNetV3-Classification-7c3aed) ![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?logo=opencv&logoColor=white) ![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)

A lightweight, real-time multi-object waste detection system combining **YOLO11n** for object localisation and **fine-tuned MobileNetV3-Large (MobileNetV3-Large-FT)** for six-class waste classification. The project explores efficient computer vision for intelligent waste management, recycling and environmental sustainability, with future mobile deployment as a design goal.

## Overview

High image classification accuracy does not necessarily translate into reliable object detection in an uncontrolled environment. Initial experiments with Sliding Window and Selective Search generated numerous candidate regions, resulting in computational overhead and false-positive predictions on people, clothing and background objects.

The hybrid approach replaces exhaustive region proposals with a learned object detector. It reuses the existing MobileNetV3 classification checkpoint without additional training or an out-of-distribution (OOD) dataset. Temporal filtering and persistent tracking improve the consistency of the live display.

## Key features

- Real-time webcam inference and static-image testing.
- Multi-object localisation using pretrained YOLO11n.
- Batched six-class waste material classification using MobileNetV3-Large-FT.
- Category allowlisting to reduce irrelevant object proposals.
- Independent object IDs, bounding-box smoothing and temporal probability smoothing.
- Confidence hysteresis and tolerance for short detection interruptions.
- CUDA acceleration and optional mixed-precision inference.
- Latest-frame processing to avoid an accumulating video-frame queue.
- Live camera FPS, AI FPS, latency and candidate statistics.

## System architecture

```mermaid
flowchart TD
    A[Webcam or static image] --> B[YOLO11n object localisation]
    B --> C{Allowed object category?}
    C -->|No| D[Discard candidate]
    C -->|Yes| E[Crop and preprocess to 224 x 224 RGB]
    E --> F[MobileNetV3-Large-FT batch classification]
    F --> G[Confidence filtering]
    G --> H{Input mode}
    H -->|Static image| J[Coloured boxes and waste labels]
    H -->|Live camera| I[IoU tracking and temporal probability smoothing]
    I --> K[Confidence hysteresis and label stabilisation]
    K --> J
```

YOLO determines **where** a candidate object is located. MobileNetV3 determines **which waste category** the object most closely resembles. Only allowed YOLO categories are forwarded to the classifier. If no candidates are accepted, the classifier is skipped; existing tracks expire after a brief retention period.

### Supported waste categories

| Class | Bounding-box colour |
| --- | --- |
| Cardboard | Orange |
| Glass | Green |
| Metal | Yellow |
| Paper | Purple |
| Plastic | Blue |
| Trash | Red |

The classification label order is `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash`.

## Technology stack

| Component | Technology |
| --- | --- |
| Object detection | Ultralytics YOLO11n |
| Classification | TIMM MobileNetV3-Large (`mobilenetv3_large_100`) |
| Deep learning | PyTorch, Torchvision |
| Image processing | OpenCV, NumPy, Pillow |
| Tracking | IoU-based association and temporal smoothing |
| Hardware acceleration | NVIDIA CUDA, optional FP16 |
| Development platform | Python, Windows |

## Project structure

```text
real-time-waste-objects-detection/
├── models/
│   ├── MobileNetV3-Large-FT.pt
│   └── yolo11n.pt
├── images/
│   └── test.jpg
├── outputs/
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── model.py
│   ├── preprocessing.py
│   ├── yolo_localizer.py
│   ├── detector.py
│   ├── tracker.py
│   └── visualization.py
├── test_image.py
├── test_camera.py
├── benchmark_gpu.py
├── check_gpu.py
├── requirements.txt
└── README.md
```

Legacy Sliding Window, Selective Search and OOD experiments may be retained separately. They are not required by the hybrid pipeline.

## Installation

### 1. Set up the environment

Clone or download this repository, then open a PowerShell terminal in the project root.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

For GPU inference, install a compatible CUDA-enabled PyTorch and Torchvision build using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). The application can also run on CPU, although performance may differ.

```powershell
python -m pip install -r requirements.txt
```

The required packages are `torch`, `torchvision`, `timm`, `ultralytics`, `opencv-python`, `numpy` and `Pillow`. If using an existing working CUDA environment, avoid replacing its PyTorch installation unnecessarily.

### 2. Prepare model weights

Create the `models/` directory if necessary and place your trained `MobileNetV3-Large-FT.pt` checkpoint inside it. The loader expects the original six-class MobileNetV3-Large state dictionary.

Download the official [YOLO11n pretrained weights](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt), or run:

```powershell
python -c "from pathlib import Path; from ultralytics import YOLO; Path('models').mkdir(exist_ok=True); YOLO('models/yolo11n.pt')"
```

Expected model files:

```text
models/MobileNetV3-Large-FT.pt
models/yolo11n.pt
```

The MobileNetV3 checkpoint must be supplied separately if it is not included in the repository. No additional training is required to run the hybrid prototype with these weights.

### 3. Verify the installation

```powershell
python -c "import torch; print(torch.__version__); print('CUDA available:', torch.cuda.is_available())"
python -m src.model
```

The classifier test should return a tensor of shape `[1, 6]`.

## Usage

### Static-image detection

Place a test image at `images/test.jpg` (or change `IMAGE_PATH` in `src/config.py`).

```powershell
python test_image.py
```

The application displays detections, prints inference statistics and saves an annotated image to `outputs/hybrid_detection.jpg`.

### Real-time camera detection

```powershell
python test_camera.py
```

| Control | Action |
| --- | --- |
| Q / Esc | Exit |
| P | Pause or resume inference |
| R | Reset tracking |
| H | Toggle performance statistics |
| Window close button | Close the preview |

### Debug and benchmark

```powershell
python benchmark_gpu.py
```

The raw YOLO debug script, if included, displays detections without the production category allowlist. It helps distinguish missed localisation from classification rejection. The existing GPU benchmark measures classifier inference; use the hybrid detector timings for end-to-end pipeline measurements.

## Configuration

Adjust `src/config.py` to tune the accuracy, stability and latency trade-offs.

| Parameter | Starting value | Purpose |
| --- | ---: | --- |
| `YOLO_IMAGE_SIZE` | 640 | Detector input resolution |
| `YOLO_CONFIDENCE` | 0.25 | Minimum localisation confidence |
| `YOLO_IOU_THRESHOLD` | 0.45 | YOLO NMS threshold |
| `MAX_DETECTIONS` | 50 | Maximum YOLO detections |
| `IMAGE_SIZE` | 224 | Classifier crop resolution |
| `BATCH_SIZE` | 8 | Classifier batch size |
| `CONFIDENCE_THRESHOLD` | 0.45 | Minimum classifier confidence |
| `NEW_TRACK_CONFIDENCE` | 0.70 | New object creation threshold |
| `EXISTING_TRACK_CONFIDENCE` | 0.45 | Existing object maintenance threshold |
| `MIN_CONFIRMATIONS` | 3 | Initial tracking confirmations |
| `MAX_MISSED` | 8 | Tolerated missed inference updates |
| `MAX_TRACK_AGE` | 0.75 s | Track expiry time |
| `PROBABILITY_SMOOTHING` | 0.25 | Weight of new class probabilities |
| `LABEL_SWITCH_MARGIN` | 0.15 | Required confidence advantage for a label change |
| `LABEL_SWITCH_CONFIRMATIONS` | 4 | Required label-switch confirmations |

These values are development defaults, not optimised operating points. Lower confidence thresholds may improve recall at the expense of additional false positives. A smaller YOLO input resolution (e.g. 480 or 320) may improve speed while reducing small-object detection performance.

## Preliminary experimental results

### Classification baseline

The original MobileNetV3-Large-FT training notebook reports the following test-set classification metrics:

| Metric | Result |
| --- | ---: |
| Accuracy | 96.66% |
| Macro F1-score | 96.41% |

These are **image classification metrics**, not object detection metrics.

### Prototype inference performance

Observed during webcam prototype testing on an NVIDIA GeForce RTX 2050 (4 GB VRAM):

| Metric | Selective Search + MobileNetV3 | YOLO11n + MobileNetV3 | Observed change |
| --- | ---: | ---: | ---: |
| Detection pipeline latency | 629 ms | 44.4 ms | 92.9% lower |
| AI processing FPS | 1.59 | 15.19 | 9.55× higher |
| Camera preview FPS | 15.4 | 15.6 | — |

These figures are individual observations from earlier prototype screenshots, not a controlled benchmark. The frames, candidate counts and acceptance outcomes differ; in particular, the hybrid snapshot had two candidates and no accepted detections. They demonstrate preliminary processing-speed potential, not validated improvements in detection accuracy. The final tracking revision has not been formally benchmarked here.

## Current limitations

- COCO-pretrained YOLO11n has no dedicated classes for many waste items, including aluminium cans, cardboard boxes and snack wrappers. The classifier cannot recover objects that the detector misses.
- An allowed object, such as a reusable bottle or cup, is not necessarily discarded waste.
- The six-class classifier lacks a dedicated non-waste class. Category filtering reduces exposure to arbitrary background crops but does not guarantee rejection of all non-waste objects.
- Tracking retains the last observed location briefly; fast movements or removal of objects can result in temporary box lag.
- Performance depends on lighting, occlusion, camera resolution, hardware and scene complexity.
- Mobile deployment and formal object detection evaluation remain future work.

## Future development

- [x] Train and evaluate a lightweight waste image classifier.
- [x] Explore Sliding Window and Selective Search baselines.
- [x] Integrate YOLO11n with MobileNetV3-Large-FT.
- [x] Implement temporal smoothing and persistent multi-object tracking.
- [ ] Evaluate on annotated multi-object scenes and independent non-waste recordings.
- [ ] Measure detection mAP, precision, recall, false positives, latency and memory under controlled conditions.
- [ ] Compare against standalone waste-specific YOLO and alternative localisation models.
- [ ] Investigate quantisation and mobile-compatible model export.
- [ ] Develop and evaluate a mobile application for on-device inference.

## Environmental sustainability

The project explores how lightweight AI could assist waste identification, recycling education and intelligent waste-sorting systems. Efficient local inference may support accessible edge applications with reduced dependence on cloud processing. Environmental benefits and actual recycling outcomes have not yet been measured.

## Acknowledgements

This project forms part of my academic journey at **Cardiff Metropolitan University (Cardiff Met)**. I would like to acknowledge **Professor Edmore Chikohora** and the university's academic environment.

## References and resources

- [Ultralytics YOLO11 documentation](https://docs.ultralytics.com/models/yolo11/)
- [Searching for MobileNetV3 — ICCV 2019](https://arxiv.org/abs/1905.02244)
- [TIMM (PyTorch Image Models)](https://github.com/huggingface/pytorch-image-models)
- [PyTorch](https://pytorch.org/)
- [OpenCV](https://opencv.org/)
- [COCO dataset](https://cocodataset.org/)

## Contributing

Feedback, bug reports and suggestions for improving detection accuracy, tracking stability and mobile inference efficiency are welcome. Please include your environment, reproduction steps and relevant logs when reporting issues.

## Licensing

A project-specific licence has not been specified in this README. Review the repository's licence (if provided), the training dataset terms and the licences of all dependencies and model weights before redistribution or commercial use. In particular, consult the [Ultralytics licensing information](https://www.ultralytics.com/license).
