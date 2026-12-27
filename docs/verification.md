# Verification executed on 2026-12-08

Recognition is NOT verified and the completion standard is not met: both trained models are absent.

## Executed checks

- Python syntax compilation: passed.
- unittest: 20 cases, 19 passed, 1 skipped, no failures after correcting a Tk state-object assertion. Full output: test-results.txt.
- Real Tk GUI initialization and timed close: python -m signsense.gui --smoke-test, exit 0.
- GUI widgets, no-source message, worker error for missing models, restored controls, stop and close tested. No GUI predictions were simulated.
- CLI help for data, train, evaluate and infer: exit 0.
- Synthetic video: 7 frames at 64x48 and 12 FPS encoded/decoded, resources released. This tests mechanics, not recognition.
- Annotation normalization, roundtrip, clipping, IoU, official ID mapping anchors, physical-track splits, reserved detector test IDs, empty detections, invalid crops, uncertain predictions and per-track EMA tested.
- Camera disconnection/release tested with a capture double. Physical webcam not tested.
- Optional free GPU notebook: valid JSON with 10 cells; not executed.

## Blockers

Both PyTorch CUDA and PyPI installation attempts failed DNS resolution: getaddrinfo failed. The official GTSRB download failed the same way. No permission override was requested or used. The .venv exists but dependencies could not be installed. Tests used the existing system Python: torch 2.15.0+cpu, OpenCV, Pillow, NumPy, sklearn, Matplotlib, Tkinter; no Torchvision or Ultralytics. NVIDIA-SMI sees RTX 5080 Laptop GPU 16 GB but the current torch cannot use CUDA. See environment.json.

## Unverified

Real dataset preparation/contact sheet, transfer learning, CUDA, saved classifier preprocessing roundtrip (skipped), actual trained model load, real image/video/webcam recognition, accuracy/F1/mAP/joint metrics/FPS, independent blur/shadow/small/occluded signs and offline inference with models.

No pretrained traffic-sign weights were obtained. Planned initial weights: official Torchvision MobileNetV3-Small ImageNet and Ultralytics YOLO11n COCO, followed by local fine-tuning. No random checkpoint is supplied for inference.

## Resume with download access

Run scripts/setup.ps1 -Compute cuda, then scripts/train-all.ps1, then .venv/Scripts/python.exe -m signsense.gui (see README for exact PowerShell commands). Complete docs/manual-validation.md afterward. Installation and training APIs were checked against official documentation, but these commands have not succeeded here. Do not claim completion or measured recognition results yet.
