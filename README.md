# Pupil Detection v2

Pupil, iris, and eyelid segmentation project built around the Dikablis eye-tracker dataset. The repo contains training notebooks, reusable segmentation helpers, and a live webcam demo that uses MediaPipe eye landmarks for coarse localization before running the segmentation model.

## Repo Layout

```text
pupil_detection/
├── pupil_detection/dataset/        # Dikablis .npz recordings (read-only)
├── artifacts/                      # Trained models, cached metadata, sample outputs
├── segmentation_multimask.py       # Shared preprocessing, model, metrics, inference helpers
├── train_pupil_segmentation.ipynb  # Main training notebook
├── live_webcam_inference.py        # Live webcam demo with MediaPipe eye localization
├── explore_dataset.ipynb           # Dataset explorer
├── requirements.txt                # Python dependencies
└── Legacy/                         # Archived v1 code
```

## Dataset

The dataset contains 280 `.npz` recordings from the Dikablis head-mounted eye tracker across three device variants (`T`, `SS`, `SA`), roughly 60,000 annotated frames at `288x384`. Each file contains:

- raw RGB video frames
- binary pupil masks
- binary iris masks
- binary eyelid masks

## Environment Rules

This repo is sensitive to Python and binary-package versions. If you ignore this section, you will usually hit TensorFlow, MediaPipe, NumPy, SciPy, or protobuf import errors.

- Use one Python interpreter consistently. Do not install packages with conda Python and run the script with `/usr/local/bin/python3` or `/opt/homebrew/bin/python3`.
- Use Python `3.11` unless you have a reason not to. It is the safest target for TensorFlow + MediaPipe + OpenCV in this repo.
- Keep `numpy<2` and `protobuf<5`. Those pins are already in `requirements.txt`.
- If you want live webcam inference on macOS, grant camera access to your terminal or IDE.

## macOS Setup

### Apple Silicon Mac

Recommended for M-series Macs:

```bash
conda create -n pupil-live python=3.11 -y
conda activate pupil-live

python -m pip install --upgrade pip
python -m pip install "numpy<2" "protobuf<5"
python -m pip install tensorflow-macos tensorflow-metal
python -m pip install scikit-learn==1.3.2 opencv-python==4.11.0.86 tf2onnx==1.16.1 onnx==1.17.0 onnxruntime==1.22.0 matplotlib mlflow mediapipe
```

Notes:

- `tensorflow-macos` + `tensorflow-metal` is the practical choice if you want local acceleration on Apple Silicon.
- If you only want CPU execution, you can try `python -m pip install -r requirements.txt`, but the Metal setup above is the better default for M-series Macs.

### Intel Mac

```bash
python3.11 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Windows Setup

### Native Windows CPU Setup

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Notes:

- Native Windows is fine for dataset exploration, notebook work, and live webcam inference.
- If you hit a MediaPipe DLL error on Windows, install the Microsoft Visual C++ Redistributable or try `python -m pip install msvc-runtime`.

### Windows NVIDIA GPU Training

Native modern TensorFlow GPU support on Windows is not the default path anymore. If you want GPU training on a Windows PC, use WSL2 with an NVIDIA setup rather than native Windows Python.

Recommended approach:

1. Install WSL2 and Ubuntu.
2. Create a Python `3.11` virtual environment inside WSL2.
3. Install TensorFlow and the repo dependencies there.
4. Train from WSL2, not from native Windows Python.

## Quick Start

### Install

If you are on Windows native or Intel macOS, the simplest path is:

```bash
python -m pip install -r requirements.txt
```

If you are on Apple Silicon, prefer the macOS Apple Silicon setup above instead of blindly using the shared requirements file.

### Verify the Environment

```bash
python --version
python -c "import numpy, cv2, mediapipe; print('ok')"
python -c "import tensorflow as tf; print(tf.__version__)"
```

Make sure `python` is the same interpreter you used for package installation.

## Training

The main training workflow lives in `train_pupil_segmentation.ipynb`.

Open the notebook and run it top to bottom. The trained model is written to:

```text
artifacts/pupil_iris_eye_outline_segmentation_best.keras
```

Training notes:

- The current notebook uses a Python generator over compressed `.npz` files, so CPU-side input work can be the bottleneck.
- On a Mac without `tensorflow-metal`, TensorFlow will usually run on CPU.
- For faster iteration, reduce `MAX_FRAMES_PER_FILE` in the notebook.
