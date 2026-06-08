# Pupil Detection

This repository contains a notebook-driven pupil detection pipeline for generating labels, training a compact temporal segmentation model, and running video inference. The active system predicts a pupil mask from an eye crop plus a temporal prior mask, then derives pupil geometry from that predicted mask.

The main implementation lives in [`pupil-detection/`](pupil-detection/). The top-level repository is organized around four workflows:

1. Split raw pupil videos into frame streams.
2. Generate training labels from local videos and external datasets.
3. Train a temporal TensorFlow/Keras segmentation model.
4. Run inference on videos with autoregressive mask feedback and optional smoothing.

## Environment

The project is Python/TensorFlow based. The pinned dependencies are in `requirements.txt`.

Notable dependencies:

```text
tensorflow==2.15.1
tensorflow-metal==1.2.0
opencv-python
numpy
matplotlib
jupyter
```

The notebooks assume they are run from either the repository root or the `pupil-detection/` directory. Several notebooks include path-resolution helpers, but launching from the repo root is the least surprising setup.

## Quick Start

From a fresh clone:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then run the workflow below. Most work happens in notebooks, so start Jupyter from the repo root or from `pupil-detection/`.

## Practical Workflow

Typical end-to-end workflow:

1. Place raw local videos in `pupil-detection/dataset/pupils/`.
2. Run `01_split_pupil_videos.py`.
3. Run `02_generate_pupil_landmarks.ipynb`.
4. Optionally run Dikablis/OpenEDS generation notebooks.
5. Run `03_train_teacher.ipynb`.
6. Confirm `artifacts/segmentation_ellipse/best_segmentation_model.keras` is written.
7. Run `03.5_test_inference.ipynb`.
8. Tune inference knobs:
   - `EYE_REGION`
   - `COARSE_CROP_SCALE`
   - `MASK_THRESHOLD`
   - `ELLIPSE_AXIS_SCALE`
   - `USE_KALMAN_FILTER`
   - `KALMAN_PROCESS_NOISE`
   - `KALMAN_MEASUREMENT_NOISE`

## Repository Structure

### Important Files

| Path | Purpose |
| --- | --- |
| `requirements.txt` | Python dependencies for scripts and notebooks. |
| `test_vids/` | Example/input videos that can be selected in `03.5_test_inference.ipynb`. |
| `pupil-detection/01_split_pupil_videos.py` | Splits raw `.mp4` videos into sampled top/bottom eye frames. |
| `pupil-detection/stack_video_halves.py` | Converts side-by-side eye videos into the stacked top/bottom layout expected by the splitter. |
| `pupil-detection/02_generate_pupil_landmarks.ipynb` | Generates local pupil crops and ellipse labels from split video frames. |
| `pupil-detection/02_generate_dikablis_landmarks.ipynb` | Converts Dikablis NPZ recordings into crops, ellipses, and cardinal point labels. |
| `pupil-detection/02_generate_OEDS_landmarks.ipynb` | Converts OpenEDS images and segmentation masks into crops and pupil ellipse labels. |
| `pupil-detection/03_train_teacher.ipynb` | Training notebook for the temporal pupil segmentation model. |
| `pupil-detection/03.5_test_inference.ipynb` | Active neural inference notebook for videos. |
| `pupil-detection/ellipse_helpers.py` | Ellipse geometry/drawing helpers, model architecture, losses, callbacks, temporal training wrapper, and custom Keras objects. |
| `pupil-detection/tracking_methods.py` | Classical pupil tracking utilities and TFLite iris coarse locator. |
| `pupil-detection/dev_notebooks/` | Diagnostic notebooks for CV inference and ellipse-boundary experiments. |
| `pupil-detection/doc_imgs/` | Images used by the CV labeling appendix. |

### Data Layout

Raw datasets live under `pupil-detection/dataset/`. Generated frames, crops, labels, trained models, videos, and debug outputs live under `pupil-detection/artifacts/`.

Active layout:

```text
pupil_detection/
  test_vids/                      # example/input videos for inference
  pupil-detection/
    dataset/
      pupils/                     # raw local pupil .mp4 videos for 01_split_pupil_videos.py
      dikablis/                   # external Dikablis dataset
      OpenEDS/                    # external OpenEDS dataset
    artifacts/
      iris_landmark.tflite        # TFLite iris landmark model used for coarse location
      pupil_frames/               # extracted frames from local pupil videos
      pupil_images/               # generated local pupil crop images
      pupil_landmarks.json        # generated local pupil ellipse labels
      cv_pipeline_Debug/          # optional CV labeling debug videos
      cv_inference/               # optional classical-CV inference output videos
      dikablis_images/            # generated Dikablis crop images
      dikablis_landmarks.json
      dikablis_pupil_landmarks.json       # optional explicit point labels
      openeds_images/             # generated OpenEDS crop images
      openeds_landmarks.json
      openeds_pupil_landmarks.json        # optional explicit point labels
      openeds_explore/            # optional fallback OpenEDS manifest location
      segmentation_ellipse/
        best_segmentation_model.keras     # inference backbone
        train_log.csv
        test_inference_video.mp4
        test_inference_h264.mp4
        checkpoints/
          best_full_model.keras           # full training model checkpoint
      segmentation_ellipse_retrained/     # optional alternate/retrained output tree
```

If raw datasets or generated artifacts are stored elsewhere, update the path constants in the relevant notebook before running generation or training.

The local pupil dataset currently consists of `.mp4` recordings in `pupil-detection/dataset/pupils/`, including short subject/session files such as `ag2.mp4`, `ag3.mp4`, `ap1.mp4`, `at2.mp4`, `jg1.mp4`, `tc_l.mp4`, `zohreh.mp4`, and several `pupilometry_*_unprocessed.mp4` captures.

## Data and Labels

### Label Format

The active training path uses ellipse labels stored in JSON. A typical entry looks like:

```json
{
  "pupil_ellipse": {
    "cx": 120.0,
    "cy": 80.0,
    "a": 18.0,
    "b": 12.0,
    "angle_deg": 30.0
  },
  "image_size": [160, 240],
  "source": "recording_or_sequence_id",
  "source_frame": 123
}
```

Field meanings:

| Field | Meaning |
| --- | --- |
| `cx`, `cy` | Pupil ellipse center in crop-image pixels. |
| `a`, `b` | Semi-axis lengths in pixels. |
| `angle_deg` | Ellipse rotation angle in degrees. |
| `image_size` | Original crop image size. |
| `source` | Sequence identifier used to build temporal windows. |
| `source_frame` | Frame index within the source sequence. |

Some generated label files also include cardinal points:

```text
pupil_center
pupil_top
pupil_bottom
pupil_left
pupil_right
```

The active training code can derive these points analytically from ellipse labels, so explicit point labels are mainly useful for inspection, validation, and auxiliary experiments.

## Pipeline

### 1. Split Local Videos

Run from the `pupil-detection/` directory or adjust paths accordingly:

```bash
python 01_split_pupil_videos.py
```

The script reads `.mp4` files from:

```text
pupil-detection/dataset/pupils/
```

These are local pupilometry recordings. The splitter processes every `.mp4` in that folder, so keep unrelated videos elsewhere or move them out before splitting.

It writes sampled PNG frames to:

```text
pupil-detection/artifacts/pupil_frames/
```

The splitter is designed for videos that contain two eye streams stacked vertically. It splits each source frame into top and bottom halves. It also inserts blank reset frames between unrelated halves so temporal tracking and later temporal modeling do not accidentally connect two different eyes or recordings.

Important settings live near the top of `01_split_pupil_videos.py`, including frame stride and duration limits.

If a source stores the eye streams side by side, convert it first:

```bash
python pupil-detection/stack_video_halves.py input.mp4 output_stacked.mp4
```

The utility places the left half above the right half while preserving frame rate. Put the resulting video in `pupil-detection/dataset/pupils/` before running the splitter.

### 2. Generate Local Pupil Labels

Run:

```text
pupil-detection/02_generate_pupil_landmarks.ipynb
```

This notebook bootstraps labels from local videos using a classical computer-vision pipeline. The detailed algorithm is documented in [CV Based Labeling](#cv-based-labeling). It:

1. Loads frames generated by the splitter.
2. Finds likely eye regions.
3. Enhances/thresholds dark pupil regions.
4. Scores pupil candidate contours.
5. Fits ellipses to likely pupil contours.
6. Rejects blinks, edge hits, and poor fits.
7. Saves crop images.
8. Writes ellipse label JSON.

Candidate ellipses are now required to meet `PUPIL_ELLIPSE_SCORE_MIN = 0.75` in the notebook before a local pupil label is saved. Lower-scoring candidates are skipped and marked as `low score` in the optional CV debug video.

It writes local training artifacts to:

```text
pupil-detection/artifacts/pupil_images/{n}.png
pupil-detection/artifacts/pupil_landmarks.json
pupil-detection/artifacts/cv_pipeline_Debug/generate_pupil_masks_cv_debug.mp4
```

The generated local pupil dataset is augmented. Each valid source frame emits `JSON_STRIDE = 26` samples. Those augmentation slots are preserved across adjacent source frames so temporal windows can use matching augmentation slots.

For local pupil JSON, temporal training links:

```text
n - 52, n - 26, n
```

because adjacent source frames are separated by `JSON_STRIDE = 26` generated samples.

Some augmentation slots are excluded from temporal loss because their random geometric transforms do not preserve temporal consistency. In the current training notebook:

```python
JSON_TEMPORAL_EXCLUDED_SLOTS = {8, 9, 21, 22}
```

### 3. Generate Dikablis Labels (TEyeD subset)

Run:

```text
pupil-detection/02_generate_dikablis_landmarks.ipynb
```

This notebook reads Dikablis NPZ recordings and writes:

```text
pupil-detection/artifacts/dikablis_images/{n}.png
pupil-detection/artifacts/dikablis_landmarks.json
pupil-detection/artifacts/dikablis_pupil_landmarks.json
```

For training, Dikablis samples are grouped by `source` and sorted by `source_frame`. Temporal windows use adjacent frames within the same source group.

### 4. Generate OpenEDS Dataset Labels

Run:

```text
pupil-detection/02_generate_OEDS_landmarks.ipynb
```

This notebook converts OpenEDS images and segmentation masks into pupil crop images and ellipse labels. It writes:

```text
pupil-detection/artifacts/openeds_images/{n}.png
pupil-detection/artifacts/openeds_landmarks.json
pupil-detection/artifacts/openeds_pupil_landmarks.json
```

The notebook fits ellipse geometry from segmentation masks and stores the resulting labels in the shared schema.

If generated OpenEDS JSON files are missing, `03_train_teacher.ipynb` can use fallback manifest rows when available at:

```text
pupil-detection/artifacts/openeds_explore/openeds_pupil_manifest.csv
```

## Model Theory

The active system treats pupil tracking as segmentation first and geometry second. The model predicts a soft pupil mask, then deterministic post-processing derives ellipse geometry from that mask.

Key design choices:

| Design choice | Rationale |
| --- | --- |
| Predict a mask instead of direct ellipse parameters | A probability mask preserves spatial uncertainty from occlusion, glints, blur, and weak boundaries. The ellipse is a compact summary derived after segmentation. |
| Use a prior mask as an input channel | The prior acts as short-term visual memory, helping the model maintain continuity when the current frame is noisy or ambiguous. |
| Use cardinal point targets | Center/top/bottom/left/right landmarks apply direct geometric pressure without forcing the network to output ellipse parameters. |
| Use padded-square coordinates | Padding avoids aspect-ratio distortion before resizing crops to `96 x 96`, keeping axes and cardinal points geometrically consistent. |
| Use temporal acceleration losses | Acceleration and reversal terms target visible frame-to-frame jitter more directly than position error alone. |
| Use moment and Kalman post-processing | [Image moments](#mask-moment-ellipse-calculation) summarize the whole predicted probability field; the [Kalman filter](#kalman-filter-smoothing) adds a lightweight smooth-motion prior after the model has interpreted the image. |

These assumptions only hold for coherent video sequences. The temporal prior should reset at source boundaries, between unrelated eye halves, and across augmentations that do not preserve temporal consistency.

## Model Architecture

The active model is a compact temporal U-Net built by:

```python
eh.build_segmentation_unet(..., temporal=True)
```

The model is implemented in `pupil-detection/ellipse_helpers.py`.

Current training configuration:

| Setting | Current value | Meaning |
| --- | --- | --- |
| `IMAGE_SIZE` | `96` | Input crop height and width. |
| `MASK_SIZE` | `96` | Output mask height and width. |
| `BASE_FILTERS` | `12` | First U-Net channel count. |
| `NUM_LEVELS` | `2` | Downsampling levels: `96 -> 48 -> 24 -> 48 -> 96`. |
| `USE_TEMPORAL` | `True` | Adds previous mask as a second input channel. |
| `BATCH_SIZE` | `64` | Training batch size in `03_train_teacher.ipynb`. |
| `EPOCHS` | `15` | Current training epoch count. |

### Input

Each model input is a 96x96 two-channel tensor:

| Channel | Shape | Meaning |
| --- | --- | --- |
| Current grayscale crop | `96 x 96 x 1` | Eye crop scaled to `[0, 1]`. |
| Prior mask | `96 x 96 x 1` | Previous pupil mask scaled to `[0, 1]`. |
| Combined input | `96 x 96 x 2` | Concatenation of current crop and prior mask. |

During the first frame of a sequence, the prior mask is all zeros.

During training, the prior is usually the previous ground-truth mask, with curriculum-controlled replacement by the previous model prediction.

During inference, the prior is always the previous predicted mask after the first frame.

### Output

The network outputs a single soft mask:

| Output | Shape | Meaning |
| --- | --- | --- |
| `mask` | `96 x 96 x 1` | Per-pixel pupil probability. |

### Architecture

The backbone is a small U-Net:

1. Input: `96 x 96 x 2`.
2. Encoder block 0: convolution, batch norm, ReLU, convolution, batch norm, ReLU.
3. Max pool to `48 x 48`.
4. Encoder block 1.
5. Max pool to `24 x 24`.
6. Bottleneck block.
7. Bilinear upsample to `48 x 48`.
8. Concatenate skip connection from encoder block 1.
9. Decoder block 1.
10. Bilinear upsample to `96 x 96`.
11. Concatenate skip connection from encoder block 0.
12. Decoder block 0.
13. Optional spatial dropout.
14. Head convolution.
15. `1 x 1` sigmoid mask output.

The saved inference backbone currently has about 70k parameters. The exact count printed by `03.5_test_inference.ipynb` is:

```text
Loaded backbone model: best_segmentation_model.keras  (69,913 params)
```

## Training

### Temporal Windows

Training uses three-frame windows:

```text
[t - 2, t - 1, t]
```

The training dataset yields:

```python
x = {
    "images": (B, 3, 96, 96, 1),
    "prior_masks": (B, 3, 96, 96, 1),
    "temporal_valid": (B,)
}

y = {
    "masks": (B, 3, 96, 96, 1),
    "cardinals": (B, 3, 5, 2),
    "ellipse_full": (B, 3, 5)
}
```

`temporal_valid` is `1` only when the three-frame window is coherent. It is `0` at source boundaries, missing previous frames, and augmentation slots that should not receive temporal smoothness loss.

Temporal windows are source-specific:

| Dataset | Temporal window construction |
| --- | --- |
| Local generated JSON | Same augmentation slot across adjacent source frames: `n - 52, n - 26, n`. |
| Dikablis | Adjacent `source_frame` rows within the same `source`. |
| OpenEDS | Adjacent `source_frame` rows within the same `source`, when sequence metadata exists. |

### Mask Targets and Cardinal Points

The model is supervised with both mask overlap losses and geometry losses.

For every target ellipse, the training code creates:

1. A rasterized target pupil mask.
2. Normalized ellipse geometry in padded-square crop coordinates.
3. Cardinal point targets:

```text
center
top
bottom
left
right
```

The cardinal points make the mask geometry trainable in a way that is directly related to the final displayed pupil ellipse.

#### Differentiable Mask-To-Cardinals Layer

`MaskToCardinals` converts the predicted soft mask into five points without breaking backpropagation.

Conceptually, it computes weighted point locations. For each boundary direction:

| Point | Preference |
| --- | --- |
| Center | High-probability foreground pixels near the pupil mass. |
| Top | Foreground pixels with smaller `y`. |
| Bottom | Foreground pixels with larger `y`. |
| Left | Foreground pixels with smaller `x`. |
| Right | Foreground pixels with larger `x`. |

The layer gives high weight to pixels that are both likely foreground and extreme in the requested direction, then computes:

$$
\widehat{p} = \operatorname{weighted\_average}(\text{pixel coordinates}, \text{direction weights})
$$

This lets the segmentation network learn from point geometry while still outputting a mask.

### Losses

The active model uses per-frame losses and temporal losses.

#### Per-Frame Losses

| Loss | Purpose |
| --- | --- |
| Dice loss | Rewards foreground overlap between predicted mask and target mask. |
| Soft IoU loss | Directly optimizes mask intersection-over-union. |
| Coordinate Huber loss | Aligns predicted mask-derived cardinal points to target cardinal points. |

Dice measures overlap between the predicted soft mask and target mask:

$$
\operatorname{dice}(\widehat{M}, M)
= \frac{2\sum_i \widehat{M}_i M_i + \epsilon}
{\sum_i \widehat{M}_i + \sum_i M_i + \epsilon}
$$

Soft IoU is the differentiable version of intersection-over-union:

$$
\operatorname{softIoU}(\widehat{M}, M)
= \frac{\sum_i \widehat{M}_i M_i + \epsilon}
{\sum_i \widehat{M}_i + \sum_i M_i - \sum_i \widehat{M}_i M_i + \epsilon}
$$

Huber loss is quadratic for small coordinate errors and linear for large errors:

$$
\operatorname{Huber}_\delta(e) =
\begin{cases}
\frac{1}{2}e^2, & |e| \le \delta \\
\delta\left(|e| - \frac{1}{2}\delta\right), & |e| > \delta
\end{cases}
$$

In simplified notation:

$$
\begin{aligned}
L_\text{dice} &= 1 - \operatorname{dice}(\widehat{M}, M) \\
L_\text{iou} &= 1 - \operatorname{softIoU}(\widehat{M}, M) \\
L_\text{coord} &= \operatorname{Huber}(C - \widehat{C}) \\
L_\text{frame} &=
  w_\text{dice} L_\text{dice}
  + w_\text{iou} L_\text{iou}
  + w_\text{coord} L_\text{coord}
\end{aligned}
$$

Current default weights in `SegmentationEllipseModel`:

| Weight | Value |
| --- | --- |
| `mask_dice_weight` | `1.0` |
| `mask_iou_loss_weight` | `1.0` |
| `coordinate_loss_weight` | `0.25` |
| `coordinate_huber_delta` | `0.02` |

#### Temporal Losses

Temporal losses operate over three-frame windows.

| Loss | Purpose |
| --- | --- |
| Cardinal acceleration loss | Penalizes predicted point acceleration that differs from label acceleration. |
| Mask acceleration loss | Penalizes abrupt mask-shape changes not present in the target sequence. |
| False-reversal penalty | Penalizes jittery direction reversals when the ground-truth motion does not reverse. |

Acceleration is measured as:

$$
a_t = v_t - 2v_{t-1} + v_{t-2}
$$

For cardinal points, define the predicted and target coordinates as:

$$
\widehat{C}_{t,k}
\quad\text{and}\quad
C_{t,k}
$$

where `t` is the frame index and `k` is the cardinal-point index. The cardinal acceleration loss compares predicted and target second differences:

$$
\begin{aligned}
\widehat{A}_{t,k}^{C}
&= \widehat{C}_{t,k} - 2\widehat{C}_{t-1,k} + \widehat{C}_{t-2,k} \\
A_{t,k}^{C}
&= C_{t,k} - 2C_{t-1,k} + C_{t-2,k} \\
L_\text{cardinal-accel}
&= \frac{1}{K}\sum_{k=1}^{K}
\operatorname{Huber}_\delta\left(\widehat{A}_{t,k}^{C} - A_{t,k}^{C}\right)
\end{aligned}
$$

For masks, define the predicted soft mask and target mask as:

$$
\widehat{M}_t
\quad\text{and}\quad
M_t
$$

The mask acceleration loss applies the same idea pixelwise:

$$
\begin{aligned}
\widehat{A}_{t}^{M}
&= \widehat{M}_{t} - 2\widehat{M}_{t-1} + \widehat{M}_{t-2} \\
A_{t}^{M}
&= M_{t} - 2M_{t-1} + M_{t-2} \\
L_\text{mask-accel}
&= \operatorname{mean}\left(
\left|\widehat{A}_{t}^{M} - A_{t}^{M}\right|
\right)
\end{aligned}
$$

The false-reversal penalty looks for predicted motion that changes direction when the target motion does not. For a point coordinate, define predicted and target velocities:

$$
\begin{aligned}
\widehat{v}_{t}^{q} &= \widehat{q}_{t} - \widehat{q}_{t-1} \\
v_{t}^{q} &= q_{t} - q_{t-1}
\end{aligned}
$$

A reversal is penalized when predicted consecutive velocities have opposite signs while the target consecutive velocities do not:

$$
L_\text{false-reversal}
= \operatorname{mean}\left[
\mathbb{1}\left(\widehat{v}_{t}^{q}\widehat{v}_{t-1}^{q} < 0\right)
\mathbb{1}\left(v_{t}^{q}v_{t-1}^{q} \ge 0\right)
\min\left(|\widehat{v}_{t}^{q}|, |\widehat{v}_{t-1}^{q}|\right)
\right]
$$

Simplified temporal objective:

$$
L_\text{temporal} =
  w_\text{accel} L_\text{cardinal-accel}
  + w_\text{mask-accel} L_\text{mask-accel}
  + w_\text{reversal} L_\text{false-reversal}
$$

Current temporal weights:

| Weight | Value |
| --- | --- |
| `acceleration_loss_weight` | `0.25` |
| `mask_acceleration_loss_weight` | `0.50` |
| `reversal_loss_weight` | `0.05` |
| `temporal_huber_delta` | `0.02` |

The total loss is:

$$
L_\text{total}
= \overline{L_\text{frame}}
  + r_\text{temporal} \cdot \mathbb{1}_\text{temporal-valid} \cdot L_\text{temporal}
$$

The temporal ramp starts low so the model first learns good masks, then increasingly learns smooth motion.

### Curriculum

Training uses a temporal curriculum implemented by `SegmentationTemporalCurriculumCallback`.

Current settings in `03_train_teacher.ipynb`:

```python
FEEDBACK_START_EPOCH = 0
FEEDBACK_WARMUP_EPOCHS = 8
FEEDBACK_TARGET = 1.0
TEMPORAL_LOSS_START_EPOCH = 3
TEMPORAL_LOSS_WARMUP_EPOCHS = 8
```

The feedback curriculum controls how often training feeds the model its previous prediction instead of the previous ground-truth mask. This makes training gradually resemble inference, where the prior always comes from the previous predicted mask.

The temporal-loss curriculum controls when acceleration and reversal losses become important.

### Running Training

Open:

```text
pupil-detection/03_train_teacher.ipynb
```

and run it from top to bottom.

Key dataset toggles:

```python
USE_PUPIL_JSON = True
USE_DIKABLIS = True
USE_OPENEDS = True
```

Training config:

```python
IMAGE_SIZE = 96
MASK_SIZE = 96
BASE_FILTERS = 12
NUM_LEVELS = 2
USE_TEMPORAL = True
BATCH_SIZE = 64
EPOCHS = 15
```

The notebook loads selected datasets, builds temporal windows, preloads images and masks, constructs `tf.data` datasets, builds the backbone, wraps it in `SegmentationEllipseModel`, and trains with callbacks.

The active checkpoint monitor is:

```text
val_mask_iou
```

### Checkpoints

Training writes two useful model files:

```text
pupil-detection/artifacts/segmentation_ellipse/best_segmentation_model.keras
pupil-detection/artifacts/segmentation_ellipse/checkpoints/best_full_model.keras
```

#### Backbone Checkpoint

```text
best_segmentation_model.keras
```

This is the inference model. It is the compact temporal U-Net backbone only. It maps:

```text
current grayscale crop + prior mask -> predicted pupil mask
```

It is saved by `KeypointCheckpointCallback` whenever `val_mask_iou` improves.

#### Full Model Checkpoint

```text
checkpoints/best_full_model.keras
```

This is the training wrapper. It contains the backbone plus custom training behavior, losses, metrics, temporal-window handling, and custom train/test steps.

Inference should normally use the backbone, not the full model. The full model is useful for resuming or inspecting training, but it requires deserializing training-only custom objects.

## Inference

Open:

```text
pupil-detection/03.5_test_inference.ipynb
```

The notebook loads the best backbone by default:

```python
MODEL_SOURCE = "auto"
BACKBONE_MODEL_PATH = ARTIFACTS_DIR / "best_segmentation_model.keras"
```

With `MODEL_SOURCE = "auto"`, the notebook prefers the backbone and falls back to the full model only if the backbone is missing.

### Inference Loop

The inference loop is autoregressive:

```python
prev_mask = zeros

for frame in video:
    region = crop_frame_region(frame, EYE_REGION)
    eye_box = coarse_find(region)
    crop = square_crop(region, eye_box)
    image = preprocess(crop)
    model_input = concat(image, prev_mask)
    pred_mask = backbone(model_input)
    ellipse = ellipse_from_mask_moments(pred_mask)
    prev_mask = pred_mask
```

### Frame Region Splitting

The inference notebook supports vertical and horizontal frame splits:

```python
EYE_REGION = "top"     # "top", "bottom", "left", or "right"
```

Use this depending on how a video stores the eye view:

| `EYE_REGION` | Crop |
| --- | --- |
| `"top"` | Upper half of the frame. |
| `"bottom"` | Lower half of the frame. |
| `"left"` | Left half of the frame. |
| `"right"` | Right half of the frame. |

### Coarse Location

`tracking_methods.py` includes a TFLite iris landmark model:

```text
pupil-detection/artifacts/iris_landmark.tflite
```

Inference uses Google's MediaPipe iris landmark model, stored as this local TFLite artifact, for coarse eye localization before the neural pupil segmentation crop is created. The coarse locator finds a rough eye/iris region; the temporal U-Net then performs pupil segmentation inside the resulting crop. The older CV labeling coarse-localization role is described in [Coarse Localization](#1-coarse-localization).

Relevant inference knobs:

```python
COARSE_MIN_SIZE = (150, 150)
COARSE_CROP_SCALE = 0.85
COARSE_RERUN_EVERY = 5
```

`COARSE_MIN_SIZE` prevents the coarse box from becoming too small.

`COARSE_CROP_SCALE` tightens or loosens the square crop around the coarse eye box:

```python
COARSE_CROP_SCALE = 1.0   # original box size
COARSE_CROP_SCALE = 0.85  # tighter
COARSE_CROP_SCALE = 0.70  # much tighter
```

`COARSE_RERUN_EVERY` controls how often the TFLite coarse locator runs. Between coarse detections, the previous crop box is reused for speed.

### Mask-To-Ellipse Inference

The network predicts a mask, not an ellipse. `03.5_test_inference.ipynb` derives the displayed ellipse from image moments, then optionally smooths it with a Kalman filter. The exact formulas are in [Mask Moment Ellipse Calculation](#mask-moment-ellipse-calculation) and [Kalman Filter Smoothing](#kalman-filter-smoothing).

Moment-based ellipse recovery uses the whole predicted probability field, so it is usually more stable than relying on one hard contour boundary. The Kalman filter is kept as post-processing: the model handles image evidence, while the filter adds a simple motion prior that pupil geometry should usually move with roughly continuous velocity.

### Output Videos

The inference notebook writes:

```text
pupil-detection/artifacts/segmentation_ellipse/test_inference_video.mp4
pupil-detection/artifacts/segmentation_ellipse/test_inference_h264.mp4
```

The OpenCV-written MP4 may use `mp4v`. The notebook re-encodes to H.264 with `ffmpeg` when available so notebook/browser playback works more reliably.

## Classical CV Baseline

The classical path lives in:

```text
pupil-detection/tracking_methods.py
pupil-detection/02_generate_pupil_landmarks.ipynb
```

It uses thresholding, contour scoring, smoothing, and ellipse fitting. See [Multi-Threshold Segmentation](#4-multi-threshold-segmentation), [Ellipse Regression](#6-ellipse-regression), [Ellipse Selection](#7-ellipse-selection), and [Temporal Smoothing](#8-temporal-smoothing) for the math and intuition. It is useful for:

- inspecting raw video quality,
- bootstrapping labels,
- comparing neural inference to a non-neural baseline,
- debugging failure cases where the neural model and coarse locator disagree.

## Troubleshooting

### Training finds no data

Check the `USE_*` flags and artifact paths in `03_train_teacher.ipynb`:

```python
USE_PUPIL_JSON
USE_DIKABLIS
USE_OPENEDS
```

At least one selected dataset must exist and load successfully.

### Temporal fraction is zero

Temporal loss requires coherent three-frame windows.

Check:

- Local pupil JSON uses `JSON_STRIDE = 26`.
- Dikablis/OpenEDS labels include `source` and `source_frame`.
- Dataset split logic preserves enough adjacent frames.
- Excluded augmentation slots are not the only selected samples.

### Shape mismatch during training

Restart the notebook kernel and rerun from the top. Stale notebook state can preserve old model objects or dataset functions.

Also confirm these settings agree:

```python
IMAGE_SIZE
MASK_SIZE
USE_TEMPORAL
BASE_FILTERS
NUM_LEVELS
```

### Full model fails to load during inference

Prefer the backbone:

```python
MODEL_SOURCE = "auto"
```

or:

```python
MODEL_SOURCE = "backbone"
```

Inference only needs `best_segmentation_model.keras`.

### Inference crop is wrong

Check:

```python
EYE_REGION
COARSE_MIN_SIZE
COARSE_CROP_SCALE
SHOW_CROP_BOX
```

Enable `SHOW_CROP_BOX = True` to inspect where the coarse locator is placing the crop.

### Ellipse jitters

First inspect the mask:

```python
SHOW_MASK = True
```

If the mask is stable but the displayed ellipse jitters, enable or strengthen the Kalman filter. See [Kalman Filter Smoothing](#kalman-filter-smoothing) for the state and update equations.

If the mask itself jitters, check:

- temporal feedback is enabled,
- the prior mask is channel 1,
- coarse crop is not jumping,
- `COARSE_CROP_SCALE` is not too tight,
- the video split region is correct.

### Ellipse size is consistently too small or too large

Adjust:

```python
ELLIPSE_AXIS_SCALE
```

This affects only the displayed ellipse derived from mask moments. It does not change model predictions. See [Mask Moment Ellipse Calculation](#mask-moment-ellipse-calculation) for how the axes are recovered.

## Design Notes

- Training coordinates are normalized in padded-square crop space.
- Inference crops are also padded to square before resizing to `96 x 96`.
- The model predicts masks; displayed ellipses are post-processing results. See [Mask Moment Ellipse Calculation](#mask-moment-ellipse-calculation).
- The saved backbone is the normal inference artifact.
- The full model is a training artifact.
- Local generated data is pre-augmented. Independent per-frame geometric augmentation should not be used for temporal training unless the same transform is applied to every frame in a window.
- Dikablis and OpenEDS temporal training depend on reliable `source` and `source_frame` metadata.
- The main assumptions are that the coarse crop contains the pupil, consecutive frames are temporally related, and pupil motion is usually smooth over short windows.
- The model can fail when the coarse locator jumps, the pupil leaves the crop, the eye is heavily occluded, or the prior mask is carried across an artificial sequence boundary.

## Appendix

### CV Based Labeling

This appendix documents the classical computer-vision process used to generate pupil labels before neural training. The goal of this stage is to turn raw eye frames into crop images, pupil masks, and ellipse labels that can supervise the segmentation model.

The CV labeler is intentionally heuristic. It is useful because it can bootstrap a large labeled dataset from videos without hand-labeling every frame. The generated labels should still be spot-checked, especially on frames with glints, eyelid occlusion, motion blur, extreme gaze angles, or poor coarse localization.

#### CV Labeling Dependencies

The current CV labeling and coarse-location path uses:

```text
opencv
tensorflow
pupil-detection/artifacts/iris_landmark.tflite
```

`tracking_methods.py` can load the iris model through TensorFlow Lite. Older versions of the labeler used Haar cascades, but the current repository does not include `haarcascade_eye.xml`.

#### 1. Coarse Localization

The first step crops the raw frame to a likely eye region. In the original CV labeler this used OpenCV pretrained Haar Cascade classifiers. In the current inference path, the same role is played by the TFLite iris coarse locator.

Coarse localization reduces the search space. Instead of thresholding the full frame, downstream processing only searches a small eye crop. This lowers computational cost and reduces false positives from other dark regions in the frame.

![Eye ROI](pupil-detection/doc_imgs/1.png)

#### 2. Preprocessing

After coarse localization, the labeler prepares the eye crop for threshold-based segmentation.

The preprocessing steps are:

1. Crop the detected eye region.
2. Remove bright glints using intensity thresholding.
3. Convert to grayscale.
4. Apply Gaussian blur to suppress pixel noise and small artifacts.

![Eye crop](pupil-detection/doc_imgs/2.png)

Bright glints are problematic because they can split the dark pupil region into multiple contours. Suppressing very bright pixels before thresholding makes the later contour extraction more stable.

#### 3. Pupil Color Estimation

The pupil is assumed to be one of the darkest regions in the eye crop. The labeler estimates a dark baseline intensity by dividing the crop into a grid and finding the darkest grid cell.

Let the grayscale image be:

$$
I(x,y)
$$

Divide the image into an `N` by `N` grid. Let each grid cell be:

$$
G_{i,j}
$$

The mean intensity of a cell is:

$$
\mu_{i,j} =
\frac{1}{|G_{i,j}|}
\sum_{(x,y) \in G_{i,j}} I(x,y)
$$

The darkest cell is:

$$
(i^*, j^*) = \operatorname*{arg\,min}_{i,j} \mu_{i,j}
$$

The darkest-cell mean becomes the dark baseline used by later thresholding steps:

$$
\mu_{i^*,j^*}
$$

![Dark-region search](pupil-detection/doc_imgs/3.png)

#### 4. Multi-Threshold Segmentation

A single threshold is brittle because pupil contrast changes across subjects, videos, lighting, and gaze direction. The labeler therefore applies multiple thresholds offset from the dark baseline.

For grayscale image `I` and threshold `T`, the binary image is:

$$
B(x,y) =
\begin{cases}
255, & I(x,y) < T \\
0, & \text{otherwise}
\end{cases}
$$

The threshold `T` is swept over several values, for example:

```text
dark_baseline + 10
dark_baseline + 15
dark_baseline + 21
dark_baseline + 30
```

Each threshold creates a candidate binary mask. Later stages extract contours and score candidate ellipses from these masks.

Example thresholded crop:

![Thresholded crop](pupil-detection/doc_imgs/output.png)

#### 5. Contour Extraction

Contours are extracted from each thresholded binary image. The labeler discards contours that are unlikely to be the pupil.

Common rejection rules include:

- contour is too small,
- contour touches the image boundary,
- contour has too few points for ellipse fitting,
- contour area or shape is implausible,
- contour is fragmented by glints or eyelids.

The remaining contour points form a point cloud that approximates the visible pupil boundary.

![Contours](pupil-detection/doc_imgs/output2.png)

#### 6. Ellipse Regression

The labeler fits an ellipse to the selected contour points. This converts a thresholded pupil blob into a compact geometric label:

```text
cx, cy, a, b, angle_deg
```

where `cx, cy` are the center coordinates, `a, b` are semi-axis lengths, and `angle_deg` is the rotation angle.

Upper eyelid occlusion often hides the top of the pupil. To reduce bias from missing top-edge points, the CV labeler emphasizes the more visible lower contour. It does this by reflecting lower-half contour points across the contour's vertical midpoint.

Let the original contour points be:

$$
P = \{(x_i, y_i) \mid i = 1,\ldots,N\}
$$

Compute the average vertical position:

$$
\bar{y} = \frac{1}{N}\sum_{i=1}^{N} y_i
$$

Select the lower-half points:

$$
P_\text{bottom} = \{(x_i, y_i) \in P \mid y_i > \bar{y}\}
$$

Reflect each lower-half point across the average vertical position:

$$
y = \bar{y}
$$

$$
(x_i, y_i) \mapsto (x_i, 2\bar{y} - y_i)
$$

Then fit using:

$$
P' = P \cup \operatorname{reflect}(P_\text{bottom})
$$

This gives the ellipse fitter more symmetric evidence when the lower pupil boundary is visible but the upper boundary is partially covered.

The general conic equation for an ellipse is:

$$
Ax^2 + Bxy + Cy^2 + Dx + Ey + F = 0
$$

The fitted parameters minimize:

$$
\sum_i \left(Ax_i^2 + Bx_i y_i + Cy_i^2 + Dx_i + Ey_i + F\right)^2
$$

subject to the ellipse constraint:

$$
B^2 - 4AC < 0
$$

In practice, the implementation uses OpenCV ellipse fitting once a suitable contour point set is selected.

![Ellipse fit](pupil-detection/doc_imgs/ellipse_fit.png)

#### 7. Ellipse Selection

Because the multi-threshold stage produces many candidate masks and contours, the labeler needs to select the best ellipse.

Each candidate is scored by comparing the ellipse to the thresholded pupil image.

The first score component measures how much of the ellipse interior is white foreground:

$$
r_\text{inside}
= \frac{\text{white pixels inside ellipse}}{\text{total pixels inside ellipse}}
$$

The second score component measures how much of the region outside the ellipse remains black background:

$$
r_\text{outside}
= \frac{\text{black pixels outside ellipse}}{\text{total pixels outside ellipse}}
$$

The final heuristic score is:

$$
\text{score} = \frac{r_\text{inside} + 0.25\,r_\text{outside}}{1.5}
$$

The best-scoring ellipse is selected as the label for that crop, subject to additional sanity checks for size, aspect ratio, center movement, and boundary contact. In `02_generate_pupil_landmarks.ipynb`, the local label generator also enforces `PUPIL_ELLIPSE_SCORE_MIN = 0.75`; candidates below that score are rejected before temporal fallback or saving.

![Ellipse selection](pupil-detection/doc_imgs/output3.png)

#### 8. Temporal Smoothing

The CV labeler smooths the selected ellipse with an exponential moving average (EMA). This is separate from the [Kalman Filter Smoothing](#kalman-filter-smoothing) used by neural inference.

For an ellipse parameter vector:

$$
p_t =
\begin{bmatrix}
c_{x,t} & c_{y,t} & w_t & h_t & \theta_t
\end{bmatrix}^\top
$$

the smoothed value is:

$$
s_t = \alpha \odot p_t + (1-\alpha) \odot s_{t-1}
$$

where:

$$
\alpha =
\begin{bmatrix}
\alpha_x & \alpha_y & \alpha_w & \alpha_h & \alpha_\theta
\end{bmatrix}^\top
$$

Here, the circled-dot operator means elementwise multiplication. Lower alpha values trust the previous ellipse more; higher alpha values react faster to the current frame.


### Mask Moment Ellipse Calculation

During neural inference, the model predicts a soft mask rather than direct ellipse parameters. The displayed ellipse is recovered from the predicted mask using image moments.

First, the mask is thresholded:

$$
\text{foreground pixels} = \{(x,y) \mid \widehat{M}(x,y) \ge \tau\}
$$

If no pixels pass the threshold, the code falls back to the soft mask probabilities as weights. Let each foreground or weighted pixel have coordinates and weight:

$$
(x_i, y_i)
\quad\text{and}\quad
w_i
$$

The weighted centroid is:

$$
\begin{aligned}
W &= \sum_i w_i \\
c_x &= \frac{\sum_i w_i x_i}{W} \\
c_y &= \frac{\sum_i w_i y_i}{W}
\end{aligned}
$$

The second central moments form a covariance matrix:

$$
\begin{aligned}
\sigma_{xx} &= \frac{\sum_i w_i(x_i-c_x)^2}{W} \\
\sigma_{yy} &= \frac{\sum_i w_i(y_i-c_y)^2}{W} \\
\sigma_{xy} &= \frac{\sum_i w_i(x_i-c_x)(y_i-c_y)}{W}
\end{aligned}
$$

$$
\Sigma =
\begin{bmatrix}
\sigma_{xx} & \sigma_{xy} \\
\sigma_{xy} & \sigma_{yy}
\end{bmatrix}
$$

The covariance eigenvectors give the ellipse orientation. The eigenvalues give the spread along each axis:

$$
\lambda_\text{major} = \max(\operatorname{eig}(\Sigma)),
\qquad
\lambda_\text{minor} = \min(\operatorname{eig}(\Sigma))
$$

For a filled ellipse, the covariance along an axis is approximately one quarter of the squared semi-axis length:

$$
\lambda \approx \frac{\text{semi-axis}^2}{4}
$$

So the semi-axis lengths are estimated as:

$$
a \approx 2\sqrt{\lambda_\text{major}},
\qquad
b \approx 2\sqrt{\lambda_\text{minor}}
$$

The final displayed ellipse is:

$$
\begin{aligned}
\text{center} &= (c_x, c_y) \\
a &= s_\text{ellipse} \cdot 2\sqrt{\lambda_\text{major}} \\
b &= s_\text{ellipse} \cdot 2\sqrt{\lambda_\text{minor}} \\
\theta &= \operatorname{angle}(\text{major-axis eigenvector})
\end{aligned}
$$

Intuition: the centroid gives the pupil center, and the covariance describes how the mask mass spreads around that center. A long horizontal pupil mask has larger horizontal variance, so its major eigenvector points horizontally and its major eigenvalue is larger.

`ELLIPSE_AXIS_SCALE` is a visual calibration factor. Use values above `1.0` if the displayed ellipse looks too small and below `1.0` if it looks too large.

### Kalman Filter Smoothing

A Kalman filter is not ellipse-specific. It is a general recursive estimator for a hidden state that evolves over time and is observed through noisy measurements. In this repo, the hidden state is chosen to be the displayed ellipse center and axis lengths, plus their velocities.

Inference can optionally enable that ellipse-state filter:

```python
USE_KALMAN_FILTER = True
KALMAN_PROCESS_NOISE = 2e-1
KALMAN_MEASUREMENT_NOISE = 0.5
```

For this application, the measured quantities are:

```text
cx, cy, a, b
```

These values are measured after the ellipse is reprojected into the displayed frame. The filter intentionally leaves `angle` unfiltered to avoid wraparound artifacts near `0/180` degrees.

The generic Kalman state is:

$$
x_t
$$

Here, the state is instantiated as ellipse position, size, and their velocities:

$$
x_t =
\begin{bmatrix}
c_{x,t} & c_{y,t} & a_t & b_t & v_{x,t} & v_{y,t} & v_{a,t} & v_{b,t}
\end{bmatrix}^\top
$$

The generic measurement is:

$$
z_t
$$

Here, the measurement contains the current frame's observed ellipse center and axes:

$$
z_t =
\begin{bmatrix}
\tilde{c}_{x,t} & \tilde{c}_{y,t} & \tilde{a}_t & \tilde{b}_t
\end{bmatrix}^\top
$$

The generic prediction step assumes the state follows a linear motion model. Here, that model is roughly constant velocity for center and axis length:

$$
\begin{aligned}
x_{t|t-1} &= F x_{t-1|t-1} \\
P_{t|t-1} &= F P_{t-1|t-1} F^\top + Q
\end{aligned}
$$

where `F` advances the state, `P` is the state uncertainty, and `Q` is process noise. In this repo's state definition, `F` advances center and axis values using their velocities. Higher process noise says the pupil ellipse can move or resize more unpredictably.

The generic update step compares the prediction to the current measurement:

$$
\begin{aligned}
y_t &= z_t - Hx_{t|t-1} \\
S_t &= HP_{t|t-1}H^\top + R \\
K_t &= P_{t|t-1}H^\top S_t^{-1} \\
x_{t|t} &= x_{t|t-1} + K_t y_t \\
P_{t|t} &= (I - K_tH)P_{t|t-1}
\end{aligned}
$$

where `H` maps the hidden state into measurement space, `y` is the measurement residual, `R` is measurement noise, and `K` is the Kalman gain. For this repo, `H` selects the four measured ellipse quantities from the eight-dimensional state.

Intuition: each frame has two opinions about the ellipse. The prediction says where the pupil should be based on recent motion. The measurement says what the current mask detected. The Kalman gain decides how much to trust each one. Noisy measurements get softened; consistent motion passes through.

General tuning:

| Change | Effect |
| --- | --- |
| Lower `KALMAN_MEASUREMENT_NOISE` | Trust current detection more, weaker smoothing. |
| Higher `KALMAN_MEASUREMENT_NOISE` | Trust filter prediction more, stronger smoothing but more lag. |
| Higher `KALMAN_PROCESS_NOISE` | Allow faster movement, weaker smoothing. |
| Lower `KALMAN_PROCESS_NOISE` | Enforce smoother motion, stronger smoothing but more lag. |
