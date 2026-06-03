# Pupil Detection and Temporal Segmentation

This directory contains the active pupil detection pipeline for generating labels, training a compact temporal segmentation model, and running video inference. The current model predicts a pupil mask from the current eye crop plus a temporal prior, then derives pupil geometry from the predicted mask.

The main workflow lives in `landmark-detection/` and is notebook-driven:

1. Split pupil videos into frames.
2. Generate pupil crop labels from classical CV tracking or external segmentation datasets.
3. Train a small temporal U-Net on three-frame windows.
4. Run inference on videos using autoregressive mask feedback.

## Repository Map

- `01_split_pupil_videos.py`: Splits input videos into top and bottom eye streams, writes sampled frames, and inserts reset frames between unrelated sequences.
- `02_generate_pupil_landmarks.ipynb`: Generates crop images and ellipse labels from local pupil videos using the classical CV tracking pipeline.
- `02_generate_dikablis_landmarks.ipynb`: Converts Dikablis NPZ recordings into crop images, ellipse labels, and cardinal point labels.
- `02_generate_OEDS_landmarks.ipynb`: Converts OpenEDS images and segmentation labels into crop images, ellipse labels, and cardinal point labels.
- `03_train.ipynb`: Active training notebook for the temporal pupil segmentation model.
- `test_inference.ipynb`: Runs trained neural model inference on video and visualizes masks, fitted ellipses, and diagnostic points.
- `test_cv_inference.ipynb`: Runs the classical OpenCV tracking baseline.
- `explore_openeds_pupil_segmentation.ipynb`: Inspects OpenEDS labels and can produce a fallback manifest for OpenEDS training data.
- `keypoint_ellipse.py`: TensorFlow/Keras model code, mask-to-cardinal extraction, temporal training wrapper, and checkpoint callback.
- `ellipse_utils.py`: Ellipse coordinate conversions and geometry helpers.
- `ellipse_tf.py`: TensorFlow losses, metrics, and training callbacks.
- `tracking_methods.py`: Classical pupil tracking and coarse iris localization utilities.

## Data Layout

The notebooks expect generated data under `landmark-detection/` and `landmark-detection/artifacts/`.

Common local outputs:

```text
landmark-detection/
  videos/                         # input mp4 files for local pupil videos
  frames/                         # extracted frames from 01_split_pupil_videos.py
  images/                         # generated local pupil crops
  landmarks.json                  # generated local pupil ellipse labels
  artifacts/
    pupil_landmarks.json
    dikablis_images/
    dikablis_landmarks.json
    dikablis_pupil_landmarks.json
    openeds_images/
    openeds_landmarks.json
    openeds_pupil_landmarks.json
    segmentation_ellipse/
      checkpoints/
```

External datasets are expected under paths used in the generation notebooks, for example:

```text
landmark-detection/dataset/dikablis/
landmark-detection/dataset/OpenEDS/
```

If your data is somewhere else, update the path constants in the relevant notebook before running it.

## Label Format

Ellipse label JSON entries use a shared schema:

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
  "source": "optional_sequence_id",
  "source_frame": 123
}
```

`cx` and `cy` are ellipse center coordinates in the crop image. `a` and `b` are semi-axis lengths. `angle_deg` is the ellipse rotation in degrees. `source` and `source_frame` are used to build temporal windows for Dikablis and OpenEDS data.

Point-landmark JSON files may also contain:

```text
pupil_center, pupil_top, pupil_bottom, pupil_left, pupil_right
```

The active training path can derive cardinal points analytically from the ellipse labels, so these point labels are mainly useful for inspection and auxiliary experiments.

## Data Generation

### 1. Split Videos

Run:

```bash
python 01_split_pupil_videos.py
```

The script reads `.mp4` files from `landmark-detection/videos/` and writes sampled PNG frames to `landmark-detection/frames/`. Each source video is split into top and bottom halves. A blank reset frame is inserted between unrelated halves so temporal smoothing does not link two different eyes.

Important settings live near the top of the script, including frame stride and duration limits.

### 2. Generate Local Pupil Labels

Run `02_generate_pupil_landmarks.ipynb` after frame extraction.

This notebook:

- finds eye crops from extracted frames,
- thresholds and scores pupil candidates,
- fits ellipses to likely pupil regions,
- rejects obvious blinks and poor fits,
- saves grayscale crop images,
- writes ellipse labels.

The generated local pupil dataset is augmented. Each valid source frame emits `JSON_STRIDE = 26` samples, preserving augmentation slots across time. For temporal training, sample `n`, `n + 26`, and `n + 52` represent the same augmentation slot across consecutive source frames.

### 3. Generate Dikablis Labels

Run `02_generate_dikablis_landmarks.ipynb` if using Dikablis data.

The notebook reads NPZ recordings and writes:

```text
artifacts/dikablis_images/{n}.png
artifacts/dikablis_landmarks.json
artifacts/dikablis_pupil_landmarks.json
```

The training notebook groups Dikablis frames by `source` and sorts within each group by `source_frame` to build temporal windows.

### 4. Generate OpenEDS Labels

Run `02_generate_OEDS_landmarks.ipynb` if using OpenEDS data.

The notebook converts segmentation masks into pupil ellipses and writes:

```text
artifacts/openeds_images/{n}.png
artifacts/openeds_landmarks.json
artifacts/openeds_pupil_landmarks.json
```

If these generated JSON artifacts are missing, `03_train.ipynb` can fall back to manifest rows produced by `explore_openeds_pupil_segmentation.ipynb`.

## Modeling

The active model is a compact temporal U-Net created by `ke.build_segmentation_unet(..., temporal=True)`.

Current `03_train.ipynb` model settings:

| Setting | Value | Meaning |
| --- | --- | --- |
| `IMAGE_SIZE` | `96` | Input crop height and width |
| `MASK_SIZE` | `96` | Output mask height and width |
| `BASE_FILTERS` | `12` | First U-Net filter count |
| `NUM_LEVELS` | `2` | Downsampling levels: `96 -> 48 -> 24 -> 48 -> 96` |
| `USE_TEMPORAL` | `True` | Add previous mask as a second input channel |

### Inputs and Outputs

Each frame is represented by two aligned 96x96 channels:

| Channel | Shape | Meaning |
| --- | --- | --- |
| Current image | `96 x 96 x 1` | Grayscale eye crop scaled to `[0, 1]` |
| Prior mask | `96 x 96 x 1` | Previous pupil mask, also scaled to `[0, 1]` |
| Combined input | `96 x 96 x 2` | `concat(current image, prior mask)` |

The model output is a single soft pupil mask:

| Output | Shape | Meaning |
| --- | --- | --- |
| `mask` | `96 x 96 x 1` | Per-pixel pupil probability |

The model does **not** directly output ellipse parameters. It predicts a mask. During training, the code extracts differentiable boundary points from the soft mask. During inference, the notebook estimates the displayed ellipse directly from the predicted mask using fast image moments.

### Temporal Prior

The prior mask depends on whether the model is training or running inference:

| Case | Prior mask |
| --- | --- |
| First frame | all zeros |
| Training | usually the previous ground-truth mask, with optional perturbation/dropout |
| Inference | previous predicted mask |

In simple notation:

| Step | Formula |
| --- | --- |
| Input construction | `z_t = concat(image_t, prior_t)` |
| First frame prior | `prior_0 = zeros` |
| Inference prior | `prior_t = predicted_mask_(t-1)` |
| Model prediction | `predicted_mask_t = model(z_t)` |

### Ellipse and Cardinal Targets

Each labeled ellipse is stored as:

| Field | Meaning |
| --- | --- |
| `cx`, `cy` | pupil center |
| `a`, `b` | semi-axis lengths |
| `angle_deg` | ellipse rotation angle |

The training code converts each ellipse into normalized padded-square coordinates:

```text
ellipse_t = (cx_t, cy_t, a_t, b_t, angle_t)
```

It also computes mask-boundary cardinal targets:

```text
cardinals_t = {
  center,
  top,
  bottom,
  left,
  right
}
```

These target points supervise the geometry of the predicted mask.

### Differentiable Mask-to-Point Extraction

`MaskToCardinals` turns the predicted soft mask into boundary points without breaking backpropagation.

Conceptually, for each direction:

| Direction | Preference |
| --- | --- |
| `top` | pixels with smaller `y` |
| `bottom` | pixels with larger `y` |
| `left` | pixels with smaller `x` |
| `right` | pixels with larger `x` |

For each direction, the layer gives high weight to pixels that are both:

1. likely foreground pupil pixels, and
2. far in the requested direction.

Then it computes a weighted average coordinate:

```text
predicted_point = weighted_average(pixel_coordinates, direction_weights)
```

This lets coordinate losses train the segmentation network end-to-end while still forcing the mask to place the pupil boundary correctly.

### Temporal Windows

Training uses three-frame windows:

```text
[t - 2, t - 1, t]
```

For generated local pupil JSON data, each source frame creates `JSON_STRIDE = 26` augmented samples. The temporal window therefore keeps the same augmentation slot across source frames:

```text
[n - 52, n - 26, n]
```

For Dikablis and OpenEDS, windows are built from adjacent `source_frame` rows within the same `source` group.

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

`temporal_valid` is `1` only when the three-frame window is coherent. It is `0` at sequence boundaries and for augmentation slots that should not receive temporal loss.

### Loss Functions

The model uses two groups of losses: per-frame segmentation/geometry losses and temporal smoothness losses.

Per-frame losses:

| Loss | What it does |
| --- | --- |
| Dice loss | Rewards overlap between the predicted mask and target mask |
| Soft IoU loss | Optimizes mask intersection-over-union directly |
| Coordinate Huber loss | Aligns predicted mask-derived boundary points with target cardinal points |

Plain formulas:

```text
dice_loss =
  1 - overlap_score(predicted_mask, target_mask)

iou_loss =
  1 - soft_iou(predicted_mask, target_mask)

coordinate_loss =
  mean_huber(target_cardinal_points - predicted_cardinal_points)

frame_loss =
  dice_weight * dice_loss
  + iou_weight * iou_loss
  + coordinate_weight * coordinate_loss
```

Temporal losses:

| Loss | What it does |
| --- | --- |
| Cardinal acceleration loss | Penalizes predicted point motion that accelerates differently from the labels |
| Mask acceleration loss | Penalizes sudden mask shape changes not present in the labels |
| False-reversal penalty | Penalizes left-right-left style jitter when the ground truth does not reverse |

Plain formulas:

```text
point_acceleration =
  point_t - 2 * point_(t-1) + point_(t-2)

mask_acceleration =
  mask_t - 2 * mask_(t-1) + mask_(t-2)

temporal_loss =
  acceleration_weight * cardinal_acceleration_loss
  + mask_acceleration_weight * mask_acceleration_loss
  + reversal_weight * false_reversal_loss
```

Total training objective:

```text
total_loss =
  average_frame_loss
  + temporal_ramp * temporal_valid * temporal_loss
```

Early epochs focus mostly on clean mask prediction. Later epochs increase the temporal ramp so the model learns smooth motion. The current config sets `FEEDBACK_TARGET = 1.0`, matching inference behavior where every frame after the first uses the previous predicted mask.

## Training

Open and run `03_train.ipynb` from top to bottom.

Key config flags:

```python
USE_PUPIL_JSON = True
USE_DIKABLIS = True
USE_OPENEDS = True
TRAIN_SUBSET = 0.1
TRAIN_DATASET_FRACTIONS = {
    "json": None,
    "dik": None,
    "openeds": None,
}
```

Use these flags to enable or disable individual datasets. Leave `TRAIN_DATASET_FRACTIONS` values as `None` to use every selected training sample. Set numeric fractions that sum to `1.0` to downsample each source without replacement.

Expected sanity checks before training:

```text
Temporal train fraction: non-zero, ideally around 0.8 for mixed coherent data
Fit input keys: ['images', 'prior_masks', 'temporal_valid']
Fit image batch: (B, 3, 96, 96, 1)
```

During training, these should not stay at zero:

```text
temporal_valid_fraction
temporal_feedback_probability
temporal_loss_ramp
```

The active checkpoint monitor is:

```text
val_mask_iou
```

If notebook output references `val_ellipse_iou`, restart the kernel and rerun from the config/import cells. That usually means stale notebook state is still active.

## Inference

Use `test_inference.ipynb` for neural model inference on videos.

The inference loop is autoregressive:

```python
prev_mask = zeros

for frame in video:
    current_crop = preprocess(frame)
    model_input = concat(current_crop, prev_mask)
    pred_mask = model(model_input)
    prev_mask = pred_mask
```

The first frame uses an all-zero prior. Every later frame uses the previous predicted mask. This mirrors the training feedback setup and reduces frame-to-frame jitter.

The inference notebook can load either the full model checkpoint or the saved backbone. With `MODEL_SOURCE = "auto"`, it prefers the saved backbone because inference only needs the segmentation network, not the full training wrapper.

Typical checkpoint locations:

```text
artifacts/segmentation_ellipse/checkpoints/best_full_model.keras
artifacts/segmentation_ellipse/best_segmentation_model.keras
```

### Fast Moment Ellipse Fit

`test_inference.ipynb` estimates the displayed ellipse from mask moments instead
of running `cv2.findContours` followed by `cv2.fitEllipse`. This avoids contour
allocation and OpenCV ellipse fitting on every frame.

The predicted mask is first thresholded into foreground support:

```text
foreground_pixels = predicted_mask >= MASK_THRESHOLD
```

If no pixels pass the threshold, the notebook falls back to the soft probabilities
so inference still returns a usable estimate.

The ellipse center is the weighted centroid of the foreground pixels:

```text
mass = sum(weights)

center_x = sum(weights * x_pixel) / mass
center_y = sum(weights * y_pixel) / mass
```

Then the notebook measures how foreground pixels are spread around that center:

```text
dx = x_pixel - center_x
dy = y_pixel - center_y

cov_xx = sum(weights * dx * dx) / mass
cov_yy = sum(weights * dy * dy) / mass
cov_xy = sum(weights * dx * dy) / mass
```

These values form a 2x2 covariance matrix:

```text
covariance =
  [[cov_xx, cov_xy],
   [cov_xy, cov_yy]]
```

The eigenvectors of this matrix point along the ellipse axes:

| Covariance result | Ellipse meaning |
| --- | --- |
| largest eigenvector | major-axis direction |
| smallest eigenvector | minor-axis direction |
| largest eigenvalue | major-axis spread |
| smallest eigenvalue | minor-axis spread |

For a filled ellipse, the covariance of pixels inside the ellipse has this
relationship:

```text
eigenvalue ~= semi_axis^2 / 4
```

So the semi-axis length is estimated as:

```text
semi_axis ~= 2 * sqrt(eigenvalue)
```

The final inferred ellipse is:

```text
center = (center_x, center_y)
a = ELLIPSE_AXIS_SCALE * 2 * sqrt(largest_eigenvalue)
b = ELLIPSE_AXIS_SCALE * 2 * sqrt(smallest_eigenvalue)
angle = angle_of_largest_eigenvector
```

`ELLIPSE_AXIS_SCALE` is a small visual calibration knob in `test_inference.ipynb`.
Use `1.0` for the mathematical estimate. If the overlay looks slightly small,
try `1.05` or `1.10`; if it looks too large, try `0.95`.

## Classical Baseline

`test_cv_inference.ipynb` and `tracking_methods.py` provide a non-neural baseline based on thresholding, contour scoring, smoothing, and ellipse fitting. This is useful for:

- debugging generated labels,
- comparing neural inference to CV tracking,
- producing overlay videos for failure analysis,
- bootstrapping labels from raw videos.

## Troubleshooting

### Temporal fraction is zero

Check that temporal sources are enabled and that data has valid sequence information:

- local pupil JSON needs `JSON_STRIDE = 26`,
- Dikablis and OpenEDS need `source` and `source_frame`,
- split logic should not place all adjacent frames across train/val/test boundaries.

### Shape mismatch in training

Restart the kernel and rerun all cells from the top. Notebook state can keep old model objects or old dataset functions alive after edits.

Also confirm these agree:

```python
IMAGE_SIZE
MASK_SIZE
USE_TEMPORAL
BASE_FILTERS
NUM_LEVELS
```

### Stale metrics or callbacks

If training logs mention old metric names, restart the kernel. The active model monitors `val_mask_iou`.

### Inference is unstable

Inspect the predicted mask first, not only the displayed ellipse. If the mask is stable but the ellipse size is slightly off, tune `ELLIPSE_AXIS_SCALE` in `test_inference.ipynb`. If the mask itself jitters, check whether temporal feedback is enabled and whether the prior mask is being passed as channel 1.

## Notes

- Coordinates are normalized in padded-square crop space during training.
- Displayed ellipses are estimated from predicted mask moments, not directly emitted by the network.
- Local generated pupil data is pre-augmented; avoid adding independent geometric augmentation across temporal windows unless the same transform is applied to every frame in the window.
- Dikablis and OpenEDS temporal windows depend on consistent `source` and `source_frame` metadata.
