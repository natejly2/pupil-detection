"""Shared pupil ellipse geometry, drawing, and TensorFlow training helpers."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np

ELLIPSE_KEYS = ("cx", "cy", "a", "b", "angle_deg")


def round2(value: float) -> float:
    return round(float(value), 2)


def normalize_ellipse_axes(ellipse_px: np.ndarray) -> np.ndarray:
    """Return [cx, cy, major_radius, minor_radius, major_axis_angle_deg]."""
    cx, cy, a, b, angle_deg = np.asarray(ellipse_px, dtype=np.float32).reshape(-1)
    if b > a:
        a, b = b, a
        angle_deg += 90.0
    angle_deg = float(angle_deg) % 180.0
    return np.asarray([cx, cy, a, b, angle_deg], dtype=np.float32)


def ellipse_dict_from_vector(ellipse_px: np.ndarray) -> dict:
    ellipse_px = normalize_ellipse_axes(ellipse_px)
    return {key: round2(value) for key, value in zip(ELLIPSE_KEYS, ellipse_px)}


def fit_ellipse_from_mask(mask: np.ndarray) -> Optional[dict]:
    """Fit an OpenCV ellipse to the largest contour in a binary mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    pts = max(contours, key=cv2.contourArea)
    if len(pts) < 5:
        return None

    (cx, cy), (full_w, full_h), angle_deg = cv2.fitEllipse(pts)
    return ellipse_dict_from_vector(
        np.asarray([cx, cy, full_w / 2.0, full_h / 2.0, angle_deg], dtype=np.float32)
    )


def normalize_ellipse(
    ellipse_px: np.ndarray,
    image_size: int,
) -> np.ndarray:
    """Map pixel ellipse params to normalized training targets in [0, 1]."""
    scale = max(image_size - 1, 1)
    cx, cy, a, b, angle_deg = ellipse_px.astype(np.float32)
    return np.asarray(
        [
            np.clip(cx / scale, 0.0, 1.0),
            np.clip(cy / scale, 0.0, 1.0),
            np.clip(a / scale, 0.0, 1.0),
            np.clip(b / scale, 0.0, 1.0),
            np.clip(angle_deg / 180.0, 0.0, 1.0),
        ],
        dtype=np.float32,
    )


def ellipse_px_to_padded_norm(
    cx: float,
    cy: float,
    a: float,
    b: float,
    angle_deg: float,
    src_w: int,
    src_h: int,
) -> np.ndarray:
    """Convert eye-crop pixel ellipse to normalized padded-square training targets."""
    cx, cy, a, b, angle_deg = normalize_ellipse_axes(
        np.asarray([cx, cy, a, b, angle_deg], dtype=np.float32)
    )
    size = max(src_w, src_h)
    pad_x = (size - src_w) // 2
    pad_y = (size - src_h) // 2
    scale = max(size - 1, 1)
    a_norm, b_norm = a / scale, b / scale
    if b_norm > a_norm:
        a_norm, b_norm = b_norm, a_norm
        angle_deg = (float(angle_deg) + 90.0) % 180.0
    return np.asarray(
        [
            np.clip((cx + pad_x) / scale, 0.0, 1.0),
            np.clip((cy + pad_y) / scale, 0.0, 1.0),
            np.clip(a_norm, 0.0, 1.0),
            np.clip(b_norm, 0.0, 1.0),
            np.clip(angle_deg / 180.0, 0.0, 1.0),
        ],
        dtype=np.float32,
    )


def padded_norm_to_ellipse_px(
    ellipse_norm: np.ndarray,
    src_w: int,
    src_h: int,
) -> np.ndarray:
    """Inverse of ``ellipse_px_to_padded_norm`` (eye-crop pixel coords)."""
    cx_n, cy_n, a_n, b_n, ang_n = np.asarray(ellipse_norm, dtype=np.float32).reshape(-1)
    size = max(src_w, src_h)
    pad_x = (size - src_w) // 2
    pad_y = (size - src_h) // 2
    scale = max(size - 1, 1)
    cx = float(cx_n) * scale - pad_x
    cy = float(cy_n) * scale - pad_y
    a = float(a_n) * scale
    b = float(b_n) * scale
    angle_deg = float(ang_n) * 180.0
    return normalize_ellipse_axes(np.asarray([cx, cy, a, b, angle_deg], dtype=np.float32))


def ellipse_norm_to_cardinals(ellipse_norm: np.ndarray) -> np.ndarray:
    """[cx, cy, a, b, angle_norm] -> (5, 2) cardinal keypoints (x, y).

    Returns [center, top, bottom, left, right] in normalized image coordinates.
    The boundary points are the ellipse extrema against its axis-aligned bounding box.
    """
    cx, cy, a, b, ang_norm = np.asarray(ellipse_norm, dtype=np.float32).reshape(-1)[:5]
    theta = float(ang_norm) * np.pi
    cos_t, sin_t = np.cos(theta), np.sin(theta)

    tx = np.arctan2(-b * sin_t, a * cos_t)
    rx = a * np.cos(tx) * cos_t - b * np.sin(tx) * sin_t
    ry = a * np.cos(tx) * sin_t + b * np.sin(tx) * cos_t
    rx2 = a * np.cos(tx + np.pi) * cos_t - b * np.sin(tx + np.pi) * sin_t
    ry2 = a * np.cos(tx + np.pi) * sin_t + b * np.sin(tx + np.pi) * cos_t
    if rx >= rx2:
        right_x, right_y = cx + rx, cy + ry
        left_x, left_y = cx + rx2, cy + ry2
    else:
        right_x, right_y = cx + rx2, cy + ry2
        left_x, left_y = cx + rx, cy + ry

    ty = np.arctan2(b * cos_t, a * sin_t)
    bx = a * np.cos(ty) * cos_t - b * np.sin(ty) * sin_t
    by = a * np.cos(ty) * sin_t + b * np.sin(ty) * cos_t
    bx2 = a * np.cos(ty + np.pi) * cos_t - b * np.sin(ty + np.pi) * sin_t
    by2 = a * np.cos(ty + np.pi) * sin_t + b * np.sin(ty + np.pi) * cos_t
    if by <= by2:
        top_x, top_y = cx + bx, cy + by
        bot_x, bot_y = cx + bx2, cy + by2
    else:
        top_x, top_y = cx + bx2, cy + by2
        bot_x, bot_y = cx + bx, cy + by

    return np.asarray(
        [
            [cx, cy],
            [top_x, top_y],
            [bot_x, bot_y],
            [left_x, left_y],
            [right_x, right_y],
        ],
        dtype=np.float32,
    )


def draw_ellipse_bgr(
    frame_bgr: np.ndarray,
    ellipse_px: np.ndarray,
    *,
    color=(0, 220, 0),
    thickness: int = 2,
    draw_center: bool = True,
) -> np.ndarray:
    """Draw ellipse on BGR image using semi-axis lengths."""
    cx, cy, a, b, angle = np.asarray(ellipse_px, dtype=np.float32).reshape(-1)
    center = (int(round(float(cx))), int(round(float(cy))))
    axes = (max(1, int(round(float(a)))), max(1, int(round(float(b)))))
    cv2.ellipse(
        frame_bgr,
        center,
        axes,
        float(angle),
        0,
        360,
        color,
        thickness,
        cv2.LINE_AA,
    )
    if draw_center:
        cv2.circle(frame_bgr, center, max(1, thickness + 1), color, -1, cv2.LINE_AA)
    return frame_bgr


# ---------------------------------------------------------------------------
# TensorFlow/Keras model and training helpers
# ---------------------------------------------------------------------------

import tensorflow as tf
import warnings

_keras_saving = getattr(tf.keras, "saving", tf.keras.utils)

# ---------------------------------------------------------------------------
# Shared model helpers
# ---------------------------------------------------------------------------

def _conv_bn_relu(x, filters, name):
    x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"{name}_conv")(x)
    x = tf.keras.layers.BatchNormalization(name=f"{name}_bn")(x)
    return tf.keras.layers.Activation("relu", name=f"{name}_relu")(x)


class KeypointCheckpointCallback(tf.keras.callbacks.Callback):
    """Save the backbone whenever a monitored val metric improves."""

    def __init__(self, checkpoint_path, monitor="val_mask_iou", mode="max"):
        super().__init__()
        self.checkpoint_path = str(checkpoint_path)
        self.monitor = monitor
        self.mode = mode
        self.best = -np.inf if mode == "max" else np.inf
        self.history = []

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current = logs.get(self.monitor)
        if current is None:
            return
        current = float(current)
        self.history.append(current)
        improved = current > self.best if self.mode == "max" else current < self.best
        if improved:
            self.best = current
            backbone = getattr(self.model, "backbone", self.model)
            backbone.save(self.checkpoint_path)
            print(f" — saved backbone ({self.monitor}={current:.4f})")


class CosineAnnealingCallback(tf.keras.callbacks.Callback):
    """Cosine annealing LR schedule with optional warmup and hold."""

    def __init__(
        self,
        max_lr: float,
        total_epochs: int,
        warmup_epochs: int = 3,
        decay_start_epoch: int | None = None,
        min_lr: float = 1e-6,
    ):
        super().__init__()
        self.max_lr = float(max_lr)
        self.total_epochs = int(total_epochs)
        self.warmup_epochs = int(warmup_epochs)
        self.decay_start_epoch = (
            self.warmup_epochs if decay_start_epoch is None else max(0, int(decay_start_epoch) - 1)
        )
        self.decay_on_start = decay_start_epoch is not None
        self.min_lr = float(min_lr)

    def on_epoch_begin(self, epoch, logs=None):
        if epoch < self.warmup_epochs:
            lr = self.max_lr * (epoch + 1) / self.warmup_epochs
        elif epoch < self.decay_start_epoch:
            lr = self.max_lr
        else:
            progress = (epoch - self.decay_start_epoch + int(self.decay_on_start)) / max(
                self.total_epochs - self.decay_start_epoch,
                1,
            )
            lr = self.min_lr + 0.5 * (self.max_lr - self.min_lr) * (
                1 + np.cos(np.pi * progress)
            )
        self.model.optimizer.learning_rate.assign(lr)


# ===========================================================================
# Segmentation-to-Keypoints Ellipse Model (v6)
# ===========================================================================


# ---------------------------------------------------------------------------
# Segmentation U-Net builder
# ---------------------------------------------------------------------------

def build_segmentation_unet(
    image_size: int = 128,
    mask_size: int = 128,
    base_filters: int = 12,
    num_levels: int = 2,
    spatial_dropout: float = 0.12,
    temporal: bool = False,
) -> tf.keras.Model:
    """Small U-Net producing a 1-channel sigmoid pupil mask.

    With the default two downsampling levels, the spatial path is
    96 -> 48 -> 24 bottleneck -> 48 -> 96.
    - Optional temporal mode: accepts a 2-channel input (current grayscale +
      previous pupil mask) when temporal=True, otherwise 1-channel grayscale.
    """
    in_channels = 2 if temporal else 1
    inp = tf.keras.Input(shape=(image_size, image_size, in_channels), name="image")
    f = base_filters

    # --- Encoder: image_size -> image_size / 2 -> image_size / 4 bottleneck ---
    encoders = []
    x = inp
    for lvl in range(num_levels):
        filters = f * min(2 ** lvl, 8)
        x = _conv_bn_relu(x, filters, name=f"enc{lvl}a")
        x = _conv_bn_relu(x, filters, name=f"enc{lvl}b")
        encoders.append(x)
        x = tf.keras.layers.MaxPooling2D(2, name=f"pool{lvl}")(x)

    # --- Bottleneck ---
    bot_filters = f * min(2 ** num_levels, 8)
    b = _conv_bn_relu(x, bot_filters, name="bottleneck_a")
    b = _conv_bn_relu(b, bot_filters, name="bottleneck_b")

    # --- Decoder ---
    x = b
    for lvl in range(num_levels - 1, -1, -1):
        filters = f * min(2 ** lvl, 8)
        x = tf.keras.layers.UpSampling2D(2, interpolation="bilinear", name=f"up{lvl}")(x)
        x = tf.keras.layers.Concatenate(name=f"skip{lvl}")([x, encoders[lvl]])
        x = _conv_bn_relu(x, filters, name=f"dec{lvl}a")
        x = _conv_bn_relu(x, filters, name=f"dec{lvl}b")

    if spatial_dropout > 0:
        x = tf.keras.layers.SpatialDropout2D(spatial_dropout, name="head_dropout")(x)

    head = tf.keras.layers.Conv2D(f * 2, 3, padding="same", activation="relu", name="head_conv")(x)
    mask_out = tf.keras.layers.Conv2D(1, 1, activation="sigmoid", name="mask")(head)

    return tf.keras.Model(
        inp, {"mask": mask_out},
        name="temporal_pupil_segmentation_unet",
    )


@_keras_saving.register_keras_serializable(package="keypoint_ellipse")
class MaskToCardinals(tf.keras.layers.Layer):
    """Extract differentiable [top, left, bottom, right] mask-boundary coordinates."""

    def __init__(
        self,
        mask_size: int = 128,
        temperature: float = 30.0,
        foreground_gain: float = 4.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.mask_size = int(mask_size)
        self.temperature = float(temperature)
        self.foreground_gain = float(foreground_gain)

    def build(self, input_shape):
        lin = np.linspace(0.0, 1.0, self.mask_size, dtype=np.float32)
        yy, xx = np.meshgrid(lin, lin, indexing="ij")
        self._xx = self.add_weight(
            name="grid_xx", shape=(1, self.mask_size, self.mask_size, 1),
            initializer=tf.keras.initializers.Constant(xx.reshape(1, self.mask_size, self.mask_size, 1)),
            trainable=False,
        )
        self._yy = self.add_weight(
            name="grid_yy", shape=(1, self.mask_size, self.mask_size, 1),
            initializer=tf.keras.initializers.Constant(yy.reshape(1, self.mask_size, self.mask_size, 1)),
            trainable=False,
        )
        super().build(input_shape)

    def _point(self, mask, direction):
        logits = (
            self.foreground_gain * tf.math.log(tf.clip_by_value(mask, 1e-6, 1.0))
            + self.temperature * direction
        )
        weights = tf.nn.softmax(tf.reshape(logits, (tf.shape(mask)[0], -1)), axis=-1)
        weights = tf.reshape(weights, tf.shape(mask))
        x = tf.reduce_sum(weights * self._xx, axis=(1, 2, 3))
        y = tf.reduce_sum(weights * self._yy, axis=(1, 2, 3))
        return tf.stack([x, y], axis=-1)

    def call(self, mask):
        return tf.stack(
            [
                self._point(mask, -self._yy),
                self._point(mask, -self._xx),
                self._point(mask, self._yy),
                self._point(mask, self._xx),
            ],
            axis=1,
        )

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "mask_size": self.mask_size,
                "temperature": self.temperature,
                "foreground_gain": self.foreground_gain,
            }
        )
        return config


def dice_loss(gt_mask: tf.Tensor, pred_mask: tf.Tensor) -> tf.Tensor:
    """Soft Dice loss for foreground masks with a small positive-pixel fraction."""
    gt_mask = tf.cast(gt_mask, pred_mask.dtype)
    inter = tf.reduce_sum(gt_mask * pred_mask, axis=(1, 2, 3))
    denom = tf.reduce_sum(gt_mask + pred_mask, axis=(1, 2, 3))
    return tf.reduce_mean(1.0 - (2.0 * inter + 1.0) / (denom + 1.0))


def mask_iou(gt_mask: tf.Tensor, pred_mask: tf.Tensor) -> tf.Tensor:
    """Soft IoU for pupil segmentation masks."""
    gt_mask = tf.cast(gt_mask, pred_mask.dtype)
    inter = tf.reduce_sum(gt_mask * pred_mask, axis=(1, 2, 3))
    union = tf.reduce_sum(gt_mask + pred_mask - gt_mask * pred_mask, axis=(1, 2, 3))
    return tf.reduce_mean((inter + 1.0) / (union + 1.0))


def cardinal_acceleration_huber(
    gt_cardinals: tf.Tensor, pred_cardinals: tf.Tensor, *, delta: float = 0.02
) -> tf.Tensor:
    """Huber loss on normalized three-frame cardinal acceleration."""
    gt_cardinals = tf.cast(gt_cardinals, pred_cardinals.dtype)
    gt_acceleration = gt_cardinals[:, 2] - 2.0 * gt_cardinals[:, 1] + gt_cardinals[:, 0]
    pred_acceleration = (
        pred_cardinals[:, 2] - 2.0 * pred_cardinals[:, 1] + pred_cardinals[:, 0]
    )
    return tf.reduce_mean(
        tf.keras.losses.huber(gt_acceleration, pred_acceleration, delta=delta),
        axis=1,
    )


def cardinal_acceleration_mae(gt_cardinals: tf.Tensor, pred_cardinals: tf.Tensor) -> tf.Tensor:
    """Mean absolute error on normalized three-frame cardinal acceleration."""
    gt_cardinals = tf.cast(gt_cardinals, pred_cardinals.dtype)
    gt_acceleration = gt_cardinals[:, 2] - 2.0 * gt_cardinals[:, 1] + gt_cardinals[:, 0]
    pred_acceleration = (
        pred_cardinals[:, 2] - 2.0 * pred_cardinals[:, 1] + pred_cardinals[:, 0]
    )
    return tf.reduce_mean(tf.abs(gt_acceleration - pred_acceleration), axis=(1, 2))


def mask_acceleration_huber(
    gt_masks: tf.Tensor, pred_masks: tf.Tensor, *, delta: float = 0.05
) -> tf.Tensor:
    """Foreground-weighted Huber loss on three-frame soft-mask acceleration."""
    gt_masks = tf.cast(gt_masks, pred_masks.dtype)
    gt_acceleration = gt_masks[:, 2] - 2.0 * gt_masks[:, 1] + gt_masks[:, 0]
    pred_acceleration = pred_masks[:, 2] - 2.0 * pred_masks[:, 1] + pred_masks[:, 0]
    error = tf.abs(gt_acceleration - pred_acceleration)
    delta = tf.cast(delta, error.dtype)
    huber = tf.where(error <= delta, 0.5 * tf.square(error), delta * (error - 0.5 * delta))
    foreground = tf.reduce_max(gt_masks, axis=1)
    weights = 1.0 + 4.0 * foreground
    return tf.reduce_sum(huber * weights, axis=(1, 2, 3)) / (
        tf.reduce_sum(weights, axis=(1, 2, 3)) + 1e-6
    )


def gated_cardinal_reversal_penalty(
    gt_cardinals: tf.Tensor,
    pred_cardinals: tf.Tensor,
    *,
    stationary_deadband: float = 0.005,
) -> tuple[tf.Tensor, tf.Tensor]:
    """Penalize predicted reversals only where ground-truth motion does not reverse."""
    gt_cardinals = tf.cast(gt_cardinals, pred_cardinals.dtype)
    gt_v0 = gt_cardinals[:, 1] - gt_cardinals[:, 0]
    gt_v1 = gt_cardinals[:, 2] - gt_cardinals[:, 1]
    pred_v0 = pred_cardinals[:, 1] - pred_cardinals[:, 0]
    pred_v1 = pred_cardinals[:, 2] - pred_cardinals[:, 1]

    gt_dot = tf.reduce_sum(gt_v0 * gt_v1, axis=-1)
    pred_dot = tf.reduce_sum(pred_v0 * pred_v1, axis=-1)
    gt_stationary = tf.logical_or(
        tf.norm(gt_v0, axis=-1) <= stationary_deadband,
        tf.norm(gt_v1, axis=-1) <= stationary_deadband,
    )
    gate = tf.logical_or(gt_dot >= 0.0, gt_stationary)
    false_reversal = tf.logical_and(pred_dot < 0.0, gate)
    penalty = tf.where(gate, tf.nn.relu(-pred_dot), tf.zeros_like(pred_dot))
    return tf.reduce_mean(penalty, axis=1), tf.reduce_mean(
        tf.cast(false_reversal, pred_cardinals.dtype), axis=1
    )


@_keras_saving.register_keras_serializable(package="keypoint_ellipse")
class SegmentationEllipseModel(tf.keras.Model):
    """Train a pupil mask with overlap and mask-derived boundary supervision."""

    def __init__(
        self,
        backbone: tf.keras.Model,
        *,
        image_size: int = 128,
        mask_size: int = 128,
        cardinal_temperature: float = 30.0,
        mask_dice_weight: float = 1.0,
        mask_iou_loss_weight: float = 1.0,
        coordinate_loss_weight: float = 0.25,
        coordinate_huber_delta: float = 0.02,
        acceleration_loss_weight: float = 0.10,
        mask_acceleration_loss_weight: float = 0.25,
        reversal_loss_weight: float = 0.02,
        temporal_huber_delta: float = 0.02,
        stationary_deadband: float = 0.005,
        prior_perturb_probability: float = 0.35,
        prior_drop_probability: float = 0.05,
        require_sequence_training: bool = False,
        **kwargs,
    ):
        legacy_args = {
            name: kwargs.pop(name)
            for name in ("mask_bce_weight", "geometry_loss_weight", "iou_mask_size")
            if name in kwargs
        }
        if legacy_args:
            warnings.warn(
                "Ignoring obsolete SegmentationEllipseModel arguments "
                f"{sorted(legacy_args)}. Reload 03_train.ipynb "
                "to use the current mask IoU, cardinal Huber, and temporal-loss config.",
                DeprecationWarning,
                stacklevel=2,
            )
        super().__init__(**kwargs)
        self.backbone = backbone
        self.image_size = int(image_size)
        self.mask_size = int(mask_size)
        self.cardinal_temperature = float(cardinal_temperature)
        self.mask_dice_weight = float(mask_dice_weight)
        self.mask_iou_loss_weight = float(mask_iou_loss_weight)
        self.coordinate_loss_weight = float(coordinate_loss_weight)
        self.coordinate_huber_delta = float(coordinate_huber_delta)
        self.acceleration_loss_weight = float(acceleration_loss_weight)
        self.mask_acceleration_loss_weight = float(mask_acceleration_loss_weight)
        self.reversal_loss_weight = float(reversal_loss_weight)
        self.temporal_huber_delta = float(temporal_huber_delta)
        self.stationary_deadband = float(stationary_deadband)
        self.prior_perturb_probability = float(prior_perturb_probability)
        self.prior_drop_probability = float(prior_drop_probability)
        self.require_sequence_training = bool(require_sequence_training)
        self.feedback_probability = tf.Variable(0.0, trainable=False, dtype=tf.float32)
        self.temporal_loss_ramp = tf.Variable(0.0, trainable=False, dtype=tf.float32)

        self.mask_to_cardinals = MaskToCardinals(
            mask_size=mask_size, temperature=cardinal_temperature
        )

        self.loss_tracker = tf.keras.metrics.Mean(name="loss")
        self.mask_dice_tracker = tf.keras.metrics.Mean(name="mask_dice")
        self.mask_iou_loss_tracker = tf.keras.metrics.Mean(name="mask_iou_loss")
        self.mask_iou_tracker = tf.keras.metrics.Mean(name="mask_iou")
        self.coord_loss_tracker = tf.keras.metrics.Mean(name="coordinate_loss")
        self.cardinal_mae_tracker = tf.keras.metrics.Mean(name="cardinal_mae_px")
        self.acceleration_mae_tracker = tf.keras.metrics.Mean(name="cardinal_acceleration_mae_px")
        self.gt_acceleration_mae_tracker = tf.keras.metrics.Mean(
            name="gt_cardinal_acceleration_mae_px"
        )
        self.pred_acceleration_mae_tracker = tf.keras.metrics.Mean(
            name="pred_cardinal_acceleration_mae_px"
        )
        self.reversal_rate_tracker = tf.keras.metrics.Mean(name="false_reversal_rate")
        self.temporal_valid_tracker = tf.keras.metrics.Mean(name="temporal_valid_fraction")
        self.temporal_loss_ramp_tracker = tf.keras.metrics.Mean(name="temporal_loss_ramp")
        self.temporal_feedback_tracker = tf.keras.metrics.Mean(
            name="temporal_feedback_probability"
        )
        self.temporal_acceleration_loss_tracker = tf.keras.metrics.Mean(
            name="temporal_acceleration_loss"
        )
        self.temporal_reversal_loss_tracker = tf.keras.metrics.Mean(
            name="temporal_reversal_loss"
        )
        self.temporal_mask_acceleration_loss_tracker = tf.keras.metrics.Mean(
            name="temporal_mask_acceleration_loss"
        )

    @property
    def metrics(self):
        return [
            self.loss_tracker,
            self.mask_dice_tracker,
            self.mask_iou_loss_tracker,
            self.mask_iou_tracker,
            self.coord_loss_tracker,
            self.cardinal_mae_tracker,
            self.acceleration_mae_tracker,
            self.gt_acceleration_mae_tracker,
            self.pred_acceleration_mae_tracker,
            self.reversal_rate_tracker,
            self.temporal_valid_tracker,
            self.temporal_loss_ramp_tracker,
            self.temporal_feedback_tracker,
            self.temporal_acceleration_loss_tracker,
            self.temporal_reversal_loss_tracker,
            self.temporal_mask_acceleration_loss_tracker,
        ]

    def get_config(self):
        config = super().get_config()
        config.update(
            {
                "backbone": _keras_saving.serialize_keras_object(self.backbone),
                "image_size": self.image_size,
                "mask_size": self.mask_size,
                "cardinal_temperature": self.cardinal_temperature,
                "mask_dice_weight": self.mask_dice_weight,
                "mask_iou_loss_weight": self.mask_iou_loss_weight,
                "coordinate_loss_weight": self.coordinate_loss_weight,
                "coordinate_huber_delta": self.coordinate_huber_delta,
                "acceleration_loss_weight": self.acceleration_loss_weight,
                "mask_acceleration_loss_weight": self.mask_acceleration_loss_weight,
                "reversal_loss_weight": self.reversal_loss_weight,
                "temporal_huber_delta": self.temporal_huber_delta,
                "stationary_deadband": self.stationary_deadband,
                "prior_perturb_probability": self.prior_perturb_probability,
                "prior_drop_probability": self.prior_drop_probability,
                "require_sequence_training": self.require_sequence_training,
            }
        )
        return config

    @classmethod
    def from_config(cls, config):
        backbone = _keras_saving.deserialize_keras_object(config.pop("backbone"))
        return cls(backbone=backbone, **config)

    def call(self, inputs, training=False):
        return self.backbone(inputs, training=training)

    def _compute(self, y, y_pred):
        mask_pred = y_pred["mask"]
        gt_mask = tf.cast(y["mask"], mask_pred.dtype)
        mask_dice = dice_loss(gt_mask, mask_pred)
        mask_iou_value = mask_iou(gt_mask, mask_pred)
        mask_iou_loss = 1.0 - mask_iou_value

        pred_cardinals = self.mask_to_cardinals(mask_pred)
        # Stored target order is [center, top, bottom, left, right].
        gt_cardinals = tf.gather(
            tf.cast(y["cardinals"], pred_cardinals.dtype), [1, 3, 2, 4], axis=1
        )
        coord_loss = tf.reduce_mean(
            tf.keras.losses.huber(
                gt_cardinals, pred_cardinals, delta=self.coordinate_huber_delta
            )
        )
        cardinal_mae = (
            tf.reduce_mean(tf.abs(gt_cardinals - pred_cardinals))
            * float(self.image_size - 1)
        )

        total = (
            self.mask_dice_weight * mask_dice
            + self.mask_iou_loss_weight * mask_iou_loss
            + self.coordinate_loss_weight * coord_loss
        )
        return total, mask_dice, mask_iou_loss, mask_iou_value, coord_loss, cardinal_mae

    def _update(self, total, mask_dice, mask_iou_loss, mask_iou_value, coord_loss, cardinal_mae):
        self.loss_tracker.update_state(total)
        self.mask_dice_tracker.update_state(mask_dice)
        self.mask_iou_loss_tracker.update_state(mask_iou_loss)
        self.mask_iou_tracker.update_state(mask_iou_value)
        self.coord_loss_tracker.update_state(coord_loss)
        self.cardinal_mae_tracker.update_state(cardinal_mae)

    def _perturb_prior(self, prior_mask):
        batch = tf.shape(prior_mask)[0]
        perturb = tf.random.uniform((batch, 1, 1, 1)) < self.prior_perturb_probability
        drop = tf.random.uniform((batch, 1, 1, 1)) < self.prior_drop_probability

        dx = tf.random.uniform((batch,), -2, 3, dtype=tf.int32)
        dy = tf.random.uniform((batch,), -2, 3, dtype=tf.int32)
        transforms = tf.stack(
            [
                tf.ones((batch,), tf.float32), tf.zeros((batch,), tf.float32), tf.cast(-dx, tf.float32),
                tf.zeros((batch,), tf.float32), tf.ones((batch,), tf.float32), tf.cast(-dy, tf.float32),
                tf.zeros((batch,), tf.float32), tf.zeros((batch,), tf.float32),
            ],
            axis=1,
        )
        shifted = tf.raw_ops.ImageProjectiveTransformV3(
            images=prior_mask,
            transforms=transforms,
            output_shape=tf.shape(prior_mask)[1:3],
            interpolation="BILINEAR",
            fill_mode="CONSTANT",
            fill_value=0.0,
        )
        dilated = tf.nn.max_pool2d(prior_mask, ksize=3, strides=1, padding="SAME")
        eroded = -tf.nn.max_pool2d(-prior_mask, ksize=3, strides=1, padding="SAME")
        morphology = tf.where(
            tf.random.uniform((batch, 1, 1, 1)) < 0.5, dilated, eroded
        )
        candidate = tf.where(
            tf.random.uniform((batch, 1, 1, 1)) < 0.5, shifted, morphology
        )
        prior_mask = tf.where(perturb, candidate, prior_mask)
        return tf.where(drop, tf.zeros_like(prior_mask), prior_mask)

    def _sequence_forward(self, x, *, training):
        images = tf.cast(x["images"], tf.float32)
        prior_masks = tf.cast(x["prior_masks"], tf.float32)
        temporal_valid = tf.cast(x["temporal_valid"], tf.bool)
        masks = []
        pred_cards = []
        previous_pred = None
        for step in range(3):
            prior = prior_masks[:, step]
            if training:
                prior = self._perturb_prior(prior)
            if step > 0:
                use_feedback = tf.logical_and(
                    temporal_valid,
                    tf.random.uniform(tf.shape(temporal_valid)) < self.feedback_probability,
                )
                use_feedback = use_feedback[:, None, None, None]
                prior = tf.where(use_feedback, tf.stop_gradient(previous_pred), prior)
            model_input = tf.concat([images[:, step], prior], axis=-1)
            pred = self.backbone(model_input, training=training)["mask"]
            masks.append(pred)
            pred_cards.append(self.mask_to_cardinals(pred))
            previous_pred = pred
        return tf.stack(masks, axis=1), tf.stack(pred_cards, axis=1)

    def _compute_sequence(self, x, y, *, training):
        tf.debugging.assert_equal(
            tf.shape(x["images"])[1],
            3,
            message="Temporal training expects 3-frame image windows.",
        )
        tf.debugging.assert_equal(
            tf.shape(y["masks"])[1],
            3,
            message="Temporal training expects 3-frame mask targets.",
        )
        pred_masks, pred_cardinals = self._sequence_forward(x, training=training)
        totals = []
        components = []
        for step in range(3):
            result = self._compute(
                {"mask": y["masks"][:, step], "cardinals": y["cardinals"][:, step]},
                {"mask": pred_masks[:, step]},
            )
            totals.append(result[0])
            components.append(result[1:])
        base_total = tf.reduce_mean(tf.stack(totals))
        base_components = [
            tf.reduce_mean(tf.stack([component[idx] for component in components]))
            for idx in range(5)
        ]

        gt_cardinals = tf.gather(
            tf.cast(y["cardinals"], pred_cardinals.dtype), [1, 3, 2, 4], axis=2
        )
        acceleration = cardinal_acceleration_huber(
            gt_cardinals, pred_cardinals, delta=self.temporal_huber_delta
        )
        mask_acceleration = mask_acceleration_huber(y["masks"], pred_masks)
        acceleration_mae = cardinal_acceleration_mae(gt_cardinals, pred_cardinals)
        gt_acceleration = gt_cardinals[:, 2] - 2.0 * gt_cardinals[:, 1] + gt_cardinals[:, 0]
        pred_acceleration = (
            pred_cardinals[:, 2] - 2.0 * pred_cardinals[:, 1] + pred_cardinals[:, 0]
        )
        gt_acceleration_mae = tf.reduce_mean(tf.abs(gt_acceleration), axis=(1, 2))
        pred_acceleration_mae = tf.reduce_mean(tf.abs(pred_acceleration), axis=(1, 2))
        reversal, reversal_rate = gated_cardinal_reversal_penalty(
            gt_cardinals, pred_cardinals, stationary_deadband=self.stationary_deadband
        )
        valid = tf.cast(x["temporal_valid"], acceleration.dtype)
        valid_count = tf.reduce_sum(valid) + 1e-6
        acceleration = tf.reduce_sum(acceleration * valid) / valid_count
        mask_acceleration = tf.reduce_sum(mask_acceleration * valid) / valid_count
        acceleration_mae = tf.reduce_sum(acceleration_mae * valid) / valid_count
        acceleration_mae *= float(self.image_size - 1)
        gt_acceleration_mae = tf.reduce_sum(gt_acceleration_mae * valid) / valid_count
        gt_acceleration_mae *= float(self.image_size - 1)
        pred_acceleration_mae = tf.reduce_sum(pred_acceleration_mae * valid) / valid_count
        pred_acceleration_mae *= float(self.image_size - 1)
        reversal = tf.reduce_sum(reversal * valid) / valid_count
        reversal_rate = tf.reduce_sum(reversal_rate * valid) / valid_count
        total = base_total + self.temporal_loss_ramp * (
            self.acceleration_loss_weight * acceleration
            + self.mask_acceleration_loss_weight * mask_acceleration
            + self.reversal_loss_weight * reversal
        )
        return (
            total,
            base_components,
            acceleration_mae,
            gt_acceleration_mae,
            pred_acceleration_mae,
            reversal_rate,
            acceleration,
            reversal,
            mask_acceleration,
        )

    def train_step(self, data):
        x, y = data[0], data[1]
        temporal_valid_fraction = tf.constant(0.0, tf.float32)
        with tf.GradientTape() as tape:
            if isinstance(x, dict) and "images" in x:
                (
                    total,
                    components,
                    acceleration_mae,
                    gt_acceleration_mae,
                    pred_acceleration_mae,
                    reversal_rate,
                    acceleration_loss,
                    reversal_loss,
                    mask_acceleration_loss,
                ) = self._compute_sequence(
                    x, y, training=True
                )
                temporal_valid_fraction = tf.reduce_mean(tf.cast(x["temporal_valid"], tf.float32))
                results = (total, *components)
            elif isinstance(x, dict) and (
                "prior_masks" in x or "temporal_valid" in x
            ):
                raise ValueError(
                    "Received a partial temporal batch. Expected keys: "
                    "'images', 'prior_masks', and 'temporal_valid'."
                )
            else:
                if self.require_sequence_training:
                    raise ValueError(
                        "SegmentationEllipseModel was configured with "
                        "require_sequence_training=True, but model.fit received "
                        "a single-frame batch. Rebuild train_ds with 3-frame "
                        "inputs {'images', 'prior_masks', 'temporal_valid'} and "
                        "rerun the model/callback cells."
                    )
                y_pred = self.backbone(x, training=True)
                results = self._compute(y, y_pred)
                total = results[0]
                acceleration_mae = tf.constant(0.0, total.dtype)
                gt_acceleration_mae = tf.constant(0.0, total.dtype)
                pred_acceleration_mae = tf.constant(0.0, total.dtype)
                reversal_rate = tf.constant(0.0, total.dtype)
                acceleration_loss = tf.constant(0.0, total.dtype)
                reversal_loss = tf.constant(0.0, total.dtype)
                mask_acceleration_loss = tf.constant(0.0, total.dtype)
        grads = tape.gradient(total, self.backbone.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.backbone.trainable_variables))
        self._update(*results)
        self.acceleration_mae_tracker.update_state(acceleration_mae)
        self.gt_acceleration_mae_tracker.update_state(gt_acceleration_mae)
        self.pred_acceleration_mae_tracker.update_state(pred_acceleration_mae)
        self.reversal_rate_tracker.update_state(reversal_rate)
        self.temporal_valid_tracker.update_state(temporal_valid_fraction)
        self.temporal_loss_ramp_tracker.update_state(self.temporal_loss_ramp)
        self.temporal_feedback_tracker.update_state(self.feedback_probability)
        self.temporal_acceleration_loss_tracker.update_state(acceleration_loss)
        self.temporal_reversal_loss_tracker.update_state(reversal_loss)
        self.temporal_mask_acceleration_loss_tracker.update_state(mask_acceleration_loss)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        x, y = data[0], data[1]
        temporal_valid_fraction = tf.constant(0.0, tf.float32)
        if isinstance(x, dict) and "images" in x:
            (
                total,
                components,
                acceleration_mae,
                gt_acceleration_mae,
                pred_acceleration_mae,
                reversal_rate,
                acceleration_loss,
                reversal_loss,
                mask_acceleration_loss,
            ) = self._compute_sequence(
                x, y, training=False
            )
            temporal_valid_fraction = tf.reduce_mean(tf.cast(x["temporal_valid"], tf.float32))
            self._update(total, *components)
        elif isinstance(x, dict) and (
            "prior_masks" in x or "temporal_valid" in x
        ):
            raise ValueError(
                "Received a partial temporal batch. Expected keys: "
                "'images', 'prior_masks', and 'temporal_valid'."
            )
        else:
            if self.require_sequence_training:
                raise ValueError(
                    "SegmentationEllipseModel was configured with "
                    "require_sequence_training=True, but validation received "
                    "a single-frame batch. Rebuild val_ds with 3-frame inputs "
                    "{'images', 'prior_masks', 'temporal_valid'} and rerun the "
                    "model/callback cells."
                )
            y_pred = self.backbone(x, training=False)
            self._update(*self._compute(y, y_pred))
            acceleration_mae = tf.constant(0.0, tf.float32)
            gt_acceleration_mae = tf.constant(0.0, tf.float32)
            pred_acceleration_mae = tf.constant(0.0, tf.float32)
            reversal_rate = tf.constant(0.0, tf.float32)
            acceleration_loss = tf.constant(0.0, tf.float32)
            reversal_loss = tf.constant(0.0, tf.float32)
            mask_acceleration_loss = tf.constant(0.0, tf.float32)
        self.acceleration_mae_tracker.update_state(acceleration_mae)
        self.gt_acceleration_mae_tracker.update_state(gt_acceleration_mae)
        self.pred_acceleration_mae_tracker.update_state(pred_acceleration_mae)
        self.reversal_rate_tracker.update_state(reversal_rate)
        self.temporal_valid_tracker.update_state(temporal_valid_fraction)
        self.temporal_loss_ramp_tracker.update_state(self.temporal_loss_ramp)
        self.temporal_feedback_tracker.update_state(self.feedback_probability)
        self.temporal_acceleration_loss_tracker.update_state(acceleration_loss)
        self.temporal_reversal_loss_tracker.update_state(reversal_loss)
        self.temporal_mask_acceleration_loss_tracker.update_state(mask_acceleration_loss)
        return {m.name: m.result() for m in self.metrics}


class SegmentationTemporalCurriculumCallback(tf.keras.callbacks.Callback):
    """Ramp feedback-mask usage and temporal losses after segmentation warmup."""

    def __init__(
        self,
        *,
        feedback_start_epoch: int = 5,
        feedback_warmup_epochs: int = 10,
        feedback_target: float = 0.5,
        temporal_start_epoch: int = 5,
        temporal_warmup_epochs: int = 10,
    ):
        super().__init__()
        self.feedback_start_epoch = int(feedback_start_epoch)
        self.feedback_warmup_epochs = max(1, int(feedback_warmup_epochs))
        self.feedback_target = float(feedback_target)
        self.temporal_start_epoch = int(temporal_start_epoch)
        self.temporal_warmup_epochs = max(1, int(temporal_warmup_epochs))

    @staticmethod
    def _ramp(epoch, start, warmup):
        if epoch < start:
            return 0.0
        return min(1.0, (epoch - start + 1) / warmup)

    def _apply(self, epoch):
        feedback = self.feedback_target * self._ramp(
            epoch, self.feedback_start_epoch, self.feedback_warmup_epochs
        )
        temporal = self._ramp(epoch, self.temporal_start_epoch, self.temporal_warmup_epochs)
        self.model.feedback_probability.assign(feedback)
        self.model.temporal_loss_ramp.assign(temporal)

    def on_train_begin(self, logs=None):
        self._apply(0)

    def on_epoch_begin(self, epoch, logs=None):
        self._apply(epoch)
        print(
            f"Temporal curriculum: feedback={float(self.model.feedback_probability.numpy()):.2f}, "
            f"loss_ramp={float(self.model.temporal_loss_ramp.numpy()):.2f}"
        )


SEGMENTATION_CUSTOM_OBJECTS = {
    "MaskToCardinals": MaskToCardinals,
    "SegmentationEllipseModel": SegmentationEllipseModel,
    "SegmentationTemporalCurriculumCallback": SegmentationTemporalCurriculumCallback,
    "CosineAnnealingCallback": CosineAnnealingCallback,
}
