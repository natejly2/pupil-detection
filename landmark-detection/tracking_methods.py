import cv2
import numpy as np
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_IRIS_MODEL_PATH = _SCRIPT_DIR / "artifacts" / "iris_landmark.tflite"
_IRIS_INTERPRETER = None
_IRIS_INPUT_DETAILS = None
_IRIS_OUTPUT_DETAILS = None

_COARSE_FLIP_HORIZONTAL = True
_COARSE_CONVERT_TO_MONO = True
_COARSE_EXTRA_PAD_RATIO = 0.10
_COARSE_BOX_PAD_FRAC = 0.12
_COARSE_BOX_PERCENTILES = (15, 85)
_COARSE_MIN_VALID_POINTS = 8


def _load_iris_interpreter():
    global _IRIS_INTERPRETER, _IRIS_INPUT_DETAILS, _IRIS_OUTPUT_DETAILS

    if _IRIS_INTERPRETER is not None:
        return _IRIS_INTERPRETER, _IRIS_INPUT_DETAILS, _IRIS_OUTPUT_DETAILS

    if not _IRIS_MODEL_PATH.exists():
        raise FileNotFoundError(f"Missing iris landmark model: {_IRIS_MODEL_PATH}")

    try:
        import tensorflow as tf
        interpreter_cls = tf.lite.Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter as interpreter_cls
        except ImportError as exc:
            raise ImportError("Install tensorflow or tflite-runtime to run MediaPipe iris coarse locate") from exc

    _IRIS_INTERPRETER = interpreter_cls(model_path=str(_IRIS_MODEL_PATH), num_threads=1)
    _IRIS_INTERPRETER.allocate_tensors()
    _IRIS_INPUT_DETAILS = _IRIS_INTERPRETER.get_input_details()
    _IRIS_OUTPUT_DETAILS = _IRIS_INTERPRETER.get_output_details()
    return _IRIS_INTERPRETER, _IRIS_INPUT_DETAILS, _IRIS_OUTPUT_DETAILS


def _prepare_iris_input(frame_bgr):
    if frame_bgr.ndim == 2:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2RGB)
    else:
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

    if _COARSE_FLIP_HORIZONTAL:
        frame_rgb = cv2.flip(frame_rgb, 1)

    if _COARSE_CONVERT_TO_MONO:
        frame_rgb = cv2.cvtColor(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)

    h, w = frame_rgb.shape[:2]
    pad_color = tuple(int(x) for x in np.mean(frame_rgb.reshape(-1, 3), axis=0))

    if w > h:
        pad_top = (w - h) // 2
        pad_bottom = w - h - pad_top
        pad_left = pad_right = 0
    else:
        pad_left = (h - w) // 2
        pad_right = h - w - pad_left
        pad_top = pad_bottom = 0

    square = cv2.copyMakeBorder(
        frame_rgb, pad_top, pad_bottom, pad_left, pad_right, cv2.BORDER_CONSTANT, value=pad_color
    )
    extra_pad = int(square.shape[1] * _COARSE_EXTRA_PAD_RATIO)
    padded = cv2.copyMakeBorder(
        square, extra_pad, extra_pad, extra_pad, extra_pad, cv2.BORDER_CONSTANT, value=pad_color
    )

    input_64 = cv2.resize(padded, (64, 64)).astype(np.float32) / 255.0
    meta = {
        "frame_shape": frame_rgb.shape[:2],
        "pad_left": pad_left,
        "pad_top": pad_top,
        "extra_pad": extra_pad,
        "padded_shape": padded.shape[:2],
    }
    return np.expand_dims(input_64, axis=0), meta


def _eye_contour_box(eye_xy):
    valid = eye_xy[np.isfinite(eye_xy).all(axis=1)]
    if len(valid) < _COARSE_MIN_VALID_POINTS:
        return None

    x1, y1 = np.percentile(valid, _COARSE_BOX_PERCENTILES[0], axis=0)
    x2, y2 = np.percentile(valid, _COARSE_BOX_PERCENTILES[1], axis=0)
    width = x2 - x1
    height = y2 - y1
    pad = _COARSE_BOX_PAD_FRAC * max(width, height)
    return float(x1 - pad), float(y1 - pad), float(x2 + pad), float(y2 + pad)


def _padded_box_to_frame_box(box, meta):
    x1, y1, x2, y2 = box
    x1 = x1 - meta["extra_pad"] - meta["pad_left"]
    x2 = x2 - meta["extra_pad"] - meta["pad_left"]
    y1 = y1 - meta["extra_pad"] - meta["pad_top"]
    y2 = y2 - meta["extra_pad"] - meta["pad_top"]

    frame_h, frame_w = meta["frame_shape"]
    if _COARSE_FLIP_HORIZONTAL:
        x1, x2 = frame_w - x2, frame_w - x1

    x1 = int(max(0, min(frame_w - 1, np.floor(x1))))
    y1 = int(max(0, min(frame_h - 1, np.floor(y1))))
    x2 = int(max(0, min(frame_w, np.ceil(x2))))
    y2 = int(max(0, min(frame_h, np.ceil(y2))))

    if x2 <= x1 or y2 <= y1:
        return None

    return x1, y1, x2 - x1, y2 - y1


def coarse_find(frame, min_size=(150, 150)):
    """Use MediaPipe iris landmarks to return an OpenCV-style eye crop box."""
    interpreter, input_details, output_details = _load_iris_interpreter()
    input_batch, meta = _prepare_iris_input(frame)

    interpreter.set_tensor(input_details[0]["index"], input_batch)
    interpreter.invoke()

    eye_contours = interpreter.get_tensor(output_details[0]["index"])[0].reshape(-1, 3)
    scale_x = meta["padded_shape"][1] / 64.0
    scale_y = meta["padded_shape"][0] / 64.0
    eye_xy = eye_contours[:, :2] * np.array([scale_x, scale_y], dtype=np.float32)

    padded_box = _eye_contour_box(eye_xy)
    if padded_box is None:
        return np.empty((0, 4), dtype=np.int32)

    frame_box = _padded_box_to_frame_box(padded_box, meta)
    if frame_box is None:
        return np.empty((0, 4), dtype=np.int32)

    x, y, w, h = frame_box
    if w < min_size[0] or h < min_size[1]:
        size = max(w, h, min_size[0], min_size[1])
        cx = x + w // 2
        cy = y + h // 2
        frame_h, frame_w = frame.shape[:2]
        x = max(0, min(frame_w - size, cx - size // 2))
        y = max(0, min(frame_h - size, cy - size // 2))
        w = min(size, frame_w - x)
        h = min(size, frame_h - y)

    return np.array([[x, y, w, h]], dtype=np.int32)

def remove_bright_spots(image, threshold=200, replace=0):
    """replaces any pixels above threshold val """
    mask = image < threshold
    image[~mask] = replace
    return image, mask


def find_dark_area(image):
    """grid search darkest area of pixels to find threshold val"""
    num_grids = 9
    h, w = image.shape[:2]
    grid_h = h // num_grids
    grid_w = w // num_grids 
    darkest_val = 255
    darkest_square = None
    for i in range(num_grids):
        for j in range(num_grids):
            grid = image[i*grid_h:(i+1)*grid_h, j*grid_w:(j+1)*grid_w]
            mean_val = np.mean(grid)
            if mean_val < darkest_val:
                darkest_val = mean_val
                darkest_square = (i*grid_h, j*grid_w, grid_h, grid_w)
    return darkest_square, darkest_val
    
def threshold_images(image, dark_point, thresholds=[0, 5, 10, 15, 20, 25, 30, 35, 40, 50]):
    """Makes image array of thresholded images based on dark point and adjustment array"""
    images = []
    h, w = image.shape
    denoised = cv2.GaussianBlur(image, (5, 5), 0)   
    kernel = np.ones((3, 3), np.uint8)

    for t in thresholds:
        _, binary = cv2.threshold(
            denoised,
            dark_point + t,
            255,
            cv2.THRESH_BINARY_INV
        )
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)

        mask = np.zeros((h + 2, w + 2), np.uint8)

        #fill holes
        flood = opened.copy()
        cv2.floodFill(flood, mask, (0, 0), 255)

        flood_inv = cv2.bitwise_not(flood)
        filled = cv2.bitwise_or(opened, flood_inv)
        # remove small noise
        # gaussian blur to smooth edges
        filled = cv2.GaussianBlur(filled, (5, 5), 2)
        images.append(filled)

    return images

def get_contours(images, min_area=1500, margin=3):
    """gets contours for thresholded images"""
    filtered_contours = []
    contour_images    = []

    for img in images:
        h, w = img.shape[:2]
        cnts, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        kept = []
        for cnt in cnts:
            if cv2.contourArea(cnt) < min_area:
                continue
            pts = cnt.reshape(-1, 2)
            # if within margin pixels of edge of image remove
            if (pts[:,0] < margin).any() or (pts[:,0] > w - margin).any() \
            or (pts[:,1] < margin).any() or (pts[:,1] > h - margin).any():
                continue
            kept.append(cnt)
        kept = sorted(kept, key=cv2.contourArea, reverse=True)[:1]
        if len(kept) > 0:
            all_pts = np.vstack([c.reshape(-1,2) for c in kept])
            all_pts = all_pts.reshape(-1,1,2).astype(np.int32)
        else:
            all_pts = np.array([], dtype=np.int32).reshape(-1,1,2)

        # convex hull because we know pupil shouldn't be concave 
        hull = cv2.convexHull(all_pts)

        ci = np.zeros_like(img)
        cv2.drawContours(ci, hull, -1, 255, 2)
        filtered_contours.append(kept)
        contour_images.append(ci)

    return filtered_contours, contour_images

def fit_ellipse(contour, bias_factor=3):
    "Fits ellipse to cloud point. Bias factor forges points below y mean to bias to bottom"
    pts = np.vstack([c.reshape(-1,2) for c in contour])
    
    mean_y     = np.mean(pts[:,1])
    bottom_pts = pts[pts[:,1] > mean_y]
    
    if bottom_pts.size and bias_factor > 0:
        weighted_pts = np.concatenate(
            [pts] + [bottom_pts]*bias_factor,
            axis=0
        )
    else:
        weighted_pts = pts
    
    weighted_pts = weighted_pts.reshape(-1,1,2).astype(np.int32)
    if len(weighted_pts) < 5:
        return None
    temp = cv2.fitEllipse(weighted_pts)
    if temp is None:
        return None
    (cx, cy), (w, h), ang = temp
    if w < h:
        reflected_pts = weighted_pts.copy()
        reflected_pts[:, 0, 1] = 2 * cy - reflected_pts[:, 0, 1]
        weighted_pts = np.concatenate([weighted_pts, reflected_pts], axis=0)

    return cv2.fitEllipse(weighted_pts)

def check_flip(ellipse):
    "Normalizes angles and axes so width is always major axis"
    (cx, cy), (w, h), ang = ellipse


    if ang > 90:
        ang -= 180
    elif ang <= -90:
        ang += 180

    if ang == 90:
        ang = 0
        w, h = h, w
    return (cx, cy), (w, h), ang


def process_eye_crop(frame, eyes, draw_mask=False):
    "Function that crops the eye region"
    x, y, w, h = eyes[0]
    size = max(w, h)
    eye_crop = frame[y:y+size, x:x+size].copy()
    eye_crop, mask = remove_bright_spots(eye_crop, threshold=220, replace=100)
    eye_gray = cv2.cvtColor(eye_crop, cv2.COLOR_BGR2GRAY)
    if mask is None:
        mask = np.zeros_like(eye_gray, dtype=np.uint8)
    if not draw_mask:
        return eye_gray, x, y, size
    return eye_gray, x, y, size, mask

def generate_ellipse_candidates(eye_gray, dark_val, thresholds):
    "Function that makes the possible ellipses"
    thresholded_images = threshold_images(eye_gray, dark_val, thresholds=thresholds)
    contours, contour_images = get_contours(thresholded_images)
    ellipse_images = []
    ellipses = []
    
    for cnt_list in contours:
        temp_img = eye_gray.copy()

        if len(cnt_list) == 0:
            ellipses.append(None)
            ellipse_images.append(temp_img)
            continue
        
        box = fit_ellipse(cnt_list)
        if box is None:
            ellipses.append(None)
            ellipse_images.append(temp_img)
            continue
        cv2.ellipse(temp_img, box, 255, 2)
        ellipses.append(box)
        ellipse_images.append(temp_img)
    
    return thresholded_images, contour_images, ellipse_images, ellipses

def calculate_ellipse_scores(thresholded_images, ellipses):
    "Scores each ellipse by filtering axis ratios, size, and the ratio of white/black pixels on inside of elipse and vice versa for outside"
    N = len(thresholded_images) 
    percents = []
    
    for i in range(N):
        eye_thresh = thresholded_images[i]
        ellipse = ellipses[i]
        if ellipse is None:
            percents.append(0)
            continue
        
        ellipse_ratio = ellipse[1][1] / ellipse[1][0]
        if ellipse_ratio > 1.75 or ellipse_ratio < 0.8:
            percents.append(0)
            continue

        mask = np.zeros_like(eye_thresh)
        (cx, cy), (w, h), ang = ellipse
        cv2.ellipse(mask,
                    (int(cx), int(cy)),
                    (int(w/2), int(h/2)),
                    ang, 0, 360,
                    255, -1)

        inside_total  = cv2.countNonZero(mask)
        inside_white  = cv2.countNonZero(cv2.bitwise_and(eye_thresh, mask))
        inside_ratio  = inside_white / inside_total if inside_total>0 else 0

        outside_mask  = cv2.bitwise_not(mask)
        outside_total = cv2.countNonZero(outside_mask)
        outside_black = cv2.countNonZero(cv2.bitwise_and(cv2.bitwise_not(eye_thresh), outside_mask))
        outside_ratio = outside_black / outside_total if outside_total>0 else 0

        # some heuristic stuff here seems to work pretty well here 
        percent = ((inside_ratio + outside_ratio*.25) / 1.5)
        roundness = 1.0 - abs(w - h) / max(w, h)
        percents.append(percent + roundness*0)
    
    return percents

def select_best_ellipse(ellipses, percents, prev_ellipse, x, y, frame_idx, debug=False, save=True):
    "More elipse filtering and uses the previous ellipse if we violate conditions"
    best_idx = int(np.argmax(percents))
    best_ellipse = ellipses[best_idx]

    if best_ellipse is None:
        if prev_ellipse is not None:
            if debug:
                print(f"Using previous ellipse {frame_idx}")
            best_ellipse, prev_x, prev_y = prev_ellipse
            x, y = prev_x, prev_y
            save = False
        else:
            print("No valid ellipse yet")
            return None, x, y
    
    if prev_ellipse is not None:
        (pcx, pcy), (pw, ph), pang = prev_ellipse[0]
        (cx, cy), (w, h), ang = best_ellipse
        # Center moves too much
        if abs(cy - pcy) > 100 or abs(cx - pcx) > 100:
            if debug:
                print(f"Teleporting detected, using previous ellipse {frame_idx}")
            best_ellipse = prev_ellipse[0]
            x, y = prev_ellipse[1], prev_ellipse[2]
            save = False


        # Too small
        elif (w * h) < 0.3 * (pw * ph):
            if debug:
                print(f"Current ellipse too small, using previous ellipse {frame_idx}")
            best_ellipse = prev_ellipse[0]
            x, y = prev_ellipse[1], prev_ellipse[2]
            save = False

    return best_ellipse, x, y, save

def apply_smoothing(best_ellipse, x, y, ema, 
                    x_alpha, y_alpha, width_alpha, height_alpha, rotation_alpha):

    best_ellipse = check_flip(best_ellipse)
    (cx, cy), (w, h), ang = best_ellipse

    current = np.array([cx + x, cy + y, w, h, ang], dtype=np.float32)
    if ema is None:
        full_ellipse = (
            (float(current[0]), float(current[1])),
            (float(current[2]), float(current[3])),
            float(current[4])
        )
        return full_ellipse, current.copy()
    alphas = np.array([x_alpha, y_alpha, width_alpha, height_alpha, rotation_alpha], dtype=np.float32)

    ema = alphas * current + (1.0 - alphas) * ema

    sm_cx, sm_cy, sm_w, sm_h, sm_ang = ema
    full_ellipse = (
        (float(sm_cx), float(sm_cy)),
        (float(sm_w), float(sm_h)),
        float(sm_ang)
    )

    return full_ellipse, ema

def check_blink(frame,
                full_ellipse,
                offset_x=0.0,
                offset_y=0.0,
                brightness_thresh=110.0):

    (cx, cy), (w, h), ang = full_ellipse

    center = (int(cx + offset_x), int(cy + offset_y))
    axes   = (int(w/2), int(h/2))

    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.ellipse(mask, center, axes, ang, 0, 360, 255, -1)

    mean_bgr = cv2.mean(frame, mask=mask)[:3]
    mean_intensity = sum(mean_bgr) / 3.0

    # 5) Blink = region too bright
    return mean_intensity > brightness_thresh
