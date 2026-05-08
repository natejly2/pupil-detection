import cv2
import numpy as np
import time
import os
import sys
import math
from math import pi
from tracking_methods import (coarse_find, remove_bright_spots, find_dark_area, threshold_images, 
                        get_contours, fit_ellipse, check_flip, prepare_frame, process_eye_crop, 
                        generate_ellipse_candidates, calculate_ellipse_scores, select_best_ellipse, 
                        apply_smoothing, display_results, check_blink)

if __name__ == "__main__":
    SHOW_PREVIEW = False   # set True to show cv2.imshow windows while running

    def show(name, img):
        if SHOW_PREVIEW:
            cv2.imshow(name, img)

    frames_folder = "Legacy/pupil-detection/frames"
    masks_folder  = "Legacy/pupil-detection/best_masks"
    images_folder = "Legacy/pupil-detection/images"
    x_alpha = 1
    y_alpha = 1
    rotation_alpha = 1
    width_alpha = 1
    height_alpha = 1
    prev_array = []
    prev_ellipse = None
    ema = None

    # thresholds=[0, 5, 10, 15, 20, 25, 30, 35, 40, 50]
    # brute force this for now 
    thresholds = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 39, 42, 45, 48]
    TOP = False
    frame_idx = 0
    prev_eyes = None
    start_time = time.time()
# loop through images in frames_folder

    if not os.path.exists(frames_folder):
        print(f"No frames found in '{frames_folder}' folder. Please run '01_video2frames.py' first.")
        sys.exit(1)
    # number of frames in frames_folder
    num_frames = len([f for f in os.listdir(frames_folder) if f.endswith('.png')])
    os.makedirs(masks_folder,  exist_ok=True)
    os.makedirs(images_folder, exist_ok=True)
    for i in range(num_frames):
        # status update
        if i % 100 == 0:
            print(f"Processing frame {i}/{num_frames}...")
        frame_path = os.path.join(frames_folder, f"{i}.png")

        frame = cv2.imread(frame_path)
        eyes = coarse_find(frame)

        if len(eyes) > 0:
            prev_eyes = eyes.copy()
        elif prev_eyes is not None:
            eyes = prev_eyes
        else:
            continue

        eye_gray, x, y, size, spots = process_eye_crop(frame, eyes, draw_mask=True)
        dark_square, dark_val = find_dark_area(eye_gray)
        to_save = eye_gray.copy()
        thresholded_images, contour_images, ellipse_images, ellipses = generate_ellipse_candidates(
            eye_gray, dark_val, thresholds)
        
        percents = calculate_ellipse_scores(thresholded_images, ellipses)
        # get index of max percent
        best_idx = int(np.argmax(percents))
        best_threshold = thresholded_images[best_idx]
        best_ellipse, x, y, save = select_best_ellipse(ellipses, percents, prev_ellipse, x, y, frame_idx)

        if not save:
            continue

        if best_ellipse is None:
            continue
            
        prev_ellipse = (best_ellipse, x, y)
        
        final_ellipse, ema = apply_smoothing(best_ellipse, x, y, ema,x_alpha=x_alpha,
                                            y_alpha=y_alpha,
                                            width_alpha=width_alpha,
                                            height_alpha=height_alpha,  
                                            rotation_alpha=rotation_alpha) 
        (cx, cy), (w, h), ang = final_ellipse
        prev_array.append(final_ellipse)

        if check_blink(frame, final_ellipse):
            continue
        # convert best_threshold to color
        # best_threshold = cv2.cvtColor(best_threshold, cv2.COLOR_GRAY2BGR)
        crop_ellipse = (int(cx - x), int(cy - y), int(w/1.95), int(h/1.95))

        # 1) make a single-channel mask the same size as best_threshold
        mask = np.zeros(best_threshold.shape[:2], dtype=np.uint8)

        # 2) draw a filled white ellipse into that mask
        center = (int(cx-x), int(cy-y))
        axes   = (int(w/1.95), int(h/1.95))
        cv2.ellipse(mask, center, axes, ang, 0, 360, 255, -1)

        spots = ~spots
        best_threshold = best_threshold.copy()
        # best_threshold[ np.any(spots, axis=2) ] = 255
        best_threshold = cv2.bitwise_and(best_threshold, mask)
        contour = cv2.findContours(best_threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # show the largest contour
        contour = max(contour[0], key=cv2.contourArea)
        # no convex here because bright spots
        export = np.zeros_like(eye_gray)
        # cv2.drawContours(eye_gray, [convex], -1, (255, 255, 255), 2)
        cv2.drawContours(export, [contour], -1, 255, -1)
        show("images", eye_gray)
        show("export", export)
        cv2.imwrite(f"{images_folder}/{frame_idx}.png", eye_gray)
        cv2.imwrite(f"{masks_folder}/{frame_idx}.png", export)
        frame_idx += 1

        src = eye_gray.copy()   # all augments read from src, never mutate it

        # brightness up
        brightup = cv2.add(src, np.ones_like(src) * np.random.randint(10, 70))
        show("brightup", brightup)
        cv2.imwrite(f"{images_folder}/{frame_idx}.png", brightup)
        cv2.imwrite(f"{masks_folder}/{frame_idx}.png", export)
        frame_idx += 1

        # brightness down
        brightdown = cv2.subtract(src, np.ones_like(src) * np.random.randint(10, 70))
        show("brightdown", brightdown)
        cv2.imwrite(f"{images_folder}/{frame_idx}.png", brightdown)
        cv2.imwrite(f"{masks_folder}/{frame_idx}.png", export)
        frame_idx += 1

        # sharpen
        sharpval = np.random.randint(5, 10)
        sharp = cv2.filter2D(src, -1, np.array([[0, -1, 0], [-1, sharpval, -1], [0, -1, 0]]))
        show("sharp", sharp)
        cv2.imwrite(f"{images_folder}/{frame_idx}.png", sharp)
        cv2.imwrite(f"{masks_folder}/{frame_idx}.png", export)
        frame_idx += 1

        # contrast
        contrast_img = cv2.convertScaleAbs(src, alpha=np.random.uniform(0.5, 1.5), beta=0)
        show("contrast", contrast_img)
        cv2.imwrite(f"{images_folder}/{frame_idx}.png", contrast_img)
        cv2.imwrite(f"{masks_folder}/{frame_idx}.png", export)
        frame_idx += 1

        # gaussian blur
        blurval = np.random.randint(1, 6) * 2 - 1
        blur = cv2.GaussianBlur(src, (blurval, blurval), 0)
        show("blur", blur)
        cv2.imwrite(f"{images_folder}/{frame_idx}.png", blur)
        cv2.imwrite(f"{masks_folder}/{frame_idx}.png", export)
        frame_idx += 1

        # gamma
        invGamma = 1.0 / np.random.uniform(0.5, 2.0)
        table = np.array([((i / 255.0) ** invGamma) * 255 for i in range(256)]).astype("uint8")
        gamma_corrected = cv2.LUT(src, table)
        show("gamma", gamma_corrected)
        cv2.imwrite(f"{images_folder}/{frame_idx}.png", gamma_corrected)
        cv2.imwrite(f"{masks_folder}/{frame_idx}.png", export)
        frame_idx += 1

        # gaussian noise
        noise = np.random.normal(0, np.random.uniform(5, 25), src.shape).astype(np.int16)
        noisy = np.clip(src.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        show("noise", noisy)
        cv2.imwrite(f"{images_folder}/{frame_idx}.png", noisy)
        cv2.imwrite(f"{masks_folder}/{frame_idx}.png", export)
        frame_idx += 1

        # horizontal flip
        flipped_img  = cv2.flip(src, 1)
        flipped_mask = cv2.flip(export, 1)
        show("flipped", flipped_img)
        cv2.imwrite(f"{images_folder}/{frame_idx}.png", flipped_img)
        cv2.imwrite(f"{masks_folder}/{frame_idx}.png", flipped_mask)
        frame_idx += 1

        # rotate
        _h, _w = src.shape[:2]
        rot_mat = cv2.getRotationMatrix2D((_w // 2, _h // 2), np.random.randint(-30, 30), 1.0)
        rotated_img  = cv2.warpAffine(src,    rot_mat, (_w, _h))
        rotated_mask = cv2.warpAffine(export, rot_mat, (_w, _h))
        show("rotated", rotated_img)
        cv2.imwrite(f"{images_folder}/{frame_idx}.png", rotated_img)
        cv2.imwrite(f"{masks_folder}/{frame_idx}.png", rotated_mask)
        frame_idx += 1

        # stretch — independent x and y scale
        sx = np.random.uniform(0.8, 1.2)
        sy = np.random.uniform(0.8, 1.2)
        stretched_img  = cv2.resize(src,    None, fx=sx, fy=sy)
        stretched_mask = cv2.resize(export, None, fx=sx, fy=sy)
        show("stretched", stretched_img)
        cv2.imwrite(f"{images_folder}/{frame_idx}.png", stretched_img)
        cv2.imwrite(f"{masks_folder}/{frame_idx}.png", stretched_mask)
        frame_idx += 1


        # pupil lighten — brighten only the pixels inside the pupil mask to
        # simulate iris bleed, glare wash, or low-contrast imaging.
        # Mask unchanged; model must still predict the full pupil region.
        lighten_pct = np.random.uniform(0.20, 0.60)
        lightened = src.copy().astype(np.float32)
        pupil_px = export > 0
        lightened[pupil_px] = np.clip(
            lightened[pupil_px] + (255 - lightened[pupil_px]) * lighten_pct, 0, 255
        )
        lightened = lightened.astype(np.uint8)
        show("lightened", lightened)
        cv2.imwrite(f"{images_folder}/{frame_idx}.png", lightened)
        cv2.imwrite(f"{masks_folder}/{frame_idx}.png", export)
        frame_idx += 1

        # blob occlusions — random-angle ellipse anchored near the pupil centre.
        # Uses bounding box of the export mask for scale, so we need it here.
        _ec, _ = cv2.findContours(export, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if _ec:
            _bx, _by, _bw, _bh = cv2.boundingRect(max(_ec, key=cv2.contourArea))
            _pcx = _bx + _bw // 2
            _pcy = _by + _bh // 2

            def _rand_blob_ellipse():
                cx_ = _pcx + np.random.randint(-int(_bw * 0.3), int(_bw * 0.3) + 1)
                cy_ = _pcy + np.random.randint(-int(_bh * 0.3), int(_bh * 0.3) + 1)
                rx_ = max(2, int(np.random.uniform(0.15, 0.40) * _bw))
                ry_ = max(2, int(np.random.uniform(0.15, 0.40) * _bh))
                ang_ = np.random.randint(0, 180)
                return (cx_, cy_), (rx_, ry_), ang_

            # dark blob — eyelashes, shadow, smudge
            blob_dark = src.copy()
            _c, _ax, _a = _rand_blob_ellipse()
            cv2.ellipse(blob_dark, _c, _ax, _a, 0, 360, 0, -1)
            show("blob_dark", blob_dark)
            cv2.imwrite(f"{images_folder}/{frame_idx}.png", blob_dark)
            cv2.imwrite(f"{masks_folder}/{frame_idx}.png", export)
            frame_idx += 1

            # bright blob — specular reflection, IR glare
            blob_bright = src.copy()
            _c, _ax, _a = _rand_blob_ellipse()
            cv2.ellipse(blob_bright, _c, _ax, _a, 0, 360, 255, -1)
            show("blob_bright", blob_bright)
            cv2.imwrite(f"{images_folder}/{frame_idx}.png", blob_bright)
            cv2.imwrite(f"{masks_folder}/{frame_idx}.png", export)
            frame_idx += 1

        # edge cutout — rectangular patch straddling the pupil boundary
        edge_contours, _ = cv2.findContours(export, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if edge_contours:
            edge_pts = max(edge_contours, key=cv2.contourArea)
            bx, by, bw, bh = cv2.boundingRect(edge_pts)
            cut_w = int(np.random.uniform(0.25, 0.5) * bw)
            cut_h = int(np.random.uniform(0.25, 0.5) * bh)
            anchor = edge_pts[np.random.randint(len(edge_pts))][0]
            rx1 = max(0, anchor[0] - cut_w // 2)
            ry1 = max(0, anchor[1] - cut_h // 2)
            rx2 = min(src.shape[1], rx1 + cut_w)
            ry2 = min(src.shape[0], ry1 + cut_h)
            cutout = src.copy()
            cutout[ry1:ry2, rx1:rx2] = int(np.mean(src))
            # show("cutout", cutout)
            cv2.imwrite(f"{images_folder}/{frame_idx}.png", cutout)
            cv2.imwrite(f"{masks_folder}/{frame_idx}.png", export)
            frame_idx += 1

        if SHOW_PREVIEW and cv2.waitKey(1) & 0xFF == ord('q'):
            break


    # save video
    end_time = time.time()
    cv2.destroyAllWindows()