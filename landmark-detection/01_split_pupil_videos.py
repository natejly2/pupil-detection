from pathlib import Path

import cv2

SCRIPT_DIR = Path(__file__).resolve().parent
VIDEO_FOLDER = SCRIPT_DIR / "dataset/pupils"
OUTPUT_FOLDER = SCRIPT_DIR / "artifacts/pupil_frames"

# Save every nth frame from each video half. 1 = all frames, 5 = every 5th frame, etc.
FRAME_STRIDE = 2

# Only process the first N seconds of each video.
MAX_SECONDS = 20.0


def main():
    if FRAME_STRIDE < 1:
        raise ValueError("FRAME_STRIDE must be at least 1.")
    if MAX_SECONDS <= 0:
        raise ValueError("MAX_SECONDS must be positive.")

    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    video_paths = sorted(VIDEO_FOLDER.glob("*.mp4"))
    if not video_paths:
        raise RuntimeError(f"No .mp4 files found in {VIDEO_FOLDER}")

    global_idx = 0

    for vp in video_paths:
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            print(f"Skipping unreadable file: {vp}")
            continue

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            cap.release()
            raise RuntimeError(f"Could not determine FPS for {vp}")
        max_source_frames = int(round(fps * MAX_SECONDS))

        print(f"Processing {vp.stem} first {MAX_SECONDS:g}s ({max_source_frames} source frames)...")

        top_frames = []
        bottom_frames = []
        last_frame = None

        first = True
        frame_idx = 0
        while True:
            if frame_idx >= max_source_frames:
                break
            ret, frame = cap.read()
            if not ret:
                break

            if first:
                h, w = frame.shape[:2]
                h2 = h // 2
                first = False

            if frame_idx % FRAME_STRIDE == 0:
                top = frame[0:h2, :]
                bottom = frame[h2:h, :]

                top_frames.append(top)
                bottom_frames.append(bottom)
                last_frame = frame

            frame_idx += 1

        cap.release()
        if last_frame is None:
            print(f"Skipping empty video: {vp}")
            continue

        for frame in top_frames:
            cv2.imwrite(str(OUTPUT_FOLDER / f"{global_idx}.png"), frame)
            global_idx += 1

        # Save a blank frame so downstream smoothing resets between video halves.
        cv2.imwrite(str(OUTPUT_FOLDER / f"{global_idx}.png"), last_frame * 0)
        global_idx += 1

        for frame in bottom_frames:
            cv2.imwrite(str(OUTPUT_FOLDER / f"{global_idx}.png"), frame)
            global_idx += 1

        cv2.imwrite(str(OUTPUT_FOLDER / f"{global_idx}.png"), last_frame * 0)
        global_idx += 1

    print(f"Saved {global_idx} frames in '{OUTPUT_FOLDER}' folder.")


if __name__ == "__main__":
    main()
