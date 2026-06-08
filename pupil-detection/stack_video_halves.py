#!/usr/bin/env python3
"""Stack a video's left half above its right half."""

import argparse
from pathlib import Path

import cv2


def parse_args():
    parser = argparse.ArgumentParser(
        description="Read a video and write a new video with the left half on top and right half on bottom."
    )
    parser.add_argument("input_video", type=Path, help="Path to the source video.")
    parser.add_argument(
        "output_video",
        type=Path,
        nargs="?",
        help="Path to the output video. Defaults to '<input_stem>_left_top_right_bottom.mp4'.",
    )
    parser.add_argument(
        "--codec",
        default="mp4v",
        help="FourCC codec for OpenCV VideoWriter. Default: mp4v.",
    )
    return parser.parse_args()


def stack_left_right(frame):
    h, w = frame.shape[:2]
    half_w = w // 2
    if half_w == 0:
        raise ValueError("Input frame is too narrow to split into left and right halves.")

    # Drop the center column for odd-width videos so both halves have equal size.
    left = frame[:, :half_w]
    right = frame[:, w - half_w :]
    return cv2.vconcat([left, right])


def main():
    args = parse_args()
    input_video = args.input_video.expanduser().resolve()
    output_video = args.output_video
    if output_video is None:
        output_video = input_video.with_name(f"{input_video.stem}_left_top_right_bottom.mp4")
    output_video = output_video.expanduser().resolve()
    output_video.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open input video: {input_video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    ret, frame = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError(f"Input video has no readable frames: {input_video}")

    stacked = stack_left_right(frame)
    out_h, out_w = stacked.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*args.codec)
    writer = cv2.VideoWriter(str(output_video), fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open output video writer: {output_video}")

    writer.write(stacked)
    written = 1

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        writer.write(stack_left_right(frame))
        written += 1

        if written % 500 == 0:
            print(f"Processed {written}/{total_frames or '?'} frames")

    cap.release()
    writer.release()
    print(f"Wrote {written} frames to {output_video} ({out_w}x{out_h} @ {fps:.2f} fps)")


if __name__ == "__main__":
    main()
