
import os
import glob
import cv2
import numpy as np

from ai_engine.cut_detector import detect_cuts


def auto_reframe(video_path, saliency_folder):
    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        raise ValueError("Could not open input video.")

    fps = video.get(cv2.CAP_PROP_FPS)
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 9:16 vertical crop using the full frame height
    crop_width = int(height * 9 / 16)

    if crop_width > width:
        raise ValueError("Input video is too narrow for this crop.")

    output_path = os.path.join(
        saliency_folder, "smartframe_vertical_9x16.mp4"
    )

    saliency_files = sorted(
        glob.glob(os.path.join(saliency_folder, "saliency_*.png"))
    )

    if not saliency_files:
        raise ValueError("No saliency maps found.")

    cuts = detect_cuts(video_path)
    cut_frames = {cut["frame"] + 1 for cut in cuts}

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (540, 960)
    )

    if not writer.isOpened():
        video.release()
        raise ValueError("Could not create output video.")

    previous_center = None
    frame_number = 0

    try:
        while True:
            success, frame = video.read()

            if not success:
                break

            frame_number += 1

            if frame_number > len(saliency_files):
                raise ValueError("Not enough saliency maps for the video.")

            saliency = cv2.imread(
                saliency_files[frame_number - 1],
                cv2.IMREAD_GRAYSCALE
            )

            if saliency is None:
                raise ValueError(
                    f"Could not read saliency map {frame_number}."
                )

            # Find the horizontal centre of attention
            moments = cv2.moments(saliency.astype(np.float32))
            
            if moments["m00"] > 0:
                target_center = moments["m10"] / moments["m00"]
            else:
                target_center = width / 2

            # Reset crop memory at shot boundaries
            if frame_number in cut_frames:
                previous_center = None

            # Smooth crop movement between frames
            if previous_center is None:
                center = target_center
            else:
                center = (
                    0.35 * target_center
                    + 0.65 * previous_center
                )

            previous_center = center

            # Keep crop inside the original frame
            x1 = int(round(center - crop_width / 2))
            x1 = max(0, min(x1, width - crop_width))
            x2 = x1 + crop_width

            cropped = frame[:, x1:x2]

            vertical_frame = cv2.resize(
                cropped, (540, 960)
            )

            writer.write(vertical_frame)

            if frame_number % 50 == 0:
                print(f"Reframed {frame_number} frames")

    finally:
        video.release()
        writer.release()

    print("\nAutomatic reframing completed!")
    print("Output:", output_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--saliency", required=True)

    args = parser.parse_args()

    auto_reframe(args.video, args.saliency)
