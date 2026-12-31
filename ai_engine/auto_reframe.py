
import os
import glob
import cv2
import numpy as np

from ai_engine.cut_detector import detect_cuts
from ai_engine.object_tracker import ObjectTracker
from ai_engine.dynamic_priority import DynamicPriority


def auto_reframe(video_path, saliency_folder, aspect_ratio="9:16"):

    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        raise ValueError("Could not open input video.")

    fps = video.get(cv2.CAP_PROP_FPS)
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # 1. ASPECT RATIO

    ratios = {
        "9:16": (9, 16),
        "1:1": (1, 1),
        "16:9": (16, 9),
        "4:5": (4, 5)
    }

    if aspect_ratio not in ratios:
        video.release()
        raise ValueError("Unsupported aspect ratio.")

    ratio_w, ratio_h = ratios[aspect_ratio]
    target_ratio = ratio_w / ratio_h

    if width / height >= target_ratio:

        crop_height = height
        crop_width = int(height * target_ratio)

    else:

        crop_width = width
        crop_height = int(width / target_ratio)

    crop_width = max(1, crop_width)
    crop_height = max(1, crop_height)

    # 2. OUTPUT RESOLUTION

    resolutions = {
        "9:16": (540, 960),
        "1:1": (720, 720),
        "16:9": (1280, 720),
        "4:5": (720, 900)
    }

    output_size = resolutions[aspect_ratio]
    output_name = aspect_ratio.replace(":", "x")

    output_path = os.path.join(
        saliency_folder,
        f"smartframe_vertical_{output_name}.mp4"
    )

    # 3. LOAD SALIENCY MAPS

    saliency_files = sorted(
        glob.glob(
            os.path.join(
                saliency_folder,
                "saliency_*.png"
            )
        )
    )

    if not saliency_files:
        video.release()
        raise ValueError("No saliency maps found.")

    # 4. OBJECT TRACKER

    object_tracker = ObjectTracker(
        max_distance=80,
        max_missing=15
    )

    # 5. PRIORITY ENGINE

    priority_engine = DynamicPriority(
        switch_margin=0.10,
        switch_frames=5,
        history_retention=60,
        missing_grace_frames=60
    )

    # 6. SCENE CHANGE DETECTION

    cuts = detect_cuts(video_path)

    cut_frames = {
        cut["frame"] + 1 for cut in cuts
    }

    # 7. CREATE OUTPUT VIDEO

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        output_size
    )

    if not writer.isOpened():
        video.release()
        raise ValueError("Could not create output video.")

    previous_x = None
    previous_y = None
    previous_primary = None

    previous_box_x = None
    previous_box_y = None
    previous_box_id = None

    frame_number = 0

    smoothing = 0.20
    box_smoothing = 0.12

    try:

        while True:

            success, frame = video.read()

            if not success:
                break

            frame_number += 1

            if frame_number > len(saliency_files):
                raise ValueError(
                    "Not enough saliency maps for the video."
                )

            # 8. READ SALIENCY MAP

            saliency = cv2.imread(
                saliency_files[frame_number - 1],
                cv2.IMREAD_GRAYSCALE
            )

            if saliency is None:
                raise ValueError(
                    f"Could not read saliency map {frame_number}."
                )

            saliency = cv2.resize(
                saliency,
                (width, height)
            )

            saliency = (
                saliency.astype(np.float32) / 255.0
            )

            # 9. RESET AT SCENE CHANGE

            if frame_number in cut_frames:

                previous_x = None
                previous_y = None
                previous_primary = None

                previous_box_x = None
                previous_box_y = None
                previous_box_id = None

                # Clear old tracks but preserve the ID counter.

                object_tracker.reset()

                priority_engine.reset()

                print(
                    f"Scene change at frame {frame_number}"
                )

            # 10. TRACK OBJECTS
            # Pass both saliency and original video frame.

            tracked_objects = object_tracker.process(
                saliency,
                frame
            )

            # 11. SELECT PRIMARY OBJECT

            scored_objects, primary_id = priority_engine.process(
                tracked_objects,
                saliency
            )

            primary_object = None

            for obj in scored_objects:

                if obj["id"] == primary_id:

                    primary_object = obj
                    break

            # 12. DETERMINE CROP TARGET

            if primary_object is not None:

                target_x, target_y = primary_object["center"]

                if primary_id != previous_primary:

                    print(
                        f"Frame {frame_number}: "
                        f"Focusing on ID {primary_id}"
                    )

                    previous_primary = primary_id

            else:

                if previous_x is not None:

                    target_x = previous_x
                    target_y = previous_y

                else:

                    target_x = width / 2
                    target_y = height / 2

            # 13. SMOOTH CAMERA MOVEMENT

            if previous_x is None:

                center_x = target_x
                center_y = target_y

            else:

                center_x = (
                    smoothing * target_x
                    + (1 - smoothing) * previous_x
                )

                center_y = (
                    smoothing * target_y
                    + (1 - smoothing) * previous_y
                )

            # 14. CALCULATE CROP BOUNDARIES

            x1 = int(round(
                center_x - crop_width / 2
            ))

            y1 = int(round(
                center_y - crop_height / 2
            ))

            x1 = max(
                0,
                min(x1, width - crop_width)
            )

            y1 = max(
                0,
                min(y1, height - crop_height)
            )

            x2 = x1 + crop_width
            y2 = y1 + crop_height

            previous_x = x1 + crop_width / 2
            previous_y = y1 + crop_height / 2

            # 15. CROP FRAME

            cropped = frame[y1:y2, x1:x2]

            # 16. RESIZE OUTPUT FRAME

            output_frame = cv2.resize(
                cropped,
                output_size,
                interpolation=cv2.INTER_LINEAR
            )

            # 17. DRAW SMOOTHED PRIMARY FOCUS BOX

            if primary_object is not None:

                if (
                    previous_box_x is None
                    or primary_id != previous_box_id
                ):

                    previous_box_x = target_x
                    previous_box_y = target_y

                else:

                    previous_box_x = (
                        box_smoothing * target_x
                        + (1 - box_smoothing) * previous_box_x
                    )

                    previous_box_y = (
                        box_smoothing * target_y
                        + (1 - box_smoothing) * previous_box_y
                    )

                previous_box_id = primary_id

                scale_x = output_size[0] / crop_width
                scale_y = output_size[1] / crop_height

                focus_x = int(
                    (previous_box_x - x1) * scale_x
                )

                focus_y = int(
                    (previous_box_y - y1) * scale_y
                )

                box_w = int(output_size[0] * 0.60)
                box_h = int(output_size[1] * 0.55)

                bx1 = max(
                    0,
                    focus_x - box_w // 2
                )

                by1 = max(
                    0,
                    focus_y - box_h // 2
                )

                bx2 = min(
                    output_size[0] - 1,
                    focus_x + box_w // 2
                )

                by2 = min(
                    output_size[1] - 1,
                    focus_y + box_h // 2
                )

                if bx1 < bx2 and by1 < by2:

                    cv2.rectangle(
                        output_frame,
                        (bx1, by1),
                        (bx2, by2),
                        (0, 255, 255),
                        3
                    )

                    label = (
                        f"PRIMARY FOCUS | ID {primary_id}"
                    )

                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.65
                    thickness = 2

                    (text_w, text_h), baseline = cv2.getTextSize(
                        label,
                        font,
                        font_scale,
                        thickness
                    )

                    label_y = max(
                        text_h + 10,
                        by1
                    )

                    cv2.rectangle(
                        output_frame,
                        (bx1, label_y - text_h - 10),
                        (
                            min(
                                bx1 + text_w + 10,
                                output_size[0] - 1
                            ),
                            label_y
                        ),
                        (0, 255, 255),
                        -1
                    )

                    cv2.putText(
                        output_frame,
                        label,
                        (bx1 + 5, label_y - 5),
                        font,
                        font_scale,
                        (0, 0, 0),
                        thickness,
                        cv2.LINE_AA
                    )

            # 18. WRITE OUTPUT FRAME

            writer.write(output_frame)

            if frame_number % 50 == 0:

                print(
                    f"Reframed {frame_number} frames"
                )

    finally:

        video.release()
        writer.release()

    print("\nIntelligent reframing completed!")
    print("Aspect ratio:", aspect_ratio)
    print("Output:", output_path)

    return output_path


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("--video", required=True)
    parser.add_argument("--saliency", required=True)

    parser.add_argument(
        "--ratio",
        default="9:16",
        choices=["9:16", "1:1", "16:9", "4:5"]
    )

    args = parser.parse_args()

    auto_reframe(
        args.video,
        args.saliency,
        args.ratio
    )
