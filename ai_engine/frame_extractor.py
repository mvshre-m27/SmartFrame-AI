
import cv2
import os


def extract_frames(video_path, output_folder, interval=1):
    """
    Extract frames from a video at regular time intervals.
    """

    os.makedirs(output_folder, exist_ok=True)

    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        raise ValueError("Could not open the video.")

    fps = video.get(cv2.CAP_PROP_FPS)
    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration = total_frames / fps if fps > 0 else 0

    frame_interval = max(1, int(fps * interval))

    saved_frames = []
    frame_number = 0

    while True:
        success, frame = video.read()

        if not success:
            break

        if frame_number % frame_interval == 0:
            filename = f"frame_{frame_number:06d}.jpg"
            filepath = os.path.join(output_folder, filename)

            cv2.imwrite(filepath, frame)
            saved_frames.append(filepath)

        frame_number += 1

    video.release()

    return {
        "fps": fps,
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "duration": duration,
        "extracted_frames": len(saved_frames),
        "frame_paths": saved_frames
    }
