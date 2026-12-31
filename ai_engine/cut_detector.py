
import cv2
import numpy as np


def detect_cuts(video_path, threshold=0.45):
    """
    Detect possible shot boundaries using histogram differences.
    """

    video = cv2.VideoCapture(video_path)

    if not video.isOpened():
        raise ValueError("Could not open video.")

    fps = video.get(cv2.CAP_PROP_FPS)

    previous_histogram = None
    cuts = []
    frame_number = 0

    while True:
        success, frame = video.read()

        if not success:
            break

        # Resize frame to reduce computation
        frame = cv2.resize(frame, (320, 180))

        # Convert frame to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Calculate colour histogram
        histogram = cv2.calcHist(
            [hsv],
            [0, 1],
            None,
            [50, 60],
            [0, 180, 0, 256]
        )

        # Normalize histogram
        cv2.normalize(histogram, histogram)

        if previous_histogram is not None:

            difference = cv2.compareHist(
                previous_histogram,
                histogram,
                cv2.HISTCMP_BHATTACHARYYA
            )

            # Check whether a scene change occurred
            if difference > threshold:

                timestamp = frame_number / fps

                cuts.append({
                    "frame": frame_number,
                    "timestamp": round(timestamp, 2),
                    "difference": round(float(difference), 3)
                })

        previous_histogram = histogram
        frame_number += 1

    video.release()

    return cuts
