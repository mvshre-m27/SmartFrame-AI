
import cv2
import numpy as np

from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort


class ObjectTracker:
    """
    Person detection and identity tracking using:
    YOLO -> person detection
    DeepSORT + MobileNet -> appearance-based identity tracking

    The output format remains:
    {
        "id": track_id,
        "bbox": (x1, y1, x2, y2),
        "center": (center_x, center_y)
    }
    """

    def __init__(
        self,
        max_distance=80,
        max_missing=15,
        confidence_threshold=0.35,
        max_age=60
    ):
        self.max_distance = max_distance
        self.max_missing = max_missing
        self.confidence_threshold = confidence_threshold

        # Retain identities through temporary occlusion.
        self.max_age = max(60, max_age, max_missing)

        print("Loading YOLO person detector...")

        self.detector = YOLO("yolov8n.pt")

        print("Initialising DeepSORT MobileNet...")

        self.deepsort = DeepSort(
            embedder="mobilenet",
            embedder_gpu=False,
            max_age=self.max_age,
            n_init=2,
            max_cosine_distance=0.3,
            nn_budget=100
        )

        self.tracks = {}
        self.next_id = 1

        print("YOLO + DeepSORT tracking ready.")

    def reset(self, reset_id_counter=False):
        """
        Clear existing tracks, for example after a scene cut.
        Keep the detector and appearance model loaded.
        """

        self.deepsort.tracker.tracks.clear()

        metric = getattr(self.deepsort.tracker, "metric", None)

        if metric is not None and hasattr(metric, "samples"):
            metric.samples.clear()

        self.tracks.clear()

        if reset_id_counter:
            self.next_id = 1

    def detect_regions(self, saliency):
        """
        Retained for compatibility with older code.
        Saliency contours are no longer used for person identity.
        """

        if saliency is None:
            return []

        normalized = cv2.normalize(
            saliency,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        _, binary = cv2.threshold(
            normalized,
            160,
            255,
            cv2.THRESH_BINARY
        )

        kernel = np.ones((5, 5), np.uint8)

        binary = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            kernel
        )

        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        regions = []

        min_area = saliency.size * 0.002

        for contour in contours:
            if cv2.contourArea(contour) < min_area:
                continue

            x, y, w, h = cv2.boundingRect(contour)

            regions.append({
                "bbox": (x, y, x + w, y + h),
                "center": (x + w // 2, y + h // 2)
            })

        return regions

    def calculate_iou(self, box_a, box_b):
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])

        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])

        intersection = max(0, x2 - x1) * max(0, y2 - y1)

        area_a = max(0, box_a[2] - box_a[0]) * max(
            0, box_a[3] - box_a[1]
        )

        area_b = max(0, box_b[2] - box_b[0]) * max(
            0, box_b[3] - box_b[1]
        )

        union = area_a + area_b - intersection

        if union == 0:
            return 0.0

        return intersection / union

    def process(self, saliency, frame=None):
        """
        Detect people in the original video frame and update
        their identities using DeepSORT.

        saliency is retained in the method signature for compatibility.
        """

        if frame is None:
            raise ValueError(
                "ObjectTracker.process requires the original video frame."
            )

        if not isinstance(frame, np.ndarray):
            raise TypeError("Frame must be an OpenCV NumPy image.")

        # YOLO detects only COCO class 0: person.
        predictions = self.detector.predict(
            source=frame,
            classes=[0],
            conf=self.confidence_threshold,
            device="cpu",
            verbose=False
        )

        detections = []

        for result in predictions:
            if result.boxes is None:
                continue

            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

                confidence = float(box.conf[0].cpu().item())

                width = max(0, x2 - x1)
                height = max(0, y2 - y1)

                if width < 2 or height < 2:
                    continue

                # DeepSORT format:
                # ([left, top, width, height], confidence, class)
                detections.append((
                    [
                        float(x1),
                        float(y1),
                        float(width),
                        float(height)
                    ],
                    confidence,
                    "person"
                ))

        # Update tracks, including frames with no detections.
        active_tracks = self.deepsort.update_tracks(
            detections,
            frame=frame
        )

        tracked_objects = []
        current_tracks = {}

        for track in active_tracks:

            if not track.is_confirmed():
                continue

            # Only return people detected in the current frame.
            if track.time_since_update > 0:
                continue

            x1, y1, x2, y2 = track.to_ltrb()

            x1 = int(max(0, x1))
            y1 = int(max(0, y1))
            x2 = int(min(frame.shape[1], x2))
            y2 = int(min(frame.shape[0], y2))

            if x2 <= x1 or y2 <= y1:
                continue

            track_id = track.track_id

            try:
                track_id = int(track_id)
            except (ValueError, TypeError):
                pass

            center_x = (x1 + x2) // 2
            center_y = (y1 + y2) // 2

            obj = {
                "id": track_id,
                "bbox": (x1, y1, x2, y2),
                "center": (center_x, center_y)
            }

            tracked_objects.append(obj)
            current_tracks[track_id] = obj

        self.tracks = current_tracks

        return tracked_objects

    def draw_tracks(self, *args):
        """
        Draw tracking boxes and IDs.

        Accepts either:
            draw_tracks(frame, tracked_objects)
        or:
            draw_tracks(tracked_objects, frame)
        """

        frame = None
        tracked_objects = None

        for arg in args:
            if isinstance(arg, np.ndarray):
                frame = arg
            elif isinstance(arg, (list, tuple)):
                tracked_objects = arg

        if frame is None:
            raise ValueError("A video frame is required for drawing.")

        if tracked_objects is None:
            tracked_objects = []

        for obj in tracked_objects:
            x1, y1, x2, y2 = obj["bbox"]
            track_id = obj["id"]

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            cv2.putText(
                frame,
                f"ID: {track_id}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        return frame
