
import numpy as np


class DynamicPriority:

    def __init__(
        self,
        switch_margin=0.10,
        switch_frames=5,
        history_retention=60,
        missing_grace_frames=60
    ):

        self.switch_margin = switch_margin
        self.switch_frames = switch_frames
        self.history_retention = history_retention
        self.missing_grace_frames = missing_grace_frames

        self.primary_id = None
        self.pending_id = None
        self.pending_count = 0
        self.primary_missing_frames = 0

        self.history = {}

    def reset(self):

        self.primary_id = None
        self.pending_id = None
        self.pending_count = 0
        self.primary_missing_frames = 0

        self.history = {}

    def calculate_score(self, track, saliency):

        track_id = track["id"]

        # ObjectTracker returns (x1, y1, x2, y2)
        x1, y1, x2, y2 = track["bbox"]

        height, width = saliency.shape

        cx, cy = track["center"]

        x1 = max(0, int(x1))
        y1 = max(0, int(y1))
        x2 = min(width, int(x2))
        y2 = min(height, int(y2))

        region = saliency[y1:y2, x1:x2]

        if region.size > 0:

            saliency_score = float(
                np.clip(region.mean(), 0, 1)
            )

        else:

            saliency_score = 0.0

        previous = self.history.get(track_id)

        if previous is not None:

            px, py = previous["center"]

            distance = np.sqrt(
                (cx - px) ** 2 +
                (cy - py) ** 2
            )

            diagonal = np.sqrt(
                width ** 2 + height ** 2
            )

            motion_score = min(
                distance / max(diagonal * 0.05, 1),
                1.0
            )

            age = previous["age"] + 1

        else:

            motion_score = 0.0
            age = 1

        center_distance = np.sqrt(
            (cx - width / 2) ** 2 +
            (cy - height / 2) ** 2
        )

        max_distance = np.sqrt(
            (width / 2) ** 2 +
            (height / 2) ** 2
        )

        center_score = 1 - (
            center_distance / max(max_distance, 1)
        )

        center_score = float(
            np.clip(center_score, 0, 1)
        )

        continuity_score = min(
            age / 15.0,
            1.0
        )

        priority = (
            0.45 * saliency_score
            + 0.25 * motion_score
            + 0.15 * center_score
            + 0.15 * continuity_score
        )

        self.history[track_id] = {
            "center": (cx, cy),
            "age": age,
            "missing_frames": 0
        }

        return float(priority)

    def update_missing_history(self, active_ids):

        for track_id in list(self.history):

            if track_id not in active_ids:

                self.history[track_id]["missing_frames"] += 1

                if (
                    self.history[track_id]["missing_frames"]
                    > self.history_retention
                ):

                    del self.history[track_id]

    def process(self, tracked_objects, saliency):

        # NO PERSONS CURRENTLY DETECTED

        if not tracked_objects:

            self.update_missing_history(set())

            self.primary_missing_frames += 1

            self.pending_id = None
            self.pending_count = 0

            # Retain the original primary ID during temporary occlusion.
            if (
                self.primary_missing_frames
                > self.missing_grace_frames
            ):

                self.primary_id = None

            return [], self.primary_id

        scored_objects = []

        for track in tracked_objects:

            score = self.calculate_score(
                track,
                saliency
            )

            scored_objects.append({
                **track,
                "priority": score
            })

        scored_objects.sort(
            key=lambda obj: obj["priority"],
            reverse=True
        )

        best = scored_objects[0]
        best_id = best["id"]

        scores = {
            obj["id"]: obj["priority"]
            for obj in scored_objects
        }

        active_ids = set(scores)

        # INITIAL PRIMARY OBJECT

        if self.primary_id is None:

            self.primary_id = best_id
            self.primary_missing_frames = 0

            self.pending_id = None
            self.pending_count = 0

        # CURRENT PRIMARY IS NOT VISIBLE

        elif self.primary_id not in active_ids:

            self.primary_missing_frames += 1

            self.pending_id = None
            self.pending_count = 0

            # Do not replace the primary with another person
            # while the original person may still be temporarily hidden.

            if (
                self.primary_missing_frames
                > self.missing_grace_frames
            ):

                self.primary_id = best_id
                self.primary_missing_frames = 0

        # CURRENT PRIMARY IS VISIBLE AGAIN

        else:

            # Original primary has returned.
            self.primary_missing_frames = 0

            if best_id != self.primary_id:

                current_score = scores[self.primary_id]
                best_score = scores[best_id]

                if best_score > (
                    current_score + self.switch_margin
                ):

                    if self.pending_id == best_id:

                        self.pending_count += 1

                    else:

                        self.pending_id = best_id
                        self.pending_count = 1

                    if self.pending_count >= self.switch_frames:

                        self.primary_id = best_id

                        self.pending_id = None
                        self.pending_count = 0

                else:

                    self.pending_id = None
                    self.pending_count = 0

            else:

                self.pending_id = None
                self.pending_count = 0

        # MARK PRIMARY OBJECT

        for obj in scored_objects:

            obj["is_primary"] = (
                obj["id"] == self.primary_id
            )

        self.update_missing_history(active_ids)

        return scored_objects, self.primary_id
