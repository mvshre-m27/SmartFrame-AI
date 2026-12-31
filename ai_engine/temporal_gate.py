
import numpy as np


class TemporalGate:

    def __init__(self, alpha=0.65):

        # Weight given to the current saliency map
        self.alpha = alpha

        # Previous frame's saliency map
        self.previous_saliency = None

    def reset(self):

        # Clear temporal memory at a shot boundary
        self.previous_saliency = None

    def process(self, current_saliency):

        current_saliency = np.asarray(
            current_saliency,
            dtype=np.float32
        )

        # First frame or new shot:
        # No previous attention to combine.
        if self.previous_saliency is None:

            gated_saliency = current_saliency.copy()

        else:

            # Combine current and previous attention
            gated_saliency = (
                self.alpha * current_saliency
                +
                (1 - self.alpha) * self.previous_saliency
            )

        # Store the updated attention map
        self.previous_saliency = gated_saliency.copy()

        return gated_saliency
