
import os
import sys
from collections import deque

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from ai_engine.temporal_gate import TemporalGate
from ai_engine.cut_detector import detect_cuts


# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VINET_DIR = os.path.join(
    BASE_DIR, "pretrained_vinet", "ViNet_S"
)

CHECKPOINT_PATH = os.path.join(
    BASE_DIR, "models", "vinet_s_dhf1k.pt"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR, "outputs", "saliency"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Make original ViNet modules importable
if VINET_DIR not in sys.path:
    sys.path.insert(0, VINET_DIR)

from ViNet_S_model import VideoSaliencyModel


class ViNetInference:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.transform = transforms.Compose([
            transforms.Resize((224, 384)),
            transforms.ToTensor(),
            transforms.Normalize(
                [0.485, 0.456, 0.406],
                [0.229, 0.224, 0.225]
            )
        ])

        self.model = VideoSaliencyModel(
            use_upsample=True,
            num_hier=3,
            num_clips=32,
            grouped_conv=True,
            root_grouping=True,
            depth=False,
            efficientnet=False,
            BiCubic=False
        )

        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=self.device
        )

        self.model.load_state_dict(checkpoint)
        self.model.to(self.device)
        self.model.eval()

        print("ViNet-S loaded successfully!")
        print("Device:", self.device)

    def predict_video(self, video_path):

        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError("Could not open video.")

        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        frames = deque(maxlen=32)
        # Initialize temporal attention gate
        temporal_gate = TemporalGate(alpha=0.65)

        # Detect shot boundaries before inference
        cuts = detect_cuts(video_path)

        # Convert zero-based cut frame numbers to one-based
        cut_frames = {
        cut["frame"] + 1 for cut in cuts
        }

        print("Detected shot boundaries:", len(cut_frames))
        video_name = os.path.splitext(
            os.path.basename(video_path)
        )[0]

        video_output = os.path.join(
            OUTPUT_DIR, video_name
        )

        os.makedirs(video_output, exist_ok=True)
        overlay_path = os.path.join(
        video_output, "saliency_overlay.mp4"
        )

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")

        overlay_writer = cv2.VideoWriter(
        overlay_path,
        fourcc,
        fps,
        (width, height)
       )

        frame_number = 0
        saved_maps = []

        try:
            with torch.inference_mode():

                while True:

                    success, frame = cap.read()

                    if not success:
                        break

                    frame_number += 1
                    # Reset temporal memory when a new shot begins
                    if frame_number in cut_frames:
                         print(f"Shot boundary detected at frame {frame_number}")

                         frames.clear()
                         temporal_gate.reset()

                    rgb = cv2.cvtColor(
                        frame, cv2.COLOR_BGR2RGB
                    )

                    image = Image.fromarray(rgb)

                    tensor = self.transform(image)

                    frames.append(tensor)

                    # Repeat the first frame until
                    # the 32-frame window is full.
                    while len(frames) < 32:
                        frames.appendleft(frames[0])

                    clip = torch.stack(
                        list(frames), dim=0
                    )

                    clip = clip.unsqueeze(0)

                    # [B, T, C, H, W] -> [B, C, T, H, W]
                    clip = clip.permute(0, 2, 1, 3, 4)

                    clip = clip.to(self.device)

                    prediction = self.model(clip)
                    if frame_number == 1:
                         print("\nRAW MODEL OUTPUT")
                         print("Shape:", prediction.shape)
                         print("Min:", prediction.min().item())
                         print("Max:", prediction.max().item())
                         print("Mean:", prediction.mean().item())
                         print("Std:", prediction.std().item())
                       

                   # Convert model prediction to NumPy
                    saliency = prediction.squeeze().cpu().numpy()

                    saliency = cv2.resize(
                     saliency, (width, height)
                    )

                    saliency = np.nan_to_num(saliency)

                    saliency = np.clip(
                    saliency, 0, 1
                    )

                   # Apply shot-aware temporal gating
                    saliency = temporal_gate.process(saliency)

                    # Normalize the saliency map for visualization
                    heatmap = cv2.normalize(
                    saliency,
                    None,
                    0,
                    255,
                    cv2.NORM_MINMAX
                   ).astype(np.uint8)

                    output_path = os.path.join(
                        video_output,
                        f"saliency_{frame_number:05d}.png"
                    )

                    cv2.imwrite(output_path, heatmap)
                    # Generate colored saliency overlay
                    colored_heatmap = cv2.applyColorMap(
                    heatmap,
                    cv2.COLORMAP_JET
                     )

                    overlay = cv2.addWeighted(
                    frame, 0.6,
                    colored_heatmap, 0.4,
                    0
                     )

                    overlay_writer.write(overlay)

                    saved_maps.append(output_path)

                    if frame_number % 10 == 0:
                        print(
                            f"Processed {frame_number} frames"
                        )

        finally:
            cap.release()
            overlay_writer.release()

        print("Saliency prediction completed!")

        return {
            "video_name": video_name,
            "total_frames": frame_number,
            "fps": fps,
            "resolution": f"{width}x{height}",
            "saliency_maps": saved_maps,
            "output_folder": video_output
        }


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video",
        required=True,
        help="Path to input video"
    )

    args = parser.parse_args()

    engine = ViNetInference()

    result = engine.predict_video(args.video)

    print("\n========== SALIENCY RESULTS ==========")
    print("Video:", result["video_name"])
    print("Frames processed:", result["total_frames"])
    print("FPS:", result["fps"])
    print("Resolution:", result["resolution"])
    print("Output folder:", result["output_folder"])
