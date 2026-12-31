
import os

from ai_engine.frame_extractor import extract_frames
from ai_engine.cut_detector import detect_cuts


def analyze_video(video_path, output_folder, interval=1):

    if not os.path.exists(video_path):
        raise FileNotFoundError("Video file not found.")

    os.makedirs(output_folder, exist_ok=True)

    print("Starting video analysis...")

    # Step 1: Extract frames
    print("Extracting frames...")

    frame_folder = os.path.join(output_folder, "frames")

    frame_results = extract_frames(
        video_path,
        frame_folder,
        interval
    )

    # Step 2: Detect shot boundaries
    print("Detecting shot boundaries...")

    cuts = detect_cuts(video_path)

    # Step 3: Combine results
    results = {
        "video_path": video_path,
        "video_info": {
            "fps": frame_results["fps"],
            "total_frames": frame_results["total_frames"],
            "width": frame_results["width"],
            "height": frame_results["height"],
            "duration": frame_results["duration"]
        },
        "extracted_frames": frame_results["extracted_frames"],
        "frame_folder": frame_folder,
        "total_cuts": len(cuts),
        "cuts": cuts
    }

    print("Video analysis completed!")

    return results
