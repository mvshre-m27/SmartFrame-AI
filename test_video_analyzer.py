
from ai_engine.video_analyzer import analyze_video

video_path = input("Enter video path: ").strip().strip('"')

results = analyze_video(
    video_path,
    "outputs/video_analysis",
    interval=1
)

print("\n========== VIDEO ANALYSIS ==========")

print("Resolution:",
      results["video_info"]["width"],
      "x",
      results["video_info"]["height"])

print("FPS:", results["video_info"]["fps"])

print("Duration:",
      round(results["video_info"]["duration"], 2),
      "seconds")

print("Frames extracted:", results["extracted_frames"])

print("Total shot boundaries:", results["total_cuts"])

print("\nDetected cuts:")

for cut in results["cuts"]:
    print(cut["timestamp"], "seconds")

print("\nExtracted frames saved at:",
      results["frame_folder"])
