
import os
import subprocess
import imageio_ffmpeg


def convert_video_to_h264(video_path):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    folder = os.path.dirname(video_path)
    filename = os.path.basename(video_path)
    name, extension = os.path.splitext(filename)

    temp_path = os.path.join(folder, name + "_h264_temp.mp4")
    backup_path = os.path.join(folder, name + "_mp4v_backup" + extension)

    command = [
        ffmpeg,
        "-y",
        "-i", video_path,
        "-map", "0:v:0",
        "-map", "0:a?",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "128k",
        "-movflags", "+faststart",
        temp_path
    ]

    try:
        subprocess.run(command, check=True)

        os.replace(video_path, backup_path)
        os.replace(temp_path, video_path)

        print(f"H.264 conversion completed: {filename}")
        print(f"Original video backup: {backup_path}")

        return video_path

    except Exception:
        if os.path.exists(temp_path):
            os.remove(temp_path)

        if os.path.exists(backup_path) and not os.path.exists(video_path):
            os.replace(backup_path, video_path)

        raise
