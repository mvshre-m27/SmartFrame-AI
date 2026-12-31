
import os
import uuid
import subprocess
import imageio_ffmpeg

from flask import (
    Flask,
    render_template,
    request,
    jsonify,
    send_from_directory
)

from werkzeug.utils import secure_filename

from ai_engine.vinet_inference import ViNetInference
from ai_engine.auto_reframe import auto_reframe


# =====================================
# APPLICATION CONFIGURATION
# =====================================

app = Flask(__name__)

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs", "saliency")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024

ALLOWED_EXTENSIONS = {
    "mp4", "mov", "avi", "mkv", "webm"
}

# Load AI model only when first required
ai_engine = None


def get_ai_engine():
    global ai_engine

    if ai_engine is None:
        ai_engine = ViNetInference()

    return ai_engine


# =====================================
# BROWSER-COMPATIBLE VIDEO CONVERSION
# =====================================

def convert_to_browser_mp4(video_path):

    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

    folder = os.path.dirname(video_path)
    filename = os.path.basename(video_path)

    name, extension = os.path.splitext(filename)

    temp_path = os.path.join(
        folder,
        f"{name}_h264_temp.mp4"
    )

    command = [
        ffmpeg_path,
        "-y",
        "-i", video_path,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-an",
        temp_path
    ]

    print(
        f"\nConverting to browser-compatible MP4: {filename}"
    )

    result = subprocess.run(
        command,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:

        if os.path.exists(temp_path):
            os.remove(temp_path)

        raise RuntimeError(
            "FFmpeg conversion failed:\n"
            + result.stderr[-3000:]
        )

    if (
        not os.path.isfile(temp_path)
        or os.path.getsize(temp_path) == 0
    ):
        raise RuntimeError(
            "FFmpeg did not produce a valid output file."
        )

    os.replace(temp_path, video_path)

    print("H.264 conversion completed!")


# =====================================
# FILE VALIDATION
# =====================================

def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# =====================================
# HOME PAGE
# =====================================

@app.route("/")
def home():

    return render_template("index.html")


# =====================================
# VIDEO STUDIO
# =====================================

@app.route("/studio")
def studio():

    return render_template("studio.html")


# =====================================
# VIDEO UPLOAD API
# =====================================

@app.route("/api/upload", methods=["POST"])
def upload_video():

    if "video" not in request.files:
        return jsonify({
            "success": False,
            "message": "No video file received."
        }), 400

    video = request.files["video"]

    if video.filename == "":
        return jsonify({
            "success": False,
            "message": "Please select a video."
        }), 400

    if not allowed_file(video.filename):
        return jsonify({
            "success": False,
            "message": "Unsupported video format."
        }), 400

    original_name = secure_filename(video.filename)

    extension = original_name.rsplit(".", 1)[1].lower()

    unique_name = f"{uuid.uuid4().hex}.{extension}"

    save_path = os.path.join(
        app.config["UPLOAD_FOLDER"],
        unique_name
    )

    video.save(save_path)

    return jsonify({
        "success": True,
        "message": "Video uploaded successfully!",
        "filename": unique_name,
        "original_name": original_name,
        "video_url": f"/media/{unique_name}"
    })


# =====================================
# AI VIDEO PROCESSING API
# =====================================

@app.route("/api/process", methods=["POST"])
def process_video():

    data = request.get_json(silent=True) or {}

    filename = data.get("filename", "")

    safe_filename = secure_filename(filename)

    if not safe_filename or safe_filename != filename:
        return jsonify({
            "success": False,
            "message": "Invalid video filename."
        }), 400

    video_path = os.path.join(
        UPLOAD_FOLDER,
        safe_filename
    )

    if not os.path.isfile(video_path):
        return jsonify({
            "success": False,
            "message": "Uploaded video not found."
        }), 404

    try:

        print("\nStarting SmartFrame AI processing...")

        # Step 1: Generate saliency maps and overlay
        engine = get_ai_engine()

        result = engine.predict_video(video_path)

        # Step 2: Generate vertical 9:16 video
        auto_reframe(
            video_path,
            result["output_folder"]
        )

        video_name = result["video_name"]

        # Step 3: Locate generated videos
        overlay_path = os.path.join(
            result["output_folder"],
            "saliency_overlay.mp4"
        )

        vertical_path = os.path.join(
            result["output_folder"],
            "smartframe_vertical_9x16.mp4"
        )

        if not os.path.isfile(overlay_path):
            raise FileNotFoundError(
                "Saliency overlay video was not generated."
            )

        if not os.path.isfile(vertical_path):
            raise FileNotFoundError(
                "Vertical output video was not generated."
            )

        # Step 4: Convert both videos to browser-compatible H.264
        convert_to_browser_mp4(overlay_path)

        convert_to_browser_mp4(vertical_path)

        # Step 5: Prepare video URLs
        overlay_url = (
            f"/outputs/{video_name}/saliency_overlay.mp4"
        )

        vertical_url = (
            f"/outputs/{video_name}/smartframe_vertical_9x16.mp4"
        )

        print("\nSmartFrame AI processing completed!")

        return jsonify({
            "success": True,
            "message": "Video processed successfully!",
            "video_name": video_name,
            "total_frames": result["total_frames"],
            "fps": result["fps"],
            "resolution": result["resolution"],
            "overlay_url": overlay_url,
            "vertical_url": vertical_url,
            "vertical_download_url": vertical_url + "?download=1"
        })

    except Exception as error:

        app.logger.exception("Video processing failed")

        return jsonify({
            "success": False,
            "message": str(error)
        }), 500


# =====================================
# ORIGINAL VIDEO PREVIEW
# =====================================

@app.route("/media/<filename>")
def preview_video(filename):

    return send_from_directory(
        UPLOAD_FOLDER,
        filename,
        as_attachment=False
    )


# =====================================
# GENERATED VIDEO PREVIEW / DOWNLOAD
# =====================================

@app.route("/outputs/<video_name>/<filename>")
def generated_video(video_name, filename):

    safe_video_name = secure_filename(video_name)

    allowed_outputs = {
        "saliency_overlay.mp4",
        "smartframe_vertical_9x16.mp4"
    }

    if (
        safe_video_name != video_name
        or filename not in allowed_outputs
    ):
        return jsonify({
            "success": False,
            "message": "Invalid output file."
        }), 404

    directory = os.path.join(
        OUTPUT_FOLDER,
        safe_video_name
    )

    file_path = os.path.join(directory, filename)

    if not os.path.isfile(file_path):
        return jsonify({
            "success": False,
            "message": "Output file not found."
        }), 404

    return send_from_directory(
        directory,
        filename,
        as_attachment=request.args.get("download") == "1",
        mimetype="video/mp4"
    )


# =====================================
# ERROR HANDLING
# =====================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "success": False,
        "message": "Video exceeds the 200 MB upload limit."
    }), 413


# =====================================
# RUN APPLICATION
# =====================================

if __name__ == "__main__":
    app.run(
        debug=False,
        use_reloader=False,
        host="127.0.0.1",
        port=5000
    )
