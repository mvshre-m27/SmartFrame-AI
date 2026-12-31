
// =====================================
// SMARTFRAME AI - VIDEO STUDIO
// =====================================

const uploadZone = document.getElementById("uploadZone");
const videoInput = document.getElementById("videoInput");
const browseButton = document.getElementById("browseButton");

const videoPreview = document.getElementById("videoPreview");
const videoContainer = document.getElementById("videoContainer");
const emptyPreview = document.getElementById("emptyPreview");

const progressContainer = document.getElementById("progressContainer");
const progressFill = document.getElementById("progressFill");
const progressPercentage = document.getElementById("progressPercentage");
const progressFilename = document.getElementById("progressFilename");

const uploadMessage = document.getElementById("uploadMessage");
const processButton = document.getElementById("processButton");
const processNote = document.getElementById("processNote");
const videoDetails = document.getElementById("videoDetails");

let uploadedVideo = null;
let currentFile = null;
let isUploading = false;
let isProcessing = false;

const allowedExtensions = ["mp4", "mov", "avi", "mkv", "webm"];
const maxFileSize = 200 * 1024 * 1024;


// =====================================
// HELPERS
// =====================================

function formatFileSize(bytes) {
    if (bytes < 1024 * 1024) {
        return (bytes / 1024).toFixed(2) + " KB";
    }

    return (bytes / (1024 * 1024)).toFixed(2) + " MB";
}

function formatDuration(seconds) {
    if (!Number.isFinite(seconds)) return "Unavailable";

    const minutes = Math.floor(seconds / 60);
    const remainingSeconds = Math.floor(seconds % 60);

    return (
        String(minutes).padStart(2, "0") +
        ":" +
        String(remainingSeconds).padStart(2, "0")
    );
}

function showMessage(message, type) {
    if (!uploadMessage) return;

    uploadMessage.textContent = message;
    uploadMessage.className = "upload-message " + type;
}

function setProgress(percentage) {
    if (progressFill) {
        progressFill.style.width = percentage + "%";
    }

    if (progressPercentage) {
        progressPercentage.textContent = percentage + "%";
    }
}

function setProcessButton(disabled, text) {
    if (!processButton) return;

    processButton.disabled = disabled;
    processButton.textContent = text;
}

function getOutputSection() {
    let section = document.getElementById("outputResults");

    if (!section) {
        section = document.createElement("section");
        section.id = "outputResults";

        section.style.cssText = `
            margin-top: 24px;
            padding: 24px;
            background: #11121e;
            border: 1px solid #303044;
            border-radius: 14px;
            color: white;
            display: none;
        `;

        if (processNote) {
            processNote.insertAdjacentElement("afterend", section);
        } else if (processButton) {
            processButton.insertAdjacentElement("afterend", section);
        }
    }

    return section;
}

const outputSection = getOutputSection();


// =====================================
// RESET
// =====================================

function resetUpload() {
    uploadedVideo = null;
    currentFile = null;

    if (videoPreview) {
        videoPreview.pause();
        videoPreview.removeAttribute("src");
        videoPreview.load();
    }

    if (videoContainer) videoContainer.style.display = "none";
    if (emptyPreview) emptyPreview.style.display = "flex";
    if (videoDetails) videoDetails.style.display = "none";
    if (progressContainer) progressContainer.style.display = "none";

    if (outputSection) {
        outputSection.style.display = "none";
        outputSection.innerHTML = "";
    }

    setProcessButton(true, "Continue to AI Analysis");

    if (processNote) {
        processNote.textContent = "Upload a video to enable the next step.";
        processNote.style.color = "";
    }

    showMessage("", "");
}


// =====================================
// FILE SELECTION
// =====================================

if (browseButton && videoInput) {
    browseButton.addEventListener("click", (event) => {
        event.stopPropagation();

        if (!isUploading && !isProcessing) {
            videoInput.click();
        }
    });
}

if (uploadZone && videoInput) {
    uploadZone.addEventListener("click", () => {
        if (!isUploading && !isProcessing) {
            videoInput.click();
        }
    });

    videoInput.addEventListener("change", () => {
        const file = videoInput.files[0];

        if (file) uploadVideo(file);
    });
}


// =====================================
// DRAG AND DROP
// =====================================

if (uploadZone) {
    uploadZone.addEventListener("dragover", (event) => {
        event.preventDefault();

        if (!isUploading && !isProcessing) {
            uploadZone.classList.add("dragover");
        }
    });

    uploadZone.addEventListener("dragleave", () => {
        uploadZone.classList.remove("dragover");
    });

    uploadZone.addEventListener("drop", (event) => {
        event.preventDefault();
        uploadZone.classList.remove("dragover");

        if (isUploading || isProcessing) return;

        const file = event.dataTransfer.files[0];

        if (file) uploadVideo(file);
    });
}


// =====================================
// VIDEO UPLOAD
// =====================================

function uploadVideo(file) {
    if (isUploading || isProcessing) return;

    resetUpload();

    const extension = file.name.split(".").pop().toLowerCase();

    if (!allowedExtensions.includes(extension)) {
        showMessage(
            "Unsupported format. Upload MP4, MOV, AVI, MKV or WEBM.",
            "error"
        );
        return;
    }

    if (file.size > maxFileSize) {
        showMessage(
            "File is too large. Maximum upload size is 200 MB.",
            "error"
        );
        return;
    }

    if (file.size === 0) {
        showMessage("The selected file is empty.", "error");
        return;
    }

    currentFile = file;
    isUploading = true;

    const formData = new FormData();
    formData.append("video", file);

    if (progressContainer) {
        progressContainer.style.display = "block";
    }

    if (progressFilename) {
        progressFilename.textContent = file.name;
    }

    setProgress(0);

    if (browseButton) {
        browseButton.disabled = true;
        browseButton.textContent = "Uploading...";
    }

    setProcessButton(true, "Uploading video...");

    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/upload", true);

    xhr.upload.addEventListener("progress", (event) => {
        if (!event.lengthComputable) return;

        const percentage = Math.round(
            (event.loaded / event.total) * 100
        );

        setProgress(percentage);
    });

    xhr.addEventListener("load", () => {
        isUploading = false;

        if (browseButton) {
            browseButton.disabled = false;
            browseButton.textContent = "Browse Videos";
        }

        let result;

        try {
            result = JSON.parse(xhr.responseText);
        } catch {
            showMessage("Invalid response received from server.", "error");
            setProcessButton(true, "Continue to AI Analysis");
            return;
        }

        if (xhr.status >= 200 && xhr.status < 300 && result.success) {
            uploadedVideo = result;

            setProgress(100);

            showMessage(
                "✓ " + result.message + " Your video is ready.",
                "success"
            );

            displayVideo(file, result.video_url);

            setProcessButton(false, "Continue to AI Analysis");

            if (processNote) {
                processNote.textContent =
                    "Upload successful. Your video is ready for AI analysis.";
            }

        } else {
            if (progressContainer) {
                progressContainer.style.display = "none";
            }

            showMessage(
                result.message || "Video upload failed.",
                "error"
            );

            setProcessButton(true, "Continue to AI Analysis");
        }
    });

    xhr.addEventListener("error", () => {
        isUploading = false;

        if (browseButton) {
            browseButton.disabled = false;
            browseButton.textContent = "Browse Videos";
        }

        if (progressContainer) {
            progressContainer.style.display = "none";
        }

        showMessage(
            "Network error. Please check whether Flask is running.",
            "error"
        );

        setProcessButton(true, "Continue to AI Analysis");
    });

    xhr.addEventListener("abort", () => {
        isUploading = false;
        showMessage("Upload was cancelled.", "error");
        setProcessButton(true, "Continue to AI Analysis");
    });

    xhr.send(formData);
}


// =====================================
// ORIGINAL VIDEO PREVIEW
// =====================================

function displayVideo(file, videoUrl) {
    if (emptyPreview) emptyPreview.style.display = "none";
    if (videoContainer) videoContainer.style.display = "block";

    if (!videoPreview) return;

    videoPreview.src = videoUrl;
    videoPreview.load();

    const fileNameElement = document.getElementById("fileName");
    const fileSizeElement = document.getElementById("fileSize");
    const durationElement = document.getElementById("duration");
    const resolutionElement = document.getElementById("resolution");

    if (fileNameElement) fileNameElement.textContent = file.name;

    if (fileSizeElement) {
        fileSizeElement.textContent = formatFileSize(file.size);
    }

    videoPreview.onloadedmetadata = () => {
        if (durationElement) {
            durationElement.textContent =
                formatDuration(videoPreview.duration);
        }

        if (resolutionElement) {
            resolutionElement.textContent =
                videoPreview.videoWidth + " × " +
                videoPreview.videoHeight;
        }

        if (videoDetails) videoDetails.style.display = "grid";
    };

    videoPreview.onerror = () => {
        showMessage(
            "Uploaded successfully, but this browser cannot preview the video codec.",
            "error"
        );
    };
}


// =====================================
// PROCESSING INDICATOR
// =====================================

function showProcessing() {
    outputSection.style.display = "block";

    outputSection.innerHTML = `
        <h2>SmartFrame AI Analysis</h2>

        <p id="processingStatus">
            Initialising AI engine...
        </p>

        <div style="
            height: 7px;
            background: #29293a;
            border-radius: 10px;
            overflow: hidden;
            margin-top: 18px;
        ">
            <div style="
                height: 100%;
                width: 30%;
                background: linear-gradient(90deg,#a78bfa,#42d8e8);
                animation: smartFramePulse 1.5s infinite alternate;
            "></div>
        </div>

        <style>
            @keyframes smartFramePulse {
                from { width: 15%; }
                to { width: 90%; }
            }
        </style>

        <p style="color:#aaa;font-size:13px;margin-top:14px;">
            ViNet-S is analysing your video, detecting shot boundaries
            and generating your vertical output. Processing time depends
            on video length and computer performance.
        </p>

        <p style="color:#a78bfa;font-size:13px;">
            Please keep this page open.
        </p>
    `;
}


// =====================================
// DISPLAY FINAL RESULTS
// =====================================

function displayResults(result) {
    outputSection.style.display = "block";

    const overlayUrl = result.overlay_url;
    const verticalUrl = result.vertical_url;

    outputSection.innerHTML = `
        <h2 style="color:#4ee5b0;">
            ✓ SmartFrame AI Processing Completed!
        </h2>

        <p style="color:#aaa;line-height:1.8;">
            Frames processed: ${Number(result.total_frames) || "N/A"}
            &nbsp; | &nbsp;
            FPS: ${Number(result.fps) || "N/A"}
            &nbsp; | &nbsp;
            Resolution: ${result.resolution || "N/A"}
        </p>

        <div style="margin-top:25px;">
            <h3>Original Video</h3>

            <video
                controls
                preload="metadata"
                style="
                    width:100%;
                    max-height:350px;
                    background:#000;
                    border-radius:10px;
                "
                src="${uploadedVideo.video_url}">
            </video>
        </div>

        <div style="margin-top:25px;">
            <h3>AI Saliency Overlay</h3>

            <p style="color:#aaa;font-size:13px;">
                Visual attention prediction generated by ViNet-S.
            </p>

            <video
                controls
                preload="metadata"
                style="
                    width:100%;
                    max-height:400px;
                    background:#000;
                    border-radius:10px;
                "
                src="${overlayUrl}">
            </video>

            <a
                href="${overlayUrl}?download=1"
                download
                style="
                    display:inline-block;
                    margin-top:12px;
                    padding:11px 18px;
                    border-radius:8px;
                    background:#29293a;
                    color:white;
                    text-decoration:none;
                    font-weight:600;
                "
            >
                Download Saliency Overlay
            </a>
        </div>

        <div style="margin-top:25px;">
            <h3>SmartFrame Vertical Output (9:16)</h3>

            <p style="color:#aaa;font-size:13px;">
                Automatically reframed video for vertical platforms.
            </p>

            <video
                controls
                preload="metadata"
                style="
                    width:100%;
                    max-width:360px;
                    max-height:600px;
                    background:#000;
                    border-radius:10px;
                    display:block;
                "
                src="${verticalUrl}">
            </video>

            <a
                href="${verticalUrl}?download=1"
                download
                style="
                    display:inline-block;
                    margin-top:12px;
                    padding:12px 22px;
                    border-radius:8px;
                    background:linear-gradient(90deg,#a78bfa,#42d8e8);
                    color:#10101a;
                    font-weight:700;
                    text-decoration:none;
                "
            >
                Download Vertical Video
            </a>
        </div>

        <p style="
            margin-top:25px;
            color:#4ee5b0;
            font-weight:600;
        ">
            ✓ Your videos are ready!
        </p>
    `;

    if (processNote) {
        processNote.textContent =
            "✓ Your video has been processed successfully!";

        processNote.style.color = "#4ee5b0";
    }
}


// =====================================
// RUN AI PROCESSING
// =====================================

if (processButton) {
    processButton.addEventListener("click", async () => {
        if (!uploadedVideo || isProcessing || isUploading) return;

        isProcessing = true;

        let mode = "auto";
        let profile = "balanced";

        const framingElement = document.getElementById("framingMode");
        const profileElement = document.getElementById("processingProfile");

        if (framingElement) mode = framingElement.value;
        if (profileElement) profile = profileElement.value;

        const settings = {
            filename: uploadedVideo.filename,
            framingMode: mode,
            processingProfile: profile,
            aspectRatio: "9:16"
        };

        sessionStorage.setItem(
            "smartframeSettings",
            JSON.stringify(settings)
        );

        setProcessButton(true, "Processing your video...");

        if (processNote) {
            processNote.textContent =
                "AI processing is running. Please keep this page open.";
            processNote.style.color = "#a78bfa";
        }

        showProcessing();

        try {
            const response = await fetch("/api/process", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    filename: uploadedVideo.filename
                })
            });

            let result;

            try {
                result = await response.json();
            } catch {
                throw new Error("The server returned an invalid response.");
            }

            if (!response.ok || !result.success) {
                throw new Error(
                    result.message || "Video processing failed."
                );
            }

            if (!result.overlay_url || !result.vertical_url) {
                throw new Error("One or more output video URLs are missing.");
            }

            displayResults(result);

        } catch (error) {
            outputSection.style.display = "block";
            outputSection.innerHTML = "";

            const heading = document.createElement("h2");
            heading.textContent = "Processing failed";
            heading.style.color = "#ff7777";

            const message = document.createElement("p");
            message.textContent = error.message;

            const help = document.createElement("p");
            help.textContent =
                "Check the Flask terminal for more information.";
            help.style.color = "#aaa";

            outputSection.append(heading, message, help);

            if (processNote) {
                processNote.textContent =
                    "AI processing failed. Please try again.";
                processNote.style.color = "#ff7777";
            }

        } finally {
            isProcessing = false;

            setProcessButton(
                !uploadedVideo,
                "Continue to AI Analysis"
            );
        }
    });
}


// =====================================
// INITIAL STATE
// =====================================

setProcessButton(true, "Continue to AI Analysis");

console.log("SmartFrame AI Studio loaded successfully.");
