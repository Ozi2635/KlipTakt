# Bundled Models

## `face_detection_yunet_2023mar.onnx`

- **Source:** [OpenCV Zoo — `face_detection_yunet`](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
- **License:** MIT License
- **Size:** ~232 KB
- **Purpose:** Lightweight CPU-only ONNX face detector used by `core/smart_reframe.py` (`cv2.FaceDetectorYN`) for Podcast speaker tracking and Hybrid Split Facecam reframing with zero GPU VRAM usage.

Bundling this compact model directly in the repository ensures Smart Reframing works offline immediately after cloning, without falling back to the legacy Haar Cascade detector.
