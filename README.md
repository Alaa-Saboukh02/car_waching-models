# Car Wash Vehicle Detection System

A computer-vision system that detects vehicles in car-wash surveillance videos using a YOLO-based object-detection model. The system processes video frame by frame, applies detection filtering to reduce false positives, and generates an annotated output video with bounding boxes and confidence scores.

## Overview

This project was developed to support car-wash monitoring and operational analysis. It uses a trained YOLO model to detect vehicles in surveillance footage, then applies several filtering rules to improve the quality of detections.

The system can be extended to support vehicle counting, entry/exit monitoring, queue management, and real-time alerts in car-wash facilities.

## Key Features

- Detects vehicles in car-wash surveillance videos using YOLO.
- Processes video frame by frame using OpenCV.
- Applies confidence thresholding to keep high-quality detections.
- Filters detections based on bounding-box size and aspect ratio.
- Removes detections located in low-relevance areas of the frame.
- Uses HSV color analysis to reduce false detections.
- Draws bounding boxes and confidence scores on detected vehicles.
- Saves the final annotated video in MP4 format.
- Supports high-resolution video processing.

## How It Works

1. The input video is loaded and prepared for analysis.
2. Each frame is passed to the trained YOLO model.
3. The model returns detected objects with bounding boxes and confidence scores.
4. The system filters detections using size, position, aspect ratio, and color-based checks.
5. Valid detections are drawn on the frame.
6. The annotated frames are saved as a final output video.

## Detection Filtering

To improve detection quality, the system applies the following filters:

- **Confidence threshold:** Removes low-confidence predictions.
- **Bounding-box area:** Removes very small detections that are likely noise.
- **Aspect ratio:** Removes unrealistic bounding-box shapes.
- **Ground-area filter:** Ignores detections near the bottom of the frame.
- **Color-based filtering:** Analyzes the detected region in HSV color space to reduce false positives.

## Technologies Used

- Python
- Ultralytics YOLO
- OpenCV
- NumPy
- Google Colab
- FFmpeg
- PyTorch

## Project Structure

```text
car-wash-vehicle-detection/
│
├── car_wash_detection.ipynb
├── best.pt
├── input_video.mp4
├── output.mp4
├── detected.mp4
└── README.md
```

## How to Run

### 1. Install requirements

```bash
pip install ultralytics opencv-python
```

### 2. Run detection on a video

```python
from ultralytics import YOLO

model = YOLO("best.pt")

results = model.predict(
    source="input_video.mp4",
    conf=0.6,
    iou=0.3,
    imgsz=1280,
    save=True,
    save_txt=True,
    save_conf=True
)
```

### 3. Run the notebook

Open `car_wash_detection.ipynb` in Google Colab and run the cells in order. Make sure to update the video path and model path according to your Google Drive structure.

## Example Output

The system produces an annotated video where each detected vehicle is surrounded by a bounding box and labeled with its confidence score:

```text
Car Wash: 0.87
```

## Possible Improvements

- Add vehicle tracking using DeepSORT or ByteTrack.
- Implement automatic vehicle counting.
- Detect vehicle entry and exit events.
- Add real-time camera streaming support.
- Deploy the model using FastAPI or Docker.
- Add a dashboard for monitoring vehicle activity.

## Disclaimer

This project is intended for educational and research purposes. Detection results may vary depending on camera quality, lighting conditions, and the training dataset.
