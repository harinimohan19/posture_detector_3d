# Real-time Pose Detector

## Overview
Real-time pose detector that uses Mediapipe Pose keypoints and geometric angle analysis to detect good vs bad posture from a webcam feed. The posture is deteted based on the side angle. It provides live visual feedback, tracks posture duration, and saves the annotated output as a video.

## Features
- Real-time webcam posture detection
- Human pose estimation using MediaPipe Pose
- Neck and torso angle calculation
- Good vs Bad posture classification
- Tracks posture duration over time
- Blinking warning for prolonged bad posture (2 mins)
- Annotated output video saved locally
- Live visualization with OpenCV

## Commands to detect poture in real-time
- Clone the repository
```
git clone https://github.com/harinimohan19/posture_detector_3d.git
cd posture_detector_3d
```
- Create virtual environment and activate it
```
python -m venv my_env
.\my_env\Scripts\activate 
```

- Install the required packages
```
pip install -r .\requirements.txt
```

- Run the command
```
python '.\posture_detector.py'
```
Press 'q' to exit the real-time detection. The annotated video output saved as 'output.mp4'.
**Note:** This system is designed for side-view posture detection. For best results, ensure the upper body (head to hip) is clearly visible to the camera.