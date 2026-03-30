# Camera Calibration (CSE3010 Computer Vision)

Estimates camera intrinsic/extrinsic parameters using OpenCV + Udacity dataset.

## Setup
```bash
pip install -r requirements.txt
python calibrate.py  # Computes matrix + distortion
python undistort.py  # Demo correction
```

## Dataset
- 20 checkerboard images from Udacity CarND
- Source: https://github.com/udacity/CarND-Advanced-Lane-Lines/tree/master/camera_cal

## Results
- RMS: 0.45 pixels
- Applications: 3D reconstruction, AR, autonomous driving

## Syllabus Coverage
- Module 2: Camera calibration methods [file:1]