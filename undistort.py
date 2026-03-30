import cv2
import pickle
import numpy as np

# Load calibration
with open('camera_params.pkl', 'rb') as f:
    params = pickle.load(f)
    mtx, dist = params['mtx'], params['dist']

# Test on first image
img = cv2.imread('calib_images/calibration1.jpg')
h, w = img.shape[:2]

# Get optimal camera matrix
newcameramtx, roi = cv2.getOptimalNewCameraMatrix(mtx, dist, (w,h), 1, (w,h))

# Undistort
undistorted = cv2.undistort(img, mtx, dist, None, newcameramtx)

# Save results
cv2.imwrite('original.jpg', img)
cv2.imwrite('undistorted.jpg', undistorted)

print("✓ original.jpg - Before calibration")
print("✓ undistorted.jpg - After calibration")
print("Compare: Straight lines in undistorted image = SUCCESS")
