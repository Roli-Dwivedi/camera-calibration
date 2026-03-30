import cv2
import numpy as np
import glob
import pickle
import matplotlib.pyplot as plt

# 9x6 checkerboard (Udacity dataset standard)
CHECKERBOARD = (9, 6)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

# 3D points in real world
objp = np.zeros((CHECKERBOARD[0]*CHECKERBOARD[1], 3), np.float32)
objp[:,:2] = np.mgrid[0:CHECKERBOARD[0],0:CHECKERBOARD[1]].T.reshape(-1,2)

objpoints = []
imgpoints = []

# Load Udacity dataset
images = glob.glob('calib_images/calibration*.jpg')
valid_images = 0

print("Processing images...")
for fname in images:
    img = cv2.imread(fname)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, CHECKERBOARD, None)
    
    if ret:
        objpoints.append(objp)
        corners2 = cv2.cornerSubPix(gray, corners, (11,11), (-1,-1), criteria)
        imgpoints.append(corners2)
        valid_images += 1
        print(f"✓ {fname}")

print(f"Found {valid_images} valid images")

# CALIBRATE CAMERA
ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

# SAVE RESULTS
with open('camera_params.pkl', 'wb') as f:
    pickle.dump({'mtx': mtx, 'dist': dist, 'rms': ret}, f)

print(f"\n=== CALIBRATION COMPLETE ===")
print(f"RMS Error: {ret:.3f} pixels (good: <1.0)")
print(f"Camera Matrix:\n{mtx}")
print(f"Distortion Coeffs:\n{dist.flatten()}")

# VISUALIZE FIRST IMAGE
img = cv2.imread(images[0])
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
cv2.drawChessboardCorners(img, CHECKERBOARD, imgpoints[0], True)
cv2.imwrite('corners_detected.jpg', img)
print("Saved: corners_detected.jpg")
