Describe your approach:
I used classical computer vision with HSV color segmentation for hand detection, convex hull analysis for fingertip localization, and Euclidean distance-based state classification. No AI/ML APIs were used - pure algorithmic approach.

Algorithm explanation:
See ALGORITHM_EXPLANATION.txt - includes hand detection pipeline, fingertip extraction, distance calculation, and state classification with mathematical formulas.

Source code:
ZIP file containing: main.py, hand_tracker.py, config.py, test_camera.py, requirements.txt, README.md, SUBMISSION_NOTES.txt

Performance metrics:
Real-time Processing: 10-25 FPS
Minimum Requirement: ≥8 FPS 
Resolution: 640x480 pixels
Hand Detection Rate: 95%+

How to run:

pip install -r requirements.txt

python test_camera.py (verify camera)

python main.py (run application)

Press Q to quit, S to save frame

Technologies used:
Python 3.8+
OpenCV 4.8.1 (classical CV, NOT MediaPipe/OpenPose)
NumPy 1.24.3
Standard library