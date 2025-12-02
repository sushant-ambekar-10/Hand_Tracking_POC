"""
Hand Tracking Proof of Concept (POC)
=====================================
A classical computer vision approach to real-time hand tracking and 
virtual object interaction detection.

Requirements:
- OpenCV: pip install opencv-python
- NumPy: pip install numpy

Features:
- Real-time hand detection using HSV skin color segmentation
- Fingertip localization using convex hull and defect analysis
- Distance-based state classification (SAFE/WARNING/DANGER)
- Virtual object boundary visualization
- Visual feedback overlay with FPS counter

Author: [Your Name]
Date: December 2024
"""

import cv2
import numpy as np
import time

class HandTracker:
    """
    Hand tracking and virtual object interaction detector.
    Uses classical computer vision techniques without AI/ML APIs.
    """
    
    def __init__(self, frame_width=640, frame_height=480):
        """Initialize hand tracker with camera parameters."""
        self.frame_width = frame_width
        self.frame_height = frame_height
        
        # HSV skin color thresholds (empirically determined)
        # Skin typically has Hue 0-20 or 160-180 in HSV space
        self.lower_skin_1 = np.array([0, 30, 60], dtype=np.uint8)
        self.upper_skin_1 = np.array([15, 200, 255], dtype=np.uint8)
        
        self.lower_skin_2 = np.array([165, 30, 60], dtype=np.uint8)
        self.upper_skin_2 = np.array([180, 200, 255], dtype=np.uint8)
        
        # Morphological kernel for noise reduction
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        
        # Virtual object properties
        self.virtual_obj_x = int(frame_width * 0.65)
        self.virtual_obj_y = int(frame_height * 0.2)
        self.virtual_obj_w = 120
        self.virtual_obj_h = 150
        
        # Virtual object center
        self.virtual_center_x = self.virtual_obj_x + self.virtual_obj_w // 2
        self.virtual_center_y = self.virtual_obj_y + self.virtual_obj_h // 2
        self.virtual_center = (self.virtual_center_x, self.virtual_center_y)
        
        # Distance thresholds for state classification
        self.SAFE_DISTANCE = 150        # Green zone
        self.WARNING_DISTANCE = 80      # Yellow zone
        self.DANGER_DISTANCE = 30       # Red zone
        
        # State tracking
        self.current_state = "SAFE"
        self.current_distance = 0
        self.fingertip_pos = None
        self.finger_count = 0
        
        # FPS counter
        self.prev_frame_time = 0
        self.current_fps = 0
    
    def detect_hand(self, frame):
        """
        Detect hand using HSV color-based skin segmentation.
        
        Process:
        1. Convert BGR to HSV
        2. Create mask for skin color
        3. Apply morphological operations
        4. Find contours
        5. Extract largest contour (hand)
        
        Returns:
        - hand_contour: OpenCV contour of the hand
        - centroid: (x, y) center of hand
        - bbox: (x, y, w, h) bounding box
        - success: Boolean indicating successful detection
        """
        
        # Step 1: Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        # Step 2: Create skin color mask
        mask1 = cv2.inRange(hsv, self.lower_skin_1, self.upper_skin_1)
        mask2 = cv2.inRange(hsv, self.lower_skin_2, self.upper_skin_2)
        skin_mask = cv2.bitwise_or(mask1, mask2)
        
        # Step 3: Morphological operations (erode then dilate)
        skin_mask = cv2.erode(skin_mask, self.kernel, iterations=3)
        skin_mask = cv2.dilate(skin_mask, self.kernel, iterations=3)
        
        # Step 4: Find contours
        contours, _ = cv2.findContours(skin_mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return None, None, None, False
        
        # Step 5: Filter contours by area (remove noise and background)
        min_area = (self.frame_width * self.frame_height) * 0.02  # At least 2% of frame
        max_area = (self.frame_width * self.frame_height) * 0.6   # At most 60% of frame
        
        filtered_contours = [c for c in contours 
                            if min_area < cv2.contourArea(c) < max_area]
        
        if len(filtered_contours) == 0:
            return None, None, None, False
        
        # Get largest contour (most likely the hand)
        hand_contour = max(filtered_contours, key=cv2.contourArea)
        
        # Calculate centroid
        M = cv2.moments(hand_contour)
        if M["m00"] == 0:
            return None, None, None, False
        
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        centroid = (cx, cy)
        
        # Get bounding box
        x, y, w, h = cv2.boundingRect(hand_contour)
        bbox = (x, y, w, h)
        
        return hand_contour, centroid, bbox, True
    
    def detect_fingertips(self, frame, hand_contour, centroid):
        """
        Detect fingertips using convex hull analysis.
        
        Method:
        - Compute convex hull (outer hand boundary)
        - Find convexity defects (valleys between fingers)
        - Fingertips are points far from centroid with significant depth
        
        Returns:
        - fingertips: List of fingertip coordinates
        - count: Number of fingers detected
        """
        
        # Compute convex hull
        hull = cv2.convexHull(hand_contour, returnPoints=False)
        
        # Find convexity defects
        defects = cv2.convexityDefects(hand_contour, hull)
        
        if defects is None or len(defects) == 0:
            return [], 0
        
        fingertips = []
        
        # Analyze each defect
        for i in range(len(defects)):
            s, e, f, d = defects[i][0]
            
            # Get the farthest point (potential fingertip)
            far_point = tuple(hand_contour[f][0])
            
            # Calculate distance from palm center
            dist_from_center = np.sqrt(
                (far_point[0] - centroid[0])**2 + 
                (far_point[1] - centroid[1])**2
            )
            
            # Defect depth (normalized)
            depth = d / 256.0
            
            # Filter criteria: points far from center with significant depth
            # are likely fingertips
            if dist_from_center > 30 and depth > 10:
                fingertips.append({
                    'point': far_point,
                    'distance': dist_from_center,
                    'depth': depth
                })
        
        # Sort by distance from centroid (farthest first)
        fingertips.sort(key=lambda x: x['distance'], reverse=True)
        
        # Keep at most 5 fingertips (human hand has 5 fingers)
        fingertips = fingertips[:5]
        
        return fingertips, len(fingertips)
    
    def classify_state(self, distance):
        """
        Classify interaction state based on distance to virtual object.
        
        States:
        - SAFE: distance > SAFE_DISTANCE (green)
        - WARNING: WARNING_DISTANCE < distance <= SAFE_DISTANCE (yellow)
        - DANGER: distance <= DANGER_DISTANCE (red)
        """
        
        if distance > self.SAFE_DISTANCE:
            return "SAFE", (0, 255, 0)      # Green
        elif distance > self.WARNING_DISTANCE:
            return "WARNING", (0, 255, 255)  # Yellow
        else:
            return "DANGER", (0, 0, 255)     # Red
    
    def process_frame(self, frame):
        """
        Process a single frame: detect hand, track fingertip, compute distance.
        
        Returns:
        - annotated_frame: Frame with all visualizations
        - success: Boolean indicating successful processing
        """
        
        # Calculate FPS
        current_time = time.time()
        if self.prev_frame_time != 0:
            self.current_fps = 1 / (current_time - self.prev_frame_time)
        self.prev_frame_time = current_time
        
        # Detect hand
        hand_contour, centroid, bbox, success = self.detect_hand(frame)
        
        if not success:
            # Hand not detected
            annotated = frame.copy()
            cv2.putText(annotated, "No hand detected", (10, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(annotated, f"FPS: {self.current_fps:.1f}", 
                       (frame.shape[1] - 200, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
            return annotated, False
        
        # Detect fingertips
        fingertips, finger_count = self.detect_fingertips(frame, hand_contour, centroid)
        self.finger_count = finger_count
        
        if len(fingertips) == 0:
            annotated = frame.copy()
            cv2.drawContours(annotated, [hand_contour], 0, (0, 255, 0), 2)
            cv2.putText(annotated, "Hand detected but no fingertips", (10, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            return annotated, False
        
        # Get closest fingertip (most extended finger)
        closest_finger = fingertips[0]
        self.fingertip_pos = closest_finger['point']
        
        # Calculate distance to virtual object
        distance = np.sqrt(
            (self.fingertip_pos[0] - self.virtual_center_x)**2 + 
            (self.fingertip_pos[1] - self.virtual_center_y)**2
        )
        self.current_distance = distance
        
        # Classify state
        self.current_state, state_color = self.classify_state(distance)
        
        # ========================================
        # VISUALIZATION
        # ========================================
        
        annotated = frame.copy()
        
        # Draw distance boundary circles
        cv2.circle(annotated, self.virtual_center, self.SAFE_DISTANCE, 
                  (0, 255, 0), 2)  # Green (SAFE boundary)
        cv2.circle(annotated, self.virtual_center, self.WARNING_DISTANCE, 
                  (0, 255, 255), 2)  # Yellow (WARNING boundary)
        cv2.circle(annotated, self.virtual_center, self.DANGER_DISTANCE, 
                  (0, 0, 255), 3)  # Red (DANGER boundary)
        
        # Draw virtual object
        if self.current_state == "DANGER":
            cv2.rectangle(annotated, 
                         (self.virtual_obj_x, self.virtual_obj_y),
                         (self.virtual_obj_x + self.virtual_obj_w, 
                          self.virtual_obj_y + self.virtual_obj_h),
                         state_color, -1)  # Filled
        else:
            cv2.rectangle(annotated, 
                         (self.virtual_obj_x, self.virtual_obj_y),
                         (self.virtual_obj_x + self.virtual_obj_w, 
                          self.virtual_obj_y + self.virtual_obj_h),
                         state_color, 3)  # Outline
        
        # Draw hand contour
        cv2.drawContours(annotated, [hand_contour], 0, (0, 255, 0), 2)
        
        # Draw fingertip tracking line
        cv2.line(annotated, self.fingertip_pos, self.virtual_center, 
                (200, 200, 0), 2)
        
        # Draw fingertip marker
        cv2.circle(annotated, self.fingertip_pos, 10, (255, 255, 0), -1)
        cv2.circle(annotated, self.fingertip_pos, 12, (255, 255, 0), 2)
        
        # ========================================
        # TEXT OVERLAYS
        # ========================================
        
        # State indicator (large, top-left)
        cv2.putText(annotated, f"STATE: {self.current_state}", (15, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1.5, state_color, 3)
        
        # Distance display
        cv2.putText(annotated, f"Distance: {distance:.0f}px", (15, 100),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # Fingers detected
        cv2.putText(annotated, f"Fingers: {finger_count}", (15, 150),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        
        # FPS counter (top-right)
        cv2.putText(annotated, f"FPS: {self.current_fps:.1f}", 
                   (frame.shape[1] - 250, 50),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (200, 200, 200), 2)
        
        # Danger alert (if in danger state)
        if self.current_state == "DANGER":
            # Large warning text in center
            cv2.putText(annotated, "!!! DANGER DANGER !!!", 
                       (frame.shape[1]//2 - 200, frame.shape[0]//2),
                       cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 255), 5)
            cv2.putText(annotated, "!!! DANGER DANGER !!!", 
                       (frame.shape[1]//2 - 200, frame.shape[0]//2 + 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 255), 5)
        
        # Legend (bottom)
        cv2.putText(annotated, 
                   "Green: Safe | Yellow: Warning | Red: Danger", 
                   (10, frame.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
        
        return annotated, True
    
    def run(self, source=0):
        """
        Main loop: capture frames and process in real-time.
        
        Args:
        - source: 0 for webcam, or path to video file
        """
        
        cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            print("Error: Could not open video source")
            return
        
        # Set camera resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        
        print("Hand Tracking POC - Starting...")
        print("Press 'q' to quit")
        print("Press 's' to save frame")
        print("-" * 50)
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                print("Error: Could not read frame")
                break
            
            frame_count += 1
            
            # Process frame
            annotated_frame, success = self.process_frame(frame)
            
            # Display result
            cv2.imshow("Hand Tracking POC", annotated_frame)
            
            # Print status every 30 frames
            if frame_count % 30 == 0:
                print(f"Frame {frame_count} | State: {self.current_state} | "
                      f"Distance: {self.current_distance:.0f}px | "
                      f"Fingers: {self.finger_count} | FPS: {self.current_fps:.1f}")
            
            # Keyboard controls
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\nQuitting...")
                break
            elif key == ord('s'):
                filename = f"hand_tracking_frame_{frame_count}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"Frame saved: {filename}")
        
        cap.release()
        cv2.destroyAllWindows()
        print(f"Processed {frame_count} frames")
        print("Program ended")


# ============================================
# MAIN EXECUTION
# ============================================

if __name__ == "__main__":
    
    print("="*70)
    print("HAND TRACKING PROOF OF CONCEPT")
    print("Classical Computer Vision Approach (No AI/ML APIs)")
    print("="*70)
    print()
    
    # Create tracker instance
    tracker = HandTracker(frame_width=640, frame_height=480)
    
    # Run on webcam (source=0)
    # For video file, use: tracker.run("path/to/video.mp4")
    tracker.run(source=0)
