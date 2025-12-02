import cv2
import numpy as np
import time


class HandTracker:
    
    def __init__(self, config):
        self.config = config
        self.frame_width = config.FRAME_WIDTH
        self.frame_height = config.FRAME_HEIGHT
        
        self.lower_skin_1 = np.array(config.LOWER_HUE_RANGE_1, dtype=np.uint8)
        self.upper_skin_1 = np.array(config.UPPER_HUE_RANGE_1, dtype=np.uint8)
        self.lower_skin_2 = np.array(config.LOWER_HUE_RANGE_2, dtype=np.uint8)
        self.upper_skin_2 = np.array(config.UPPER_HUE_RANGE_2, dtype=np.uint8)
        
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, 
            (config.KERNEL_SIZE, config.KERNEL_SIZE)
        )
        
        self.setup_virtual_object()
        
        self.current_state = "SAFE"
        self.current_distance = 0
        self.fingertip_position = None
        self.finger_count = 0
        self.previous_frame_time = 0
        self.current_fps = 0
    
    def setup_virtual_object(self):
        obj_x = int(self.frame_width * self.config.VIRTUAL_OBJ_X_PERCENT)
        obj_y = int(self.frame_height * self.config.VIRTUAL_OBJ_Y_PERCENT)
        obj_width = self.config.VIRTUAL_OBJ_WIDTH
        obj_height = self.config.VIRTUAL_OBJ_HEIGHT
        
        self.virtual_object_bounds = (obj_x, obj_y, obj_width, obj_height)
        self.virtual_center_x = obj_x + obj_width // 2
        self.virtual_center_y = obj_y + obj_height // 2
        self.virtual_center = (self.virtual_center_x, self.virtual_center_y)
    
    def detect_hand_region(self, frame):
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        
        mask_first_range = cv2.inRange(
            hsv_frame, 
            self.lower_skin_1, 
            self.upper_skin_1
        )
        mask_second_range = cv2.inRange(
            hsv_frame, 
            self.lower_skin_2, 
            self.upper_skin_2
        )
        combined_mask = cv2.bitwise_or(mask_first_range, mask_second_range)
        
        combined_mask = cv2.erode(
            combined_mask, 
            self.kernel, 
            iterations=3
        )
        combined_mask = cv2.dilate(
            combined_mask, 
            self.kernel, 
            iterations=3
        )
        
        contours, _ = cv2.findContours(
            combined_mask, 
            cv2.RETR_TREE, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        if len(contours) == 0:
            return None, None, None, False
        
        min_area_threshold = (self.frame_width * self.frame_height) * self.config.MIN_HAND_AREA_PERCENT
        max_area_threshold = (self.frame_width * self.frame_height) * self.config.MAX_HAND_AREA_PERCENT
        
        valid_contours = [
            contour for contour in contours 
            if min_area_threshold < cv2.contourArea(contour) < max_area_threshold
        ]
        
        if len(valid_contours) == 0:
            return None, None, None, False
        
        hand_contour = max(valid_contours, key=cv2.contourArea)
        
        moments = cv2.moments(hand_contour)
        if moments["m00"] == 0:
            return None, None, None, False
        
        centroid_x = int(moments["m10"] / moments["m00"])
        centroid_y = int(moments["m01"] / moments["m00"])
        centroid = (centroid_x, centroid_y)
        
        x, y, w, h = cv2.boundingRect(hand_contour)
        bounding_box = (x, y, w, h)
        
        return hand_contour, centroid, bounding_box, True
    
    def extract_fingertips(self, hand_contour, centroid):
        convex_hull = cv2.convexHull(hand_contour, returnPoints=False)
        convexity_defects = cv2.convexityDefects(hand_contour, convex_hull)
        
        if convexity_defects is None or len(convexity_defects) == 0:
            return [], 0
        
        fingertip_list = []
        
        for defect_index in range(len(convexity_defects)):
            start_idx, end_idx, farthest_idx, depth_value = convexity_defects[defect_index][0]
            
            farthest_point = tuple(hand_contour[farthest_idx][0])
            
            distance_from_palm = np.sqrt(
                (farthest_point[0] - centroid[0]) ** 2 + 
                (farthest_point[1] - centroid[1]) ** 2
            )
            
            normalized_depth = depth_value / 256.0
            
            if (distance_from_palm > self.config.MINIMUM_DISTANCE_FROM_CENTER and 
                normalized_depth > self.config.MINIMUM_DEFECT_DEPTH):
                
                fingertip_list.append({
                    'position': farthest_point,
                    'distance_from_center': distance_from_palm,
                    'depth': normalized_depth
                })
        
        fingertip_list.sort(key=lambda x: x['distance_from_center'], reverse=True)
        fingertip_list = fingertip_list[:self.config.MAXIMUM_FINGERS]
        
        return fingertip_list, len(fingertip_list)
    
    def determine_interaction_state(self, distance):
        if distance > self.config.SAFE_DISTANCE:
            return "SAFE", (0, 255, 0)
        elif distance > self.config.WARNING_DISTANCE:
            return "WARNING", (0, 255, 255)
        else:
            return "DANGER", (0, 0, 255)
    
    def calculate_fps(self):
        current_time = time.time()
        if self.previous_frame_time != 0:
            self.current_fps = 1 / (current_time - self.previous_frame_time)
        self.previous_frame_time = current_time
    
    def draw_safety_boundaries(self, frame, state_color):
        cv2.circle(
            frame, 
            self.virtual_center, 
            self.config.SAFE_DISTANCE, 
            (0, 255, 0), 
            2
        )
        cv2.circle(
            frame, 
            self.virtual_center, 
            self.config.WARNING_DISTANCE, 
            (0, 255, 255), 
            2
        )
        cv2.circle(
            frame, 
            self.virtual_center, 
            self.config.DANGER_DISTANCE, 
            (0, 0, 255), 
            3
        )
    
    def draw_virtual_object(self, frame, state_color):
        obj_x, obj_y, obj_w, obj_h = self.virtual_object_bounds
        
        if self.current_state == "DANGER":
            cv2.rectangle(
                frame, 
                (obj_x, obj_y),
                (obj_x + obj_w, obj_y + obj_h),
                state_color, 
                -1
            )
        else:
            cv2.rectangle(
                frame, 
                (obj_x, obj_y),
                (obj_x + obj_w, obj_y + obj_h),
                state_color, 
                3
            )
    
    def draw_hand_visualization(self, frame, hand_contour, fingertip):
        cv2.drawContours(frame, [hand_contour], 0, (0, 255, 0), 2)
        cv2.line(frame, fingertip, self.virtual_center, (200, 200, 0), 2)
        cv2.circle(frame, fingertip, 10, (255, 255, 0), -1)
        cv2.circle(frame, fingertip, 12, (255, 255, 0), 2)
    
    def add_status_text(self, frame, state_color):
        cv2.putText(
            frame, 
            f"STATE: {self.current_state}", 
            (15, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 
            1.5, 
            state_color, 
            3
        )
        
        cv2.putText(
            frame, 
            f"Distance: {self.current_distance:.0f}px", 
            (15, 100),
            cv2.FONT_HERSHEY_SIMPLEX, 
            1, 
            (255, 255, 255), 
            2
        )
        
        cv2.putText(
            frame, 
            f"Fingers: {self.finger_count}", 
            (15, 150),
            cv2.FONT_HERSHEY_SIMPLEX, 
            1, 
            (255, 255, 255), 
            2
        )
        
        cv2.putText(
            frame, 
            f"FPS: {self.current_fps:.1f}", 
            (frame.shape[1] - 250, 50),
            cv2.FONT_HERSHEY_SIMPLEX, 
            1, 
            (200, 200, 200), 
            2
        )
        
        if self.current_state == "DANGER":
            cv2.putText(
                frame, 
                "!!! DANGER DANGER !!!", 
                (frame.shape[1]//2 - 200, frame.shape[0]//2),
                cv2.FONT_HERSHEY_SIMPLEX, 
                2.5, 
                (0, 0, 255), 
                5
            )
            cv2.putText(
                frame, 
                "!!! DANGER DANGER !!!", 
                (frame.shape[1]//2 - 200, frame.shape[0]//2 + 50),
                cv2.FONT_HERSHEY_SIMPLEX, 
                2.5, 
                (0, 0, 255), 
                5
            )
        
        cv2.putText(
            frame, 
            "Green: Safe | Yellow: Warning | Red: Danger", 
            (10, frame.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX, 
            0.7, 
            (200, 200, 200), 
            1
        )
    
    def process_frame(self, frame):
        self.calculate_fps()
        
        hand_contour, centroid, bbox, detection_successful = self.detect_hand_region(frame)
        
        if not detection_successful:
            output_frame = frame.copy()
            cv2.putText(
                output_frame, 
                "No hand detected", 
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, 
                (0, 0, 255), 
                2
            )
            cv2.putText(
                output_frame, 
                f"FPS: {self.current_fps:.1f}", 
                (output_frame.shape[1] - 200, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.9, 
                (200, 200, 200), 
                2
            )
            return output_frame, False
        
        fingertips, finger_count = self.extract_fingertips(hand_contour, centroid)
        self.finger_count = finger_count
        
        if len(fingertips) == 0:
            output_frame = frame.copy()
            cv2.drawContours(output_frame, [hand_contour], 0, (0, 255, 0), 2)
            cv2.putText(
                output_frame, 
                "Hand detected but no fingertips", 
                (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 
                1, 
                (0, 255, 255), 
                2
            )
            return output_frame, False
        
        primary_fingertip = fingertips[0]
        self.fingertip_position = primary_fingertip['position']
        
        distance_to_object = np.sqrt(
            (self.fingertip_position[0] - self.virtual_center_x) ** 2 + 
            (self.fingertip_position[1] - self.virtual_center_y) ** 2
        )
        self.current_distance = distance_to_object
        
        self.current_state, state_color = self.determine_interaction_state(distance_to_object)
        
        output_frame = frame.copy()
        
        self.draw_safety_boundaries(output_frame, state_color)
        self.draw_virtual_object(output_frame, state_color)
        self.draw_hand_visualization(output_frame, hand_contour, self.fingertip_position)
        self.add_status_text(output_frame, state_color)
        
        return output_frame, True
