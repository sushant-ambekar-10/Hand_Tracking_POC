import cv2
import sys
import config
from hand_tracker import HandTracker


def initialize_camera():
    camera = cv2.VideoCapture(config.CAMERA_INDEX, cv2.CAP_DSHOW)
    
    if not camera.isOpened():
        print("Error: Cannot access camera")
        print("\nTroubleshooting steps:")
        print("1. Check Device Manager for camera status")
        print("2. Verify camera permissions in Windows Privacy settings")
        print("3. Close other applications using the camera (Zoom, Teams, etc.)")
        print("4. Run test_camera.py first")
        sys.exit(1)
    
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
    
    for _ in range(5):
        camera.read()
    
    return camera


def handle_keyboard_input(frame_counter, annotated_frame):
    key = cv2.waitKey(1) & 0xFF
    
    if key == ord('q'):
        return 'quit'
    elif key == ord('s'):
        filename = f"frames/hand_tracking_frame_{frame_counter}.jpg"
        cv2.imwrite(filename, annotated_frame)
        return 'saved'
    
    return 'continue'


def display_startup_message():
    print("=" * 70)
    print("HAND TRACKING PROOF OF CONCEPT")
    print("Classical Computer Vision System")
    print("=" * 70)
    print("\nInitializing...")
    print("Controls:")
    print("  Q - Quit application")
    print("  S - Save current frame")
    print("-" * 70)


def main():
    display_startup_message()
    
    camera = initialize_camera()
    tracker = HandTracker(config)
    
    frame_counter = 0
    
    while True:
        frame_available, frame_data = camera.read()
        
        if not frame_available:
            print("Error: Cannot read frame")
            break
        
        frame_counter += 1
        
        processed_frame, success = tracker.process_frame(frame_data)
        
        cv2.imshow("Hand Tracking System", processed_frame)
        
        keyboard_action = handle_keyboard_input(frame_counter, processed_frame)
        
        if keyboard_action == 'quit':
            print("\nShutting down application...")
            break
        elif keyboard_action == 'saved':
            print(f"Frame saved: {frame_counter}")
        
        if frame_counter % 60 == 0:
            print(f"Frames: {frame_counter} | State: {tracker.current_state} | "
                  f"Distance: {tracker.current_distance:.0f}px | "
                  f"Fingers: {tracker.finger_count} | FPS: {tracker.current_fps:.1f}")
    
    camera.release()
    cv2.destroyAllWindows()
    print(f"Total frames processed: {frame_counter}")
    print("Application closed successfully")


if __name__ == "__main__":
    main()
