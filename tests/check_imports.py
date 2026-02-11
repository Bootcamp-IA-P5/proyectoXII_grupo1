import sys
print("Starting...")
try:
    import cv2
    print("cv2 imported")
    from ultralytics import YOLO
    print("YOLO imported")
except Exception as e:
    print(f"Error: {e}")
