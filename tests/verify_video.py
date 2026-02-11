import cv2
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from src.inference.predict import process_video, get_model, get_class_names

def create_dummy_video(filename="tests/test_video.mp4", duration=2, fps=30):
    height, width = 480, 640
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Use mp4v for generation
    out = cv2.VideoWriter(filename, fourcc, fps, (width, height))
    
    for i in range(duration * fps):
        # Create a black frame
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Draw a moving rectangle
        x = int((i / (duration * fps)) * (width - 100))
        cv2.rectangle(frame, (x, 200), (x + 100, 300), (0, 255, 0), -1)
        
        out.write(frame)
    
    out.release()
    print(f"Created dummy video: {filename}")
    return filename

def test_video_processing():
    video_path = create_dummy_video()
    
    print("Loading model...")
    try:
        model = get_model("models/best.pt")
        class_names = get_class_names(model)
        print(f"Model loaded. Classes: {class_names}")
        
        print("Processing video...")
        stats = process_video(model, video_path, class_names=class_names)
        
        print("Stats received:")
        print(stats)
        
        if Path(stats["output_video"]).exists():
            print("✅ Output video generated successfully.")
            # Verify stats keys
            expected_keys = ["total_frames", "frames_with_detection", "total_detections", 
                             "total_time_seconds", "detection_time_seconds", "percentage", "output_video"]
            if all(k in stats for k in expected_keys):
                print("✅ Stats keys verified.")
            else:
                print("❌ Stats keys missing.")
        else:
            print("❌ Output video not found.")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_video_processing()
