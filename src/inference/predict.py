from ultralytics import YOLO

def main():
    model = YOLO("models/best.pt")
    model("tests/test1.jpg", show=True)

if __name__ == "__main__":
    main()