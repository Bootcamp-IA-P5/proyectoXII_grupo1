from PIL import Image
import os

input_dir = "data/raw"
output_dir = "data/converted"

os.makedirs(output_dir, exist_ok=True)

for file in os.listdir(input_dir):
    if file.lower().endswith((".webp", ".png", ".jpg", ".jpeg")):
        img = Image.open(os.path.join(input_dir, file)).convert("RGB")
        img.save(
            os.path.join(output_dir, file.split(".")[0] + ".jpg"),
            "JPEG",
            quality=95
        )
        print(f"Converted {file} to JPEG format.")
        img.close()                                             