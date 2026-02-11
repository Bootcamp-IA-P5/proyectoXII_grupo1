import os
import shutil
import random

raw_dir = "data/converted/"
img_train = "data/dataset/images/train"
img_val = "data/dataset/images/val"
lbl_train = "data/dataset/labels/train"
lbl_val = "data/dataset/labels/val"

os.makedirs(img_train, exist_ok=True)
os.makedirs(img_val, exist_ok=True)
os.makedirs(lbl_train, exist_ok=True)
os.makedirs(lbl_val, exist_ok=True)

images = [f for f in os.listdir(raw_dir) if f.endswith(".jpg")]
random.shuffle(images)

split = int(0.8 * len(images))
train_imgs = images[:split]
val_imgs = images[split:]

def move(files, img_dest, lbl_dest):
    for img in files:
        shutil.copy(os.path.join(raw_dir, img), img_dest)
        label = img.replace(".jpg", ".txt")
        shutil.copy(os.path.join(raw_dir, label), lbl_dest)

move(train_imgs, img_train, lbl_train)
move(val_imgs, img_val, lbl_val)

print("Dataset dividido correctamente")
