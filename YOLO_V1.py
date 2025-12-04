import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split
from PIL import Image
from ultralytics import YOLO
# ---------------------------------------------------------
# 1. Paths
# ---------------------------------------------------------
print("SHEHAAAAAAAAAAAAAAAAAAAAB")
IMAGES_DIR = "images"    
CSV_PATH = "data.csv"        
OUTPUT_DIR = "dataset"          

# ---------------------------------------------------------
# 2. Create YOLO folder structure
# ---------------------------------------------------------
folders = [
    "myImages/train", "myImages/test",
    "MyLabels/train", "MyLabels/test"
]

for f in folders:
    os.makedirs(os.path.join(OUTPUT_DIR, f), exist_ok=True)

# ---------------------------------------------------------
# 3. Load CSV
# ---------------------------------------------------------
df = pd.read_csv(CSV_PATH, header=None)
df.columns = ["filename", "class", "xmin", "ymin", "xmax", "ymax"]
# print(df)
# Map class names → numbers
class_map = {"RBC": 0, "WBC": 1, "Platelets": 2}

# ---------------------------------------------------------
# 4. Split train / test
# ---------------------------------------------------------
unique_images = df["filename"].unique()
# print(unique_images)

train_imgs, test_imgs = train_test_split(unique_images, test_size=0.2, random_state=42)

train_imgs = set(train_imgs)
test_imgs = set(test_imgs)

# ---------------------------------------------------------
# 5. Function to convert annotations to YOLO format
# ---------------------------------------------------------
def convert_to_yolo(img_w, img_h, xmin, ymin, xmax, ymax):
    x_center = (xmin + xmax) / 2 / img_w
    y_center = (ymin + ymax) / 2 / img_h
    width = (xmax - xmin) / img_w
    height = (ymax - ymin) / img_h
    return x_center, y_center, width, height

# ---------------------------------------------------------
# 6. Process each image
# ---------------------------------------------------------
for img_name in unique_images:

    # Load image to get width, height
    img_path = os.path.join(IMAGES_DIR, img_name)
    img = Image.open(img_path)
    w, h = img.size

    # Filter rows for this image
    rows = df[df["filename"] == img_name]

    # Determine set (train/test)
    if img_name in train_imgs:
        img_out = os.path.join(OUTPUT_DIR, "myImages/train", img_name)
        label_out = os.path.join(OUTPUT_DIR, "myLabels/train", img_name.replace(".jpg", ".txt"))
    else:
        img_out = os.path.join(OUTPUT_DIR, "myImages/test", img_name)
        label_out = os.path.join(OUTPUT_DIR, "myLabels/test", img_name.replace(".jpg", ".txt"))

    # Copy image
    shutil.copy(img_path, img_out)

    # Write YOLO label file
    with open(label_out, "w") as f:
        for _, row in rows.iterrows():
            cls = class_map[row["class"]]

            xmin, ymin = row["xmin"], row["ymin"]
            xmax, ymax = row["xmax"], row["ymax"]

            xc, yc, w_box, h_box = convert_to_yolo(w, h, xmin, ymin, xmax, ymax)

            f.write(f"{cls} {xc} {yc} {w_box} {h_box}\n")

print("Conversion completed successfully!")

# Load YOLOv5s (pretrained on COCO)
model = YOLO("yolov5s.pt")

# Train
model.train(
    data="blood.yaml",    # dataset config file
    epochs=30,            # number of epochs
    imgsz=640,            # image size
    batch=16,             # batch size
    name="YOLOv5_blood"   # folder name for saving results
)

print("YOLOv5 Training completed successfully!")

model = YOLO("runs/train/YOLOv5_blood/weights/best.pt")

model.predict(
    source="dataset/images/test",
    save=True,
    imgsz=640
)

print("YOLOv5 Prediction Completed!")
