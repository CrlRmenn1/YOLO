# Banana Leaf Disease Classifier (YOLO + Gradio)

Fast and lightweight image classifier for Monday presentation.

## 1) Project Folders (Already Created)

The project now includes these working folders:

- data/BananaLSD/train/Healthy
- data/BananaLSD/train/Sigatoka
- data/BananaLSD/train/Cordana
- data/BananaLSD/train/Pestaliopsis
- data/BananaLSD/val/Healthy
- data/BananaLSD/val/Sigatoka
- data/BananaLSD/val/Cordana
- data/BananaLSD/val/Pestaliopsis
- uploads (put test images here for quick scanning)
- models/exports (ONNX/OpenVINO copies land here)

## 2) Dataset Layout

Put your images into this exact structure:

BananaLSD/
- train/
  - Healthy/
  - Sigatoka/
  - Cordana/
  - Pestaliopsis/
- val/
  - Healthy/
  - Sigatoka/
  - Cordana/
  - Pestaliopsis/

Each class folder should contain .jpg/.jpeg/.png images.

## 3) Install

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

## 4) Train (Fast Baseline)

python train.py --model yolov8n-cls.pt --epochs 25 --imgsz 224 --batch 32 --name baseline

This saves:
- Best PyTorch model (.pt)
- ONNX export copied to models/exports
- OpenVINO export copied to models/exports (unless --no-openvino is used)

## 5) Run Local Web App (Upload Only)

python app.py --model runs/banana_cls/baseline/weights/best.pt

Open:
http://127.0.0.1:7860

Interface behavior:
- Upload images only (no webcam)
- Shows top 3 class predictions with confidence

## 6) Scan a Single Banana Leaf Image from File

Put an image in uploads/, then run:

python scan_image.py --model runs/banana_cls/baseline/weights/best.pt --image uploads\my_leaf.jpg

This prints the top 3 predictions in the terminal.

## 7) Optional: Faster CPU Demo Settings

If your laptop is weak, try:

python train.py --epochs 12 --batch 16 --imgsz 224 --name quickdemo --no-openvino

Then launch:

python app.py --model runs/banana_cls/quickdemo/weights/best.pt

## 8) Build Talking Points (for presentation)

- Why YOLOv8n-cls: compact and quick to train
- Why 224x224: matches dataset scale and keeps compute low
- Offline deployment: ONNX/OpenVINO export for local inference without cloud dependency
