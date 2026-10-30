"""
SafeSite AI — YOLOv8-Nano Safety Vest Model Trainer & ONNX Exporter
Trains an isolated YOLOv8n object detection model specifically on Safety Vests,
validates accuracy, and automatically exports to `safesite_vest_yolov8n.onnx` for
high-speed, GPU-free inference alongside the Helmet ONNX model at the kiosk.
"""

import os
import shutil
import argparse

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_YAML = os.path.join(BASE_DIR, "dataset", "vest_yolo", "data.yaml")
TARGET_ONNX = os.path.join(BASE_DIR, "safesite_vest_yolov8n.onnx")

def train_vest_model(epochs=30, batch=16, imgsz=416, device="cpu"):
    print("\n=======================================================")
    print("      SafeSite AI — Safety Vest Model Trainer          ")
    print("=======================================================")

    if not os.path.exists(DATA_YAML):
        print(f"[ERROR] Could not find {DATA_YAML}.")
        print("Please run `python prepare_vest_dataset.py` first to generate vest training files.")
        return False

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] Ultralytics is not installed. Run: pip install ultralytics")
        return False

    print(f"Loading base YOLOv8n architecture...")
    model = YOLO("yolov8n.pt")

    print(f"Beginning vest training:")
    print(f"  - Epochs:    {epochs}")
    print(f"  - Batch:     {batch}")
    print(f"  - Image Size:{imgsz}x{imgsz}")
    print(f"  - Device:    {device}")
    print(f"  - Data YAML: {DATA_YAML}\n")

    results = model.train(
        data=DATA_YAML,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        device=device,
        project=os.path.join(BASE_DIR, "runs"),
        name="safesite_vest_yolo",
        exist_ok=True,
        verbose=True
    )

    print("\nTraining complete! Locating best trained weights...")
    weights_path = os.path.join(BASE_DIR, "runs", "safesite_vest_yolo", "weights", "best.pt")
    if not os.path.exists(weights_path):
        weights_path = os.path.join(BASE_DIR, "runs", "safesite_vest_yolo", "weights", "last.pt")

    if not os.path.exists(weights_path):
        print(f"[ERROR] Could not locate trained weights at {weights_path}")
        return False

    print(f"[OK] Found trained vest weights at: {weights_path}")
    print("\nExporting model to ONNX format (opset 12)...")

    trained_model = YOLO(weights_path)
    onnx_file = trained_model.export(format="onnx", imgsz=imgsz, opset=12)

    if onnx_file and os.path.exists(onnx_file):
        shutil.copyfile(onnx_file, TARGET_ONNX)
        print(f"\n=======================================================")
        print("  [SUCCESS] Vest Neural Net Successfully Exported & Deployed!")
        print(f"  - Output Model: {TARGET_ONNX}")
        print("=======================================================")
        print("SafeSite Vision Engine will now automatically detect and use")
        print("this custom trained Vest ONNX model alongside the Helmet model\n")
        return True
    else:
        print("[ERROR] ONNX export failed.")
        return False

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SafeSite Vest YOLOv8n model")
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs (default: 30)")
    parser.add_argument("--batch", type=int, default=16, help="Batch size (default: 16)")
    parser.add_argument("--imgsz", type=int, default=416, help="Image resolution (default: 416)")
    parser.add_argument("--device", type=str, default="cpu", help="Device to train on ('cpu' or '0')")
    args = parser.parse_args()

    train_vest_model(epochs=args.epochs, batch=args.batch, imgsz=args.imgsz, device=args.device)
