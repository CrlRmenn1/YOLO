import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO


REQUIRED_CLASSES = ["Healthy", "Sigatoka", "Cordana", "Pestaliopsis"]


def validate_dataset(dataset_root: Path) -> None:
    for split in ("train", "val"):
        split_dir = dataset_root / split
        if not split_dir.exists():
            raise FileNotFoundError(f"Missing split folder: {split_dir}")

        for class_name in REQUIRED_CLASSES:
            class_dir = split_dir / class_name
            if not class_dir.exists():
                raise FileNotFoundError(f"Missing class folder: {class_dir}")

            image_count = len(list(class_dir.glob("*.jpg"))) + len(list(class_dir.glob("*.jpeg"))) + len(list(class_dir.glob("*.png")))
            if image_count == 0:
                raise ValueError(f"No images found in {class_dir}")


def train_and_export(
    data_dir: Path,
    model_name: str,
    epochs: int,
    imgsz: int,
    batch: int,
    project: str,
    run_name: str,
    export_dir: Path,
    export_openvino: bool,
) -> None:
    validate_dataset(data_dir)

    model = YOLO(model_name)

    results = model.train(
        data=str(data_dir),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        project=project,
        name=run_name,
        verbose=True,
    )

    save_dir = Path(results.save_dir)
    best_model = save_dir / "weights" / "best.pt"
    if not best_model.exists():
        raise FileNotFoundError(f"Expected best model not found: {best_model}")

    best = YOLO(str(best_model))
    export_dir.mkdir(parents=True, exist_ok=True)

    print("\nExporting ONNX...")
    onnx_path = best.export(format="onnx", imgsz=imgsz)
    onnx_src = Path(str(onnx_path))
    onnx_dst = export_dir / onnx_src.name
    shutil.copy2(onnx_src, onnx_dst)
    print(f"ONNX exported to: {onnx_dst}")

    if export_openvino:
        print("\nExporting OpenVINO...")
        ov_path = best.export(format="openvino", imgsz=imgsz)
        ov_src = Path(str(ov_path))
        ov_dst = export_dir / ov_src.name
        if ov_dst.exists():
            shutil.rmtree(ov_dst)
        shutil.copytree(ov_src, ov_dst)
        print(f"OpenVINO exported to: {ov_dst}")

    print("\nTraining and export completed.")
    print(f"Best model: {best_model}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO banana leaf disease classifier")
    parser.add_argument("--data", type=Path, default=Path("data/BananaLSD"), help="Dataset root containing train/ and val/")
    parser.add_argument("--model", type=str, default="yolov8n-cls.pt", help="Base YOLO classification model")
    parser.add_argument("--epochs", type=int, default=25, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=224, help="Image size")
    parser.add_argument("--batch", type=int, default=32, help="Batch size")
    parser.add_argument("--project", type=str, default="runs/banana_cls", help="Output project directory")
    parser.add_argument("--name", type=str, default="baseline", help="Run name")
    parser.add_argument("--export-dir", type=Path, default=Path("models/exports"), help="Directory to copy exported models into")
    parser.add_argument("--no-openvino", action="store_true", help="Skip OpenVINO export")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_and_export(
        data_dir=args.data,
        model_name=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        run_name=args.name,
        export_dir=args.export_dir,
        export_openvino=not args.no_openvino,
    )
