import argparse
from pathlib import Path

from ultralytics import YOLO


def classify_image(model_path: Path, image_path: Path, imgsz: int = 224) -> None:
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    model = YOLO(str(model_path))
    result = model.predict(source=str(image_path), imgsz=imgsz, verbose=False)[0]

    if result.probs is None:
        print("No prediction probabilities returned.")
        return

    names = result.names
    top_ids = result.probs.top5[:3]
    top_conf = result.probs.top5conf[:3]

    print(f"Image: {image_path}")
    print("Top predictions:")
    for idx, conf in zip(top_ids, top_conf):
        print(f"- {names[int(idx)]}: {float(conf):.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan one banana leaf image")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("runs/banana_cls/baseline/weights/best.pt"),
        help="Path to trained model (.pt)",
    )
    parser.add_argument("--image", type=Path, required=True, help="Path to leaf image")
    parser.add_argument("--imgsz", type=int, default=224, help="Inference image size")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    classify_image(model_path=args.model, image_path=args.image, imgsz=args.imgsz)
