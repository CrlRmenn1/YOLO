import argparse
from pathlib import Path
from typing import Dict

import gradio as gr
from ultralytics import YOLO


def load_model(model_path: Path) -> YOLO:
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    return YOLO(str(model_path))


def build_predict_fn(model: YOLO):
    def predict(image) -> Dict[str, float]:
        if image is None:
            return {"No image uploaded": 1.0}

        result = model.predict(source=image, imgsz=224, verbose=False)[0]
        if result.probs is None:
            return {"No prediction available": 1.0}

        names = result.names
        top_ids = result.probs.top5[:3]
        top_conf = result.probs.top5conf[:3]

        return {names[int(i)]: float(c) for i, c in zip(top_ids, top_conf)}

    return predict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gradio app for banana leaf disease classification")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("runs/banana_cls/baseline/weights/best.pt"),
        help="Path to trained YOLO classification model (.pt)",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Host to bind Gradio app")
    parser.add_argument("--port", type=int, default=7860, help="Port to bind Gradio app")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model = load_model(args.model)

    demo = gr.Interface(
        fn=build_predict_fn(model),
        inputs=gr.Image(type="numpy", sources=["upload"], label="Upload Banana Leaf Image"),
        outputs=gr.Label(num_top_classes=3, label="Predictions"),
        title="Banana Leaf Disease Classifier",
        description="Upload an image to classify Healthy, Sigatoka, Cordana, or Pestaliopsis.",
        flagging_mode="never",
    )

    demo.launch(server_name=args.host, server_port=args.port, share=False)
