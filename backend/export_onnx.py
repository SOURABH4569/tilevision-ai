import json
from pathlib import Path
import torch
from transformers import AutoModelForDepthEstimation, SegformerForSemanticSegmentation

MODELS_DIR = Path(__file__).parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

SEGFORMER_ID = "nvidia/segformer-b2-finetuned-ade-512-512"
DEPTH_ID = "depth-anything/Depth-Anything-V2-Small-hf"


class SegformerWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=pixel_values).logits


class DepthWrapper(torch.nn.Module):
    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.model(pixel_values=pixel_values).predicted_depth


def main() -> None:
    print("1/2 Exporting SegFormer-B2 to ONNX...")
    seg_model = SegformerForSemanticSegmentation.from_pretrained(SEGFORMER_ID).eval()
    (MODELS_DIR / "ade20k_labels.json").write_text(
        json.dumps(seg_model.config.id2label), encoding="utf-8"
    )

    dummy_seg = torch.randn(1, 3, 512, 512)
    torch.onnx.export(
        SegformerWrapper(seg_model),
        dummy_seg,
        str(MODELS_DIR / "segformer_b2.onnx"),
        input_names=["pixel_values"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
    )

    print("2/2 Exporting Depth Anything V2 Small to ONNX...")
    depth_model = AutoModelForDepthEstimation.from_pretrained(DEPTH_ID).eval()
    dummy_depth = torch.randn(1, 3, 518, 518)
    torch.onnx.export(
        DepthWrapper(depth_model),
        dummy_depth,
        str(MODELS_DIR / "depth_anything_v2.onnx"),
        input_names=["pixel_values"],
        output_names=["predicted_depth"],
        opset_version=17,
        do_constant_folding=True,
    )

    print("Done! Saved ONNX models in:", MODELS_DIR)


if __name__ == "__main__":
    main()