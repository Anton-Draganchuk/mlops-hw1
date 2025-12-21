import argparse
import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForImageClassification

import onnxruntime as ort

MODEL_ID = "google/vit-base-patch16-224"
ONNX_PATH = "vit_proj32.onnx"

class VitWrapper(nn.Module):
    def __init__(self, model_id: str, local_files_only: bool = False):
        super().__init__()
        self.backbone = AutoModelForImageClassification.from_pretrained(
            model_id,
            local_files_only=local_files_only,
        )
        out_dim = self.backbone.config.num_labels
        self.proj = nn.Linear(out_dim, 32, bias=True)

    def forward(self, PIXEL_VALUES: torch.Tensor) -> torch.Tensor:
        # PIXEL_VALUES: (B,3,224,224), float32
        logits = self.backbone(pixel_values=PIXEL_VALUES).logits  # (B, num_labels)
        y = self.proj(logits)                                     # (B,32)
        return y

def parse_args():
    parser = argparse.ArgumentParser(description="Export ViT to ONNX and compare outputs.")
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--onnx-path", default=ONNX_PATH)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Use only cached HF weights (avoid network).",
    )
    return parser.parse_args()

def main():
    args = parse_args()
    torch.manual_seed(0)
    model = VitWrapper(args.model_id, local_files_only=args.local_files_only).eval()

    # синтетика
    pixel_values = torch.randn(args.batch, 3, 224, 224, dtype=torch.float32)

    # экспорт ONNX (batch-ось динамическая)
    torch.onnx.export(
        model,
        (pixel_values,),
        args.onnx_path,
        input_names=["PIXEL_VALUES"],
        output_names=["PROJ32"],
        dynamic_axes={"PIXEL_VALUES": {0: "B"}, "PROJ32": {0: "B"}},
        opset_version=18,
        dynamo=True,
    )

    # сравнение torch vs onnxruntime
    with torch.no_grad():
        y_torch = model(pixel_values).cpu().numpy()

    sess = ort.InferenceSession(args.onnx_path, providers=["CPUExecutionProvider"])
    y_ort = sess.run(
        ["PROJ32"],
        {"PIXEL_VALUES": pixel_values.cpu().numpy()}
    )[0]

    diff = np.abs(y_torch - y_ort)
    print("ONNX saved:", args.onnx_path)
    print("max_abs_diff:", diff.max())
    print("mean_abs_diff:", diff.mean())

if __name__ == "__main__":
    main()
