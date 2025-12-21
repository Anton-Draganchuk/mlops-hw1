import argparse
import torch
import torch.nn as nn
from transformers import AutoModelForImageClassification
from thop import profile

MODEL_ID = "google/vit-base-patch16-224"

class VitWrapper(nn.Module):
    def __init__(self, model_id: str, local_files_only: bool = False):
        super().__init__()
        self.backbone = AutoModelForImageClassification.from_pretrained(
            model_id,
            local_files_only=local_files_only,
        )
        self.proj = nn.Linear(self.backbone.config.num_labels, 32)

    def forward(self, PIXEL_VALUES):
        logits = self.backbone(pixel_values=PIXEL_VALUES).logits
        return self.proj(logits)

def parse_args():
    parser = argparse.ArgumentParser(description="FLOP counter via thop")
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1],
        help="Batch sizes to profile (default: 1)",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Use only cached HF weights (avoid network).",
    )
    return parser.parse_args()

def main():
    args = parse_args()

    model = VitWrapper(MODEL_ID, local_files_only=args.local_files_only).eval()
    model.to("cpu")

    for bsz in args.batch_sizes:
        x = torch.randn(bsz, 3, 224, 224)
        flops, params = profile(model, inputs=(x,), verbose=False)
        print(f"B={bsz}: FLOPs={flops/1e9:.2f} GF, Params={params/1e6:.2f} M")

if __name__ == "__main__":
    main()
