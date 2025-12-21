import argparse
import io
import numpy as np
from PIL import Image
import tritonclient.http as httpclient


def make_image_bytes(path: str = None) -> bytes:
    if path:
        with open(path, "rb") as f:
            return f.read()
    rng = np.random.default_rng(0)
    arr = (rng.random((224, 224, 3)) * 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def parse_args():
    parser = argparse.ArgumentParser(description="Quick Triton sanity-check via HTTP client.")
    parser.add_argument("--url", default="localhost:8000", help="Triton HTTP endpoint.")
    parser.add_argument("--model-name", default="vit_ensemble")
    parser.add_argument("--image", help="Path to an image file (defaults to synthetic noise).")
    return parser.parse_args()


def main():
    args = parse_args()
    client = httpclient.InferenceServerClient(url=args.url, verbose=False)

    raw = make_image_bytes(args.image)
    # max_batch_size > 0 ⇒ prepend batch dim. Expect shape [B, 1].
    inputs = [httpclient.InferInput("RAW_IMAGE", [1, 1], "BYTES")]
    inputs[0].set_data_from_numpy(np.array([[raw]], dtype=np.object_))

    outputs = [httpclient.InferRequestedOutput("PROJ32")]
    result = client.infer(model_name=args.model_name, inputs=inputs, outputs=outputs)
    proj = result.as_numpy("PROJ32")

    print("Received PROJ32 shape:", proj.shape)
    print("First row (rounded):", np.round(proj[0], 4))


if __name__ == "__main__":
    main()
