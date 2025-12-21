import io
from typing import List

import numpy as np
from PIL import Image
import triton_python_backend_utils as pb_utils

IMAGE_SIZE = 224
IMAGE_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
IMAGE_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32)


def _preprocess_bytes(raw_bytes: bytes) -> np.ndarray:
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    resample = getattr(Image, "Resampling", Image).BICUBIC
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE), resample=resample)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGE_MEAN) / IMAGE_STD
    arr = np.transpose(arr, (2, 0, 1))  # (C,H,W)
    return arr


class TritonPythonModel:
    def initialize(self, args):
        # Nothing to initialize; kept for API completeness.
        pass

    def execute(self, requests):
        responses = []
        for request in requests:
            raw_batch = pb_utils.get_input_tensor_by_name(request, "RAW_IMAGE").as_numpy()
            batch_tensors = []
            for raw in raw_batch:
                # raw is an object array element; extract the bytes payload
                payload = raw[0] if isinstance(raw, np.ndarray) else raw
                batch_tensors.append(_preprocess_bytes(bytes(payload)))

            batch_array = np.stack(batch_tensors, axis=0).astype(np.float32)
            output_tensor = pb_utils.Tensor("PIXEL_VALUES", batch_array)
            responses.append(pb_utils.InferenceResponse(output_tensors=[output_tensor]))
        return responses
