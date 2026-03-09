import pickle
import torch
import numpy as np
from pathlib import Path
from subprocess import run


def load_cifar10_batch(batch_path: Path):
    batch = pickle.loads(batch_path.read_bytes(), encoding="bytes")
    images = batch[b"data"].astype(np.float32) / 255.
    images = images.reshape(-1, 3, 32, 32)
    labels = batch[b"labels"]
    return images, labels


def predict(backend, image_path):
    result = run([f"python-{backend}", "models.py", image_path], capture_output=True)
    prediction = int(result.stdout.decode("utf-8"))
    return prediction


def is_chimera(image):
    image_path = Path("/tmp/image")
    image_path.write_bytes(pickle.dumps(image))

    openblas_prediction = predict("openblas", image_path)
    blis_prediction = predict("blis", image_path)
    return openblas_prediction != blis_prediction


def torch_float32_to_np_uint8(tensor):
    return tensor.mul(255).add_(0.5).clamp_(0, 255).to("cpu", torch.uint8).numpy()


def np_uint8_to_torch_float32(ndarr):
    return torch.as_tensor(ndarr).to(torch.float32).div(255)


def quantize_image(t: torch.Tensor) -> np.ndarray:
    return torch_float32_to_np_uint8(np_uint8_to_torch_float32(t))
    