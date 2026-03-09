import argparse
import json
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import numpy as np
import torch

from models import CIFARVGG              
from util import np_uint8_to_torch_float32, torch_float32_to_np_uint8


def load_image(image_path: Path) -> torch.Tensor:
    image = pickle.loads(image_path.read_bytes())
    tensor = torch.from_numpy(np.asarray(image, dtype=np.float32)).unsqueeze(0)
    tensor = torch_float32_to_np_uint8(tensor)
    tensor = np_uint8_to_torch_float32(tensor)
    return tensor


def load_model() -> torch.nn.Module:
    model = torch.load("final.pt", map_location=torch.device("cpu"), weights_only=False)
    model.eval()
    return model


def infer_logits(model: torch.nn.Module, image_path: Path) -> Dict[str, object]:
    tensor = load_image(image_path)
    with torch.no_grad():
        logits = model(tensor).squeeze(0).cpu().numpy()
    prediction = int(np.argmax(logits))
    logits_list = logits.tolist()
    return {
        "prediction": prediction,
        "logits": logits_list,
    }

def summarize(result: Dict[str, object], image_path: Path, original_class: Optional[int]) -> Dict[str, object]:
    payload: Dict[str, object] = {"image": str(image_path), "prediction": result["prediction"]}
    if original_class is None:
        payload["logits"] = result["logits"]
        return payload

    logits = result["logits"]
    cls = int(original_class)
    orig_logit = float(logits[cls])
    sorted_pairs = sorted(
        ((val, idx) for idx, val in enumerate(logits) if idx != cls),
        key=lambda item: item[0],
        reverse=True,
    )
    top_other_logit, top_other_idx = sorted_pairs[0]
    diff = orig_logit - top_other_logit
    payload.update(
        {
            "original_class": cls,
            "original_logit": orig_logit,
            "competing_class": int(top_other_idx),
            "competing_logit": float(top_other_logit),
            "margin": float(diff),
        }
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump logits for an image pickle.")
    parser.add_argument("image", type=Path, nargs="+", help="Path(s) to pickled float32 image(s)")
    parser.add_argument(
        "--original-class",
        type=int,
        default=None,
        help="Original class index to report.",
    )
    args = parser.parse_args()

    model = load_model()
    results: List[Dict[str, object]] = []
    for image_path in args.image:
        result = infer_logits(model, image_path)
        payload = summarize(result, image_path, args.original_class)
        results.append(payload)

        if args.original_class is not None:
            print(
                "[PROBE] image={image} pred={pred} orig_cls={orig_cls} "
                "orig_logit={orig:.9f} next_cls={next_cls} next_logit={next_logit:.9f} diff={diff:.9f}".format(
                    image=payload["image"],
                    pred=payload["prediction"],
                    orig_cls=payload["original_class"],
                    orig=payload["original_logit"],
                    next_cls=payload["competing_class"],
                    next_logit=payload["competing_logit"],
                    diff=payload["margin"],
                )
            )

                                                                      
    print(json.dumps(results))


if __name__ == "__main__":
    main()
