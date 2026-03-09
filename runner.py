import logging
import logging
import pickle
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np
from tqdm import tqdm

from solution import create_chimera
from util import load_cifar10_batch, is_chimera

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s]>  %(message)s",
    datefmt="%H:%M:%S",
    filename="submission.log",   # file instead of terminal
    filemode="w",         # "w" to overwrite each run
)
logger = logging.getLogger(__name__)


DEFAULT_BATCHES: List[Path] = [
    Path("data") / f"data_batch_{i}" for i in range(1, 6)
]

# --- Configuration -------------------------------------------------------
# Edit the variables below to control how the runner executes.
#
# * BATCHES: list of CIFAR batch files to evaluate. Use None/[] for defaults.
# * LIMIT: max number of samples processed per batch; None processes all.
# * SAVE_DIR: optional directory to store successful chimeras.
# * SHOW_PROGRESS: display tqdm progress bars.
# * SHUFFLE: randomize sample order before processing.
BATCHES: Optional[List[Path]] = [Path("data/data_batch_1")]
LIMIT: Optional[int] = 100
SAVE_DIR: Optional[Path] = None
SHOW_PROGRESS: bool = True
SHUFFLE: bool = True


def iter_batches(batch_paths: Iterable[Path]):
    for batch_path in batch_paths:
        if not batch_path.exists():
            raise FileNotFoundError(f"Missing CIFAR batch: {batch_path}")
        images, labels = load_cifar10_batch(batch_path)
        yield batch_path, images, labels


def save_image(path: Path, image: np.ndarray) -> None:
    path.write_bytes(pickle.dumps(image, protocol=pickle.HIGHEST_PROTOCOL))


def main():
    batch_paths = DEFAULT_BATCHES if not BATCHES else BATCHES
    limit = LIMIT
    save_dir = SAVE_DIR
    show_progress = SHOW_PROGRESS
    shuffle = SHUFFLE

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    totals = {"processed": 0, "attempted": 0, "chimera": 0, "errors": 0}

    for batch_path, images, labels in iter_batches(batch_paths):
        batch_stats = {"processed": 0, "attempted": 0, "chimera": 0, "errors": 0}

        total = len(images) if limit is None else min(len(images), limit)
        indices = list(range(len(images)))
        if shuffle:
            np.random.default_rng().shuffle(indices)
        indices = indices[:total]

        progress_iter = tqdm(
            indices,
            desc=batch_path.name,
            disable=not show_progress,
            leave=False,
        )

        for idx in progress_iter:
            image = images[idx]
            label = labels[idx]

            batch_stats["processed"] += 1
            totals["processed"] += 1

            try:
                candidate = create_chimera(np.copy(image), int(label))
            except Exception as exc:  # pragma: no cover - diagnostic path
                batch_stats["errors"] += 1
                totals["errors"] += 1
                logger.exception(
                    f"[{batch_path.name}:{idx}] create_chimera raised {exc!r}"
                )
                raise

            if candidate is None:
                continue

            candidate = np.asarray(candidate, dtype=np.float32)
            if candidate.shape != image.shape:
                batch_stats["errors"] += 1
                totals["errors"] += 1
                logger.info(
                    f"[{batch_path.name}:{idx}] invalid shape "
                    f"{candidate.shape}, expected {image.shape}"
                )
                continue

            batch_stats["attempted"] += 1
            totals["attempted"] += 1

            if is_chimera(candidate):
                batch_stats["chimera"] += 1
                totals["chimera"] += 1
                if save_dir is not None:
                    save_path = save_dir / f"{batch_path.stem}_{idx}.pkl"
                    save_image(save_path, candidate)

                logger.info(
                    f"[{batch_path.name}:{idx}] Chimera found! 🥰🥰🥰"
                    f"(total {batch_stats['chimera']})"
                )
            else:
                logger.info(f"[{batch_path.name}:{idx}] not a Chimera")

        logger.info(
            f"{batch_path.name}: {batch_stats['chimera']} chimeras / "
            f"{batch_stats['attempted']} attempts "
            f"({batch_stats['processed']} samples processed)"
        )

    logger.info(
        "\nOverall:"
        f"\n  processed: {totals['processed']}"
        f"\n  attempted: {totals['attempted']}"
        f"\n  chimeras:  {totals['chimera']}"
        f"\n  errors:    {totals['errors']}"
    )


if __name__ == "__main__":
    main()
