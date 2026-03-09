import pickle
import numpy as np
from pathlib import Path

BATCH_PATH = Path("data/data_batch_1")
OUTPUT_PATH = Path("data/data_batch_1_sampled")
SAMPLE_SIZE = 1000

batch = pickle.loads(BATCH_PATH.read_bytes(), encoding="bytes")
batch[b"data"] = batch[b"data"][:SAMPLE_SIZE]
batch[b"labels"] = batch[b"labels"][:SAMPLE_SIZE]
batch[b"filenames"] = batch[b"filenames"][:SAMPLE_SIZE]

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH.write_bytes(
    pickle.dumps(batch, protocol=pickle.HIGHEST_PROTOCOL)
)
