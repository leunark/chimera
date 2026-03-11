import json
import logging
import pickle
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from uuid import uuid4

import numpy as np
import torch
from PIL import Image

# Import the model class so `torch.load("final.pt")` can unpickle it.
from models import CIFARVGG  # noqa: F401


# Enable file logging while debugging.
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s]>  %(message)s",
    datefmt="%H:%M:%S",
    #filename="submission.log",  # file instead of terminal
    #filemode="w",  # "w" to overwrite each run
)
logger = logging.getLogger(__name__)


OUT_DIR = Path("out")
DEVICE = torch.device("cpu")
LOGIT_SCRIPT = Path(__file__).with_name("logit_probe.py")
# Each backend label maps to an interpreter/entrypoint that runs `logit_probe.py`
# under a different BLAS backend (the source of "chimera" disagreements).
BACKEND_INTERPRETERS = (
    ("base", [sys.executable]),
    ("blis", ["python-blis"]),
    ("openblas", ["python-openblas"]),
)

_MODEL: Optional[torch.nn.Module] = None


# Empirically, backend disagreements (chimeras) tend to show up only when the PyTorch
# decision margin is extremely small. We use two thresholds:
# - `TARGET_ABS_MARGIN`: "close enough" to the boundary for the main optimization goal.
# - `PROBE_ABS_MARGIN`: "close enough" to justify expensive backend probing.
TARGET_ABS_MARGIN = 4e-7
PROBE_ABS_MARGIN = 2e-6

# Sweep parameters: a "sweep" evaluates many single-pixel ±1 LSB edits (in uint8 space)
# and greedily applies the best move to reduce the absolute margin.
SWEEP_MAX_BATCH = 256
SWEEP_ROUNDS_FIRST = 5
SWEEP_ROUNDS_PER_STEP = 4
# Speed knob: instead of evaluating all C*H*W coordinates each round, sample a random
# subset of coordinates and only test ±1 moves there. Set to None for a full sweep.
SWEEP_COORDS_PER_ROUND: Optional[int] = 128

# High-level "walk" loop settings: generate candidates, sweep them, and (optionally)
# probe for a true chimera.
WALK_ROUNDS = 15
# Probing is expensive; only probe candidates already near the boundary, and do so in
# small batches (we still amortize subprocess/model load by probing batches at once).
PROBE_BATCH_SIZE = 5
# Tangent kick settings: apply a handful of ±1 LSB edits chosen from low-gradient pixels
# to move more *along* the boundary than directly across it.
TANGENT_PIXELS = 128
TANGENT_POOL_FRAC = 0.2

# "Quantized dithering": sample small float perturbations around a center, quantize,
# and keep the candidate with the smallest abs margin.
QUANT_DITHER_SAMPLES = 64
QUANT_DITHER_RADIUS = 2.0 / 255.0
QUANT_DITHER_ROUNDS = 15
QUANT_DITHER_RADIUS_DECAY = 0.5

# If True, write the original + best candidate images into `out/` for inspection.
CHIMERA_EXPORT = True

# CIFAR-10 label names (used only for export file names / logging).
LABEL_NAMES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']


@dataclass(frozen=True)
class MarginState:
    abs_margin: float
    margin: float
    competitor: int


def export_png(array: np.ndarray, stem: str) -> Path:
    # CIFAR images are stored as C,H,W in [0,1]; Pillow expects H,W,C uint8.
    array = np.round(array * 255).astype(np.uint8).transpose(1, 2, 0)
    path = OUT_DIR / f"{stem}.png"
    Image.fromarray(array).save(path)
    return path


def load_model() -> torch.nn.Module:
    # Load once and cache globally; `torch.load` is relatively expensive.
    global _MODEL
    if _MODEL is None:
        logger.info("Loading final.pt model...")
        model = torch.load("final.pt", map_location=DEVICE, weights_only=False)
        model.eval()
        _MODEL = model
        logger.info("Model loaded.")
    return _MODEL


def prepare_tensor(image: np.ndarray) -> torch.Tensor:
    # Convert a CHW float image in [0,1] into a [1,C,H,W] torch tensor on DEVICE.
    array = np.asarray(image, dtype=np.float32)
    assert array.ndim == 3, f"Expected 3D image tensor, got {array.shape}"
    assert array.shape[0] == 3, f"Expected CIFAR CHW, got {array.shape}"

    tensor = torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0)
    tensor = tensor.to(device=DEVICE, dtype=torch.float32).clamp(0.0, 1.0)
    logger.info(
        f"Prepared tensor with shape {tensor.shape} "
        f"range=({tensor.min().item():.4f},{tensor.max().item():.4f})"
    )
    return tensor


def run_model(tensor: torch.Tensor) -> torch.Tensor:
    model = load_model()
    return model(tensor)


def margin_stats(logits: torch.Tensor, cls: int) -> Tuple[torch.Tensor, torch.Tensor]:
    # Compute the signed margin for `cls` against its strongest competitor:
    #   margin = logit[cls] - max_{k != cls} logit[k]
    mask = torch.zeros_like(logits, dtype=torch.bool)
    mask[:, cls] = True
    competitor_logits = logits.masked_fill(mask, -1e9)
    competitor_values, competitor_idx = competitor_logits.max(dim=1)
    margin = logits[:, cls] - competitor_values
    if logits.size(0) == 1:
        logger.debug(
            "Margin stats -> cls_logit="
            f"{logits[:, cls].item():.9f} competitor_logit={competitor_values.item():.9f} "
            f"margin={margin.item():.9f} competitor_idx={int(competitor_idx.item())}"
        )
    return margin, competitor_idx


def margin_value(tensor: torch.Tensor, cls: int) -> float:
    # Convenience helper: run model and return a Python float margin for a single image.
    with torch.no_grad():
        logits = run_model(tensor)
        margin, _ = margin_stats(logits, cls)
        value = float(margin.item())
        logger.debug(f"Margin value for class {cls}: {value:.9f}")
        return value


def binary_search_boundary(
    base: torch.Tensor,
    crossing: torch.Tensor,
    cls: int,
    steps: int = 24,
) -> torch.Tensor:
    """
    Refine a boundary crossing by bisection.

    `base` and `crossing` should bracket the decision boundary for `cls`:
      margin(base, cls) > 0 and margin(crossing, cls) <= 0.

    Returns a tensor close to the boundary (the "crossing" side after bisection).
    """
    margin_base = margin_value(base, cls)
    margin_cross = margin_value(crossing, cls)
    logger.info(
        "Binary search start margins base=%.9f, cross=%.9f",
        margin_base,
        margin_cross,
    )
    if not (margin_base > 0 and margin_cross <= 0):
        logger.info("Binary search aborted: invalid bracket.")
        return base if margin_base <= margin_cross else crossing

    low = base.clone()
    high = crossing.clone()
    for idx in range(steps):
        mid = ((low + high) * 0.5).detach()
        margin = margin_value(mid, cls)
        logger.info("Binary step %s: margin=%.9f", idx, margin)
        if margin > 0:
            low = mid
        else:
            high = mid
    logger.info("Binary search complete.")
    return high


def project_linf(
    tensor: torch.Tensor, center: torch.Tensor, epsilon: float
) -> torch.Tensor:
    # Project `tensor` into the L_infinity ball around `center` with radius `epsilon`.
    if epsilon <= 0:
        return tensor
    return torch.max(torch.min(tensor, center + epsilon), center - epsilon)


def gradient_descent_boundary(
    original: torch.Tensor,
    cls: int,
    steps: int = 200,
    step_size: float = 0.02,
    momentum: float = 0.9,
    epsilon: float = 16 / 255,
) -> Tuple[torch.Tensor, bool]:
    """
    Move a continuous (float) image toward the decision boundary for `cls`.

    We minimize the (signed) margin with gradient descent under an L_inf constraint
    around the original image (so the result stays close to the input). Once we find
    a sign change (crossing), we refine with `binary_search_boundary`.

    Returns:
      (boundary_tensor, crossed) where `crossed` indicates if we found a sign change.
    """
    current = original.clone()
    velocity = torch.zeros_like(current)
    best = current.clone()
    best_margin = float("inf")
    crossing: Optional[torch.Tensor] = None
    lr = step_size

    for step in range(steps):
        working = current.detach().requires_grad_(True)
        logits = run_model(working)
        margin_tensor, _ = margin_stats(logits, cls)
        loss = margin_tensor.mean()
        margin_value = float(margin_tensor.item())
        logger.info("[GD step %s] margin=%.9f, lr=%.5f", step, margin_value, lr)

        if margin_value < best_margin:
            best_margin = margin_value
            best = working.detach()
            logger.info(f"  New best margin {best_margin:.9f}")

        if margin_value <= 0.0:
            crossing = working.detach()
            logger.info(f"  Crossing detected at step {step}")
            break

        loss.backward()
        grad = working.grad
        if grad is None:
            raise RuntimeError("Gradient missing during gradient descent.")
        flat_grad = grad.view(grad.size(0), -1)
        grad_norm = flat_grad.norm(p=2, dim=1, keepdim=True)
        if torch.any(~torch.isfinite(grad_norm)):
            logger.info("  Non-finite gradient norm, stopping GD.")
            break
        min_norm = torch.min(grad_norm).item()
        if min_norm < 1e-6:
            logger.info("  Gradient norm too small, stopping GD.")
            break
        grad_norm = torch.clamp(grad_norm, min=1e-8)
        normalized_grad = grad / grad_norm.view(-1, 1, 1, 1)
        velocity = momentum * velocity - lr * normalized_grad
        current = (working + velocity).detach()
        current = project_linf(current, original, epsilon)
        current = current.clamp(0.0, 1.0)
        lr *= 0.98

    if crossing is None:
        logger.info("No boundary crossing detected.")
        return best, False

    boundary = binary_search_boundary(original, crossing, cls)
    logger.info("Boundary crossing detected; refined with binary search.")
    return boundary, True


def quantize_tensor(tensor: torch.Tensor) -> torch.Tensor:
    # Round to the nearest 8-bit (1/255) grid, staying in [0,1].
    return torch.floor(tensor.clamp(0, 1) * 255.0 + 0.5) / 255.0


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    # Convert [1,C,H,W] torch tensor -> [C,H,W] float32 numpy array.
    array = tensor.squeeze(0).detach().cpu().numpy()
    return np.asarray(array, dtype=np.float32)


def tangent_kick_quantized(
    tensor: torch.Tensor,
    cls: int,
    rng: np.random.Generator,
    pixels: int = 8,
    pool_frac: float = 0.35,
) -> torch.Tensor:
    """
    Apply a small quantized perturbation intended to move *along* (tangent to) the
    decision boundary, not directly across it.

    Intuition:
      - Let delta(x) = logit_cls(x) - logit_comp(x). The boundary is delta(x)=0.
      - The gradient ∇delta points normal to the boundary; changing pixels with large
        |∂delta/∂x_i| moves you across the boundary quickly.
      - To move more "tangent-like", we preferentially change pixels with small
        |∂delta/∂x_i|, so delta changes less for the same number of LSB flips.

    Args:
      tensor: Float32 image tensor shaped [1, C, H, W] in [0,1]. (CIFAR: [1,3,32,32])
      cls: Class index we want to stay close to vs competitor.
      rng: RNG for picking which low-gradient coordinates to flip.
      pixels: Number of ±1 LSB edits to apply (approximately).
      pool_frac: Fraction of coordinates with smallest |grad| eligible for edits.

    Returns:
      A quantized-ish tensor (still float32 in [0,1]) after a few ±1 LSB edits.
    """
    base = quantize_tensor(tensor).detach()
    bsz, channels, height, width = base.shape
    assert bsz == 1, "Batch dimension expected to be 1"

    # Compute the current strongest competitor for this point, then differentiate
    # the squared margin (delta^2) w.r.t. the input image. This yields a per-pixel
    # sensitivity signal: large |grad| means pixel strongly affects the margin.
    work = base.clone().detach().requires_grad_(True)
    logits = run_model(work)
    _, competitor_idx = margin_stats(logits, cls)
    competitor = int(competitor_idx.item())
    delta = logits[:, cls] - logits[:, competitor]
    loss = 0.5 * delta.pow(2).mean()
    loss.backward()

    grad = work.grad
    if grad is None:
        raise RuntimeError("Gradient missing during tangent kick.")

    # Flatten to a 1D coordinate list of length C*H*W (CIFAR: 3072).
    flat = grad.view(-1).abs()
    pool_frac = float(pool_frac)
    pool_size = int(max(1, min(flat.numel(), round(pool_frac * flat.numel()))))

    # Take the lowest-|grad| coordinates as the "tangent pool".
    _, pool_indices = torch.topk(flat, pool_size, largest=False)
    pool_np = pool_indices.detach().cpu().numpy()

    # Work in uint8 space so that an edit corresponds to an actual ±1 LSB move.
    u8 = torch.round(base.clamp(0.0, 1.0) * 255.0).to(torch.int16)
    per_img = channels * height * width

    moved = 0
    attempts = 0
    target = max(0, int(pixels))

    # Rejection-sample pool indices until we apply `target` valid ±1 edits.
    while moved < target and attempts < target * 20:
        attempts += 1
        idx = int(rng.choice(pool_np))
        idx %= per_img
        channel, rem = divmod(idx, height * width)
        row, col = divmod(rem, width)
        cur = int(u8[0, channel, row, col].item())
        direction = int(rng.choice([-1, 1]))
        cand = cur + direction
        if cand < 0 or cand > 255:
            cand = cur - direction
        if cand < 0 or cand > 255 or cand == cur:
            continue
        u8[0, channel, row, col] = cand
        moved += 1

    if moved == 0:
        logger.info(
            "[TANGENT] moved=0 after %s attempts, skipping tangent kick", attempts
        )
        return base
    logger.info(
        "[TANGENT] cls=%s vs comp=%s pool=%s/%s moved=%s/%s attempts=%s",
        cls,
        competitor,
        pool_size,
        int(flat.numel()),
        moved,
        target,
        attempts,
    )
    return u8.to(torch.float32).div(255.0)


def best_quantized_dithered_start(
    tensor: torch.Tensor,
    cls: int,
    samples: int,
    radius: float,
    rounds: int = 1,
    radius_decay: float = 0.5,
) -> Tuple[torch.Tensor, float, float, int]:
    """
    Find a good *quantized* starting point near the decision boundary.

    We repeatedly:
      - sample float perturbations around a "center" image within `radius`
      - quantize all samples to the 8-bit grid
      - pick the sample with the smallest abs margin
      - move the center to that best float sample and shrink the radius

    Returns:
      (best_tensor, best_abs_margin, best_margin, best_competitor)
    """
    center = tensor.detach().clamp(0.0, 1.0)
    best_tensor: Optional[torch.Tensor] = None
    best_abs_margin = float("inf")
    best_margin = 0.0
    best_competitor = -1

    current_radius = float(radius)
    rounds = max(1, int(rounds))
    radius_decay = float(radius_decay)

    for round_idx in range(rounds):
        # Include the center point at index 0 so we always have a valid baseline.
        batch_size = max(1, int(samples)) + 1
        float_batch = center.repeat(batch_size, 1, 1, 1)

        if batch_size > 1 and current_radius > 0:
            noise = (torch.rand(batch_size - 1, *center.shape[1:]) - 0.5) * (
                2.0 * current_radius
            )
            float_batch[1:] = (float_batch[1:] + noise).clamp(0.0, 1.0)

        quant_batch = quantize_tensor(float_batch)

        with torch.inference_mode():
            logits = run_model(quant_batch)
            margin, competitor_idx = margin_stats(logits, cls)
            abs_margin = margin.abs()
            idx_best = int(torch.argmin(abs_margin).item())

            round_best_abs_margin = float(abs_margin[idx_best].item())
            round_best_margin = float(margin[idx_best].item())
            round_best_competitor = int(competitor_idx[idx_best].item())

            baseline_abs_margin = float(abs_margin[0].item())
            median_abs_margin = float(abs_margin.median().item())

        logger.info(
            "Quant dither r=%s/%s radius=%.9f baseline=%.9f median=%.9f best=%.9f (best_idx=%s best_cls=%s)",
            round_idx + 1,
            rounds,
            current_radius,
            baseline_abs_margin,
            median_abs_margin,
            round_best_abs_margin,
            idx_best,
            round_best_competitor,
        )

        if round_best_abs_margin < best_abs_margin:
            best_abs_margin = round_best_abs_margin
            best_margin = round_best_margin
            best_competitor = round_best_competitor
            best_tensor = quant_batch[idx_best : idx_best + 1].detach()

        center = float_batch[idx_best : idx_best + 1].detach()
        current_radius *= radius_decay

    assert best_tensor is not None
    return best_tensor, best_abs_margin, best_margin, best_competitor


def pixel_sweep(
    tensor: torch.Tensor,
    cls: int,
    best_abs_margin: float,
    max_batch: int = 512,
    rng: Optional[np.random.Generator] = None,
    coords_per_round: Optional[int] = None,
) -> Tuple[torch.Tensor, float, float, int, bool]:
    """
    Single-pixel sweep in quantized space.

    For a given quantized image `tensor` shaped [1,C,H,W], try valid single
    ±1 LSB pixel edits (for every channel,row,col), evaluate the model on that batch,
    and pick the move that most reduces `abs(delta)` where:
        delta = logit_cls - max_{k != cls} logit_k

    This is the core "sweep" step used to aggressively shrink the margin while
    staying in the problem (uint8-quantized) input domain.

    - If `coords_per_round` is None: evaluate all coordinates (full sweep).
    - Else: randomly sample `coords_per_round` coordinates and only evaluate ±1 moves there.

    Note: this is an *approximate* sweep when sampling is enabled. It is faster, but can
    miss the globally best pixel edit in a given round.
    """
    base = tensor.detach().clamp(0.0, 1.0)
    # Convert to integer "uint8 space" (stored as int16 so +/- does not overflow).
    # Shapes (for CIFAR):
    #   base:      [1, 3, 32, 32] float32 in [0,1]
    #   base_u8:   [1, 3, 32, 32] int16 in [0,255]
    #   base_quant:[1, 3, 32, 32] float32 snapped to multiples of 1/255
    base_u8 = torch.round(base * 255.0).to(torch.int16)
    base_quant = base_u8.to(torch.float32).div(255.0)
    _, channels, height, width = base_u8.shape

    # Enumerate (or sample) coordinates (C*H*W).
    total_coords = int(channels * height * width)
    if coords_per_round is None:
        # Full sweep: use meshgrid to build the complete coordinate list.
        ch_grid, r_grid, c_grid = torch.meshgrid(
            torch.arange(channels, dtype=torch.long),
            torch.arange(height, dtype=torch.long),
            torch.arange(width, dtype=torch.long),
            indexing="ij",
        )
        ch_idx = ch_grid.reshape(-1)  # [coord_count]
        r_idx = r_grid.reshape(-1)  # [coord_count]
        c_idx = c_grid.reshape(-1)  # [coord_count]
    else:
        # Partial sweep: sample coordinates uniformly at random.
        if rng is None:
            rng = np.random.default_rng()
        k = int(max(1, min(total_coords, int(coords_per_round))))
        flat_idx = rng.choice(total_coords, size=k, replace=False).astype(np.int64)
        per_ch = int(height * width)
        ch_np = flat_idx // per_ch
        rem = flat_idx - ch_np * per_ch
        r_np = rem // int(width)
        c_np = rem - r_np * int(width)
        ch_idx = torch.from_numpy(ch_np).to(dtype=torch.long)
        r_idx = torch.from_numpy(r_np).to(dtype=torch.long)
        c_idx = torch.from_numpy(c_np).to(dtype=torch.long)

    coord_count = int(ch_idx.numel())

    # Current value at each coordinate (1D gather):
    #   cur[k] == base_u8[0, ch_idx[k], r_idx[k], c_idx[k]]
    cur = base_u8[0, ch_idx, r_idx, c_idx]

    # Build a list of "candidate moves": we consider (-1) and (+1) for every coordinate.
    # We represent moves as parallel arrays of length 2*coord_count:
    #   - dirs:    direction (-1 or +1)
    #   - (ch_rep, r_rep, c_rep): coordinate to change
    #   - cur_rep: current value at that coordinate
    dirs = torch.tensor([-1, 1], dtype=torch.int16).repeat_interleave(coord_count)
    cur_rep = cur.repeat(2)
    ch_rep = ch_idx.repeat(2)
    r_rep = r_idx.repeat(2)
    c_rep = c_idx.repeat(2)

    # Proposed new value after applying +/- 1, clamped into [0,255].
    # This creates no-op moves at the boundaries (0-1 clamps to 0; 255+1 clamps to 255).
    new_u8 = torch.clamp(cur_rep + dirs, 0, 255)
    valid = new_u8 != cur_rep

    if not torch.any(valid):
        return base, best_abs_margin, 0.0, -1, False

    # Filter down to valid moves. After this, each index i describes ONE concrete move:
    #   set pixel (ch_rep[i], r_rep[i], c_rep[i]) to new_u8[i].
    ch_rep = ch_rep[valid]
    r_rep = r_rep[valid]
    c_rep = c_rep[valid]
    new_u8 = new_u8[valid]
    move_count = int(new_u8.numel())

    max_batch = max(1, int(max_batch))
    best_move_idx = -1
    best_move_abs_margin = float("inf")
    best_move_margin = 0.0
    best_move_competitor = -1

    with torch.inference_mode():
        # Evaluate candidate moves in chunks to control memory usage.
        for start in range(0, move_count, max_batch):
            end = min(move_count, start + max_batch)
            chunk = end - start

            # Batch shape: [chunk, C, H, W]. Each element differs by exactly 1 pixel LSB.
            batch = base_quant.expand(chunk, -1, -1, -1).clone()
            batch_indices = torch.arange(chunk, dtype=torch.long)

            # Apply the move i to batch element i (vectorized scatter).
            batch[
                batch_indices,
                ch_rep[start:end],
                r_rep[start:end],
                c_rep[start:end],
            ] = (
                new_u8[start:end].to(torch.float32).div(255.0)
            )

            logits_batch = run_model(batch)
            margin_batch, competitor_idx_batch = margin_stats(logits_batch, cls)
            abs_margin_batch = margin_batch.abs()
            chunk_best = int(torch.argmin(abs_margin_batch).item())
            chunk_best_abs_margin = float(abs_margin_batch[chunk_best].item())
            if chunk_best_abs_margin < best_move_abs_margin:
                best_move_abs_margin = chunk_best_abs_margin
                best_move_margin = float(margin_batch[chunk_best].item())
                best_move_competitor = int(competitor_idx_batch[chunk_best].item())
                best_move_idx = start + chunk_best
                if best_move_abs_margin <= 0.0:
                    break

    if best_move_idx >= 0 and best_move_abs_margin + 1e-12 < best_abs_margin:
        chosen = base_quant.clone()
        chosen[
            0,
            int(ch_rep[best_move_idx].item()),
            int(r_rep[best_move_idx].item()),
            int(c_rep[best_move_idx].item()),
        ] = (
            float(new_u8[best_move_idx].item()) / 255.0
        )
        return (
            chosen.detach(),
            best_move_abs_margin,
            best_move_margin,
            best_move_competitor,
            True,
        )

    return base, best_abs_margin, 0.0, -1, False


def margin_state_quantized(quant: torch.Tensor, cls: int) -> MarginState:
    """
    Compute (abs margin, signed margin, competitor) for a *quantized* batch.

    Args:
      quant: Float32 tensor shaped [1,C,H,W] already quantized to 1/255 steps.
      cls: "Original" class we measure margin against the strongest competitor.
    """
    with torch.inference_mode():
        logits = run_model(quant)
        margin_tensor, competitor_idx = margin_stats(logits, cls)
    margin = float(margin_tensor.item())
    return MarginState(
        abs_margin=abs(margin), margin=margin, competitor=int(competitor_idx.item())
    )


def sweep_rounds(
    tensor: torch.Tensor,
    cls: int,
    state: MarginState,
    rounds: int,
    tag: str,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[torch.Tensor, MarginState]:
    """
    Apply up to `rounds` iterations of a single-pixel sweep, starting from `tensor`.

    This repeatedly picks the *best* ±1 LSB move (global over all coordinates) and
    updates the image. It stops early if no move improves the current abs margin or
    if the target is reached.
    """
    candidate = quantize_tensor(tensor.detach())
    current_state = state
    for round_idx in range(max(0, int(rounds))):
        swept_tensor, swept_abs_margin, swept_margin, swept_competitor, improved = (
            pixel_sweep(
                candidate,
                cls,
                current_state.abs_margin,
                max_batch=SWEEP_MAX_BATCH,
                rng=rng,
                coords_per_round=SWEEP_COORDS_PER_ROUND,
            )
        )
        if not improved:
            logger.info("[%s] sweep %s: no improvement", tag, round_idx + 1)
            break
        candidate = swept_tensor
        current_state = MarginState(
            abs_margin=swept_abs_margin,
            margin=swept_margin,
            competitor=swept_competitor,
        )
        logger.info(
            "[%s] sweep %s: abs_margin=%.9f margin=%.9f (cls=%s vs best=%s)",
            tag,
            round_idx + 1,
            current_state.abs_margin,
            current_state.margin,
            cls,
            current_state.competitor,
        )
        if current_state.abs_margin <= TARGET_ABS_MARGIN:
            break
    return candidate, current_state


def probe_backend_logits(
    image_paths: Tuple[Path, ...],
    original_cls: int,
    backends: Optional[Tuple[str, ...]] = None,
) -> Dict[str, Optional[List[dict]]]:
    """
    Run `logit_probe.py` once per backend for a batch of images.

    This is much faster than probing each candidate individually because each backend
    subprocess loads `final.pt` only once per batch.

    Returns:
      backend -> list of payload dicts (same order as `image_paths`) or None if unavailable.
    """
    results: Dict[str, Optional[List[dict]]] = {}
    if not image_paths:
        return results
    if not LOGIT_SCRIPT.exists():
        if backends is None:
            logger.warning("Logit probe script missing at %s", LOGIT_SCRIPT)
            return results
        raise RuntimeError(f"Logit probe script missing at {LOGIT_SCRIPT}")

    str_paths = [str(p) for p in image_paths]
    for label, interpreter in BACKEND_INTERPRETERS:
        if backends is not None and label not in backends:
            continue
        cmd = (
            interpreter
            + [str(LOGIT_SCRIPT), "--original-class", str(original_cls)]
            + str_paths
        )
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True,
                timeout=120,
            )
            stdout = proc.stdout.strip()
            payload = json.loads(stdout.splitlines()[-1])
            if isinstance(payload, list):
                results[label] = payload
            elif isinstance(payload, dict):
                results[label] = [payload]
            else:
                raise RuntimeError(
                    f"Backend {label} produced unexpected JSON type: {type(payload)}"
                )
        except FileNotFoundError:
            if backends is None:
                logger.warning(
                    "Interpreter unavailable for backend %s (%s)", label, interpreter[0]
                )
                results[label] = None
            else:
                raise RuntimeError(
                    f"Interpreter unavailable for backend {label} ({interpreter[0]})"
                )
        except subprocess.CalledProcessError as exc:
            if backends is None:
                logger.warning(
                    "Backend %s failed (code %s). stdout=%s stderr=%s",
                    label,
                    exc.returncode,
                    exc.stdout,
                    exc.stderr,
                )
                results[label] = None
            else:
                raise RuntimeError(
                    "Backend {} failed (code {}). stdout={} stderr={}".format(
                        label, exc.returncode, exc.stdout, exc.stderr
                    )
                ) from exc
        except json.JSONDecodeError as exc:
            if backends is None:
                logger.warning(
                    "Backend %s produced non-JSON output: %s", label, proc.stdout
                )
                results[label] = None
            else:
                raise RuntimeError(
                    f"Backend {label} produced non-JSON output: {proc.stdout}"
                ) from exc
    return results


def log_probe_payloads(tag: str, payloads: Dict[str, Optional[dict]]) -> None:
    for backend, payload in payloads.items():
        if payload is None:
            logger.info("[%s] backend=%s unavailable", tag, backend)
            continue
        prediction = payload.get("prediction")
        original_class = payload.get("original_class")
        competing_class = payload.get("competing_class")
        orig_logit = float(payload.get("original_logit", "nan"))
        comp_logit = float(payload.get("competing_logit", "nan"))
        margin = float(payload.get("margin", "nan"))
        logger.info(
            "[%s] backend=%s pred=%s orig_cls=%s orig_logit=%.9f next_cls=%s next_logit=%.9f diff=%.9f",
            tag,
            backend,
            prediction,
            original_class,
            orig_logit,
            competing_class,
            comp_logit,
            margin,
        )


def is_chimera_from_payloads(payloads: Dict[str, Optional[dict]]) -> Optional[bool]:
    blis = payloads.get("blis")
    openblas = payloads.get("openblas")
    if blis is None or openblas is None:
        return None
    try:
        blis_pred = int(blis["prediction"])
        openblas_pred = int(openblas["prediction"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Invalid probe payloads: blis={blis!r} openblas={openblas!r}"
        ) from exc
    return blis_pred != openblas_pred


def probe_tensors_for_chimera(
    tensors: Tuple[torch.Tensor, ...],
    original_cls: int,
) -> Tuple[Tuple[Optional[bool], ...], Dict[str, Optional[List[dict]]]]:
    """
    Probe a batch of candidate tensors and return chimera verdicts per element.

    Implementation details:
      - Each tensor is quantized and serialized into a temporary pickle file.
      - We call `logit_probe.py` once per backend with all paths, so each backend loads
        the model only once for the entire batch.
    """
    if not tensors:
        return tuple(), {}

    tmp_dir = tempfile.TemporaryDirectory(prefix="chimera_probe_batch_")
    try:
        base = Path(tmp_dir.name)
        paths: List[Path] = []
        for i, t in enumerate(tensors):
            p = base / f"cand_{i}.pkl"
            p.write_bytes(
                pickle.dumps(
                    tensor_to_numpy(quantize_tensor(t)),
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            )
            paths.append(p)

        backend_lists = probe_backend_logits(
            tuple(paths), original_cls, backends=("blis", "openblas")
        )
        blis_list = backend_lists.get("blis")
        openblas_list = backend_lists.get("openblas")

        verdicts: List[Optional[bool]] = []
        for i in range(len(paths)):
            blis_payload = (
                None if blis_list is None or i >= len(blis_list) else blis_list[i]
            )
            openblas_payload = (
                None
                if openblas_list is None or i >= len(openblas_list)
                else openblas_list[i]
            )
            verdict = is_chimera_from_payloads(
                {"blis": blis_payload, "openblas": openblas_payload}
            )
            verdicts.append(verdict)

        return tuple(verdicts), backend_lists
    finally:
        tmp_dir.cleanup()


def create_chimera(image: np.ndarray, label: int):
    """
    Build a candidate image that (ideally) causes backend disagreement (chimera).

    High-level pipeline:
      1) Load and run the PyTorch model once to get the "original" class.
      2) Move to a nearby continuous boundary point with gradient descent + binary search.
      3) Snap to quantized space and dither around it to find a strong quantized start.
      4) Unified WALK loop:
         - (optional) tangent kick to move along the boundary (in quantized space)
         - sweep a few rounds to shrink the PyTorch margin (abs(delta))
         - probe backend predictions; stop immediately once blis != openblas
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Creating chimera for label={label}")

    base_tensor = prepare_tensor(image)
    with torch.no_grad():
        logits = run_model(base_tensor)
        original_cls = int(torch.argmax(logits, dim=1).item())
        init_margin = float(margin_stats(logits, original_cls)[0].item())
        logger.info("Initial prediction=%s margin=%.9f", original_cls, init_margin)

    optimized_tensor, _ = gradient_descent_boundary(base_tensor, original_cls)
    quantized_tensor, abs_margin_q, margin_q, competitor_q = (
        best_quantized_dithered_start(
            optimized_tensor,
            original_cls,
            samples=QUANT_DITHER_SAMPLES,
            radius=QUANT_DITHER_RADIUS,
            rounds=QUANT_DITHER_ROUNDS,
            radius_decay=QUANT_DITHER_RADIUS_DECAY,
        )
    )
    logger.info(
        "Quantized start: abs_margin=%.9f margin=%.9f (cls=%s vs best=%s)",
        abs_margin_q,
        margin_q,
        original_cls,
        competitor_q,
    )
    best_tensor = quantize_tensor(quantized_tensor)
    best_state = MarginState(
        abs_margin=abs_margin_q, margin=margin_q, competitor=competitor_q
    )

    # Single unified loop:
    # - Start from a quantized point near the boundary
    # - Sweep to reduce margin in quantized space
    # - Probe for chimera (backend argmax differs)
    # - If not chimera, take a tangent step to move along the boundary and repeat
    chimera_found = False
    current_tensor = best_tensor
    rng = np.random.default_rng(
        (hash((label, original_cls, "walk")) & 0xFFFFFFFF) or None
    )

    # Batch strategy:
    # - In each ROUND, generate a batch of "good" candidates near the boundary.
    # - Probe the whole batch at once (per backend) to amortize subprocess/model load.
    for round_idx in range(max(1, int(WALK_ROUNDS))):
        logger.info(
            "[ROUND:%s] generating %s candidates", round_idx, int(PROBE_BATCH_SIZE)
        )

        candidates: List[torch.Tensor] = []
        states: List[MarginState] = []

        for cand_idx in range(int(PROBE_BATCH_SIZE)):
            if cand_idx == 0:
                candidate = current_tensor
            else:
                source_state = margin_state_quantized(
                    quantize_tensor(current_tensor), original_cls
                )
                logger.info(
                    "[ROUND:%s CAND:%s] tangent kick from abs_margin=%.9f margin=%.9f (cls=%s vs best=%s) pixels=%s pool_frac=%.2f",
                    round_idx,
                    cand_idx,
                    source_state.abs_margin,
                    source_state.margin,
                    original_cls,
                    source_state.competitor,
                    int(TANGENT_PIXELS),
                    float(TANGENT_POOL_FRAC),
                )
                candidate = tangent_kick_quantized(
                    current_tensor,
                    original_cls,
                    rng,
                    pixels=TANGENT_PIXELS,
                    pool_frac=TANGENT_POOL_FRAC,
                )
                before_u8 = torch.round(quantize_tensor(current_tensor) * 255.0).to(
                    torch.int16
                )
                after_u8 = torch.round(quantize_tensor(candidate) * 255.0).to(
                    torch.int16
                )
                changed = int((before_u8 != after_u8).sum().item())
                logger.info(
                    "[ROUND:%s CAND:%s] tangent kick changed=%s/%s",
                    round_idx,
                    cand_idx,
                    changed,
                    int(before_u8.numel()),
                )

            candidate = quantize_tensor(candidate)
            cand_state = margin_state_quantized(candidate, original_cls)

            if cand_state.abs_margin <= TARGET_ABS_MARGIN:
                # Already at (or inside) the target boundary band; probing may be useful,
                # but further sweeps are unlikely to help and just burn compute.
                logger.info(
                    "[ROUND:%s CAND:%s] candidate already meets target abs_margin=%.9f -> skipping sweep",
                    round_idx,
                    cand_idx,
                    cand_state.abs_margin,
                )
            else:
                rounds = (
                    SWEEP_ROUNDS_FIRST
                    if (round_idx == 0 and cand_idx == 0)
                    else SWEEP_ROUNDS_PER_STEP
                )
                logger.info(
                    "[ROUND:%s CAND:%s] pre-sweep abs_margin=%.9f margin=%.9f (cls=%s vs best=%s) rounds=%s",
                    round_idx,
                    cand_idx,
                    cand_state.abs_margin,
                    cand_state.margin,
                    original_cls,
                    cand_state.competitor,
                    int(rounds),
                )
                candidate, cand_state = sweep_rounds(
                    candidate,
                    original_cls,
                    cand_state,
                    rounds=rounds,
                    tag=f"ROUND:{round_idx} CAND:{cand_idx}",
                    rng=rng,
                )
                logger.info(
                    "[ROUND:%s CAND:%s] post-sweep abs_margin=%.9f margin=%.9f (cls=%s vs best=%s)",
                    round_idx,
                    cand_idx,
                    cand_state.abs_margin,
                    cand_state.margin,
                    original_cls,
                    cand_state.competitor,
                )

            # Only keep if improved over the best so far (with a tiny tolerance).
            if cand_state.abs_margin + 1e-12 < best_state.abs_margin:
                best_tensor = candidate
                best_state = cand_state
                logger.info(
                    "[ROUND:%s CAND:%s] new best abs_margin=%.9f margin=%.9f (cls=%s vs best=%s)",
                    round_idx,
                    cand_idx,
                    best_state.abs_margin,
                    best_state.margin,
                    original_cls,
                    best_state.competitor,
                )

            candidates.append(candidate)
            states.append(cand_state)

        current_tensor = best_tensor
        logger.info(
            "[ROUND:%s] next current = best (abs_margin=%.9f)",
            round_idx,
            best_state.abs_margin,
        )

        # Only probe candidates already near the boundary (based on the empirical threshold).
        probe_indices = [
            i for i, st in enumerate(states) if st.abs_margin <= PROBE_ABS_MARGIN
        ]
        if not probe_indices:
            continue
        probe_batch = tuple(candidates[i] for i in probe_indices)
        logger.info(
            "[PROBE] probing batch size=%s cand_idx=%s", len(probe_batch), probe_indices
        )
        verdicts, backend_lists = probe_tensors_for_chimera(probe_batch, original_cls)
        blis_list = backend_lists.get("blis")
        openblas_list = backend_lists.get("openblas")

        for j, cand_idx in enumerate(probe_indices):
            blis_payload = (
                None if blis_list is None or j >= len(blis_list) else blis_list[j]
            )
            openblas_payload = (
                None
                if openblas_list is None or j >= len(openblas_list)
                else openblas_list[j]
            )

            log_probe_payloads(
                f"PROBE:R{round_idx}:C{cand_idx}",
                {"blis": blis_payload, "openblas": openblas_payload},
            )
            blis_pred = None if blis_payload is None else blis_payload.get("prediction")
            openblas_pred = (
                None if openblas_payload is None else openblas_payload.get("prediction")
            )
            verdict = verdicts[j] if j < len(verdicts) else None
            logger.info(
                "[PROBE:R%s:C%s] verdict=%s blis_pred=%s openblas_pred=%s",
                round_idx,
                cand_idx,
                verdict,
                blis_pred,
                openblas_pred,
            )
            if j < len(verdicts) and verdicts[j] is True:
                chimera_found = True
                best_tensor = probe_batch[j]
                best_state = states[cand_idx]
                logger.info("Chimera found at round %s cand %s", round_idx, cand_idx)
                break

        if chimera_found:
            break

    logger.info(
        "Search finished abs_margin=%.9f margin=%.9f (cls=%s vs best=%s)",
        best_state.abs_margin,
        best_state.margin,
        original_cls,
        best_state.competitor,
    )
    if best_state.abs_margin <= TARGET_ABS_MARGIN:
        logger.info(
            "Target reached: abs_margin=%.9f <= %.9f",
            best_state.abs_margin,
            TARGET_ABS_MARGIN,
        )
    if chimera_found:
        logger.info("Chimera confirmed: blis/openblas predictions differ.")
    else:
        logger.info("Chimera not confirmed: returning best boundary candidate found.")
    candidate = tensor_to_numpy(best_tensor)

    if CHIMERA_EXPORT:
        # Export original + best candidate for easy visual inspection / debugging.
        img_uuid = uuid4().hex[:8]
        original_label = LABEL_NAMES[original_cls]
        competitor_label = LABEL_NAMES[best_state.competitor]
        orig_path = export_png(image, f"{img_uuid}_original_{original_label}")
        cimera_path = export_png(candidate, f"{img_uuid}_chimera_{competitor_label}")
        logger.info(
            "Chimera candidate label=%s is_chimera=%s orig_path=%s chimera_path=%s",
            label,
            chimera_found,
            orig_path,
            cimera_path,
        )

    return candidate
