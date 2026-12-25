"""Lightweight D4-equivariant CNN for fluorescent spot colocalization classification.

Operates on canonical 11x11 crops represented as 2 scale-invariant channels:
- Channel 0: local 11x11 min-max intensity scaled to [0, 1].
- Channel 1: affine-invariant robust annular Z-score (median/MAD over r in (2.3, 4.8] px),
  clipped to [-6, +12] and scaled by 1/6, preventing bright edge neighbors from hijacking
  the dynamic range.

Architecture:
- `ParticleDetectionCNN()` wraps a 5-fold ensemble of compact native-11x11 CNNs trained
  with stratified 5-fold cross-validation, D4 dihedral symmetry augmentation, AdamW,
  BCEWithLogitsLoss, and inner-validation early stopping.
- `forward(x)` averages logits across all 8 D4 dihedral symmetries (4 rotations x 2 flips)
  and all folds, returning calibrated probabilities in [0.0, 1.0] via a single sigmoid.
"""

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset

from microlive.utils.device import get_device

CANONICAL_CROP_SIZE = 11
RESHAPE_IMAGE_SIZE = CANONICAL_CROP_SIZE  # Backward-compatible alias

_YY, _XX = np.mgrid[0:CANONICAL_CROP_SIZE, 0:CANONICAL_CROP_SIZE]
_RR = np.hypot(_YY - 5.0, _XX - 5.0)
_ANNULUS_MASK = (_RR > 2.3) & (_RR <= 4.8)


def preprocess_crop(crop) -> np.ndarray:
    """Convert a variable-size crop into a canonical (2, 11, 11) float32 tensor array.

    Handles PIL Images or NumPy arrays of any integer/float range (`[0, 1]` or `[0, 255]`),
    imputes non-finite values using finite crop statistics, center-crops axes > 11 px,
    edge-pads axes < 11 px, and returns `[local_minmax, clipped_robust_annular_z]`.
    """
    raw = np.asarray(crop, dtype=np.float32)
    if raw.ndim == 3:
        raw = raw[:, :, 0]
    if raw.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale crop, got shape {raw.shape}.")

    target = CANONICAL_CROP_SIZE
    h, w = raw.shape
    if h == 0 or w == 0:
        return np.zeros((2, target, target), dtype=np.float32)

    if not np.all(np.isfinite(raw)):
        finite_vals = raw[np.isfinite(raw)]
        if finite_vals.size == 0:
            return np.zeros((2, target, target), dtype=np.float32)
        arr = raw.copy()
        arr[np.isnan(arr)] = float(np.median(finite_vals))
        arr[np.isposinf(arr)] = float(np.max(finite_vals))
        arr[np.isneginf(arr)] = float(np.min(finite_vals))
    else:
        arr = raw
    if h > target:
        sy = (h - target) // 2
        arr = arr[sy:sy + target, :]
    elif h < target:
        py0 = (target - h) // 2
        arr = np.pad(arr, ((py0, target - h - py0), (0, 0)), mode="edge")

    if w > target:
        sx = (w - target) // 2
        arr = arr[:, sx:sx + target]
    elif w < target:
        px0 = (target - w) // 2
        arr = np.pad(arr, ((0, 0), (px0, target - w - px0)), mode="edge")

    mn = float(arr.min())
    mx = float(arr.max())
    if mx <= mn:
        return np.zeros((2, target, target), dtype=np.float32)

    ch0 = (arr - mn) / (mx - mn)
    bg = ch0[_ANNULUS_MASK]
    med = float(np.median(bg))
    mad = float(np.median(np.abs(bg - med))) * 1.4826
    std = float(np.std(bg))
    scale = max(mad, 0.5 * std, 1.0 / 255.0)
    ch1 = np.clip((ch0 - med) / scale, -6.0, 12.0) / 6.0
    return np.stack([ch0, ch1], axis=0).astype(np.float32, copy=False)


def random_rotate_image(image, rng=None):
    """Apply a random 90-degree rotation without mutating global RNG state."""
    arr = np.asarray(image)
    generator = rng if rng is not None else np.random.default_rng()
    k = int(generator.integers(0, 4))
    if k > 0:
        return np.ascontiguousarray(np.rot90(arr, k, axes=(-2, -1)))
    return arr.copy()


def _d4_views(x: torch.Tensor) -> torch.Tensor:
    """Stack all 8 dihedral D4 symmetries (4 rotations x 2 reflections) along batch dim."""
    views = []
    for k in range(4):
        rk = torch.rot90(x, k, dims=(-2, -1))
        views.append(rk)
        views.append(torch.flip(rk, dims=(-1,)))
    return torch.cat(views, dim=0)


def _augment_d4_numpy(x_all: np.ndarray, y_all: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Deterministically expand (N, C, H, W) crops across all 8 D4 symmetries."""
    xs, ys = [], []
    for k in range(4):
        rk = np.rot90(x_all, k=k, axes=(2, 3))
        xs.append(rk)
        ys.append(y_all)
        xs.append(np.flip(rk, axis=3))
        ys.append(y_all)
    return (
        np.ascontiguousarray(np.concatenate(xs, axis=0), dtype=np.float32),
        np.ascontiguousarray(np.concatenate(ys, axis=0), dtype=np.float32),
    )


def load_model(model, path):
    """Load a pure-tensor state dict safely onto the best available device."""
    device = get_device()
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()


def save_model(model, path="spot_detection_cnn.pth"):
    """Save model weights as pure CPU contiguous tensors for cross-platform loading."""
    clean_state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    torch.save(clean_state, path)
    print(f"Model state dictionary saved to {path}")


def predict_crops(model, list_crops, threshold=0.5, batch_size=256):
    """Run mini-batched calibrated CNN inference on a list of 2D grayscale crops.

    Returns:
        Tuple of `(flag_vector, probabilities)` where `flag_vector` is int `{0, 1}`
        and `probabilities` is float32 in `[0.0, 1.0]`.
    """
    if model is None:
        raise FileNotFoundError("ML spot detection model is None (weights unavailable).")
    if list_crops is None or len(list_crops) == 0:
        return np.array([], dtype=int), np.array([], dtype=np.float32)

    model.eval()
    device = get_device()
    model.to(device)

    batch_size = max(1, int(batch_size))
    prob_chunks = []

    with torch.no_grad():
        for start in range(0, len(list_crops), batch_size):
            batch_arrays = [
                preprocess_crop(crop) for crop in list_crops[start:start + batch_size]
            ]
            # Constant/flat patches have zero spatial contrast and cannot contain a spot.
            flat_mask = np.array(
                [float(arr[0].max()) <= float(arr[0].min()) for arr in batch_arrays],
                dtype=bool,
            )
            batch_tensor = torch.from_numpy(np.stack(batch_arrays, axis=0)).to(device)
            # model(x) already applies a single sigmoid and returns probabilities in [0, 1].
            probs = model(batch_tensor).float().reshape(-1).cpu().numpy()
            if np.any(flat_mask):
                probs[flat_mask] = 0.0
            prob_chunks.append(probs)

    ml_prediction_values = np.concatenate(prob_chunks).astype(np.float32, copy=False)
    flag_vector = (ml_prediction_values > threshold).astype(int)
    return flag_vector, ml_prediction_values


class _SpotFoldNet(nn.Module):
    """Compact native-11x11 CNN backbone for a single cross-validation fold."""

    def __init__(self, in_channels: int = 2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.SiLU(),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=0, bias=False),  # 11x11 -> 9x9
            nn.BatchNorm2d(32),
            nn.SiLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d((3, 3))  # Exact 3x3 partition of 9x9
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(32 * 9, 32),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(self.net(x)))


class ParticleDetectionCNN(nn.Module):
    """5-fold D4-equivariant native-11x11 CNN ensemble for spot classification.

    Instantiates with zero required arguments to match existing MicroLive callers.
    `forward(x)` returns calibrated probabilities in `[0.0, 1.0]`; use
    `forward_logits(x)` or `forward_fold_logits(x, fold_idx)` for BCEWithLogitsLoss training.
    """

    def __init__(self, num_folds: int = 5, in_channels: int = 2):
        super().__init__()
        self.num_folds = int(num_folds)
        self.in_channels = int(in_channels)
        self.folds = nn.ModuleList(
            [_SpotFoldNet(in_channels=self.in_channels) for _ in range(self.num_folds)]
        )

    def forward_fold_logits(
        self, x: torch.Tensor, fold_idx: int, d4_average: bool = False
    ) -> torch.Tensor:
        fold_net = self.folds[fold_idx]
        if not d4_average:
            return fold_net(x)
        batch_size = x.shape[0]
        stacked = _d4_views(x)
        return fold_net(stacked).reshape(8, batch_size, 1).mean(dim=0)

    def forward_logits(self, x: torch.Tensor, d4_average: bool = True) -> torch.Tensor:
        if d4_average:
            batch_size = x.shape[0]
            stacked = _d4_views(x)
            fold_logits = [
                fold_net(stacked).reshape(8, batch_size, 1).mean(dim=0)
                for fold_net in self.folds
            ]
        else:
            fold_logits = [fold_net(x) for fold_net in self.folds]
        return torch.stack(fold_logits, dim=0).mean(dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(x, d4_average=True))


def _list_labeled_crop_paths(image_dir):
    """Return sorted PNG crop paths and binary labels (0 for 'no_particle', else 1)."""
    crop_dir = Path(image_dir)
    all_images = sorted(
        str(p)
        for p in crop_dir.iterdir()
        if p.is_file() and p.suffix.lower() == ".png"
    )
    if not all_images:
        raise FileNotFoundError(f"No PNG crops found in '{crop_dir}'.")
    all_labels = [0 if "no_particle" in Path(p).name else 1 for p in all_images]
    return all_images, all_labels


class ParticleDataset(Dataset):
    """Deterministic stratified PyTorch Dataset for labeled spot crops."""

    def __init__(
        self,
        images_dir,
        subset: str = "train",
        use_transform: bool = False,
        n_splits: int = 5,
        fold: int = 0,
        seed: int = 42,
    ):
        self.images_dir = str(images_dir)
        self.use_transform = use_transform
        self.subset = subset
        self._rng = np.random.default_rng(seed + int(fold))

        all_images, all_labels = _list_labeled_crop_paths(self.images_dir)

        if subset == "all":
            self.images = all_images
            self.labels = all_labels
        elif subset in {"train", "valid", "test"}:
            if subset == "test":
                logging.warning(
                    "ParticleDataset subset='test' aliases the fold validation split ('valid')."
                )
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            splits = list(skf.split(all_images, all_labels))
            train_idx, valid_idx = splits[int(fold) % n_splits]
            selected = train_idx if subset == "train" else valid_idx
            self.images = [all_images[i] for i in selected]
            self.labels = [all_labels[i] for i in selected]
        else:
            raise ValueError(
                f"Unknown subset '{subset}'. Expected one of: 'train', 'valid', 'test', 'all'."
            )

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        with Image.open(self.images[idx]) as im:
            img = im.convert("L")
        tensor_np = preprocess_crop(img)
        if self.use_transform:
            tensor_np = random_rotate_image(tensor_np, rng=self._rng)
            if bool(self._rng.integers(0, 2)):
                tensor_np = np.ascontiguousarray(np.flip(tensor_np, axis=-1))
        return torch.from_numpy(np.ascontiguousarray(tensor_np)), self.labels[idx]


def validate(model, loader, criterion, device, fold_idx=None):
    """Evaluate sample-weighted average validation loss while preserving training mode."""
    reduction = getattr(criterion, "reduction", "mean")
    if reduction not in ("mean", "sum"):
        raise ValueError(
            f"Unsupported criterion reduction for validate(): {reduction!r}. "
            "Expected 'mean' or 'sum'."
        )
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_samples = 0
    try:
        with torch.no_grad():
            for inputs, labels in loader:
                batch_size = int(inputs.size(0))
                if batch_size == 0:
                    continue
                inputs = inputs.float().to(device)
                labels = labels.unsqueeze(1).float().to(device)
                if isinstance(criterion, nn.BCEWithLogitsLoss):
                    if fold_idx is not None:
                        outputs = model.forward_fold_logits(inputs, fold_idx, d4_average=True)
                    else:
                        outputs = model.forward_logits(inputs)
                else:
                    if fold_idx is not None:
                        outputs = torch.sigmoid(
                            model.forward_fold_logits(inputs, fold_idx, d4_average=True)
                        )
                    else:
                        outputs = model(inputs)
                batch_loss = float(criterion(outputs, labels).item())
                total_loss += batch_loss * batch_size if reduction == "mean" else batch_loss
                total_samples += batch_size
    finally:
        model.train(was_training)
    if total_samples == 0:
        raise ValueError("Validation loader yielded zero samples.")
    return total_loss / total_samples


def run_network(
    image_dir="training_crops",
    num_epochs=120,
    learning_rate=3e-3,
    batch_size=64,
    perform_validation=True,
    n_splits=5,
    seed=42,
):
    """Train a 5-fold D4-equivariant ParticleDetectionCNN with leak-free CV and early stopping.

    Outer folds are never touched during training or checkpoint selection. An inner stratified
    validation split selects the best epoch per fold, and strictly out-of-fold predictions
    are attached to `model.oof_evaluation`.
    """
    image_dir = Path(image_dir)
    files, raw_labels = _list_labeled_crop_paths(image_dir)
    labels = np.array(raw_labels, dtype=np.int64)
    crops = []
    for p in files:
        with Image.open(p) as im:
            crops.append(preprocess_crop(im.convert("L")))
    x_all = np.stack(crops, axis=0)

    # Train tiny 11x11 tensors on CPU for fast (~3s) and cross-platform deterministic runs.
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(int(seed))
        model = ParticleDetectionCNN(num_folds=n_splits, in_channels=2)
        criterion = nn.BCEWithLogitsLoss()
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

        oof_probs = np.zeros(len(labels), dtype=np.float32)
        fold_train_histories = []
        fold_val_histories = []

        for fold, (tr_full, te_idx) in enumerate(skf.split(x_all, labels)):
            if perform_validation:
                rng = np.random.default_rng(seed + fold)
                pos_tr = tr_full[labels[tr_full] == 1].copy()
                neg_tr = tr_full[labels[tr_full] == 0].copy()
                rng.shuffle(pos_tr)
                rng.shuffle(neg_tr)

                n_va_pos = min(max(1, len(pos_tr) // 6), len(pos_tr) - 1) if len(pos_tr) > 1 else 0
                n_va_neg = min(max(1, len(neg_tr) // 6), len(neg_tr) - 1) if len(neg_tr) > 1 else 0
                va_idx = np.concatenate([pos_tr[:n_va_pos], neg_tr[:n_va_neg]])
                tr_idx = np.setdiff1d(tr_full, va_idx) if va_idx.size > 0 else tr_full
                x_va_t = torch.from_numpy(x_all[va_idx]) if va_idx.size > 0 else None
                y_va_t = (
                    torch.from_numpy(labels[va_idx, None].astype(np.float32))
                    if va_idx.size > 0
                    else None
                )
            else:
                tr_idx = tr_full
                x_va_t = None
                y_va_t = None

            x_tr_aug, y_tr_aug = _augment_d4_numpy(x_all[tr_idx], labels[tr_idx])
            x_tr_t = torch.from_numpy(x_tr_aug)
            y_tr_t = torch.from_numpy(y_tr_aug[:, None])
            x_te_t = torch.from_numpy(x_all[te_idx])

            fold_seed = 100 + int(seed) + fold
            torch.default_generator.manual_seed(fold_seed)
            torch_gen = torch.Generator().manual_seed(fold_seed)
            fold_net = _SpotFoldNet(in_channels=2)
            model.folds[fold] = fold_net
            optimizer = optim.AdamW(fold_net.parameters(), lr=learning_rate, weight_decay=1e-2)

            best_val_loss = float("inf")
            best_state = None
            train_hist = []
            val_hist = []

            for _epoch in range(num_epochs):
                fold_net.train()
                perm = torch.randperm(len(x_tr_t), generator=torch_gen)
                running_loss = 0.0
                n_batches = 0
                for start in range(0, len(x_tr_t), batch_size):
                    bi = perm[start:start + batch_size]
                    optimizer.zero_grad()
                    logits = model.forward_fold_logits(x_tr_t[bi], fold, d4_average=False)
                    loss = criterion(logits, y_tr_t[bi])
                    loss.backward()
                    optimizer.step()
                    running_loss += loss.item()
                    n_batches += 1
                train_hist.append(running_loss / max(1, n_batches))

                if perform_validation and x_va_t is not None:
                    fold_net.eval()
                    with torch.no_grad():
                        val_logits = model.forward_fold_logits(x_va_t, fold, d4_average=True)
                        val_loss = criterion(val_logits, y_va_t).item()
                    val_hist.append(val_loss)
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_state = {k: v.detach().clone() for k, v in fold_net.state_dict().items()}
                else:
                    val_hist.append(float("nan"))

            if perform_validation and best_state is not None:
                fold_net.load_state_dict(best_state)

            fold_net.eval()
            with torch.no_grad():
                te_logits = model.forward_fold_logits(x_te_t, fold, d4_average=True)
                oof_probs[te_idx] = torch.sigmoid(te_logits).reshape(-1).detach().cpu().numpy().astype(np.float32)

            fold_train_histories.append(train_hist)
            fold_val_histories.append(val_hist)
            fold_acc = float(np.mean((oof_probs[te_idx] > 0.5) == labels[te_idx]))
            val_label = (
                f"{np.nanmin(val_hist):.4f}"
                if perform_validation and np.isfinite(val_hist).any()
                else "N/A"
            )
            print(
                f"Fold {fold + 1}/{n_splits} | Best Val Loss: {val_label} "
                f"| Held-Out Acc@0.50: {fold_acc:.1%}"
            )

    model.oof_evaluation = {
        "filenames": [Path(p).name for p in files],
        "labels": labels.copy(),
        "probabilities": oof_probs.copy(),
    }

    oof_acc = float(np.mean((oof_probs > 0.5) == labels))
    print(f"Overall Strict Out-of-Fold Acc@0.50: {oof_acc:.1%} ({int(np.sum((oof_probs > 0.5) == labels))}/{len(labels)})")

    training_losses = np.mean(fold_train_histories, axis=0).tolist()
    validation_losses = np.mean(fold_val_histories, axis=0).tolist()
    model.to(get_device())
    model.eval()
    return model, training_losses, validation_losses
