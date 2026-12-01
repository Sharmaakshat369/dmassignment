
"""ASD (Application Server Dataset) pipeline for EASTKB.

Loads OMI-7, OMI-8, or OMI-9 independently.
Preserves the original [0, 1]-scaled data.
Uses chronological 80/20 train/validation splitting.
Generates sliding windows using ASD settings: window=16, stride=8.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple
import pickle

import numpy as np

from eastkb import sliding_windows


DEFAULT_DATA_DIR = Path(__file__).parent / "data" / "ASD"

ASD_MACHINES = ("omi-7", "omi-8", "omi-9")


@dataclass
class ASDDataset:
    machine_id: str

    # Original author-provided data
    train_raw: np.ndarray
    test_raw: np.ndarray
    test_labels: np.ndarray

    # Chronological 80/20 split of training data
    train_split_raw: np.ndarray
    val_split_raw: np.ndarray

    # ASD data is already scaled by its source.
    # These fields retain the same interface as the SMD pipeline.
    train_split_scaled: np.ndarray
    val_split_scaled: np.ndarray
    test_scaled: np.ndarray

    # No additional normalization is performed.
    mean: np.ndarray
    std: np.ndarray
    zero_std_indices: np.ndarray

    # Sliding windows
    train_windows: np.ndarray
    train_starts: np.ndarray
    val_windows: np.ndarray
    val_starts: np.ndarray
    test_windows: np.ndarray
    test_starts: np.ndarray

    # Continuous anomaly intervals [start, end)
    anomaly_segments: List[Tuple[int, int]]


def load_pickle(path: Path) -> np.ndarray:
    """Loads a NumPy array stored in a pickle file."""

    if not path.exists():
        raise FileNotFoundError(f"ASD file not found: {path}")

    with path.open("rb") as f:
        data = pickle.load(f)

    return np.asarray(data)


def find_anomaly_segments(
    labels: np.ndarray,
) -> List[Tuple[int, int]]:
    """Finds continuous anomaly intervals [start, end)."""

    labels = np.asarray(labels, dtype=int)

    diffs = np.diff(
        np.concatenate(([0], labels, [0]))
    )

    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]

    return list(zip(starts.tolist(), ends.tolist()))


def load_asd_dataset(
    machine: str = "omi-7",
    data_dir: Path = DEFAULT_DATA_DIR,
    val_ratio: float = 0.2,
    window: int = 16,
    stride: int = 8,
) -> ASDDataset:
    """Loads one ASD machine and prepares its training and test windows."""

    machine = machine.lower()

    if machine not in ASD_MACHINES:
        raise ValueError(
            f"Unknown ASD machine: {machine}. "
            f"Choose one of {ASD_MACHINES}"
        )

    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1.")

    if window <= 0 or stride <= 0:
        raise ValueError("window and stride must be positive.")

    # --------------------------------------------------
    # 1. Load the official ASD files
    # --------------------------------------------------

    train_path = data_dir / f"{machine}_train.pkl"
    test_path = data_dir / f"{machine}_test.pkl"
    label_path = data_dir / f"{machine}_test_label.pkl"

    train_raw = load_pickle(train_path).astype(np.float32)
    test_raw = load_pickle(test_path).astype(np.float32)
    test_labels = load_pickle(label_path)

    # --------------------------------------------------
    # 2. Validate data dimensions
    # --------------------------------------------------

    if train_raw.ndim != 2:
        raise ValueError(
            f"Expected 2D training data, got {train_raw.shape}"
        )

    if test_raw.ndim != 2:
        raise ValueError(
            f"Expected 2D test data, got {test_raw.shape}"
        )

    if train_raw.shape[1] != 19 or test_raw.shape[1] != 19:
        raise ValueError(
            "ASD must contain 19 variables per timestamp. "
            f"Train: {train_raw.shape}, Test: {test_raw.shape}"
        )

    test_labels = np.asarray(test_labels).reshape(-1)

    if len(test_raw) != len(test_labels):
        raise ValueError(
            f"Test observations ({len(test_raw)}) do not match "
            f"labels ({len(test_labels)})."
        )

    # --------------------------------------------------
    # 3. Validate values and labels
    # --------------------------------------------------

    for name, array in (
        ("train", train_raw),
        ("test", test_raw),
        ("test labels", test_labels),
    ):
        if not np.isfinite(array).all():
            raise ValueError(f"NaN or Inf found in {name} data.")

    if not np.isin(test_labels, [0, 1]).all():
        raise ValueError("Test labels must contain only 0 and 1.")

    test_labels = test_labels.astype(np.int64)

    # The official ASD files are already scaled to [0, 1].
    tolerance = 1e-6

    if (
        train_raw.min() < -tolerance
        or train_raw.max() > 1.0 + tolerance
        or test_raw.min() < -tolerance
        or test_raw.max() > 1.0 + tolerance
    ):
        raise ValueError(
            "Expected ASD data to be scaled to [0, 1]. "
            "Inspect the source data before applying normalization."
        )

    # --------------------------------------------------
    # 4. Chronological train/validation split
    # --------------------------------------------------

    cut = int(len(train_raw) * (1.0 - val_ratio))

    train_split_raw = train_raw[:cut].copy()
    val_split_raw = train_raw[cut:].copy()

    if len(train_split_raw) < window or len(val_split_raw) < window:
        raise ValueError(
            "Training or validation split is shorter than the window."
        )

    # --------------------------------------------------
    # 5. Preserve original ASD scaling
    # --------------------------------------------------

    train_split_scaled = train_split_raw.copy()
    val_split_scaled = val_split_raw.copy()
    test_scaled = test_raw.copy()

    # Metadata only: these are NOT used to transform the data.
    mean = train_split_raw.mean(axis=0)
    std = train_split_raw.std(axis=0)
    zero_std_indices = np.where(std < 1e-8)[0]

    # --------------------------------------------------
    # 6. Generate sliding windows
    # --------------------------------------------------

    train_windows, train_starts = sliding_windows(
        train_split_scaled, window, stride
    )

    val_windows, val_starts = sliding_windows(
        val_split_scaled, window, stride
    )

    test_windows, test_starts = sliding_windows(
        test_scaled, window, stride
    )

    # --------------------------------------------------
    # 7. Verify test timestamp coverage
    # --------------------------------------------------

    test_coverage = np.zeros(len(test_raw), dtype=np.int32)

    for start in test_starts:
        test_coverage[start:start + window] += 1

    if (test_coverage == 0).any():
        raise RuntimeError(
            "Some test timestamps are not covered by sliding windows."
        )

    # --------------------------------------------------
    # 8. Extract anomaly intervals
    # --------------------------------------------------

    anomaly_segments = find_anomaly_segments(test_labels)

    return ASDDataset(
        machine_id=machine,
        train_raw=train_raw,
        test_raw=test_raw,
        test_labels=test_labels,
        train_split_raw=train_split_raw,
        val_split_raw=val_split_raw,
        train_split_scaled=train_split_scaled,
        val_split_scaled=val_split_scaled,
        test_scaled=test_scaled,
        mean=mean,
        std=std,
        zero_std_indices=zero_std_indices,
        train_windows=train_windows,
        train_starts=train_starts,
        val_windows=val_windows,
        val_starts=val_starts,
        test_windows=test_windows,
        test_starts=test_starts,
        anomaly_segments=anomaly_segments,
    )
