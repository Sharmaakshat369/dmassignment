"""SMD (Server Machine Dataset) pipeline for EASTKB.

Validates dimensions, 38-variable integrity, strict chronological 80/20 train/val split,
train-only standardization with zero-variance protection, sliding window generation with
tail coverage, and point-level anomaly label alignment.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, List, Dict, Any
import numpy as np

from eastkb import sliding_windows


DEFAULT_DATA_DIR = Path(__file__).parent / "data" / "SMD"


@dataclass
class SMDDataset:
    machine_id: str
    train_raw: np.ndarray          # Unscaled full training array (T_train, 38)
    test_raw: np.ndarray           # Unscaled test array (T_test, 38)
    test_labels: np.ndarray        # Binary ground truth labels (T_test,)
    
    # 80/20 chronological train/val splits (unscaled)
    train_split_raw: np.ndarray    # (T_tr, 38) first 80%
    val_split_raw: np.ndarray      # (T_va, 38) last 20%
    
    # Standardized arrays (scaled using train_split_raw mean & std only)
    train_split_scaled: np.ndarray
    val_split_scaled: np.ndarray
    test_scaled: np.ndarray
    
    # Normalization parameters (computed strictly on train_split_raw)
    mean: np.ndarray               # (38,)
    std: np.ndarray                # (38,)
    zero_std_indices: np.ndarray   # Indices of features with near-zero variance
    
    # Sliding windows (window=16, stride=4)
    train_windows: np.ndarray      # (W_tr, 16, 38)
    train_starts: np.ndarray       # (W_tr,)
    val_windows: np.ndarray        # (W_va, 16, 38)
    val_starts: np.ndarray         # (W_va,)
    test_windows: np.ndarray       # (W_te, 16, 38)
    test_starts: np.ndarray        # (W_te,)
    
    # Anomaly metadata
    anomaly_segments: List[Tuple[int, int]]  # [(start_idx, end_idx), ...]


def find_anomaly_segments(labels: np.ndarray) -> List[Tuple[int, int]]:
    """Identifies continuous anomaly intervals [start, end) from point-level binary labels."""
    labels = np.asarray(labels, dtype=int)
    diffs = np.diff(np.concatenate([[0], labels, [0]]))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return list(zip(starts.tolist(), ends.tolist()))


def load_smd_dataset(
    machine: str = "machine-1-1",
    data_dir: Path = DEFAULT_DATA_DIR,
    val_ratio: float = 0.2,
    window: int = 16,
    stride: int = 4,
    eps: float = 1e-8,
) -> SMDDataset:
    """Loads and validates SMD dataset strictly adhering to EASTKB specifications.
    
    Verification checks enforced:
    1. Dimensions: 38 variables per time step.
    2. Chronological 80/20 train/val split without shuffling.
    3. Train-only normalization: mean and std calculated strictly on train_split.
    4. Zero-variance protection: constant features have std clamped to 1.0 (no NaNs/Infs).
    5. Sliding windows: length=16, stride=4 with full tail coverage.
    6. Point-level alignment: test window start indices cover every test timestamp.
    7. Zero leakage: test data is never observed during normalization or splitting.
    """
    train_path = data_dir / "train" / f"{machine}.txt"
    test_path = data_dir / "test" / f"{machine}.txt"
    label_path = data_dir / "test_label" / f"{machine}.txt"

    if not train_path.exists():
        raise FileNotFoundError(f"SMD train file not found: {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"SMD test file not found: {test_path}")
    if not label_path.exists():
        raise FileNotFoundError(f"SMD label file not found: {label_path}")

    # 1. Load raw data
    train_raw = np.loadtxt(train_path, delimiter=",", dtype=np.float32)
    test_raw = np.loadtxt(test_path, delimiter=",", dtype=np.float32)
    test_labels = np.loadtxt(label_path, dtype=int)

    # 2. Check variable dimensions
    if train_raw.ndim != 2 or train_raw.shape[1] != 38:
        raise ValueError(f"Expected 38 features in train, got shape {train_raw.shape}")
    if test_raw.ndim != 2 or test_raw.shape[1] != 38:
        raise ValueError(f"Expected 38 features in test, got shape {test_raw.shape}")
    if len(test_raw) != len(test_labels):
        raise ValueError(f"Test length {len(test_raw)} does not match label length {len(test_labels)}")

    # 3. Chronological 80/20 train/val split (paper Table 1: 20% validation)
    cut = int(len(train_raw) * (1.0 - val_ratio))
    train_split_raw = train_raw[:cut]
    val_split_raw = train_raw[cut:]

    # 4. Standardization statistics computed strictly on train_split_raw (No leakage)
    mean = train_split_raw.mean(axis=0)
    std = train_split_raw.std(axis=0)
    zero_std_indices = np.where(std < eps)[0]
    
    # Safe std: clamp near-zero std to 1.0 so constant features become zero-centered constants
    safe_std = std.copy()
    safe_std[safe_std < eps] = 1.0

    train_split_scaled = (train_split_raw - mean) / safe_std
    val_split_scaled = (val_split_raw - mean) / safe_std
    test_scaled = (test_raw - mean) / safe_std

    # Sanity check: Ensure no NaN or Inf
    assert not np.isnan(train_split_scaled).any(), "NaN found in scaled training split"
    assert not np.isnan(val_split_scaled).any(), "NaN found in scaled validation split"
    assert not np.isnan(test_scaled).any(), "NaN found in scaled test set"

    # 5. Sliding window generation with tail coverage
    train_windows, train_starts = sliding_windows(train_split_scaled, window, stride)
    val_windows, val_starts = sliding_windows(val_split_scaled, window, stride)
    test_windows, test_starts = sliding_windows(test_scaled, window, stride)

    # 6. Verify full test point-level coverage
    test_coverage = np.zeros(len(test_raw), dtype=int)
    for s in test_starts:
        test_coverage[s:s + window] += 1
    if (test_coverage < 1).any():
        raise RuntimeError("Sliding window generation failed to achieve complete test point coverage")

    # 7. Extract anomaly segment intervals
    anomaly_segments = find_anomaly_segments(test_labels)

    return SMDDataset(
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
