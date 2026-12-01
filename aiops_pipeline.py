
"""AIOps KPI dataset pipeline for EASTKB.

Loads the first KPI subsequence from the official AIOps training CSV
and ground-truth HDF file.

Uses the paper-reported split sizes:
    Training:   6,790 observations
    Validation: 1,697 observations
    Testing:    8,784 observations

Applies train-only standardization, sliding window generation with
tail coverage, and point-level anomaly label alignment.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple, List

import numpy as np
import pandas as pd

from eastkb import sliding_windows


DEFAULT_DATA_DIR = Path(__file__).parent / "data" / "AIOps"

TRAIN_SIZE = 6790
VAL_SIZE = 1697
TEST_SIZE = 8784


@dataclass
class AIOpsDataset:
    kpi_id: str

    # Selected raw observations
    train_raw: np.ndarray
    test_raw: np.ndarray
    train_labels: np.ndarray
    val_labels: np.ndarray
    test_labels: np.ndarray

    # Fixed chronological splits
    train_split_raw: np.ndarray
    val_split_raw: np.ndarray

    # Standardized arrays
    train_split_scaled: np.ndarray
    val_split_scaled: np.ndarray
    test_scaled: np.ndarray

    # Training-only normalization parameters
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

    # Test anomaly metadata
    anomaly_segments: List[Tuple[int, int]]


def find_anomaly_segments(
    labels: np.ndarray,
) -> List[Tuple[int, int]]:
    """Identify continuous anomaly intervals [start, end)."""

    labels = np.asarray(labels, dtype=int)

    diffs = np.diff(
        np.concatenate([[0], labels, [0]])
    )

    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]

    return list(zip(starts.tolist(), ends.tolist()))


def load_aiops_dataset(
    data_dir: Path = DEFAULT_DATA_DIR,
    window: int = 16,
    stride: int = 8,
    eps: float = 1e-8,
) -> AIOpsDataset:
    """Load and validate the first AIOps KPI subsequence."""

    train_path = data_dir / "phase2_train.csv"
    test_path = data_dir / "phase2_ground_truth.hdf"

    if not train_path.exists():
        raise FileNotFoundError(
            f"AIOps training CSV not found: {train_path}"
        )

    if not test_path.exists():
        raise FileNotFoundError(
            f"AIOps ground-truth HDF file not found: {test_path}"
        )

    # 1. Load official training and testing files
    train_df = pd.read_csv(train_path)
    test_df = pd.read_hdf(test_path, key="data")

    required_columns = {"timestamp", "value", "label", "KPI ID"}

    if not required_columns.issubset(train_df.columns):
        raise ValueError("Training CSV is missing required columns")

    if not required_columns.issubset(test_df.columns):
        raise ValueError("Ground-truth HDF is missing required columns")

    # HDF KPI IDs may be UUID objects; convert them to strings
    train_df["KPI ID"] = train_df["KPI ID"].astype(str)
    test_df["KPI ID"] = test_df["KPI ID"].astype(str)

    # 2. Select the first KPI in the original CSV order
    kpi_id = train_df["KPI ID"].iloc[0]

    train_kpi = train_df[
        train_df["KPI ID"] == kpi_id
    ].sort_values("timestamp").reset_index(drop=True)

    test_kpi = test_df[
        test_df["KPI ID"] == kpi_id
    ].sort_values("timestamp").reset_index(drop=True)

    # 3. Extract the paper-reported observation counts
    required_train = TRAIN_SIZE + VAL_SIZE

    if len(train_kpi) < required_train:
        raise ValueError(
            f"First KPI has only {len(train_kpi)} training observations; "
            f"{required_train} are required."
        )

    if len(test_kpi) < TEST_SIZE:
        raise ValueError(
            f"First KPI has only {len(test_kpi)} test observations; "
            f"{TEST_SIZE} are required."
        )

    train_selected = train_kpi.iloc[:required_train]
    test_selected = test_kpi.iloc[:TEST_SIZE]

    # 4. Extract values and labels
    train_raw = train_selected["value"].to_numpy(
        dtype=np.float32
    ).reshape(-1, 1)

    train_labels = train_selected["label"].to_numpy(
        dtype=int
    )

    test_raw = test_selected["value"].to_numpy(
        dtype=np.float32
    ).reshape(-1, 1)

    test_labels = test_selected["label"].to_numpy(
        dtype=int
    )

    # Fixed chronological training/validation split
    train_split_raw = train_raw[:TRAIN_SIZE]
    val_split_raw = train_raw[TRAIN_SIZE:]

    train_labels_split = train_labels[:TRAIN_SIZE]
    val_labels = train_labels[TRAIN_SIZE:]

    # 5. Validate dimensions and labels
    if train_raw.shape != (required_train, 1):
        raise ValueError(
            f"Unexpected training shape: {train_raw.shape}"
        )

    if test_raw.shape != (TEST_SIZE, 1):
        raise ValueError(
            f"Unexpected test shape: {test_raw.shape}"
        )

    if not np.isin(train_labels, [0, 1]).all():
        raise ValueError("Training labels must be binary (0 or 1)")

    if not np.isin(test_labels, [0, 1]).all():
        raise ValueError("Test labels must be binary (0 or 1)")

    if not np.isfinite(train_raw).all():
        raise ValueError("Non-finite values found in training data")

    if not np.isfinite(test_raw).all():
        raise ValueError("Non-finite values found in test data")

    # 6. Calculate normalization statistics using training data only
    mean = train_split_raw.mean(axis=0)
    std = train_split_raw.std(axis=0)

    zero_std_indices = np.where(std < eps)[0]

    safe_std = std.copy()
    safe_std[safe_std < eps] = 1.0

    train_split_scaled = (
        train_split_raw - mean
    ) / safe_std

    val_split_scaled = (
        val_split_raw - mean
    ) / safe_std

    test_scaled = (
        test_raw - mean
    ) / safe_std

    # 7. Verify scaled arrays
    if not np.isfinite(train_split_scaled).all():
        raise ValueError("Invalid values in scaled training data")

    if not np.isfinite(val_split_scaled).all():
        raise ValueError("Invalid values in scaled validation data")

    if not np.isfinite(test_scaled).all():
        raise ValueError("Invalid values in scaled test data")

    # 8. Generate sliding windows
    train_windows, train_starts = sliding_windows(
        train_split_scaled, window, stride
    )

    val_windows, val_starts = sliding_windows(
        val_split_scaled, window, stride
    )

    test_windows, test_starts = sliding_windows(
        test_scaled, window, stride
    )

    # 9. Verify complete test point-level coverage
    test_coverage = np.zeros(len(test_raw), dtype=int)

    for start in test_starts:
        test_coverage[start:start + window] += 1

    if (test_coverage < 1).any():
        raise RuntimeError(
            "Sliding windows failed to cover every test observation"
        )

    # 10. Extract test anomaly intervals
    anomaly_segments = find_anomaly_segments(test_labels)

    return AIOpsDataset(
        kpi_id=kpi_id,
        train_raw=train_raw,
        test_raw=test_raw,
        train_labels=train_labels_split,
        val_labels=val_labels,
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
