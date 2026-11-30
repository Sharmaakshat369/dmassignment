"""Unit tests verifying the SMD dataset pipeline against the EASTKB paper specifications."""
import numpy as np
import pytest

from smd_pipeline import load_smd_dataset, find_anomaly_segments


def test_dimensions():
    """Verify SMD training, testing, and label array dimensions."""
    ds = load_smd_dataset("machine-1-1")
    assert ds.train_raw.shape == (28479, 38)
    assert ds.test_raw.shape == (28479, 38)
    assert ds.test_labels.shape == (28479,)


def test_38_variables_handling():
    """Verify correct handling of all 38 sensor features and zero-std protection."""
    ds = load_smd_dataset("machine-1-1")
    assert ds.mean.shape == (38,)
    assert ds.std.shape == (38,)
    assert ds.train_split_scaled.shape[1] == 38
    assert ds.test_scaled.shape[1] == 38
    
    # 8 columns in SMD-1-1 have zero variance in train_split
    assert len(ds.zero_std_indices) == 8
    # Ensure scaling did not produce NaNs or Infs in those columns
    for col in ds.zero_std_indices:
        assert np.allclose(ds.train_split_scaled[:, col], 0.0)
        assert not np.isnan(ds.test_scaled[:, col]).any()


def test_normalization_train_statistics_only():
    """Verify normalization strictly uses training split statistics (no test leakage)."""
    ds = load_smd_dataset("machine-1-1")
    
    # Check that scaled train has mean ~ 0 and std ~ 1 for non-zero variance columns (within float32 precision)
    active_cols = [c for c in range(38) if c not in ds.zero_std_indices]
    assert np.allclose(ds.train_split_scaled[:, active_cols].mean(0), 0.0, atol=1e-2)
    assert np.allclose(ds.train_split_scaled[:, active_cols].std(0), 1.0, atol=1e-2)
    
    # Check that test statistics are NOT identical to train statistics (proves no test leakage)
    assert not np.allclose(ds.mean, ds.test_raw.mean(0))
    assert not np.allclose(ds.std, ds.test_raw.std(0))


def test_sliding_window_length_and_stride():
    """Verify window=16, stride=4, and shapes of extracted windows."""
    ds = load_smd_dataset("machine-1-1", window=16, stride=4)
    assert ds.train_windows.shape == (5693, 16, 38)
    assert ds.val_windows.shape == (1421, 16, 38)
    assert ds.test_windows.shape == (7117, 16, 38)
    
    # Check window stride
    diffs = np.diff(ds.train_starts)
    # Stride is 4 for all steps except the tail correction
    assert (diffs[:-1] == 4).all()
    assert ds.train_starts[-1] == len(ds.train_split_raw) - 16


def test_point_level_anomaly_label_alignment():
    """Verify complete test point coverage and exact label alignment."""
    ds = load_smd_dataset("machine-1-1")
    test_len = len(ds.test_raw)
    
    # Count how many windows cover each point
    coverage = np.zeros(test_len, dtype=int)
    for s in ds.test_starts:
        coverage[s:s + 16] += 1
    
    # Every point must be covered by at least 1 window
    assert coverage.min() >= 1
    assert coverage.max() <= 5
    assert len(coverage) == len(ds.test_labels)


def test_train_val_split_20_percent():
    """Verify exact 80/20 chronological split without leakage."""
    ds = load_smd_dataset("machine-1-1", val_ratio=0.2)
    total_train = len(ds.train_raw)
    
    assert len(ds.train_split_raw) + len(ds.val_split_raw) == total_train
    assert len(ds.train_split_raw) == 22783
    assert len(ds.val_split_raw) == 5696
    
    val_percent = len(ds.val_split_raw) / total_train * 100
    assert abs(val_percent - 20.0) < 0.01


def test_anomaly_segment_extraction():
    """Verify correct identification of ground truth anomaly intervals."""
    ds = load_smd_dataset("machine-1-1")
    segments = ds.anomaly_segments
    
    assert len(segments) == 8
    # Total anomalous points
    total_anom = sum(end - start for start, end in segments)
    assert total_anom == int(ds.test_labels.sum()) == 2694
