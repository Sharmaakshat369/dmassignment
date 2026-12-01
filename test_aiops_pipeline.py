
"""Test the AIOps dataset pipeline."""

from aiops_pipeline import load_aiops_dataset


def main():
    dataset = load_aiops_dataset()

    print("=" * 60)
    print("EASTKB - AIOPS PIPELINE TEST")
    print("=" * 60)

    print("\nKPI ID:", dataset.kpi_id)

    print("\nRaw observation counts:")
    print("Training:", len(dataset.train_raw))
    print("  Training split:", len(dataset.train_split_raw))
    print("  Validation split:", len(dataset.val_split_raw))
    print("Testing:", len(dataset.test_raw))

    print("\nWindow shapes:")
    print("Training:", dataset.train_windows.shape)
    print("Validation:", dataset.val_windows.shape)
    print("Testing:", dataset.test_windows.shape)

    print("\nLabel counts:")
    print("Training anomalies:", int(dataset.train_labels.sum()))
    print("Validation anomalies:", int(dataset.val_labels.sum()))
    print("Testing anomalies:", int(dataset.test_labels.sum()))

    print("\nNormalization:")
    print("Mean:", dataset.mean)
    print("Std:", dataset.std)
    print("Zero-variance features:", dataset.zero_std_indices)

    print("\nAnomaly segments:", len(dataset.anomaly_segments))

    print("\nFirst test windows:")
    print(dataset.test_starts[:5])

    print("\nLast test windows:")
    print(dataset.test_starts[-5:])

    print("\nPipeline test completed successfully.")


if __name__ == "__main__":
    main()
