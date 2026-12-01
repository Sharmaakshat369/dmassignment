
from asd_pipeline import load_asd_dataset

machines = ["omi-7", "omi-8", "omi-9"]

for machine in machines:
    print("\n" + "=" * 50)
    print(f"Testing {machine}")
    print("=" * 50)

    dataset = load_asd_dataset(machine=machine)

    print("Training raw:", dataset.train_raw.shape)
    print("Training split:", dataset.train_split_raw.shape)
    print("Validation split:", dataset.val_split_raw.shape)
    print("Test raw:", dataset.test_raw.shape)

    print("Training windows:", dataset.train_windows.shape)
    print("Validation windows:", dataset.val_windows.shape)
    print("Testing windows:", dataset.test_windows.shape)

    print("Test labels:", dataset.test_labels.shape)
    print("Anomaly segments:", len(dataset.anomaly_segments))
