
import pickle
from pathlib import Path
import numpy as np

DATA_DIR = Path("data/ASD")

FILES = [
    "omi-7_train.pkl",
    "omi-7_test.pkl",
    "omi-7_test_label.pkl",
    "omi-8_train.pkl",
    "omi-8_test.pkl",
    "omi-8_test_label.pkl",
    "omi-9_train.pkl",
    "omi-9_test.pkl",
    "omi-9_test_label.pkl",
]


def inspect_object(obj, name):
    print(f"\nFile: {name}")
    print("-" * 60)
    print("Object type:", type(obj))

    if isinstance(obj, dict):
        print("Dictionary keys:", list(obj.keys()))
        for key, value in obj.items():
            inspect_object(value, f"{name}[{key}]")
        return

    if isinstance(obj, (list, tuple)):
        print("Length:", len(obj))
        if len(obj) > 0:
            print("First element type:", type(obj[0]))
        return

    if hasattr(obj, "shape"):
        print("Shape:", obj.shape)

    if hasattr(obj, "dtype"):
        print("Data type:", obj.dtype)

    if hasattr(obj, "columns"):
        print("Columns:", list(obj.columns))

    try:
        arr = np.asarray(obj)
        print("Array shape:", arr.shape)

        if np.issubdtype(arr.dtype, np.number):
            print("Minimum:", np.nanmin(arr))
            print("Maximum:", np.nanmax(arr))
            print("NaN count:", np.isnan(arr).sum())
            print("Infinite count:", np.isinf(arr).sum())

            if "label" in name:
                print("Unique label values:", np.unique(arr, return_counts=True))

    except (TypeError, ValueError) as error:
        print("Could not convert to NumPy:", error)


def main():
    print("=" * 65)
    print("EASTKB - OFFICIAL ASD DATASET INSPECTION")
    print("=" * 65)

    for filename in FILES:
        path = DATA_DIR / filename

        if not path.exists():
            print(f"\nMISSING FILE: {filename}")
            continue

        with open(path, "rb") as file:
            obj = pickle.load(file)

        inspect_object(obj, filename)

    print("\nInspection completed.")


if __name__ == "__main__":
    main()
