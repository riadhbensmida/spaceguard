"""Environment, dependency, and dataset verification script for SpaceGuard."""

from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import sys


# Mapping of pip package names to their Python import module names.
REQUIRED_PACKAGES: list[tuple[str, str]] = [
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("scikit-learn", "sklearn"),
    ("imbalanced-learn", "imblearn"),
    ("scipy", "scipy"),
    ("jupyter", "jupyter"),
    ("ipykernel", "ipykernel"),
    ("joblib", "joblib"),
    ("requests", "requests"),
    ("openpyxl", "openpyxl"),
    ("streamlit", "streamlit"),
]

# Resolve paths relative to the repository root (parent of src/).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "spaceguard1.csv"


def check_packages() -> bool:
    """Verify that all required libraries can be imported and print their versions."""
    all_ok = True
    print("\n--- Checking Required Libraries ---")
    for dist_name, import_name in REQUIRED_PACKAGES:
        try:
            import_module(import_name)
            pkg_version = version(dist_name)
            print(f"[OK]   {dist_name:<18} version: {pkg_version}")
        except (ImportError, PackageNotFoundError) as exc:
            print(f"[FAIL] {dist_name:<18} error: {exc}")
            all_ok = False
    return all_ok


def check_dataset(dataset_path: Path) -> bool:
    """Verify that the raw dataset exists and can be loaded with pandas."""
    print("\n--- Checking Dataset ---")
    print(f"Expected path: {dataset_path}")
    if not dataset_path.is_file():
        print("[FAIL] Dataset file not found.")
        return False

    try:
        pandas = import_module("pandas")
        df = pandas.read_csv(dataset_path)
        rows, cols = df.shape
        print(f"[OK]   Dataset loaded successfully: {rows} rows, {cols} columns")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"[FAIL] Could not load dataset: {exc}")
        return False


def main() -> int:
    """Run full environment diagnostics and return exit code 0 on success."""
    print("=== SpaceGuard Environment Check ===")
    print(f"Python version   : {sys.version.split()[0]}")
    print(f"Python executable: {sys.executable}")

    packages_ok = check_packages()
    dataset_ok = check_dataset(DATASET_PATH)

    print("\n--- Summary ---")
    if packages_ok and dataset_ok:
        print("Environment is correctly configured and ready for SpaceGuard development.")
        return 0

    print("Environment check failed. Please review the errors above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

