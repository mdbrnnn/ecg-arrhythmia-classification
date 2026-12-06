from __future__ import annotations

import importlib
import platform
import sys


REQUIRED_PACKAGES = [
    "numpy",
    "pandas",
    "scipy",
    "matplotlib",
    "seaborn",
    "sklearn",
    "wfdb",
    "yaml",
    "tqdm",
    "torch",
    "imblearn",
    "joblib",
]


def main() -> None:
    print(f"Python: {sys.version.split()[0]}")
    print(f"Executable: {sys.executable}")
    print(f"Operating system: {platform.platform()}")

    failed = []
    for package in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(package)
            version = getattr(module, "__version__", "installed")
            print(f"[OK] {package}: {version}")
        except Exception as exc:
            failed.append(package)
            print(f"[FAILED] {package}: {exc}")

    if failed:
        raise SystemExit(
            "Missing or broken packages: "
            + ", ".join(failed)
            + ". See the installation instructions in README.md"
        )

    print("Environment check passed.")


if __name__ == "__main__":
    main()

