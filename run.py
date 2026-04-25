#!/usr/bin/env python3
"""
MoodLens orchestration entrypoint.

This script can:
1. Install dependencies
2. Download/verify FER-2013 dataset
3. Train model (optional)
4. Evaluate model (optional)
5. Run real-time inference (optional)
"""

import argparse
import importlib.util
import platform
import subprocess
import sys
import time
from pathlib import Path


class Colors:
    """ANSI color helper."""

    HEADER = "\033[95m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    END = "\033[0m"
    BOLD = "\033[1m"


REQUIREMENT_IMPORT_MAP = {
    "opencv-python": "cv2",
    "scikit-learn": "sklearn",
    "Pillow": "PIL",
    "tensorflow": "tensorflow",
    "numpy": "numpy",
    "pandas": "pandas",
    "matplotlib": "matplotlib",
    "requests": "requests",
    "tqdm": "tqdm",
    "kaggle": "kaggle",
    "flask": "flask",
    "psutil": "psutil",
}


def print_header(text):
    print(f"\n{Colors.BOLD}{Colors.CYAN}{'=' * 70}")
    print(text)
    print(f"{'=' * 70}{Colors.END}\n")


def print_success(text):
    print(f"{Colors.GREEN}[OK] {text}{Colors.END}")


def print_warning(text):
    print(f"{Colors.YELLOW}[WARN] {text}{Colors.END}")


def print_error(text):
    print(f"{Colors.RED}[ERROR] {text}{Colors.END}")


def print_info(text):
    print(f"{Colors.BLUE}[INFO] {text}{Colors.END}")


def check_python_version():
    """Check Python version (requires 3.8+)."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print_error(f"Python 3.8+ required, found {version.major}.{version.minor}")
        return False
    print_success(f"Python {version.major}.{version.minor}.{version.micro}")
    return True


def parse_requirements(requirements_file):
    packages = []
    for line in requirements_file.read_text(encoding="utf-8").splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("#"):
            continue
        for splitter in ("==", ">=", "<=", "!=", "~=", ">"):
            if splitter in cleaned:
                cleaned = cleaned.split(splitter)[0].strip()
                break
        packages.append(cleaned)
    return packages


def resolve_import_name(package_name):
    return REQUIREMENT_IMPORT_MAP.get(package_name, package_name.replace("-", "_"))


def install_dependencies():
    """Install dependencies from requirements.txt when missing."""
    print_header("Checking Dependencies")

    requirements_file = Path("requirements.txt")
    if not requirements_file.exists():
        print_error("requirements.txt not found")
        return False

    required_packages = parse_requirements(requirements_file)
    missing_packages = []

    for package in required_packages:
        import_name = resolve_import_name(package)
        is_available = importlib.util.find_spec(import_name) is not None
        if is_available:
            print_success(f"{package} is installed")
        else:
            missing_packages.append(package)
            print_warning(f"{package} is missing")

    if not missing_packages:
        print_success("All dependencies are already installed")
        return True

    print_info("Installing missing dependencies from requirements.txt...")
    cmd = [sys.executable, "-m", "pip", "install", "-r", str(requirements_file)]
    print_info(f"Running: {' '.join(cmd)}")

    try:
        subprocess.run(cmd, check=True)
        print_success("Dependency installation completed")
        return True
    except subprocess.CalledProcessError as exc:
        print_error(f"Dependency installation failed: {exc}")
        return False


def download_dataset():
    """Download FER-2013 dataset if missing."""
    print_header("Preparing Dataset")
    try:
        from dataset import DatasetDownloader
    except ImportError as exc:
        print_error(f"Could not import dataset downloader: {exc}")
        return False

    downloader = DatasetDownloader()
    if downloader.verify_dataset():
        print_success("Dataset already exists and is valid")
        return True

    print_info("Dataset not found. Starting download...")
    print_warning("This can take a few minutes.")

    if downloader.download():
        print_success("Dataset downloaded and verified")
        return True

    print_error("Dataset download failed")
    return False


def find_available_model(user_model=None):
    """Return best available model path."""
    candidates = []
    if user_model:
        user_path = Path(user_model)
        candidates.append(user_path)
        candidates.append(Path("models") / user_path.name)
    candidates.extend(
        [
            Path("models/emotion_model.h5"),
            Path("models/best_model.keras"),
            Path("models/moodlens_model.h5"),
            Path("models/moodlens_model.keras"),
            Path("emotion_model.h5"),
            Path("best_model.keras"),
            Path("moodlens_model.h5"),
            Path("moodlens_model.keras"),
        ]
    )

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def train_model():
    """Run training pipeline."""
    print_header("Training Model")
    try:
        from train import train_model as train_fn
    except ImportError as exc:
        print_error(f"Could not import train.py: {exc}")
        return False

    start = time.time()
    try:
        _, accuracy = train_fn()
    except Exception as exc:
        print_error(f"Training failed: {exc}")
        return False

    elapsed = time.time() - start
    print_success(f"Training finished in {elapsed / 60:.1f} minutes")
    print_info(f"Final test accuracy: {accuracy * 100:.2f}%")
    return True


def evaluate_model(model_path, test_dir, use_tta=True):
    """Run evaluation pipeline."""
    print_header("Evaluating Model")
    try:
        from evaluate import evaluate
    except ImportError as exc:
        print_error(f"Could not import evaluate.py: {exc}")
        return False

    results = evaluate(
        model_path=str(model_path),
        test_dir=str(test_dir),
        use_tta=use_tta,
    )
    print_info(
        "Evaluation summary: baseline="
        f"{results['baseline_accuracy'] * 100:.2f}%"
        + (
            f", tta={results['tta_accuracy'] * 100:.2f}%"
            if results["tta_accuracy"] is not None
            else ""
        )
    )
    return True


def launch_inference(model_path=None):
    """Start real-time MoodLens inference."""
    print_header("Launching MoodLens Inference")
    try:
        from inference import RealTimeEmotionDetector
    except ImportError as exc:
        print_error(f"Could not import inference.py: {exc}")
        return False

    try:
        detector = RealTimeEmotionDetector(model_path=str(model_path) if model_path else None)
        detector.run()
        return True
    except Exception as exc:
        print_error(f"Inference failed: {exc}")
        return False


def check_hardware():
    """Print lightweight hardware info."""
    print_header("Hardware Check")
    try:
        import tensorflow as tf

        gpus = tf.config.list_physical_devices("GPU")
        if gpus:
            print_success(f"GPU detected: {len(gpus)}")
            for gpu in gpus:
                print_info(f"  - {gpu.name}")
        else:
            print_warning("No GPU detected, CPU mode will be used")
    except Exception:
        print_warning("Could not detect GPU state")

    try:
        import psutil

        ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        print_info(f"RAM: {ram_gb:.1f} GB")
    except Exception:
        print_info("RAM details unavailable (psutil not installed)")


def parse_args():
    parser = argparse.ArgumentParser(description="MoodLens project runner.")
    parser.add_argument("--skip-install", action="store_true", help="Skip dependency installation check.")
    parser.add_argument("--skip-download", action="store_true", help="Skip dataset download/verification.")
    parser.add_argument("--train", action="store_true", help="Run model training.")
    parser.add_argument("--evaluate", action="store_true", help="Run model evaluation.")
    parser.add_argument("--inference", action="store_true", help="Run real-time inference.")
    parser.add_argument("--model", default=None, help="Optional model path override.")
    parser.add_argument("--test-dir", default="data/fer2013/test", help="Test directory for evaluation.")
    parser.add_argument("--no-tta", action="store_true", help="Disable TTA during evaluation.")
    return parser.parse_args()


def main():
    args = parse_args()

    if platform.system() == "Windows":
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
        except Exception:
            pass

    print(f"\n{Colors.BOLD}{Colors.GREEN}")
    print("+--------------------------------------------------------------------+")
    print("|                            MoodLens                                |")
    print("|        Real-Time Facial Emotion Recognition and Analysis           |")
    print("+--------------------------------------------------------------------+")
    print(Colors.END)

    if not check_python_version():
        sys.exit(1)

    check_hardware()

    if not args.skip_install and not install_dependencies():
        print_error("Stopping because dependencies are not ready.")
        sys.exit(1)

    # Only enforce dataset if we need training or evaluation.
    if (args.train or args.evaluate) and not args.skip_download:
        if not download_dataset():
            print_error("Stopping because dataset is not ready.")
            sys.exit(1)

    model_path = find_available_model(args.model)

    if args.train:
        if not train_model():
            sys.exit(1)
        model_path = find_available_model(args.model)

    if args.evaluate:
        if model_path is None:
            print_error("No model found for evaluation. Train first or pass --model.")
            sys.exit(1)
        if not evaluate_model(model_path, Path(args.test_dir), use_tta=not args.no_tta):
            sys.exit(1)

    run_inference = args.inference or not (args.train or args.evaluate or args.inference)
    if run_inference:
        if model_path is None:
            print_error("No model found for inference. Train first or pass --model.")
            sys.exit(1)
        launch_inference(model_path)


if __name__ == "__main__":
    main()
