"""
MoodLens dataset helper.

Provides FER-2013 dataset verification and download helpers.
"""

import subprocess
import sys
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm


class DatasetDownloader:
    """Handles download and extraction of FER-2013 dataset."""

    def __init__(self, data_dir="data"):
        self.data_dir = Path(data_dir)
        self.fer_dir = self.data_dir / "fer2013"
        self.csv_path = self.fer_dir / "fer2013.csv"
        # Kaggle endpoint. Usually requires Kaggle API auth/session.
        self.download_url = "https://www.kaggle.com/api/v1/datasets/download/msambare/fer2013"

    def check_kaggle_auth(self):
        """Check whether Kaggle API credentials exist."""
        kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
        return kaggle_json.exists()

    def install_kaggle_api(self):
        """Install Kaggle API package if missing."""
        try:
            import kaggle  # noqa: F401
            return True
        except ImportError:
            print("Installing kaggle package...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "kaggle"])
            return True

    def download_with_kaggle_api(self):
        """Download using Kaggle API (requires auth)."""
        try:
            from kaggle.api.kaggle_api_extended import KaggleApi

            api = KaggleApi()
            api.authenticate()

            print("Downloading FER-2013 dataset via Kaggle API...")
            self.fer_dir.mkdir(parents=True, exist_ok=True)

            api.dataset_download_files("msambare/fer2013", path=str(self.fer_dir), unzip=True)
            return True
        except Exception as exc:
            print(f"Kaggle API download failed: {exc}")
            return False

    def download_direct(self):
        """Try direct HTTP download (may fail without Kaggle auth)."""
        print("Attempting direct download...")
        self.fer_dir.mkdir(parents=True, exist_ok=True)
        zip_path = self.fer_dir / "fer2013.zip"

        try:
            response = requests.get(self.download_url, stream=True, timeout=60)
            response.raise_for_status()

            total_size = int(response.headers.get("content-length", 0))
            with tqdm(total=total_size, unit="B", unit_scale=True, desc="Downloading") as pbar:
                with open(zip_path, "wb") as zip_file:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            zip_file.write(chunk)
                            pbar.update(len(chunk))

            print("Extracting archive...")
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(self.fer_dir)

            zip_path.unlink()
            return True
        except Exception as exc:
            print(f"Direct download failed: {exc}")
            if zip_path.exists():
                zip_path.unlink()
            return False

    def verify_dataset(self):
        """Check whether CSV format or folder format dataset exists."""
        if self.csv_path.exists() and self.csv_path.stat().st_size > 1024 * 1024:
            print(f"Dataset found at: {self.csv_path}")
            return True

        train_dir = self.fer_dir / "train"
        test_dir = self.fer_dir / "test"
        emotions = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]

        if train_dir.exists() and test_dir.exists():
            train_emotion_dirs = [d for d in train_dir.iterdir() if d.is_dir() and d.name.lower() in emotions]
            test_emotion_dirs = [d for d in test_dir.iterdir() if d.is_dir() and d.name.lower() in emotions]

            if len(train_emotion_dirs) >= 5 and len(test_emotion_dirs) >= 5:
                print(f"Dataset found in folder format at: {self.fer_dir}")
                print(f"  Train folder: {train_dir}")
                print(f"  Test folder: {test_dir}")
                return True

        return False

    def download(self):
        """Main download method with fallback strategies."""
        if self.verify_dataset():
            print("Dataset already exists and verified.")
            return True

        print("=" * 60)
        print("MoodLens FER-2013 Dataset Download")
        print("=" * 60)

        if self.check_kaggle_auth():
            print("Kaggle API configured. Attempting Kaggle download...")
            self.install_kaggle_api()
            if self.download_with_kaggle_api():
                return self.verify_dataset()

        print("Kaggle API not configured or failed. Trying direct download...")
        if self.download_direct():
            return self.verify_dataset()

        print("=" * 60)
        print("AUTOMATIC DOWNLOAD FAILED")
        print("=" * 60)
        print("\nPlease download FER-2013 manually:")
        print("1. Open: https://www.kaggle.com/datasets/msambare/fer2013")
        print("2. Download and extract dataset")
        print("3. Place data inside: data/fer2013/")
        print("\nOr configure Kaggle API:")
        print("1. Create account at kaggle.com")
        print("2. Go to Account -> API -> Create API token")
        print("3. Place kaggle.json in ~/.kaggle/")
        return False
