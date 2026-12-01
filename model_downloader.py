"""Utility to ensure the MediaPipe Gesture Recognizer model file is present."""

from pathlib import Path
import sys
import urllib.error
import urllib.request

MODEL_FILENAME = "gesture_recognizer.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
)


def _progress_hook(block_num: int, block_size: int, total_size: int) -> None:
    """Print download progress for urllib.request.urlretrieve."""
    downloaded = block_num * block_size
    if total_size > 0:
        downloaded = min(downloaded, total_size)
        percent = (downloaded / total_size) * 100
        downloaded_mb = downloaded / (1024 * 1024)
        total_mb = total_size / (1024 * 1024)
        sys.stdout.write(
            f"\rDownloading {MODEL_FILENAME}: {percent:5.1f}% "
            f"({downloaded_mb:.2f}/{total_mb:.2f} MB)"
        )
    else:
        downloaded_mb = downloaded / (1024 * 1024)
        sys.stdout.write(f"\rDownloading {MODEL_FILENAME}: {downloaded_mb:.2f} MB")
    sys.stdout.flush()


def ensure_model_exists() -> str:
    """Ensure gesture_recognizer.task exists in the project directory.

    Downloads the model from Google's official MediaPipe storage URL if missing.

    Returns:
        Absolute path to the model file as a string.
    """
    project_dir = Path(__file__).resolve().parent
    model_path = project_dir / MODEL_FILENAME

    if model_path.is_file() and model_path.stat().st_size > 0:
        print(f"Model found: {model_path}")
        return str(model_path)

    temp_path = project_dir / f"{MODEL_FILENAME}.part"
    print(f"Model not found. Downloading from:\n{MODEL_URL}")

    try:
        urllib.request.urlretrieve(MODEL_URL, temp_path, reporthook=_progress_hook)
        sys.stdout.write("\n")
        temp_path.replace(model_path)
    except (urllib.error.URLError, OSError) as exc:
        if temp_path.exists():
            temp_path.unlink()
        raise RuntimeError(f"Failed to download {MODEL_FILENAME}: {exc}") from exc

    print(f"Download complete: {model_path}")
    return str(model_path)


if __name__ == "__main__":
    ensure_model_exists()
