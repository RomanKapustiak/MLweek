"""Common utilities for audio processing."""

import re
from pathlib import Path
from typing import List, Tuple
import numpy as np
import librosa


def load_audio(path: str, sr: int = 22050, mono: bool = True) -> Tuple[np.ndarray, int]:
    """Load and normalize audio file."""
    y, _ = librosa.load(path, sr=sr, mono=mono)
    return librosa.util.normalize(y), sr


def normalize_name(name: str) -> str:
    """Normalize filename for matching."""
    name = Path(str(name)).stem.lower().strip()
    name = name.replace("'", "'").replace("`", "'")
    return re.sub(r"[\s_]+", " ", name).strip()


def list_audio_files(folder: str, extensions: List[str] = None) -> List[Path]:
    """List all audio files in folder."""
    extensions = extensions or ['.wav', '.mp3', '.flac']
    folder = Path(folder)
    files = []
    for ext in extensions:
        files.extend(folder.rglob(f"*{ext}"))
    return sorted(files)


def l2_normalize(vector: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """L2 normalize a vector."""
    norm = np.linalg.norm(vector)
    return vector / norm if norm > eps else vector
