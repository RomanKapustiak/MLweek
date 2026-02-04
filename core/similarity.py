"""Similarity metrics for music comparison."""

import numpy as np
import librosa
from collections import Counter


def cosine_similarity(v1: np.ndarray, v2: np.ndarray, eps: float = 1e-8) -> float:
    """Cosine similarity between two vectors [0, 1]."""
    dot = np.dot(v1.flatten(), v2.flatten())
    return float(max(0, dot / (np.linalg.norm(v1) * np.linalg.norm(v2) + eps)))


def dtw_similarity(seq1: np.ndarray, seq2: np.ndarray) -> float:
    """DTW-based similarity [0, 1]."""
    try:
        D, _ = librosa.sequence.dtw(seq1, seq2, metric='cosine')
        cost = D[-1, -1] / (D.shape[0] + D.shape[1])
        return max(0, 1 - cost)
    except Exception:
        return 0.0


def overlap_coefficient(set1: set, set2: set) -> float:
    """Overlap coefficient normalized by smaller set."""
    if not set1 or not set2:
        return 0.0
    return len(set1 & set2) / min(len(set1), len(set2))


def jaccard_similarity(set1: set, set2: set) -> float:
    """Jaccard similarity (IoU)."""
    if not set1 and not set2:
        return 1.0
    union = len(set1 | set2)
    return len(set1 & set2) / union if union > 0 else 0.0


def cosine_counter_similarity(c1: Counter, c2: Counter) -> float:
    """Cosine similarity between frequency counters."""
    all_keys = set(c1.keys()) | set(c2.keys())
    dot = sum(c1.get(k, 0) * c2.get(k, 0) for k in all_keys)
    norm1 = sum(v**2 for v in c1.values()) ** 0.5
    norm2 = sum(v**2 for v in c2.values()) ** 0.5
    return dot / (norm1 * norm2) if norm1 and norm2 else 0.0
