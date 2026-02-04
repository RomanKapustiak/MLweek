"""Core utilities for music plagiarism detection."""

from .features import extract_chroma, extract_mfcc, extract_embedding, compute_oti, beat_sync
from .similarity import cosine_similarity, dtw_similarity, overlap_coefficient, jaccard_similarity
from .utils import load_audio, normalize_name, list_audio_files, l2_normalize

__all__ = [
    'extract_chroma', 'extract_mfcc', 'extract_embedding', 'compute_oti', 'beat_sync',
    'cosine_similarity', 'dtw_similarity', 'overlap_coefficient', 'jaccard_similarity',
    'load_audio', 'normalize_name', 'list_audio_files', 'l2_normalize',
]
