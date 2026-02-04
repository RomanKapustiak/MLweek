"""DTW Spectral Approach - tempo-invariant comparison via Dynamic Time Warping."""

import numpy as np
import librosa
from typing import Dict


class DTWComparator:
    """Compare audio using DTW on mel spectrograms."""

    def __init__(self, sr: int = 16000, n_mels: int = 20):
        self.sr = sr
        self.n_mels = n_mels

    def extract_features(self, audio_path: str) -> np.ndarray:
        """Extract log mel spectrogram [time x features]."""
        y, _ = librosa.load(audio_path, sr=self.sr)
        y = librosa.util.normalize(y.astype(np.float32))
        n_fft = int(0.025 * self.sr)
        hop_length = int(0.01 * self.sr)
        mel = librosa.feature.melspectrogram(y=y, sr=self.sr, n_mels=self.n_mels, n_fft=n_fft, hop_length=hop_length)
        return librosa.power_to_db(mel, ref=np.max).T

    def compare(self, audio1: str, audio2: str) -> Dict:
        """Compare two audio files using DTW."""
        feat1 = self.extract_features(audio1)
        feat2 = self.extract_features(audio2)

        dtw_sim = self._dtw_similarity(feat1, feat2)
        subseq_sim = self._subsequence_dtw(feat1, feat2) if len(feat1) != len(feat2) else dtw_sim

        return {
            'score': max(dtw_sim, subseq_sim),
            'dtw_similarity': dtw_sim,
            'subsequence_similarity': subseq_sim,
            'length_ratio': min(len(feat1), len(feat2)) / max(len(feat1), len(feat2)),
        }

    def _dtw_similarity(self, seq1: np.ndarray, seq2: np.ndarray) -> float:
        """Full DTW similarity."""
        try:
            D, _ = librosa.sequence.dtw(seq1.T, seq2.T, metric='cosine')
            return max(0, 1 - D[-1, -1] / (D.shape[0] + D.shape[1]))
        except Exception:
            return 0.0

    def _subsequence_dtw(self, seq1: np.ndarray, seq2: np.ndarray) -> float:
        """Subsequence DTW for partial matches."""
        if len(seq1) > len(seq2):
            seq1, seq2 = seq2, seq1
        try:
            D, _ = librosa.sequence.dtw(seq1.T, seq2.T, metric='cosine', subseq=True)
            return max(0, 1 - np.min(D[-1, :]) / len(seq1))
        except Exception:
            return 0.0
