"""Baseline Optimized Approach - combined metrics with OTI and beat sync."""

import numpy as np
import librosa
from dataclasses import dataclass
from typing import Dict


@dataclass
class BaselineConfig:
    """Configuration for baseline detector."""
    sr: int = 22050
    use_beat_sync: bool = True
    use_oti: bool = True
    w_dtw: float = 0.35
    w_subsequence: float = 0.25
    w_cosine: float = 0.20
    w_mfcc: float = 0.20
    threshold: float = 0.55


class BaselineDetector:
    """Plagiarism detector combining DTW, cosine, OTI, and beat sync."""

    def __init__(self, config: BaselineConfig = None):
        self.cfg = config or BaselineConfig()

    def extract_features(self, audio_path: str) -> Dict:
        """Extract HPCP and MFCC with optional beat sync."""
        y, _ = librosa.load(audio_path, sr=self.cfg.sr, mono=True)
        y = librosa.util.normalize(y)

        hpcp = librosa.feature.chroma_cens(y=y, sr=self.cfg.sr)
        mfcc = librosa.feature.mfcc(y=y, sr=self.cfg.sr, n_mfcc=13)

        if self.cfg.use_beat_sync:
            _, beats = librosa.beat.beat_track(y=y, sr=self.cfg.sr)
            if len(beats) > 2:
                hpcp = librosa.util.sync(hpcp, beats, aggregate=np.median)
                mfcc = librosa.util.sync(mfcc, beats, aggregate=np.median)

        return {'hpcp': hpcp, 'mfcc': mfcc}

    def compare(self, audio1: str, audio2: str) -> Dict:
        """Compare two audio files."""
        feat1, feat2 = self.extract_features(audio1), self.extract_features(audio2)
        h1, h2 = feat1['hpcp'], feat2['hpcp']
        m1, m2 = feat1['mfcc'], feat2['mfcc']

        # OTI alignment
        oti = self._compute_oti(h1, h2) if self.cfg.use_oti else 0
        h2 = np.roll(h2, oti, axis=0) if oti else h2

        # Compute metrics
        dtw_sim = self._dtw_similarity(h1, h2)
        subseq_sim = self._subsequence_dtw(h1, h2)
        cos_sim = self._cosine_similarity(h1, h2)
        mfcc_sim = self._cosine_similarity(m1, m2)

        score = (self.cfg.w_dtw * dtw_sim + self.cfg.w_subsequence * subseq_sim +
                 self.cfg.w_cosine * cos_sim + self.cfg.w_mfcc * mfcc_sim)

        if subseq_sim > dtw_sim + 0.1:
            score = max(score, 0.7 * subseq_sim + 0.3 * score)

        return {
            'score': score,
            'is_plagiarism': score >= self.cfg.threshold,
            'dtw_similarity': dtw_sim,
            'subsequence_similarity': subseq_sim,
            'cosine_similarity': cos_sim,
            'mfcc_similarity': mfcc_sim,
            'oti': oti,
        }

    def _compute_oti(self, h1: np.ndarray, h2: np.ndarray) -> int:
        """Compute Optimal Transposition Index."""
        g1 = np.mean(h1, axis=1)
        g2 = np.mean(h2, axis=1)
        g1, g2 = g1 / (np.linalg.norm(g1) + 1e-8), g2 / (np.linalg.norm(g2) + 1e-8)
        corr = np.real(np.fft.ifft(np.fft.fft(g1) * np.conj(np.fft.fft(g2))))
        return int(np.argmax(corr))

    def _dtw_similarity(self, f1: np.ndarray, f2: np.ndarray) -> float:
        """DTW similarity."""
        try:
            D, _ = librosa.sequence.dtw(f1, f2, metric='cosine')
            return max(0, 1 - D[-1, -1] / (D.shape[0] + D.shape[1]))
        except Exception:
            return 0.0

    def _subsequence_dtw(self, f1: np.ndarray, f2: np.ndarray) -> float:
        """Subsequence DTW."""
        if f1.shape[1] > f2.shape[1]:
            f1, f2 = f2, f1
        try:
            D, _ = librosa.sequence.dtw(f1, f2, metric='cosine', subseq=True)
            return max(0, 1 - np.min(D[-1, :]) / f1.shape[1])
        except Exception:
            return 0.0

    def _cosine_similarity(self, f1: np.ndarray, f2: np.ndarray) -> float:
        """Global cosine similarity."""
        g1, g2 = np.mean(f1, axis=1), np.mean(f2, axis=1)
        return max(0, np.dot(g1, g2) / (np.linalg.norm(g1) * np.linalg.norm(g2) + 1e-8))
