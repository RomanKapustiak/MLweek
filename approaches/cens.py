# Stem-Based Approach - analysis via HPCP features with OTI alignment

import numpy as np
import librosa
from dataclasses import dataclass
from scipy.spatial.distance import cdist


@dataclass
class StemConfig:
    sr: int = 22050
    use_beat_sync: bool = True
    use_oti: bool = True
    threshold: float = 0.50


@dataclass
class StemResult:
    score: float
    is_plagiarism: bool
    global_dtw: float
    global_cosine: float
    oti: int


class StemDetector:
    # Stem-based plagiarism detector using HPCP features

    def __init__(self, config: StemConfig = None):
        self.cfg = config or StemConfig()

    def compare(self, audio1: str, audio2: str) -> StemResult:
        # Compare two audio files
        hpcp1 = self._extract_hpcp(audio1)
        hpcp2 = self._extract_hpcp(audio2)

        # Compute OTI if enabled
        if self.cfg.use_oti:
            oti = self._compute_oti(hpcp1, hpcp2)
            hpcp2 = np.roll(hpcp2, oti, axis=0)
        else:
            oti = 0

        # Compute similarities
        dtw_sim = self._dtw_similarity(hpcp1, hpcp2)
        cos_sim = self._cosine_similarity(hpcp1, hpcp2)

        # Combined score (weighted)
        score = 0.6 * dtw_sim + 0.4 * cos_sim

        return StemResult(
            score=score,
            is_plagiarism=score >= self.cfg.threshold,
            global_dtw=dtw_sim,
            global_cosine=cos_sim,
            oti=oti
        )

    def _extract_hpcp(self, audio_path: str) -> np.ndarray:
        # Extract HPCP (chroma) features
        y, _ = librosa.load(audio_path, sr=self.cfg.sr, mono=True)
        y = librosa.util.normalize(y)

        # Extract chroma CENS (more robust to noise)
        hpcp = librosa.feature.chroma_cens(y=y, sr=self.cfg.sr)

        # Beat synchronization if enabled
        if self.cfg.use_beat_sync:
            tempo, beats = librosa.beat.beat_track(y=y, sr=self.cfg.sr)
            hpcp = librosa.util.sync(hpcp, beats, aggregate=np.median)

        return hpcp

    def _compute_oti(self, hpcp1: np.ndarray, hpcp2: np.ndarray) -> int:
        # Compute Optimal Transposition Index
        profile1 = np.mean(hpcp1, axis=1)
        profile2 = np.mean(hpcp2, axis=1)

        # Cross-correlation via FFT
        correlation = np.fft.ifft(np.fft.fft(profile1) * np.conj(np.fft.fft(profile2)))
        oti = int(np.argmax(np.real(correlation)))

        return oti

    def _dtw_similarity(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        # Compute DTW-based similarity
        cost = cdist(feat1.T, feat2.T, metric='cosine')

        n, m = cost.shape
        dtw = np.full((n + 1, m + 1), np.inf)
        dtw[0, 0] = 0

        for i in range(1, n + 1):
            for j in range(1, m + 1):
                dtw[i, j] = cost[i-1, j-1] + min(dtw[i-1, j], dtw[i, j-1], dtw[i-1, j-1])

        distance = dtw[n, m] / (n + m)
        return 1 / (1 + distance)

    def _cosine_similarity(self, feat1: np.ndarray, feat2: np.ndarray) -> float:
        # Compute cosine similarity between global profiles
        profile1 = np.mean(feat1, axis=1)
        profile2 = np.mean(feat2, axis=1)

        dot = np.dot(profile1, profile2)
        norm1 = np.linalg.norm(profile1)
        norm2 = np.linalg.norm(profile2)

        if norm1 < 1e-8 or norm2 < 1e-8:
            return 0.0

        return float(dot / (norm1 * norm2))
