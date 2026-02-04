"""Audio Embedding Approach - fast similarity via fixed-size vectors."""

import numpy as np
import librosa
from typing import Dict, List, Tuple


class EmbeddingComparator:
    """Compare audio using embedding vectors."""

    def __init__(self, sr: int = 22050):
        self.sr = sr

    def extract_embedding(self, audio_path: str) -> np.ndarray:
        """Extract normalized embedding (~112 dims)."""
        y, _ = librosa.load(audio_path, sr=self.sr, mono=True)
        y = librosa.util.normalize(y)

        features = []

        # Chroma (48 dims)
        chroma = librosa.feature.chroma_cens(y=y, sr=self.sr)
        chroma_mean = np.mean(chroma, axis=1)
        features.extend(chroma_mean)
        features.extend(np.std(chroma, axis=1))
        features.extend(np.sort(chroma_mean)[::-1])
        features.extend(np.diff(chroma_mean, append=chroma_mean[0]))

        # MFCC (40 dims)
        mfcc = librosa.feature.mfcc(y=y, sr=self.sr, n_mfcc=20)
        features.extend(np.mean(mfcc, axis=1))
        features.extend(np.std(mfcc, axis=1))

        # Spectral (12 dims)
        contrast = librosa.feature.spectral_contrast(y=y, sr=self.sr)
        features.extend(np.mean(contrast, axis=1))
        centroid = librosa.feature.spectral_centroid(y=y, sr=self.sr)[0]
        features.extend([np.mean(centroid), np.std(centroid)])
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=self.sr)[0]
        features.extend([np.mean(rolloff), np.std(rolloff)])

        # Tonnetz (6 dims)
        tonnetz = librosa.feature.tonnetz(y=y, sr=self.sr)
        features.extend(np.mean(tonnetz, axis=1))

        # Rhythm (3 dims)
        tempo, _ = librosa.beat.beat_track(y=y, sr=self.sr)
        features.append(float((tempo - 60) / 120))
        onset = librosa.onset.onset_strength(y=y, sr=self.sr)
        features.extend([np.mean(onset), np.std(onset)])

        # Energy (4 dims)
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        features.extend([np.mean(zcr), np.std(zcr)])
        rms = librosa.feature.rms(y=y)[0]
        features.extend([np.mean(rms), np.std(rms)])

        emb = np.array(features, dtype=np.float32)
        return emb / (np.linalg.norm(emb) + 1e-8)

    def compare(self, audio1: str, audio2: str) -> Dict:
        """Compare two audio files."""
        emb1 = self.extract_embedding(audio1)
        emb2 = self.extract_embedding(audio2)
        return {'score': float(np.dot(emb1, emb2)), 'embedding_dim': len(emb1)}
