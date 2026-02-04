"""Feature extraction for audio analysis."""

import numpy as np
import librosa
from .utils import l2_normalize


def extract_chroma(y: np.ndarray, sr: int = 22050) -> np.ndarray:
    """Extract chroma/HPCP features [12 x T]."""
    return librosa.feature.chroma_cens(y=y, sr=sr)


def extract_mfcc(y: np.ndarray, sr: int = 22050, n_mfcc: int = 20) -> np.ndarray:
    """Extract MFCC features [n_mfcc x T]."""
    return librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)


def extract_mel_spectrogram(y: np.ndarray, sr: int = 22050, n_mels: int = 20) -> np.ndarray:
    """Extract mel spectrogram [n_mels x T]."""
    n_fft = int(0.025 * sr)
    hop_length = int(0.01 * sr)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length)
    return librosa.power_to_db(mel, ref=np.max)


def extract_embedding(y: np.ndarray, sr: int = 22050) -> np.ndarray:
    """Extract fixed-size embedding vector (~112 dims)."""
    features = []

    # Chroma (48 dims)
    chroma = librosa.feature.chroma_cens(y=y, sr=sr)
    chroma_mean = np.mean(chroma, axis=1)
    features.extend(chroma_mean)
    features.extend(np.std(chroma, axis=1))
    features.extend(np.sort(chroma_mean)[::-1])
    features.extend(np.diff(chroma_mean, append=chroma_mean[0]))

    # MFCC (40 dims)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    features.extend(np.mean(mfcc, axis=1))
    features.extend(np.std(mfcc, axis=1))

    # Spectral (12 dims)
    contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    features.extend(np.mean(contrast, axis=1))
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    features.extend([np.mean(centroid), np.std(centroid)])
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
    features.extend([np.mean(rolloff), np.std(rolloff)])

    # Tonnetz (6 dims)
    tonnetz = librosa.feature.tonnetz(y=y, sr=sr)
    features.extend(np.mean(tonnetz, axis=1))

    # Rhythm (3 dims)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    features.append(float((tempo - 60) / 120))
    onset = librosa.onset.onset_strength(y=y, sr=sr)
    features.extend([np.mean(onset), np.std(onset)])

    # Energy (4 dims)
    zcr = librosa.feature.zero_crossing_rate(y)[0]
    features.extend([np.mean(zcr), np.std(zcr)])
    rms = librosa.feature.rms(y=y)[0]
    features.extend([np.mean(rms), np.std(rms)])

    return l2_normalize(np.array(features, dtype=np.float32))


def beat_sync(features: np.ndarray, y: np.ndarray, sr: int = 22050) -> np.ndarray:
    """Synchronize features to beat grid."""
    _, beats = librosa.beat.beat_track(y=y, sr=sr)
    if len(beats) > 2:
        return librosa.util.sync(features, beats, aggregate=np.median)
    return features


def compute_oti(h1: np.ndarray, h2: np.ndarray) -> int:
    """Compute Optimal Transposition Index (0-11 semitones)."""
    g1 = l2_normalize(np.mean(h1, axis=1))
    g2 = l2_normalize(np.mean(h2, axis=1))
    corr = np.real(np.fft.ifft(np.fft.fft(g1) * np.conj(np.fft.fft(g2))))
    return int(np.argmax(corr))


def apply_oti(h: np.ndarray, oti: int) -> np.ndarray:
    """Apply OTI shift to chroma features."""
    return np.roll(h, oti, axis=0) if oti != 0 else h
