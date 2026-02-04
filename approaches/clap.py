"""CLAP Embedding Approach - neural audio embeddings via pre-trained CLAP model."""

import numpy as np
import librosa
from dataclasses import dataclass
from typing import Dict, Optional
from pathlib import Path
import torch
from transformers import ClapModel, ClapProcessor



@dataclass
class ClapConfig:
    """Configuration for CLAP detector."""
    model_id: str = "laion/larger_clap_music"
    sample_rate: int = 48000
    chunk_sec: float = 15.0
    hop_sec: float = 15.0
    threshold: float = 0.55
    device: str = "auto"


@dataclass
class ClapResult:
    """Result from CLAP comparison."""
    score: float
    is_plagiarism: bool
    embedding_dim: int


class ClapComparator:
    """Compare audio using CLAP neural embeddings."""

    def __init__(self, config: ClapConfig = None):

        self.cfg = config or ClapConfig()
        self.device = self._get_device()
        self.model = None
        self.processor = None
        self.cache = {}
        self._load_model()

    def _get_device(self) -> str:
        """Determine device to use."""
        if self.cfg.device != "auto":
            return self.cfg.device
        if torch.cuda.is_available():
            return "cuda"
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _load_model(self):
        """Load CLAP model and processor."""
        print(f"Loading CLAP model: {self.cfg.model_id} on {self.device}")
        self.model = ClapModel.from_pretrained(self.cfg.model_id).to(self.device).eval()
        self.processor = ClapProcessor.from_pretrained(self.cfg.model_id)
        print("CLAP model loaded successfully")

    def extract_embedding(self, audio_path: str) -> Optional[np.ndarray]:
        """Extract CLAP embedding from audio file."""
        if audio_path in self.cache:
            return self.cache[audio_path]

        try:
            # Load audio at CLAP's sample rate (48kHz)
            y, sr = librosa.load(audio_path, sr=self.cfg.sample_rate, mono=True)

            # Chunk audio
            chunk_samples = int(self.cfg.chunk_sec * sr)
            hop_samples = int(self.cfg.hop_sec * sr)

            embeddings = []
            for start in range(0, len(y) - chunk_samples + 1, hop_samples):
                chunk = y[start:start + chunk_samples]
                emb = self._embed_chunk(chunk, sr)
                if emb is not None:
                    embeddings.append(emb)

            # Handle short audio (less than one chunk)
            if not embeddings and len(y) > 0:
                emb = self._embed_chunk(y, sr)
                if emb is not None:
                    embeddings.append(emb)

            if not embeddings:
                return None

            # Mean pooling + L2 normalize
            mean_emb = np.mean(np.stack(embeddings), axis=0)
            norm = np.linalg.norm(mean_emb)
            normalized = mean_emb / norm if norm > 1e-8 else mean_emb

            self.cache[audio_path] = normalized
            return normalized

        except Exception as e:
            print(f"CLAP embedding error for {audio_path}: {e}")
            return None

    def _embed_chunk(self, audio: np.ndarray, sr: int) -> Optional[np.ndarray]:
        """Embed a single audio chunk."""
        try:
            inputs = self.processor(
                audios=audio,
                sampling_rate=sr,
                return_tensors="pt"
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model.get_audio_features(**inputs)
                return outputs.cpu().numpy().squeeze()
        except Exception as e:
            print(f"Chunk embedding error: {e}")
            return None

    def compare(self, audio1: str, audio2: str) -> ClapResult:
        """Compare two audio files using CLAP embeddings."""
        emb1 = self.extract_embedding(audio1)
        emb2 = self.extract_embedding(audio2)

        if emb1 is None or emb2 is None:
            return ClapResult(score=0.0, is_plagiarism=False, embedding_dim=0)

        # Cosine similarity (embeddings are already L2 normalized)
        score = float(np.dot(emb1, emb2))
        score = max(0.0, min(1.0, score))  # Clamp to [0, 1]

        return ClapResult(
            score=score,
            is_plagiarism=score >= self.cfg.threshold,
            embedding_dim=len(emb1)
        )

    def clear_cache(self):
        """Clear embedding cache."""
        self.cache.clear()
