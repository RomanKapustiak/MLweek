"""Audio processing: Demucs source separation and MERT embeddings."""
import os
import torch
import torchaudio
import librosa
import numpy as np
import soundfile as sf
from typing import Optional
from tqdm import tqdm

from app import config


class AudioProcessor:
    """Process audio files with Demucs separation and MERT embeddings."""
    
    def __init__(self):
        self.device = config.DEVICE
        self.demucs_model = None
        self.mert_model = None
        self.mert_processor = None
        self._models_loaded = False
        
        # Create cache directories
        os.makedirs(config.SEPARATED_CACHE_DIR, exist_ok=True)
    
    def load_models(self):
        """Load ML models (Demucs and MERT)."""
        if self._models_loaded:
            return
            
        print("Loading ML models...")
        
        if config.USE_DEMUCS:
            print("  Loading Demucs...")
            from demucs.pretrained import get_model
            self.demucs_model = get_model(config.DEMUCS_MODEL_NAME)
            self.demucs_model.to(self.device)
            self.demucs_model.eval()
        
        if config.USE_AI_EMBEDDINGS:
            print("  Loading MERT...")
            from transformers import Wav2Vec2FeatureExtractor, AutoModel
            self.mert_processor = Wav2Vec2FeatureExtractor.from_pretrained(
                config.MERT_MODEL_NAME, trust_remote_code=True
            )
            self.mert_model = AutoModel.from_pretrained(
                config.MERT_MODEL_NAME, trust_remote_code=True
            ).to(self.device)
            self.mert_model.eval()
        
        self._models_loaded = True
        print("Models loaded successfully!")
    
    @property
    def models_loaded(self) -> bool:
        return self._models_loaded
    
    def _run_demucs(self, file_path: str):
        """Run Demucs source separation."""
        from demucs.apply import apply_model
        
        wav_numpy, sr = sf.read(file_path)
        wav = torch.from_numpy(wav_numpy).float()
        
        if wav.ndim == 2:
            wav = wav.t()
        else:
            wav = wav.unsqueeze(0)
        
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        else:
            wav = wav[:2, :]
        
        if sr != self.demucs_model.samplerate:
            resampler = torchaudio.transforms.Resample(sr, self.demucs_model.samplerate)
            wav = resampler(wav)
        
        ref = wav.mean(0)
        wav = (wav - ref.mean()) / ref.std()
        wav = wav.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            sources = apply_model(
                self.demucs_model, wav, 
                shifts=1, split=True, overlap=0.25, progress=False
            )
        
        sources = sources * ref.std() + ref.mean()
        return sources.cpu()
    
    def separate_and_load(self, file_path: str) -> tuple[Optional[np.ndarray], int]:
        """Separate audio and return harmonic mix (vocals + other + bass, no drums)."""
        if not config.USE_DEMUCS:
            return self._load_original(file_path)
        
        track_name = os.path.splitext(os.path.basename(file_path))[0]
        track_folder = os.path.join(config.SEPARATED_CACHE_DIR, track_name)
        os.makedirs(track_folder, exist_ok=True)
        
        vocals_path = os.path.join(track_folder, "vocals.wav")
        other_path = os.path.join(track_folder, "other.wav")
        bass_path = os.path.join(track_folder, "bass.wav")
        
        # Run separation if not cached
        if not os.path.exists(vocals_path):
            try:
                sources = self._run_demucs(file_path)
                mapping = {1: "bass.wav", 2: "other.wav", 3: "vocals.wav"}
                for idx, fname in mapping.items():
                    audio_data = sources[0, idx].t().numpy()
                    sf.write(
                        os.path.join(track_folder, fname), 
                        audio_data, 
                        self.demucs_model.samplerate
                    )
            except Exception as e:
                print(f"Demucs failed: {e}. Using original.")
                return self._load_original(file_path)
        
        # Load separated sources and mix
        try:
            y_v, _ = librosa.load(vocals_path, sr=config.SAMPLE_RATE)
            y_o, _ = librosa.load(other_path, sr=config.SAMPLE_RATE)
            y_b, _ = librosa.load(bass_path, sr=config.SAMPLE_RATE)
            
            min_len = min(len(y_v), len(y_o), len(y_b))
            y_harmonic = y_v[:min_len] + y_o[:min_len] + y_b[:min_len]
            return librosa.util.normalize(y_harmonic), config.SAMPLE_RATE
        except Exception:
            return self._load_original(file_path)
    
    def _load_original(self, path: str) -> tuple[Optional[np.ndarray], int]:
        """Load original audio file."""
        try:
            y, sr = librosa.load(path, sr=config.SAMPLE_RATE)
            return y, sr
        except Exception:
            return None, config.SAMPLE_RATE
    
    def get_mert_embedding(self, chunk: np.ndarray, sr: int) -> Optional[torch.Tensor]:
        """Get MERT embedding for audio chunk."""
        if not config.USE_AI_EMBEDDINGS or self.mert_model is None:
            return None
        
        inputs = self.mert_processor(
            chunk, sampling_rate=sr, 
            return_tensors="pt", padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.mert_model(**inputs, output_hidden_states=True)
        
        return outputs.hidden_states[-1].mean(dim=1).squeeze().cpu()
    
    def process_windows(self, y: np.ndarray, sr: int) -> list[dict]:
        """Process audio into overlapping windows with embeddings and chroma."""
        frames = len(y)
        win_samples = int(config.WINDOW_SIZE * sr)
        step_samples = int(config.WINDOW_STEP * sr)
        
        windows = []
        
        if frames <= win_samples:
            return [{
                'start': 0,
                'end': frames / sr,
                'emb': self.get_mert_embedding(y, sr),
                'chroma': librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=512)
            }]
        
        for start in range(0, frames - win_samples + 1, step_samples):
            end = start + win_samples
            chunk = y[start:end]
            windows.append({
                'start': start / sr,
                'end': end / sr,
                'emb': self.get_mert_embedding(chunk, sr),
                'chroma': librosa.feature.chroma_cqt(y=chunk, sr=sr, hop_length=512)
            })
        
        return windows
    
    def compute_full_chroma(self, y: np.ndarray, sr: int) -> np.ndarray:
        """Compute full chroma features for audio."""
        return librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=512)


# Global processor instance
processor = AudioProcessor()
