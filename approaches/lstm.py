"""Triplet Loss LSTM Approach - neural embeddings from MIDI."""

import numpy as np
from typing import Dict, Optional
from pathlib import Path
import pretty_midi
import torch
import torch.nn as nn
import mido
# Lazy imports for torch/mido/pretty_midi (may not be installed)


class TripletLSTMComparator:
    """Compare MIDI files using triplet-loss trained LSTM embeddings."""

    def __init__(self, model_path: str = None):
        self.model = None
        self.max_length = 500
        self.sample_rate = 100
        self.cache = {}

        if model_path and Path(model_path).exists():
            self._load_model(model_path)

    def _load_model(self, model_path: str):
        """Load pre-trained PyTorch model."""
        try:

            class LSTMEmbedding(nn.Module):
                def __init__(self, input_size=128, hidden_size=64, num_layers=2, embedding_size=64, dropout=0.3):
                    super().__init__()
                    self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True,
                                       dropout=dropout if num_layers > 1 else 0, bidirectional=True)
                    att_size = hidden_size * 2
                    self.attention = nn.Sequential(nn.Linear(att_size, att_size), nn.Tanh(), nn.Linear(att_size, 1))
                    self.fc = nn.Sequential(nn.Linear(att_size, hidden_size), nn.ReLU(),
                                           nn.Dropout(dropout), nn.Linear(hidden_size, embedding_size))

                def forward(self, x):
                    out, _ = self.lstm(x)
                    att = torch.softmax(self.attention(out), dim=1)
                    ctx = torch.sum(att * out, dim=1)
                    return nn.functional.normalize(self.fc(ctx), p=2, dim=1)

            ckpt = torch.load(model_path, map_location='cpu')
            cfg = ckpt.get('config', {})
            self.model = LSTMEmbedding(
                input_size=cfg.get('input_size', 128),
                hidden_size=cfg.get('hidden_size', 64),
                num_layers=cfg.get('num_layers', 2),
                embedding_size=cfg.get('embedding_size', 64)
            )
            self.model.load_state_dict(ckpt['model_state_dict'])
            self.model.eval()
            print(f"Loaded triplet model from {model_path}")
        except Exception as e:
            print(f"Failed to load model: {e}")

    def _parse_midi(self, midi_path: str) -> Optional[np.ndarray]:
        """Parse MIDI to piano roll [time x 128]."""
        try:
            midi = pretty_midi.PrettyMIDI(midi_path)
            pr = midi.get_piano_roll(fs=self.sample_rate).T / 127.0
            return self._pad_truncate(pr)
        except:
            pass

        try:
            
            mid = mido.MidiFile(midi_path)
            total_time = max(sum(m.time for m in t) for t in mid.tracks)
            tempo = 500000
            for t in mid.tracks:
                for m in t:
                    if m.type == 'set_tempo':
                        tempo = m.tempo
                        break
            spt = tempo / (mid.ticks_per_beat * 1000000)
            frames = min(int(total_time * spt * self.sample_rate) + 1, self.max_length * 2)
            pr = np.zeros((frames, 128))
            for t in mid.tracks:
                tick = 0
                for m in t:
                    tick += m.time
                    f = int(tick * spt * self.sample_rate)
                    if f < frames and m.type == 'note_on' and m.velocity > 0:
                        pr[f, m.note] = m.velocity / 127.0
            return self._pad_truncate(pr)
        except Exception as e:
            print(f"MIDI parse error: {e}")
            return None

    def _pad_truncate(self, data: np.ndarray) -> np.ndarray:
        """Pad or truncate to max_length"""
        if len(data) > self.max_length:
            return data[:self.max_length].astype(np.float32)
        if len(data) < self.max_length:
            pad = np.zeros((self.max_length - len(data), 128))
            return np.vstack([data, pad]).astype(np.float32)
        return data.astype(np.float32)

    def extract_embedding(self, midi_path: str) -> Optional[np.ndarray]:
        """Extract embedding from MIDI file"""
        if midi_path in self.cache:
            return self.cache[midi_path]
        if self.model is None:
            return None

        features = self._parse_midi(midi_path)
        if features is None:
            return None

        try:
           
            with torch.no_grad():
                emb = self.model(torch.FloatTensor(features).unsqueeze(0)).cpu().numpy().squeeze()
                self.cache[midi_path] = emb
                return emb
        except Exception as e:
            print(f"Embedding error: {e}")
            return None

    def compare(self, midi1: str, midi2: str) -> Dict:
        """Compare two MIDI files."""
        emb1, emb2 = self.extract_embedding(midi1), self.extract_embedding(midi2)
        if emb1 is None or emb2 is None:
            return {'score': 0, 'error': 'Failed to extract embeddings'}

        dist = float(np.linalg.norm(emb1 - emb2))
        sim = float(np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2) + 1e-8))
        return {'score': max(0, 1 - dist / 2), 'distance': dist, 'similarity': sim}

    def is_model_loaded(self) -> bool:
        return self.model is not None
