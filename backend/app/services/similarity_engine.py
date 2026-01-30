"""Similarity engine: MERT + DTW matching from s4_2.ipynb."""
import os
import glob
import pickle
import torch
import numpy as np
import librosa
from datetime import datetime
from typing import Optional
from tqdm import tqdm

from app import config
from app.services.audio_processor import processor


class SimilarityEngine:
    """Find similar songs using MERT embeddings and shift-invariant DTW."""
    
    def __init__(self):
        self.database: dict = {}
        self._db_loaded = False
        self._last_updated: Optional[str] = None
    
    @property
    def database_ready(self) -> bool:
        return self._db_loaded and len(self.database) > 0
    
    @property
    def song_count(self) -> int:
        return len(self.database)
    
    @property
    def last_updated(self) -> Optional[str]:
        return self._last_updated
    
    def load_database(self) -> bool:
        """Load cached database or build new one."""
        if os.path.exists(config.EMBEDDINGS_CACHE_FILE):
            print(f"Loading cached embeddings from {config.EMBEDDINGS_CACHE_FILE}...")
            try:
                with open(config.EMBEDDINGS_CACHE_FILE, 'rb') as f:
                    cache_data = pickle.load(f)
                    self.database = cache_data.get('database', {})
                    self._last_updated = cache_data.get('last_updated')
                self._db_loaded = True
                print(f"Loaded {len(self.database)} songs from cache.")
                return True
            except Exception as e:
                print(f"Failed to load cache: {e}")
        
        # Build database if no cache
        return self.build_database()
    
    def build_database(self) -> bool:
        """Build embeddings database from original songs."""
        if not os.path.exists(config.ORIGINAL_DIR):
            print(f"Warning: Original directory not found: {config.ORIGINAL_DIR}")
            self._db_loaded = True
            return False
        
        files = glob.glob(os.path.join(config.ORIGINAL_DIR, '*.wav'))
        if not files:
            print("No .wav files found in original directory.")
            self._db_loaded = True
            return False
        
        print(f"Building database from {len(files)} original songs...")
        
        for f in tqdm(files, desc="Indexing originals"):
            y, sr = processor.separate_and_load(f)
            if y is not None:
                mert_wins = processor.process_windows(y, sr)
                full_chroma = processor.compute_full_chroma(y, sr)
                duration = len(y) / sr  # Calculate duration in seconds
                
                self.database[os.path.basename(f)] = {
                    'mert_windows': mert_wins,
                    'full_chroma': full_chroma,
                    'duration': duration
                }
        
        # Save cache
        self._last_updated = datetime.now().isoformat()
        os.makedirs(os.path.dirname(config.EMBEDDINGS_CACHE_FILE), exist_ok=True)
        
        try:
            with open(config.EMBEDDINGS_CACHE_FILE, 'wb') as f:
                pickle.dump({
                    'database': self.database,
                    'last_updated': self._last_updated
                }, f)
            print(f"Saved embeddings cache to {config.EMBEDDINGS_CACHE_FILE}")
        except Exception as e:
            print(f"Failed to save cache: {e}")
        
        self._db_loaded = True
        print(f"Database ready with {len(self.database)} songs.")
        return True
    
    def find_matches(self, query_path: str, top_n: int = 5) -> list[dict]:
        """Find matching original songs for query audio."""
        y, sr = processor.separate_and_load(query_path)
        if y is None:
            return []
        
        query_windows = processor.process_windows(y, sr)
        
        if not self.database:
            return []
        
        # Stage 1: MERT candidate filtering
        candidates_scores = {}
        for q_win in query_windows:
            q_emb = q_win['emb']
            if q_emb is None:
                continue
                
            for orig_name, data in self.database.items():
                for o_win in data['mert_windows']:
                    o_emb = o_win['emb']
                    if o_emb is None:
                        continue
                    
                    sim = torch.nn.functional.cosine_similarity(
                        q_emb.unsqueeze(0), o_emb.unsqueeze(0)
                    ).item()
                    
                    if sim > candidates_scores.get(orig_name, 0):
                        candidates_scores[orig_name] = sim
        
        # Top candidates
        top_candidates = sorted(
            candidates_scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:config.TOP_CANDIDATES]
        
        # Stage 2: Shift-invariant DTW for top candidates
        results = []
        colors = ['bg-sky-400', 'bg-violet-400', 'bg-emerald-400', 'bg-amber-400', 'bg-rose-400']
        
        for idx, (orig_name, mert_score) in enumerate(top_candidates):
            orig_chroma = self.database[orig_name]['full_chroma']
            best_dtw_sim = 0.0
            best_q_start = 0
            best_q_end = 0
            
            for q_win in query_windows:
                q_chroma = q_win['chroma']
                
                # Check 12 key shifts
                min_dist = float('inf')
                for i in range(12):
                    shifted = np.roll(q_chroma, i, axis=0)
                    try:
                        D, wp = librosa.sequence.dtw(
                            X=shifted, Y=orig_chroma, 
                            metric='cosine', subseq=True
                        )
                        dist = np.min(D[-1, :]) / shifted.shape[1]
                        if dist < min_dist:
                            min_dist = dist
                    except Exception:
                        continue
                
                sim = max(0, 1 - (min_dist * 1.5))
                if sim > best_dtw_sim:
                    best_dtw_sim = sim
                    best_q_start = q_win['start']
                    best_q_end = q_win['end']
            
            # Ensemble score
            final_score = (best_dtw_sim * config.DTW_WEIGHT) + (mert_score * config.MERT_WEIGHT)
            
            # Extract artist/title from filename
            name_parts = orig_name.replace('.wav', '').split(' - ')
            if len(name_parts) >= 2:
                artist = name_parts[0].strip()
                title = ' - '.join(name_parts[1:]).strip()
            else:
                artist = "Unknown"
                title = orig_name.replace('.wav', '')
            
            # Get music length from database
            music_length = self.database[orig_name].get('duration', 0.0)
            
            results.append({
                'title': title,
                'artist': artist,
                'score': round(final_score * 100, 2),
                'time': f"{int(best_q_start // 60):02d}:{int(best_q_start % 60):02d} - {int(best_q_end // 60):02d}:{int(best_q_end % 60):02d}",
                'mert_score': round(mert_score, 2),
                'dtw_score': round(best_dtw_sim, 2),
                'color': colors[idx % len(colors)],
                'music_length': round(music_length, 2)
            })
        
        # Sort by score
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_n]


# Global engine instance
engine = SimilarityEngine()
