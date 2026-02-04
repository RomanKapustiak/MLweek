"""N-gram MIDI Approach - interval-based comparison for transposition invariance."""

import numpy as np
import mido
from collections import Counter
from typing import List, Tuple, Dict


def extract_notes_from_midi(midi_path: str) -> List[int]:
    """Extract note sequence from MIDI file."""
    try:
        mid = mido.MidiFile(midi_path)
        notes = []
        for track in mid.tracks:
            for msg in track:
                if msg.type == 'note_on' and msg.velocity > 0:
                    notes.append(msg.note)
        return notes
    except Exception as e:
        print(f"Error reading {midi_path}: {e}")
        return []


def notes_to_intervals(notes: List[int]) -> List[int]:
    """Convert notes to intervals (transposition-invariant)."""
    if len(notes) < 2:
        return []
    return [notes[i+1] - notes[i] for i in range(len(notes)-1)]


def get_ngrams(sequence: List[int], n: int) -> List[Tuple]:
    """Create n-grams from sequence."""
    if len(sequence) < n:
        return []
    return [tuple(sequence[i:i+n]) for i in range(len(sequence)-n+1)]


class MidiNgramComparator:
    """Compare MIDI files using n-gram similarity on intervals."""

    def __init__(self, n_values: List[int] = None, use_sliding: bool = True):
        self.n_values = n_values or [3, 4, 5]
        self.use_sliding = use_sliding

    def compare(self, midi1: str, midi2: str) -> Dict:
        """Compare two MIDI files."""
        notes1, notes2 = extract_notes_from_midi(midi1), extract_notes_from_midi(midi2)
        if not notes1 or not notes2:
            return {'score': 0, 'details': {}}

        seq1, seq2 = notes_to_intervals(notes1), notes_to_intervals(notes2)
        if not seq1 or not seq2:
            return {'score': 0, 'details': {}}

        # Determine shorter/longer sequence
        short_seq, long_seq = (seq1, seq2) if len(seq1) <= len(seq2) else (seq2, seq1)
        length_ratio = len(short_seq) / len(long_seq)

        # Choose method based on length difference
        if self.use_sliding and length_ratio < 0.8:
            results = self._sliding_compare(short_seq, long_seq)
        else:
            results = self._simple_compare(seq1, seq2)

        return self._aggregate(results, length_ratio, len(notes1), len(notes2))

    def _simple_compare(self, seq1: List[int], seq2: List[int]) -> Dict:
        """Simple n-gram comparison."""
        results = {}
        for n in self.n_values:
            ng1, ng2 = get_ngrams(seq1, n), get_ngrams(seq2, n)
            if not ng1 or not ng2:
                continue
            set1, set2 = set(ng1), set(ng2)
            c1, c2 = Counter(ng1), Counter(ng2)
            results[n] = {
                'cosine': self._cosine(c1, c2),
                'overlap': len(set1 & set2) / min(len(set1), len(set2)) if set1 and set2 else 0,
                'jaccard': len(set1 & set2) / len(set1 | set2) if set1 | set2 else 0,
            }
        return results

    def _sliding_compare(self, short_seq: List[int], long_seq: List[int]) -> Dict:
        """Sliding window comparison."""
        window_size = len(short_seq)
        step = max(1, int(window_size * 0.25))
        best = {n: {'cosine': 0, 'overlap': 0, 'jaccard': 0} for n in self.n_values}

        short_ng = {n: get_ngrams(short_seq, n) for n in self.n_values}
        short_sets = {n: set(ng) for n, ng in short_ng.items()}
        short_cnt = {n: Counter(ng) for n, ng in short_ng.items()}

        for start in range(0, len(long_seq) - window_size + 1, step):
            window = long_seq[start:start + window_size]
            for n in self.n_values:
                if not short_ng[n]:
                    continue
                wng = get_ngrams(window, n)
                if not wng:
                    continue
                wset, wcnt = set(wng), Counter(wng)
                best[n]['cosine'] = max(best[n]['cosine'], self._cosine(short_cnt[n], wcnt))
                best[n]['overlap'] = max(best[n]['overlap'], len(short_sets[n] & wset) / min(len(short_sets[n]), len(wset)))
                best[n]['jaccard'] = max(best[n]['jaccard'], len(short_sets[n] & wset) / len(short_sets[n] | wset) if short_sets[n] | wset else 0)
        return best

    def _aggregate(self, results: Dict, length_ratio: float, n1: int, n2: int) -> Dict:
        """Aggregate scores across n-values."""
        cosines = [r['cosine'] for r in results.values()]
        overlaps = [r['overlap'] for r in results.values()]
        if not cosines:
            return {'score': 0, 'details': results}
        score = (max(cosines) + max(overlaps) + sum(cosines)/len(cosines)) / 3
        return {'score': score, 'max_cosine': max(cosines), 'max_overlap': max(overlaps),
                'length_ratio': length_ratio, 'notes_count': (n1, n2), 'details': results}

    @staticmethod
    def _cosine(c1: Counter, c2: Counter) -> float:
        """Cosine similarity between counters."""
        keys = set(c1.keys()) | set(c2.keys())
        dot = sum(c1.get(k, 0) * c2.get(k, 0) for k in keys)
        n1 = sum(v**2 for v in c1.values()) ** 0.5
        n2 = sum(v**2 for v in c2.values()) ** 0.5
        return dot / (n1 * n2) if n1 and n2 else 0.0
