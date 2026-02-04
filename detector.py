
from typing import Dict
from dataclasses import dataclass


@dataclass
class DetectionResult:
    score: float
    is_plagiarism: bool
    approach: str
    details: Dict


class PlagiarismDetector:

    APPROACHES = ['fingerprint', 'spectral', 'chroma', 'cens', 'clap', 'ngram', 'lstm']

    def __init__(self, approach: str = 'chroma', threshold: float = 0.55):
        if approach not in self.APPROACHES:
            raise ValueError(f"Unknown approach: {approach}")
        self.approach = approach
        self.threshold = threshold
        self._detector = self._create_detector()

    def _create_detector(self):
        if self.approach == 'fingerprint':
            from approaches.fingerprint import EmbeddingComparator
            return EmbeddingComparator()

        elif self.approach == 'spectral':
            from approaches.spectral import DTWComparator
            return DTWComparator()

        elif self.approach == 'chroma':
            from approaches.chroma import BaselineDetector, BaselineConfig
            return BaselineDetector(BaselineConfig(threshold=self.threshold))

        elif self.approach == 'cens':
            from approaches.cens import StemDetector, StemConfig
            return StemDetector(StemConfig(threshold=self.threshold))

        elif self.approach == 'clap':
            from approaches.clap import ClapComparator, ClapConfig
            return ClapComparator(ClapConfig(threshold=self.threshold))

        elif self.approach == 'ngram':
            from approaches.ngram import MidiNgramComparator
            return MidiNgramComparator()

        elif self.approach == 'lstm':
            from approaches.lstm import TripletLSTMComparator
            return TripletLSTMComparator()

    def compare(self, audio1: str, audio2: str) -> DetectionResult:
        result = self._detector.compare(audio1, audio2)
        if isinstance(result, dict):
            score = result.get('score', 0)
            is_plag = result.get('is_plagiarism', score >= self.threshold)
            details = result
        else:
            score = result.score
            is_plag = result.is_plagiarism
            details = result.__dict__
        return DetectionResult(score=score, is_plagiarism=is_plag, approach=self.approach, details=details)


def quick_compare(audio1: str, audio2: str, approach: str = 'chroma') -> float:
    return PlagiarismDetector(approach).compare(audio1, audio2).score


def detect_plagiarism(audio1: str, audio2: str, threshold: float = 0.55, approach: str = 'chroma') -> bool:
    return PlagiarismDetector(approach, threshold).compare(audio1, audio2).is_plagiarism
