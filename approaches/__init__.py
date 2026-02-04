# Plagiarism detection approaches

from .fingerprint import EmbeddingComparator
from .spectral import DTWComparator
from .chroma import BaselineDetector
from .cens import StemDetector
from .ngram import MidiNgramComparator
from .lstm import TripletLSTMComparator

try:
    from .clap import ClapComparator, ClapConfig, ClapResult
    CLAP_AVAILABLE = True
except ImportError:
    CLAP_AVAILABLE = False

__all__ = [
    'EmbeddingComparator',
    'DTWComparator',
    'BaselineDetector',
    'StemDetector',
    'MidiNgramComparator',
    'TripletLSTMComparator',
    'ClapComparator',
    'ClapConfig',
    'ClapResult',
    'CLAP_AVAILABLE',
]
