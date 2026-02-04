"""Music Plagiarism Detection Package."""

from .detector import PlagiarismDetector, DetectionResult, quick_compare, detect_plagiarism

__version__ = '1.0.0'
__all__ = ['PlagiarismDetector', 'DetectionResult', 'quick_compare', 'detect_plagiarism']
