"""Configuration constants for BeatGuard backend."""
import os

# Audio Processing
SAMPLE_RATE = 24000  # MERT requires 24kHz
WINDOW_SIZE = 12  # seconds
WINDOW_STEP = 4   # seconds

# Models
USE_DEMUCS = True
USE_AI_EMBEDDINGS = True
DEMUCS_MODEL_NAME = "htdemucs"
MERT_MODEL_NAME = "m-a-p/MERT-v1-95M"

# Device (CPU for Docker)
DEVICE = "cpu"

# Paths
DATASETS_DIR = os.getenv("DATASETS_DIR", "/app/datasets")
ORIGINAL_DIR = os.path.join(DATASETS_DIR, "original")
CACHE_DIR = os.getenv("CACHE_DIR", "/app/cache")
EMBEDDINGS_CACHE_FILE = os.path.join(CACHE_DIR, "original_embeddings.pkl")
SEPARATED_CACHE_DIR = os.path.join(CACHE_DIR, "separated")

# External APIs
SEGMENTATION_API_URL = os.getenv("SEGMENTATION_API_URL", "http://13.220.223.194:8000")

# Similarity
TOP_CANDIDATES = 5
DTW_WEIGHT = 0.6
MERT_WEIGHT = 0.4
