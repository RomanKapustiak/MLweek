"""Pydantic models for API requests and responses."""
from pydantic import BaseModel
from typing import Optional

class Segment(BaseModel):
    """A segment of a song (intro, verse, chorus, etc.)."""
    start: float
    end: float
    time: str
    duration: float
    label: str

class Match(BaseModel):
    """A matching original song."""
    title: str
    artist: str
    score: float
    time: str
    mert_score: float
    dtw_score: float
    color: str
    music_length: float  # Total duration of the matched song in seconds

class SegmentStats(BaseModel):
    """Statistics about song segments."""
    count: int
    duration: float
    labels: dict[str, int]

class AnalysisResponse(BaseModel):
    """Full analysis response."""
    filename: str
    processing_sec: float
    segments: list[Segment]
    structure: str
    stats: SegmentStats
    matches: list[Match]
    max_score: float
    
class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    models_loaded: bool
    database_ready: bool

class DatabaseStatus(BaseModel):
    """Database status response."""
    loaded: bool
    song_count: int
    cache_file: str
    last_updated: Optional[str] = None
