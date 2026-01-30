"""Music segmentation via external API."""
import os
import requests
from typing import Optional

from app import config
from app.models import Segment, SegmentStats


def analyze_segments(file_path: str) -> tuple[list[Segment], str, SegmentStats, float]:
    """
    Send audio file to segmentation API and parse response.
    
    Returns:
        Tuple of (segments list, structure string, stats, processing time)
    """
    url = f"{config.SEGMENTATION_API_URL}/analyze"
    filename = os.path.basename(file_path)
    
    try:
        with open(file_path, "rb") as f:
            files = {"file": (filename, f, "audio/wav")}
            response = requests.post(url, files=files, timeout=300)
        
        if response.status_code != 200:
            print(f"Segmentation API error: {response.status_code}")
            return _empty_result()
        
        data = response.json()
        
        # Parse segments
        segments = [
            Segment(
                start=seg['start'],
                end=seg['end'],
                time=seg['time'],
                duration=seg['duration'],
                label=seg['label']
            )
            for seg in data.get('segments', [])
        ]
        
        # Parse stats
        raw_stats = data.get('stats', {})
        stats = SegmentStats(
            count=raw_stats.get('count', 0),
            duration=raw_stats.get('duration', 0.0),
            labels=raw_stats.get('labels', {})
        )
        
        return (
            segments,
            data.get('structure', ''),
            stats,
            data.get('processing_sec', 0.0)
        )
        
    except requests.exceptions.Timeout:
        print(f"Segmentation API timeout for: {filename}")
        return _empty_result()
    except Exception as e:
        print(f"Segmentation error: {e}")
        return _empty_result()


def _empty_result():
    """Return empty result when segmentation fails."""
    return (
        [],
        '',
        SegmentStats(count=0, duration=0.0, labels={}),
        0.0
    )
