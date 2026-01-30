"""BeatGuard FastAPI Backend."""
import os
import time
import tempfile
import shutil
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app import config
from app.models import AnalysisResponse, HealthResponse, DatabaseStatus, Match
from app.services.audio_processor import processor
from app.services.similarity_engine import engine
from app.services import segmentation


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models and database on startup."""
    print("Starting BeatGuard Backend...")
    
    # Load ML models
    processor.load_models()
    
    # Load or build embeddings database
    engine.load_database()
    
    yield
    
    print("Shutting down BeatGuard Backend...")


app = FastAPI(
    title="BeatGuard API",
    description="Music plagiarism detection using MERT and Demucs",
    version="1.0.0",
    lifespan=lifespan
)

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        models_loaded=processor.models_loaded,
        database_ready=engine.database_ready
    )


@app.get("/database/status", response_model=DatabaseStatus)
async def database_status():
    """Get database status."""
    return DatabaseStatus(
        loaded=engine.database_ready,
        song_count=engine.song_count,
        cache_file=config.EMBEDDINGS_CACHE_FILE,
        last_updated=engine.last_updated
    )


@app.post("/database/refresh")
async def refresh_database():
    """Rebuild the embeddings database from original songs."""
    success = engine.build_database()
    return {
        "success": success,
        "song_count": engine.song_count,
        "message": "Database rebuilt successfully" if success else "Failed to rebuild database"
    }


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_audio(file: UploadFile = File(...)):
    """
    Analyze uploaded audio file.
    
    1. Save uploaded file temporarily
    2. Run segmentation via external API
    3. Find similar songs in database
    4. Return combined results
    """
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    
    # Check file type
    allowed_extensions = {'.wav', '.mp3', '.ogg', '.flac', '.m4a'}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400, 
            detail=f"Unsupported file type. Allowed: {', '.join(allowed_extensions)}"
        )
    
    start_time = time.time()
    
    # Save uploaded file
    temp_dir = tempfile.mkdtemp()
    temp_path = os.path.join(temp_dir, file.filename)
    
    try:
        with open(temp_path, 'wb') as f:
            shutil.copyfileobj(file.file, f)
        
        # Run segmentation
        segments, structure, stats, seg_time = segmentation.analyze_segments(temp_path)
        
        # Find similar songs
        matches = engine.find_matches(temp_path)
        
        # Calculate max score
        max_score = max((m['score'] for m in matches), default=0.0)
        
        # Convert matches to Match models
        match_models = [
            Match(
                title=m['title'],
                artist=m['artist'],
                score=m['score'],
                time=m['time'],
                mert_score=m['mert_score'],
                dtw_score=m['dtw_score'],
                color=m['color'],
                music_length=m['music_length']
            )
            for m in matches
        ]
        
        processing_time = time.time() - start_time
        
        return AnalysisResponse(
            filename=file.filename,
            processing_sec=round(processing_time, 2),
            segments=segments,
            structure=structure,
            stats=stats,
            matches=match_models,
            max_score=max_score
        )
        
    finally:
        # Cleanup temp file
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
