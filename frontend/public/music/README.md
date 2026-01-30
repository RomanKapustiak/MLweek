# Music Files for Audio Playback

## Audio File Location

Place audio files (MP3 or WAV) in this directory (`/public/music/`) to enable audio playback for matched songs.

## File Naming Convention

Audio files should be named according to the format: **Artist - Song Title.wav** or **Artist - Song Title.mp3**

### Examples from your current files:
- `Astrud Gilberto - Maria Quiet.wav`
- `Queen - Under Pressure _Official Video_.wav`  
- `Sam Smith - I'm Not The Only One.wav`
- `September - Cry For You.wav`

## Adding Audio Files

1. Place your audio files (MP3 or WAV) in `frontend/public/music/`
2. Ensure filenames match the exact pattern: `{Artist} - {Title}.{ext}`
   - The artist and title should match what the backend returns in analysis results
3. The audio player will automatically load and play these files when users click the play button

## Notes

- The frontend is configured to look for audio files at `/music/{Artist} - {Title}.wav`
- Both WAV and MP3 formats are supported
- File names must match exactly (including special characters like parentheses, underscores, etc.)
- If a file is not found, the audio player will fail gracefully without errors
