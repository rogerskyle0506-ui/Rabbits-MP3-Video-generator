# Exact-Lyrics Static Image Music Video Builder

Drop your `.mp3`, cover image (`input/cover.jpg`), and `input/lyrics.txt` into `input/` and run **Build Static Image Music Video** in GitHub Actions.

## What's New
- **Exact forced lyric alignment (`stable-ts`):** Uses your exact lyrics from `input/lyrics.txt` (auto-stripping `[Intro]`, `[Verse 1]`, `[Chorus]`, etc.) and locks each line directly to the vocals—zero misheard words and zero drift.
- **Hard size cap (< 25 MB, safely under 30 MB):** Automatically calculates the exact H.264 video bitrate cap from your song length and MP3 size while keeping your original MP3 audio 100% untouched (`-c:a copy`).
- **Clean readable captions:** Centered white bold lyrics over a subtle dark pill backdrop so text pops cleanly over bright artwork.
- **SRT/LRC support:** Also supports dropping a pre-timed `.srt` or `.lrc` into `input/` if you ever want manual millisecond control.
