# Audio-to-MP4 Music Video Builder (GitHub Actions)

Drop any `.mp3`, `.wav`, `.m4a`, or `.flac` song into the `input/` folder, push to GitHub, and download a full-length, audio-reactive `.mp4` music video from the **Actions** tab.

## Audio Quality & Full-Length Guarantee
- **Never cuts off your song:** Uses `ffprobe` to read the exact track duration and pads the video length slightly past the final millisecond (no `-shortest` cutoff).
- **Zero audio downgrade:** For `.mp3` and `.m4a`/`.aac` files, uses FFmpeg `-c:a copy` so your original audio stream goes straight into the MP4 untouched (exact same sample rate, exact same bitrate, zero re-encoding). For `.wav`/`.flac`, keeps your exact native sample rate at 320 kbps AAC for maximum web/Nextdoor compatibility.
- **No sync drift:** Visual beats and lyrics map directly to exact audio timestamps.

## Quick Setup
1. Create a new GitHub repository.
2. Upload all files from this ZIP keeping the folder layout intact:
   - `generate_video.py`
   - `requirements.txt`
   - `.github/workflows/make-video.yml`
   - `input/.gitkeep`
3. *(Optional)* For higher-detail AI scene art via Hugging Face FLUX, add a free Hugging Face read token in **Settings -> Secrets and variables -> Actions -> New repository secret** named `HF_TOKEN`. Without a token, it still works automatically using free fallback art + neon visuals.
4. Upload your `.mp3` file into the `input/` folder and commit.
5. Go to **Actions** -> click the completed workflow run -> download **`music-videos-mp4`** under **Artifacts**.
