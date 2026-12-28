# Static Image + Audio to Compact MP4

- Your static cover image is already packed in `input/cover.jpg`.
- Upload your `.mp3` (or `.wav`/`.m4a`/`.flac`) into `input/` and run the workflow.
- Keeps full original audio length and sample rate (`-c:a copy` for MP3/M4A) and keeps the final MP4 compact (~15-25 MB).
- Note: The workflow file is in `.githubb/workflows/make-video.yml` as requested.
