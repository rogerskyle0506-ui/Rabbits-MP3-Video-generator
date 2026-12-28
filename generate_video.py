import argparse
import glob
import json
import math
import os
import re
import subprocess
import textwrap

import cv2
import librosa
import numpy as np
from faster_whisper import WhisperModel
from PIL import Image, ImageDraw, ImageFont


def probe_audio(audio_path):
    """Read exact audio metadata directly from the source file via ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        "-select_streams", "a:0",
        audio_path,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    info = json.loads(res.stdout)
    streams = info.get("streams", [])
    if not streams:
        raise RuntimeError(f"No audio stream found in {audio_path}")

    stream = streams[0]
    fmt = info.get("format", {})

    durations = []
    for raw in (stream.get("duration"), fmt.get("duration")):
        if raw is not None:
            try:
                val = float(raw)
                if val > 0:
                    durations.append(val)
            except (TypeError, ValueError):
                pass

    if not durations:
        raise RuntimeError(f"Could not determine duration for {audio_path}")

    exact_duration = max(durations)
    codec_name = (stream.get("codec_name") or "").lower()
    sample_rate = int(stream.get("sample_rate") or 44100)
    channels = int(stream.get("channels") or 2)
    bit_rate = stream.get("bit_rate") or fmt.get("bit_rate")

    print("      Source audio info (preserved untouched):")
    print(f"        Codec       : {codec_name}")
    print(f"        Sample rate : {sample_rate} Hz")
    print(f"        Channels    : {channels}")
    print(f"        Duration    : {exact_duration:.3f} sec")
    if bit_rate:
        print(f"        Bitrate     : {int(bit_rate) // 1000} kbps")

    return {
        "duration": exact_duration,
        "codec": codec_name,
        "sample_rate": sample_rate,
        "channels": channels,
        "bit_rate": bit_rate,
    }


def find_static_image(audio_path, explicit_image=None):
    """
    Find the user's static image:
    1. Explicit --image path if provided
    2. Same-name image next to the audio file (e.g., song.png for song.mp3)
    3. Any .png/.jpg/.jpeg/.webp inside the same folder as the audio file (input/)
    """
    if explicit_image and os.path.isfile(explicit_image):
        return explicit_image

    folder = os.path.dirname(os.path.abspath(audio_path))
    stem = os.path.splitext(os.path.basename(audio_path))[0]
    exts = (".png", ".jpg", ".jpeg", ".webp")

    # 1. Exact matching base name
    for ext in exts:
        candidate = os.path.join(folder, stem + ext)
        if os.path.isfile(candidate):
            return candidate

    # 2. First image found in input/
    images = []
    for entry in sorted(os.listdir(folder)):
        if entry.lower().endswith(exts):
            full = os.path.join(folder, entry)
            if os.path.isfile(full):
                images.append(full)
    if images:
        return images[0]

    return None


def prepare_background(image_path, width, height):
    """
    Load the user's static image and fit it cleanly to width x height
    without stretching or cropping out important art/text.
    Uses a subtle blurred fill behind non-16:9 images.
    """
    if not image_path:
        raise FileNotFoundError(
            "No static image found in input/. Upload a .png or .jpg into input/ alongside your audio file."
        )

    pil_img = Image.open(image_path).convert("RGB")
    src = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    sh, sw = src.shape[:2]

    # Check if aspect ratios already match closely -> direct clean resize
    if abs((sw / float(sh)) - (width / float(height))) < 0.05:
        return cv2.resize(src, (width, height), interpolation=cv2.INTER_AREA)

    # Blurred fill backdrop so portrait/square covers look polished on 16:9 feeds
    scale_fill = max(width / float(sw), height / float(sh))
    bg_w = max(width, int(round(sw * scale_fill)))
    bg_h = max(height, int(round(sh * scale_fill)))
    bg = cv2.resize(src, (bg_w, bg_h), interpolation=cv2.INTER_AREA)
    bx = (bg_w - width) // 2
    by = (bg_h - height) // 2
    bg = bg[by : by + height, bx : bx + width]
    bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=28)
    bg = (bg.astype(np.float32) * 0.40).astype(np.uint8)

    # Sharp centered foreground image
    scale_fit = min(width / float(sw), height / float(sh))
    fg_w = max(1, int(round(sw * scale_fit)))
    fg_h = max(1, int(round(sh * scale_fit)))
    fg = cv2.resize(src, (fg_w, fg_h), interpolation=cv2.INTER_AREA)
    fx = (width - fg_w) // 2
    fy = (height - fg_h) // 2
    bg[fy : fy + fg_h, fx : fx + fg_w] = fg
    return bg


def pick_accent_color(bg_bgr):
    """Pick a clean bright accent color from the image for the equalizer bars."""
    hsv = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2HSV)
    # Focus on saturated pixels so we match the artwork's vibe
    mask = (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 60)
    if np.any(mask):
        median_hue = int(np.median(hsv[:, :, 0][mask]))
        swatch = np.uint8([[[median_hue, 210, 255]]])
        bgr = cv2.cvtColor(swatch, cv2.COLOR_HSV2BGR)[0, 0]
        return (int(bgr[0]), int(bgr[1]), int(bgr[2]))
    return (255, 195, 70)  # Clean cyan-blue fallback


def analyze_bars(audio_path, exact_duration, fps=24, num_bars=44):
    """Analyze an in-memory copy of the audio strictly for equalizer bars."""
    print(f"[1/3] Analyzing audio spectrum for equalizer bars: {audio_path}")
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    total_frames = max(1, math.ceil(exact_duration * fps) + 2)
    frame_times = np.arange(total_frames, dtype=np.float64) / float(fps)

    n_fft = 2048
    hop_length = 512
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    stft_times = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop_length)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    bin_edges = np.geomspace(45, 9000, num_bars + 1)
    bars = np.zeros((total_frames, num_bars), dtype=np.float32)
    kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)

    for b in range(num_bars):
        mask = (freqs >= bin_edges[b]) & (freqs < bin_edges[b + 1])
        if np.any(mask):
            raw = S[mask].mean(axis=0)
            interp = np.interp(frame_times, stft_times[: len(raw)], raw).astype(np.float32)
            scale = float(np.percentile(interp, 98)) + 1e-6
            interp = np.clip(interp / scale, 0.0, 1.0)
            bars[:, b] = np.convolve(interp, kernel, mode="same")

    return total_frames, bars


def transcribe_lyrics_full_song(audio_path):
    """
    Transcribe lyrics across the ENTIRE song.
    Fixes the cutoff issue by disabling Silero VAD (vad_filter=False), which
    otherwise mistakes loud beats/instruments for non-speech and drops vocals.
    """
    print("[2/3] Transcribing full-song captions with Faster-Whisper (music-safe mode)...")
    try:
        model = WhisperModel("base", device="cpu", compute_type="int8")
        segments, _ = model.transcribe(
            audio_path,
            beam_size=3,
            vad_filter=False,
            condition_on_previous_text=False,
            no_speech_threshold=0.90,
            word_timestamps=True,
        )

        captions = []
        for seg in segments:
            words = getattr(seg, "words", None) or []
            if words:
                # Group words into clean, readable 5-7 word caption chunks
                chunk = []
                for w in words:
                    token = (w.word or "").strip()
                    if not token:
                        continue
                    chunk.append((float(w.start), float(w.end), token))
                    is_pause = len(chunk) >= 6 or token.endswith((".", "!", "?", ","))
                    if is_pause and len(chunk) >= 3:
                        text = " ".join(c[2] for c in chunk).strip()
                        captions.append((chunk[0][0], chunk[-1][1], text))
                        chunk = []
                if chunk:
                    text = " ".join(c[2] for c in chunk).strip()
                    captions.append((chunk[0][0], chunk[-1][1], text))
            else:
                text = (seg.text or "").strip()
                if text:
                    captions.append((float(seg.start), float(seg.end), text))

        print(f"      Found {len(captions)} caption lines across the track.")
        return captions
    except Exception as e:
        print(f"      Caption transcription skipped due to error: {e}")
        return []


def load_font(size):
    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ]
    for path in font_paths:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_lyric_overlay(frame_bgr, text, font, width, height):
    if not text:
        return frame_bgr
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)

    wrapped = textwrap.wrap(text, width=38)[:2]
    line_height = int(height * 0.062)
    y_start = int(height * 0.77) - (len(wrapped) * line_height) // 2

    for idx, line in enumerate(wrapped):
        bbox = draw.textbbox((0, 0), line, font=font)
        tw = bbox[2] - bbox[0]
        x = (width - tw) // 2
        y = y_start + idx * line_height
        for ox in (-3, 0, 3):
            for oy in (-3, 0, 3):
                if ox or oy:
                    draw.text((x + ox, y + oy), line, font=font, fill=(0, 0, 0))
        draw.text((x, y), line, font=font, fill=(255, 255, 255))

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def build_audio_ffmpeg_args(audio_meta, audio_mode="auto"):
    codec = audio_meta["codec"]
    sr = audio_meta["sample_rate"]
    channels = audio_meta["channels"]

    mp4_copy_codecs = {"mp3", "aac", "mp4a"}
    if audio_mode == "copy" or (audio_mode == "auto" and codec in mp4_copy_codecs):
        print(f"      Audio mux mode: DIRECT STREAM COPY (-c:a copy) — original {codec.upper()} @ {sr} Hz untouched!")
        return ["-c:a", "copy"]

    print(f"      Audio mux mode: High-quality AAC 320k preserving exact original {sr} Hz / {channels}ch")
    return ["-c:a", "aac", "-b:a", "320k", "-ar", str(sr), "-ac", str(channels)]


def sanitize_filename(name):
    cleaned = re.sub(r"[#<>:\"/\\|?*]+", "", name).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned or "music_video"


def render_pure_static(bg_bgr, audio_path, output_path, audio_meta, audio_mode="auto"):
    """
    Ultra-lightweight pure static image + full untouched audio MP4.
    Renders in ~3 seconds and keeps file size tiny (~1-2 MB + original audio).
    """
    temp_img = output_path + ".bg_tmp.png"
    cv2.imwrite(temp_img, bg_bgr)
    audio_args = build_audio_ffmpeg_args(audio_meta, audio_mode=audio_mode)
    # Pad duration slightly past audio end so audio is never clipped
    pad_duration = f"{audio_meta['duration'] + 0.15:.3f}"

    try:
        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-loop", "1",
            "-framerate", "2",
            "-t", pad_duration,
            "-i", temp_img,
            "-i", audio_path,
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:v", "libx264",
            "-tune", "stillimage",
            "-preset", "medium",
            "-crf", "26",
            "-r", "24",
            "-pix_fmt", "yuv420p",
            *audio_args,
            "-movflags", "+faststart",
            output_path,
        ]
        print(f"[3/3] Encoding ultra-compact pure-static MP4: {output_path}")
        subprocess.run(ffmpeg_cmd, check=True)
    finally:
        if os.path.exists(temp_img):
            os.remove(temp_img)


def render_static_with_overlays(
    bg_bgr,
    audio_path,
    output_path,
    audio_meta,
    width=1280,
    height=720,
    fps=24,
    audio_mode="auto",
    enable_captions=True,
    enable_equalizer=True,
):
    """
    Static user image (zero AI drift, zero zoom/shake bloat) + optional full-song
    captions + subtle bottom equalizer. Keeps MP4 compact (~12-25 MB for a 4-min song).
    """
    exact_duration = audio_meta["duration"]
    total_frames, bars = analyze_bars(audio_path, exact_duration=exact_duration, fps=fps)
    lyrics = transcribe_lyrics_full_song(audio_path) if enable_captions else []

    accent = pick_accent_color(bg_bgr)
    font = load_font(max(24, int(height * 0.048)))
    audio_args = build_audio_ffmpeg_args(audio_meta, audio_mode=audio_mode)

    # Cap video bitrate cleanly so a 4-minute MP4 stays ~15-25 MB (never 130 MB!)
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{width}x{height}",
        "-pix_fmt", "bgr24",
        "-r", str(fps),
        "-i", "-",
        "-i", audio_path,
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "26",
        "-maxrate", "700k",
        "-bufsize", "1400k",
        "-g", str(fps * 4),
        "-pix_fmt", "yuv420p",
        *audio_args,
        "-movflags", "+faststart",
        output_path,
    ]

    print(f"[3/3] Rendering compact MP4 ({total_frames} frames @ {fps}fps): {output_path}")
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    # Cache rendered lyric overlay frames so identical text isn't redrawn every frame
    last_text = None
    cached_base_with_text = bg_bgr

    lyric_idx = 0
    num_bars = bars.shape[1]
    bar_area_w = int(width * 0.84)
    start_x = (width - bar_area_w) // 2
    bar_w = max(4, bar_area_w // num_bars - 4)
    base_y = height - 24

    try:
        for f in range(total_frames):
            t = f / float(fps)

            # Find active caption
            active_text = ""
            if lyrics:
                while lyric_idx < len(lyrics) and lyrics[lyric_idx][1] < t:
                    lyric_idx += 1
                if lyric_idx < len(lyrics) and lyrics[lyric_idx][0] <= t <= lyrics[lyric_idx][1]:
                    active_text = lyrics[lyric_idx][2]

            if active_text != last_text:
                last_text = active_text
                if active_text:
                    cached_base_with_text = draw_lyric_overlay(bg_bgr.copy(), active_text, font, width, height)
                else:
                    cached_base_with_text = bg_bgr

            if enable_equalizer:
                frame = cached_base_with_text.copy()
                f_bars = bars[f]
                for i in range(num_bars):
                    bh = int(f_bars[i] * (height * 0.14)) + 3
                    bx = start_x + i * (bar_w + 4)
                    cv2.rectangle(frame, (bx, base_y - bh), (bx + bar_w, base_y), accent, -1)
                    cv2.rectangle(
                        frame,
                        (bx, base_y - bh - 3),
                        (bx + bar_w, base_y - bh),
                        (255, 255, 255),
                        -1,
                    )
            else:
                frame = cached_base_with_text

            proc.stdin.write(frame.tobytes())
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait()

    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg exited with code {proc.returncode}")


def render_video(
    audio_path,
    output_path,
    image_path=None,
    width=1280,
    height=720,
    fps=24,
    audio_mode="auto",
    pure_static=False,
    no_captions=False,
    no_equalizer=False,
):
    print(f"[0/3] Inspecting original audio track: {audio_path}")
    audio_meta = probe_audio(audio_path)

    img_file = find_static_image(audio_path, explicit_image=image_path)
    print(f"      Using static image: {img_file}")
    bg_bgr = prepare_background(img_file, width, height)

    # Also allow dropping an empty file named input/pure_static.txt to force pure static mode
    input_dir = os.path.dirname(os.path.abspath(audio_path))
    if os.path.exists(os.path.join(input_dir, "pure_static.txt")):
        pure_static = True

    if pure_static or (no_captions and no_equalizer):
        render_pure_static(bg_bgr, audio_path, output_path, audio_meta, audio_mode=audio_mode)
    else:
        render_static_with_overlays(
            bg_bgr=bg_bgr,
            audio_path=audio_path,
            output_path=output_path,
            audio_meta=audio_meta,
            width=width,
            height=height,
            fps=fps,
            audio_mode=audio_mode,
            enable_captions=not no_captions,
            enable_equalizer=not no_equalizer,
        )

    out_mb = os.path.getsize(output_path) / (1024 * 1024)
    print("Verifying final MP4 audio stream...")
    out_meta = probe_audio(output_path)
    diff = abs(out_meta["duration"] - audio_meta["duration"])
    print(f"Done! Saved MP4: {output_path} | Size: {out_mb:.2f} MB | Duration diff: {diff:.3f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Turn audio + static image into a compact full-length MP4.")
    parser.add_argument("--input", required=True, help="Input MP3/WAV/M4A/FLAC file")
    parser.add_argument("--output", required=True, help="Output MP4 file")
    parser.add_argument("--image", default=None, help="Optional explicit static image path")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=24)
    # Kept for backwards compatibility with existing make-video.yml
    parser.add_argument("--scene-seconds", type=int, default=12)
    parser.add_argument(
        "--audio-mode",
        choices=["auto", "copy", "aac320"],
        default="auto",
        help="auto = bit-for-bit copy for MP3/AAC, 320k native-SR AAC for WAV/FLAC",
    )
    parser.add_argument("--pure-static", action="store_true", help="Pure static image only (~10 MB, no captions/bars)")
    parser.add_argument("--no-captions", action="store_true", help="Disable lyric captions")
    parser.add_argument("--no-equalizer", action="store_true", help="Disable bottom equalizer bars")
    args = parser.parse_args()

    out_dir = os.path.dirname(args.output)
    out_base = os.path.basename(args.output)
    stem, ext = os.path.splitext(out_base)
    safe_output = os.path.join(out_dir, f"{sanitize_filename(stem)}{ext or '.mp4'}")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    render_video(
        audio_path=args.input,
        output_path=safe_output,
        image_path=args.image,
        width=args.width,
        height=args.height,
        fps=args.fps,
        audio_mode=args.audio_mode,
        pure_static=args.pure_static,
        no_captions=args.no_captions,
        no_equalizer=args.no_equalizer,
    )
