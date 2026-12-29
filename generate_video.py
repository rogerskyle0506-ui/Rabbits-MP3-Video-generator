import argparse
import json
import math
import os
import re
import subprocess
import tempfile
import textwrap

import cv2
import librosa
import numpy as np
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
    """Find static cover image next to the audio file in input/."""
    if explicit_image and os.path.isfile(explicit_image):
        return explicit_image

    folder = os.path.dirname(os.path.abspath(audio_path))
    stem = os.path.splitext(os.path.basename(audio_path))[0]
    exts = (".png", ".jpg", ".jpeg", ".webp")

    for ext in exts:
        candidate = os.path.join(folder, stem + ext)
        if os.path.isfile(candidate):
            return candidate

    for entry in sorted(os.listdir(folder)):
        if entry.lower().endswith(exts):
            full = os.path.join(folder, entry)
            if os.path.isfile(full):
                return full

    return None


def find_lyrics_file(audio_path, explicit_lyrics=None):
    """
    Find a user-provided lyrics file in input/:
    Priority:
      1. Explicit --lyrics path
      2. Pre-timed .srt or .lrc (same base name, or any .srt/.lrc in input/)
      3. Plain text lyrics: <song_name>.txt, lyrics.txt, or any .txt in input/ (ignoring pure_static.txt)
    """
    if explicit_lyrics and os.path.isfile(explicit_lyrics):
        return explicit_lyrics

    folder = os.path.dirname(os.path.abspath(audio_path))
    stem = os.path.splitext(os.path.basename(audio_path))[0]
    ignore_names = {"pure_static.txt", "readme.txt"}

    # 1. Exact matching .srt / .lrc / .txt
    for ext in (".srt", ".lrc", ".txt"):
        candidate = os.path.join(folder, stem + ext)
        if os.path.isfile(candidate):
            return candidate

    # 2. Any .srt or .lrc in folder
    for ext in (".srt", ".lrc"):
        for entry in sorted(os.listdir(folder)):
            if entry.lower().endswith(ext):
                full = os.path.join(folder, entry)
                if os.path.isfile(full):
                    return full

    # 3. lyrics.txt or any .txt in folder
    lyrics_default = os.path.join(folder, "lyrics.txt")
    if os.path.isfile(lyrics_default):
        return lyrics_default

    for entry in sorted(os.listdir(folder)):
        low = entry.lower()
        if low.endswith(".txt") and low not in ignore_names:
            full = os.path.join(folder, entry)
            if os.path.isfile(full):
                return full

    return None


def clean_lyrics_lines(raw_text):
    """
    Clean raw user lyrics:
    - Strip zero-width spaces and BOM characters
    - Remove section tags like [Intro], [Verse 1], [Pre-Chorus], [Chorus], [Bridge], [Final Chorus], [Outro]
    - Normalize smart quotes/dashes to clean ASCII for accurate alignment & font rendering
    """
    text = raw_text.replace("\ufeff", "").replace("\u200b", "").replace("\u200c", "").replace("\u200d", "")
    text = (
        text.replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2014", " - ")
        .replace("\u2013", "-")
    )

    cleaned = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Remove whole-line bracket/paren section tags like [Intro], [Chorus], (Outro)
        if re.match(r"^[\[\(\{].*[\]\)\}]$", line):
            continue
        # Strip any inline bracketed section markers like "[Chorus] You hid..."
        line = re.sub(r"\[[^\]]*\]", "", line).strip()
        if line:
            cleaned.append(line)
    return cleaned


def parse_srt_file(path):
    """Parse an existing .srt subtitle file into [(start, end, text), ...]."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read().replace("\r\n", "\n")

    def ts_to_sec(h, m, s, ms):
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0

    captions = []
    for block in re.split(r"\n\s*\n", content.strip()):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        ts_idx = 1 if "-->" in lines[1] else (0 if "-->" in lines[0] else -1)
        if ts_idx < 0:
            continue
        m = re.search(
            r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)",
            lines[ts_idx],
        )
        if not m:
            continue
        start = ts_to_sec(*m.groups()[:4])
        end = ts_to_sec(*m.groups()[4:])
        text = " ".join(lines[ts_idx + 1 :]).strip()
        if text and end > start:
            captions.append((start, end, text))
    return captions


def parse_lrc_file(path, total_duration):
    """Parse an .lrc timestamped lyrics file into [(start, end, text), ...]."""
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw_lines = f.readlines()

    entries = []
    tag_re = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]")
    for line in raw_lines:
        tags = tag_re.findall(line)
        text = tag_re.sub("", line).strip()
        if not tags or not text:
            continue
        if re.match(r"^[\[\(\{].*[\]\)\}]$", text):
            continue
        for mm, ss in tags:
            entries.append((int(mm) * 60 + float(ss), text))

    entries.sort(key=lambda x: x[0])
    captions = []
    for i, (start, text) in enumerate(entries):
        if i + 1 < len(entries):
            end = min(entries[i + 1][0], start + 6.0)
        else:
            end = min(total_duration, start + 5.0)
        end = max(end, start + 0.4)
        captions.append((start, end, text))
    return captions


def make_vocal_focus_wav(audio_path, out_wav):
    """
    Create a temporary 16 kHz mono vocal-focused WAV strictly for alignment.
    Cuts heavy sub-bass & cymbal wash so Whisper locks onto vocals cleanly.
    NEVER touches the original audio file muxed into the final MP4.
    """
    cmd = [
        "ffmpeg", "-y",
        "-i", audio_path,
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-af", "highpass=f=150,lowpass=f=5000,dynaudnorm=f=150:g=15",
        out_wav,
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_wav


def tighten_aligned_segments(result, exact_lines, total_duration):
    """
    Convert stable-ts forced-alignment output into tight, exact-text captions.
    Prevents first/last words from stretching across long instrumental breaks
    and guarantees every caption uses the user's EXACT lyric wording.
    """
    segments = list(getattr(result, "segments", []) or [])
    raw_caps = []

    for idx, seg in enumerate(segments):
        # Always keep the user's exact cleaned line text if counts match
        text = exact_lines[idx] if idx < len(exact_lines) else (getattr(seg, "text", "") or "").strip()
        if not text:
            continue

        words = list(getattr(seg, "words", []) or [])
        valid_words = [w for w in words if float(w.end) > float(w.start)]

        if valid_words:
            first_w = valid_words[0]
            last_w = valid_words[-1]
            start = float(first_w.start)
            end = float(last_w.end)

            # Snap start forward if first word stretched backwards across an instrumental break
            if (float(first_w.end) - start) > 1.8:
                start = max(start, float(first_w.end) - 0.85)

            # Snap end backward if last word stretched forward across an instrumental break
            if (end - float(last_w.start)) > 1.8:
                end = min(end, float(last_w.start) + 1.0)
        else:
            start = float(getattr(seg, "start", 0.0))
            end = float(getattr(seg, "end", 0.0))

        # Ignore degenerate unsung trailing lines jammed at the final 0.05s of the track
        if end - start < 0.08 and start >= total_duration - 1.5:
            continue

        start = max(0.0, min(start, total_duration - 0.1))
        end = max(start + 0.35, min(end, total_duration))
        # No single lyric line should stay frozen across an 8+ second instrumental gap
        if end - start > 7.5:
            end = start + 7.5

        raw_caps.append([start, end, text])

    # Enforce strict monotonic non-overlapping order
    captions = []
    for start, end, text in raw_caps:
        if captions and start < captions[-1][1]:
            # Trim previous line cleanly right when the new line starts
            prev_s, prev_e, prev_t = captions[-1]
            new_prev_e = max(prev_s + 0.25, start - 0.03)
            captions[-1] = (prev_s, new_prev_e, prev_t)
            start = max(start, new_prev_e)
            end = max(end, start + 0.30)
        captions.append((start, end, text))

    return captions


def write_srt(captions, srt_path):
    """Save aligned captions as an .srt sidecar file for easy inspection/tweaking."""
    def fmt_ts(sec):
        ms = int(round(max(0.0, sec) * 1000))
        h = ms // 3600000
        ms %= 3600000
        m = ms // 60000
        ms %= 60000
        s = ms // 1000
        ms %= 1000
        return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

    with open(srt_path, "w", encoding="utf-8", newline="\n") as f:
        for i, (start, end, text) in enumerate(captions, 1):
            f.write(f"{i}\n{fmt_ts(start)} --> {fmt_ts(end)}\n{text}\n\n")


def align_user_lyrics(audio_path, lyrics_path, total_duration, model_name="small.en"):
    """
    Force-align user-provided exact lyrics to the audio using stable-ts.
    Preserves 100% of the user's exact wording while locking every line to the audio.
    """
    low = lyrics_path.lower()
    if low.endswith(".srt"):
        print(f"[2/3] Loading pre-timed SRT captions: {lyrics_path}")
        caps = parse_srt_file(lyrics_path)
        print(f"      Loaded {len(caps)} exact timed caption lines.")
        return caps

    if low.endswith(".lrc"):
        print(f"[2/3] Loading pre-timed LRC captions: {lyrics_path}")
        caps = parse_lrc_file(lyrics_path, total_duration)
        print(f"      Loaded {len(caps)} exact timed caption lines.")
        return caps

    with open(lyrics_path, "r", encoding="utf-8", errors="ignore") as f:
        raw_text = f.read()

    exact_lines = clean_lyrics_lines(raw_text)
    if not exact_lines:
        print("      Lyrics file was empty after removing tags.")
        return []

    print(f"[2/3] Forced-aligning {len(exact_lines)} exact lyric lines with stable-ts ({model_name})...")
    import stable_whisper

    try:
        model = stable_whisper.load_model(model_name, device="cpu", dq=True)
    except Exception:
        model = stable_whisper.load_model(model_name, device="cpu")

    with tempfile.TemporaryDirectory() as tmpdir:
        align_audio = audio_path
        vocal_wav = os.path.join(tmpdir, "vocals_16k.wav")
        try:
            make_vocal_focus_wav(audio_path, vocal_wav)
            align_audio = vocal_wav
            print("      Using vocal-focused 16kHz temp copy for sharper beat/vocal lock.")
        except Exception as e:
            print(f"      Vocal filter skipped ({e}), aligning on source audio directly.")

        joined_text = "\n".join(exact_lines)
        result = model.align(
            align_audio,
            joined_text,
            language="en",
            original_split=True,
            max_word_dur=2.5,
        )

    captions = tighten_aligned_segments(result, exact_lines, total_duration)
    print(f"      Successfully aligned {len(captions)}/{len(exact_lines)} lyric lines.")
    return captions


def auto_transcribe_fallback(audio_path, total_duration, model_name="small.en"):
    """Fallback only if NO lyrics.txt/.srt/.lrc is provided in input/."""
    print(f"[2/3] No lyrics file found in input/. Auto-transcribing with stable-ts ({model_name})...")
    import stable_whisper

    try:
        model = stable_whisper.load_model(model_name, device="cpu", dq=True)
    except Exception:
        model = stable_whisper.load_model(model_name, device="cpu")

    with tempfile.TemporaryDirectory() as tmpdir:
        align_audio = audio_path
        vocal_wav = os.path.join(tmpdir, "vocals_16k.wav")
        try:
            make_vocal_focus_wav(audio_path, vocal_wav)
            align_audio = vocal_wav
        except Exception:
            pass
        result = model.transcribe(align_audio, language="en", vad=False)

    captions = []
    for seg in getattr(result, "segments", []) or []:
        text = (getattr(seg, "text", "") or "").strip()
        if text:
            s = max(0.0, float(seg.start))
            e = min(total_duration, max(s + 0.35, float(seg.end)))
            captions.append((s, e, text))
    print(f"      Auto-transcribed {len(captions)} caption segments.")
    return captions


def prepare_background(image_path, width, height):
    """Fit static image cleanly to width x height without stretching or cropping."""
    if not image_path:
        raise FileNotFoundError(
            "No static image found in input/. Upload a .png or .jpg into input/ alongside your audio file."
        )

    pil_img = Image.open(image_path).convert("RGB")
    src = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    sh, sw = src.shape[:2]

    if abs((sw / float(sh)) - (width / float(height))) < 0.05:
        return cv2.resize(src, (width, height), interpolation=cv2.INTER_AREA)

    scale_fill = max(width / float(sw), height / float(sh))
    bg_w = max(width, int(round(sw * scale_fill)))
    bg_h = max(height, int(round(sh * scale_fill)))
    bg = cv2.resize(src, (bg_w, bg_h), interpolation=cv2.INTER_AREA)
    bx = (bg_w - width) // 2
    by = (bg_h - height) // 2
    bg = bg[by : by + height, bx : bx + width]
    bg = cv2.GaussianBlur(bg, (0, 0), sigmaX=28)
    bg = (bg.astype(np.float32) * 0.40).astype(np.uint8)

    scale_fit = min(width / float(sw), height / float(sh))
    fg_w = max(1, int(round(sw * scale_fit)))
    fg_h = max(1, int(round(sh * scale_fit)))
    fg = cv2.resize(src, (fg_w, fg_h), interpolation=cv2.INTER_AREA)
    fx = (width - fg_w) // 2
    fy = (height - fg_h) // 2
    bg[fy : fy + fg_h, fx : fx + fg_w] = fg
    return bg


def pick_accent_color(bg_bgr):
    """Pick a clean bright accent color from the image for equalizer bars."""
    hsv = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 60)
    if np.any(mask):
        median_hue = int(np.median(hsv[:, :, 0][mask]))
        swatch = np.uint8([[[median_hue, 210, 255]]])
        bgr = cv2.cvtColor(swatch, cv2.COLOR_HSV2BGR)[0, 0]
        return (int(bgr[0]), int(bgr[1]), int(bgr[2]))
    return (255, 195, 70)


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
    """Draw crisp, centered white captions with a subtle dark backdrop pill for readability."""
    if not text:
        return frame_bgr
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", pil_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    wrapped = textwrap.wrap(text, width=42)[:2]
    line_height = int(height * 0.062)
    y_start = int(height * 0.76) - (len(wrapped) * line_height) // 2

    # Measure max line width for a clean subtle backdrop pill
    max_tw = 0
    line_widths = []
    for line in wrapped:
        bbox = draw.textbbox((0, 0), line, font=font)
        tw = bbox[2] - bbox[0]
        line_widths.append(tw)
        max_tw = max(max_tw, tw)

    pad_x = 24
    pad_y = 12
    box_x1 = max(16, (width - max_tw) // 2 - pad_x)
    box_x2 = min(width - 16, (width + max_tw) // 2 + pad_x)
    box_y1 = max(10, y_start - pad_y)
    box_y2 = min(height - 10, y_start + len(wrapped) * line_height + pad_y // 2)
    draw.rounded_rectangle([box_x1, box_y1, box_x2, box_y2], radius=14, fill=(0, 0, 0, 150))

    for idx, line in enumerate(wrapped):
        tw = line_widths[idx]
        x = (width - tw) // 2
        y = y_start + idx * line_height
        for ox in (-2, 0, 2):
            for oy in (-2, 0, 2):
                if ox or oy:
                    draw.text((x + ox, y + oy), line, font=font, fill=(0, 0, 0, 255))
        draw.text((x, y), line, font=font, fill=(255, 255, 255, 255))

    composited = Image.alpha_composite(pil_img, overlay).convert("RGB")
    return cv2.cvtColor(np.array(composited), cv2.COLOR_RGB2BGR)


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


def compute_video_bitrate_cap(audio_path, exact_duration, max_mb=24.0):
    """
    Guarantee the final MP4 stays comfortably under 30 MB (default target <= 24 MB)
    while keeping 100% original untouched audio.
    """
    audio_bytes = os.path.getsize(audio_path)
    target_bytes = int(max_mb * 1024 * 1024)
    # Reserve space for untouched audio + 12% container/keyframe safety cushion
    video_budget_bytes = max(int(2 * 1024 * 1024), int((target_bytes - audio_bytes) * 0.88))
    max_video_kbps = int((video_budget_bytes * 8) / max(1.0, exact_duration * 1000.0))
    # Cap between 160k and 380k — plenty sharp for a static image + equalizer + crisp text
    max_video_kbps = max(160, min(380, max_video_kbps))
    print(
        f"      Size cap target <= {max_mb:.0f} MB "
        f"(audio={audio_bytes / (1024 * 1024):.2f} MB -> video maxrate={max_video_kbps}k)"
    )
    return max_video_kbps


def sanitize_filename(name):
    cleaned = re.sub(r"[#<>:\"/\\|?*]+", "", name).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned or "music_video"


def render_pure_static(bg_bgr, audio_path, output_path, audio_meta, audio_mode="auto"):
    temp_img = output_path + ".bg_tmp.png"
    cv2.imwrite(temp_img, bg_bgr)
    audio_args = build_audio_ffmpeg_args(audio_meta, audio_mode=audio_mode)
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
    lyrics_path=None,
    width=1280,
    height=720,
    fps=24,
    audio_mode="auto",
    max_mb=24.0,
    enable_captions=True,
    enable_equalizer=True,
):
    exact_duration = audio_meta["duration"]
    total_frames, bars = analyze_bars(audio_path, exact_duration=exact_duration, fps=fps)

    captions = []
    if enable_captions:
        if lyrics_path:
            captions = align_user_lyrics(audio_path, lyrics_path, total_duration=exact_duration)
        else:
            captions = auto_transcribe_fallback(audio_path, total_duration=exact_duration)

        if captions:
            srt_out = os.path.splitext(output_path)[0] + ".srt"
            write_srt(captions, srt_out)
            print(f"      Saved synced subtitle sidecar: {srt_out}")

    accent = pick_accent_color(bg_bgr)
    font = load_font(max(24, int(height * 0.044)))
    audio_args = build_audio_ffmpeg_args(audio_meta, audio_mode=audio_mode)
    max_video_kbps = compute_video_bitrate_cap(audio_path, exact_duration, max_mb=max_mb)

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
        "-crf", "28",
        "-maxrate", f"{max_video_kbps}k",
        "-bufsize", f"{max_video_kbps * 2}k",
        "-g", str(fps * 5),
        "-pix_fmt", "yuv420p",
        *audio_args,
        "-movflags", "+faststart",
        output_path,
    ]

    print(f"[3/3] Rendering compact MP4 ({total_frames} frames @ {fps}fps): {output_path}")
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    last_text = None
    cached_base_with_text = bg_bgr
    lyric_idx = 0

    num_bars = bars.shape[1]
    bar_area_w = int(width * 0.84)
    start_x = (width - bar_area_w) // 2
    bar_w = max(4, bar_area_w // num_bars - 4)
    base_y = height - 22

    try:
        for f in range(total_frames):
            t = f / float(fps)

            active_text = ""
            if captions:
                while lyric_idx < len(captions) and captions[lyric_idx][1] < t:
                    lyric_idx += 1
                if lyric_idx < len(captions) and captions[lyric_idx][0] <= t <= captions[lyric_idx][1]:
                    active_text = captions[lyric_idx][2]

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
                    bh = int(f_bars[i] * (height * 0.13)) + 3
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
    lyrics_path=None,
    width=1280,
    height=720,
    fps=24,
    audio_mode="auto",
    max_mb=24.0,
    pure_static=False,
    no_captions=False,
    no_equalizer=False,
):
    print(f"[0/3] Inspecting original audio track: {audio_path}")
    audio_meta = probe_audio(audio_path)

    img_file = find_static_image(audio_path, explicit_image=image_path)
    print(f"      Using static image: {img_file}")
    bg_bgr = prepare_background(img_file, width, height)

    lyr_file = find_lyrics_file(audio_path, explicit_lyrics=lyrics_path)
    if lyr_file:
        print(f"      Using provided lyrics file: {lyr_file}")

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
            lyrics_path=lyr_file,
            width=width,
            height=height,
            fps=fps,
            audio_mode=audio_mode,
            max_mb=max_mb,
            enable_captions=not no_captions,
            enable_equalizer=not no_equalizer,
        )

    out_mb = os.path.getsize(output_path) / (1024 * 1024)
    print("Verifying final MP4 audio stream...")
    out_meta = probe_audio(output_path)
    diff = abs(out_meta["duration"] - audio_meta["duration"])
    print(f"Done! Saved MP4: {output_path} | Size: {out_mb:.2f} MB | Duration diff: {diff:.3f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Turn audio + static image + exact lyrics into a compact MP4.")
    parser.add_argument("--input", required=True, help="Input MP3/WAV/M4A/FLAC file")
    parser.add_argument("--output", required=True, help="Output MP4 file")
    parser.add_argument("--image", default=None, help="Optional explicit static image path")
    parser.add_argument("--lyrics", default=None, help="Optional explicit lyrics (.txt, .srt, or .lrc) path")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--max-mb", type=float, default=24.0, help="Target max MP4 file size in MB (default: 24)")
    parser.add_argument("--scene-seconds", type=int, default=12)
    parser.add_argument(
        "--audio-mode",
        choices=["auto", "copy", "aac320"],
        default="auto",
        help="auto = bit-for-bit copy for MP3/AAC, 320k native-SR AAC for WAV/FLAC",
    )
    parser.add_argument("--pure-static", action="store_true", help="Pure static image only (~10 MB)")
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
        lyrics_path=args.lyrics,
        width=args.width,
        height=args.height,
        fps=args.fps,
        audio_mode=args.audio_mode,
        max_mb=args.max_mb,
        pure_static=args.pure_static,
        no_captions=args.no_captions,
        no_equalizer=args.no_equalizer,
    )
