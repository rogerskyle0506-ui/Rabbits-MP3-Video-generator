import argparse
import io
import json
import math
import os
import re
import subprocess
import textwrap
import time
import urllib.parse

import cv2
import librosa
import numpy as np
import requests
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

    # Prefer the longer of stream duration vs container duration so nothing is ever cut off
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


def analyze_audio(audio_path, exact_duration, fps=30):
    """
    Analyze an in-memory copy of the audio for beats, bass, highs, and aura.
    NOTE: This NEVER modifies or resamples the actual audio file muxed into the MP4.
    """
    print(f"[1/4] Analyzing audio frequencies, beats, and aura: {audio_path}")
    # Load an in-memory mono copy strictly for visual reactivity analysis
    y, sr = librosa.load(audio_path, sr=22050, mono=True)
    # Pad extra 2 frames so video is always >= exact audio duration (zero cutoff)
    total_frames = max(1, math.ceil(exact_duration * fps) + 2)
    frame_times = np.arange(total_frames, dtype=np.float64) / float(fps)

    n_fft = 2048
    hop_length = 512
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    stft_times = librosa.frames_to_time(np.arange(S.shape[1]), sr=sr, hop_length=hop_length)
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    def map_to_video_frames(arr):
        arr = np.asarray(arr, dtype=np.float32)
        if len(arr) == 0:
            return np.zeros(total_frames, dtype=np.float32)
        # Exact time interpolation prevents any A/V sync drift over long tracks
        interp = np.interp(frame_times, stft_times[: len(arr)], arr).astype(np.float32)
        scale = float(np.percentile(interp, 98)) + 1e-6
        interp = np.clip(interp / scale, 0.0, 1.0)
        kernel = np.array([0.2, 0.6, 0.2], dtype=np.float32)
        return np.convolve(interp, kernel, mode="same")

    bass = map_to_video_frames(S[(freqs >= 20) & (freqs <= 250)].mean(axis=0))
    mids = map_to_video_frames(S[(freqs > 250) & (freqs <= 2000)].mean(axis=0))
    highs = map_to_video_frames(S[(freqs > 2000) & (freqs <= 8000)].mean(axis=0))

    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    onset = map_to_video_frames(onset_env)

    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop_length)[0]
    brightness = map_to_video_frames(centroid)

    # 48 logarithmic spectrum bars
    num_bars = 48
    bin_edges = np.geomspace(40, 9000, num_bars + 1)
    bars = np.zeros((total_frames, num_bars), dtype=np.float32)
    for b in range(num_bars):
        mask = (freqs >= bin_edges[b]) & (freqs < bin_edges[b + 1])
        if np.any(mask):
            bars[:, b] = map_to_video_frames(S[mask].mean(axis=0))

    return {
        "duration": exact_duration,
        "total_frames": total_frames,
        "bass": bass,
        "mids": mids,
        "highs": highs,
        "onset": onset,
        "brightness": brightness,
        "bars": bars,
    }


def transcribe_lyrics(audio_path):
    print("[2/4] Transcribing lyrics with Faster-Whisper (CPU)...")
    try:
        model = WhisperModel("base", device="cpu", compute_type="int8")
        segments, _ = model.transcribe(audio_path, beam_size=3, vad_filter=True)
        lyrics = []
        for seg in segments:
            text = seg.text.strip()
            if text:
                lyrics.append((float(seg.start), float(seg.end), text))
        print(f"      Found {len(lyrics)} lyric segments.")
        return lyrics
    except Exception as e:
        print(f"      Whisper skipped due to error: {e}")
        return []


def classify_aura(avg_bass, avg_energy, avg_bright):
    if avg_bass > 0.55 and avg_energy > 0.50:
        return (
            "intense dark cyberpunk rebellion, glowing crimson red and molten orange lighting, dramatic smoke, cinematic 4k",
            (40, 90, 255),  # BGR: fiery orange-red
        )
    if avg_energy < 0.35 and avg_bright < 0.45:
        return (
            "moody underground basement studio late at night, glowing blue laptop screen, deep shadows, cinematic noir",
            (255, 190, 40),  # BGR: electric cyan-blue
        )
    if avg_bright > 0.55:
        return (
            "neon-lit night city highway, glowing gold and teal reflections, electric energy, ultra detailed digital art",
            (180, 230, 50),  # BGR: teal-gold
        )
    return (
        "gritty urban midnight alley, glowing purple and cyan fog, atmospheric neon lights, cinematic music video still",
        (255, 70, 200),  # BGR: neon magenta-purple
    )


def make_procedural_scene(width, height, color_bgr, seed):
    """High-contrast procedural neon fallback so rendering never fails offline."""
    rng = np.random.default_rng(seed)
    y_grid, x_grid = np.mgrid[0:height, 0:width].astype(np.float32)

    img = np.zeros((height, width, 3), dtype=np.float32)
    accent = np.array([color_bgr[2], color_bgr[0], color_bgr[1]], dtype=np.float32)

    # Multi-layered nebula orbs
    for orb_i in range(4):
        cx = width * rng.uniform(0.15, 0.85)
        cy = height * rng.uniform(0.15, 0.65)
        radius = width * rng.uniform(0.18, 0.42)
        dist = np.sqrt((x_grid - cx) ** 2 + (y_grid - cy) ** 2)
        glow = np.exp(-(dist ** 2) / (2.0 * (radius ** 2)))
        col = np.array(color_bgr, dtype=np.float32) if orb_i % 2 == 0 else accent * 0.75
        img += glow[:, :, None] * col * rng.uniform(0.35, 0.65)

    # Atmospheric wave texture
    wave = 0.5 + 0.5 * np.sin(x_grid * 0.008 + seed) * np.cos(y_grid * 0.011 - seed * 0.5)
    img += wave[:, :, None] * np.array(color_bgr, dtype=np.float32) * 0.14
    img = np.clip(img, 0, 255).astype(np.uint8)

    # Perspective synthwave horizon grid
    horizon_y = int(height * 0.58)
    grid_col = tuple(int(v * 0.45) for v in color_bgr)
    cv2.line(img, (0, horizon_y), (width, horizon_y), color_bgr, 2)

    for step in range(1, 14):
        frac = (step / 13.0) ** 1.85
        gy = int(horizon_y + frac * (height - horizon_y))
        cv2.line(img, (0, gy), (width, gy), grid_col, 1)

    vanish_x = width // 2
    for offset in range(-12, 13):
        bottom_x = int(vanish_x + offset * (width * 0.11))
        cv2.line(img, (vanish_x, horizon_y), (bottom_x, height), grid_col, 1)

    return img


def fetch_ai_scene(prompt, width, height, color_bgr, seed):
    hf_token = os.getenv("HF_TOKEN", "").strip()

    # 1. Try Hugging Face FLUX.1-schnell if HF_TOKEN secret is set
    if hf_token:
        try:
            resp = requests.post(
                "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell",
                headers={"Authorization": f"Bearer {hf_token}"},
                json={"inputs": prompt},
                timeout=60,
            )
            if resp.status_code == 200 and resp.content:
                pil_img = Image.open(io.BytesIO(resp.content)).convert("RGB")
                pil_img = pil_img.resize((width, height), Image.Resampling.LANCZOS)
                return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
            print(f"      HF returned status {resp.status_code}, trying fallback...")
        except Exception as e:
            print(f"      HF image fallback ({e})")

    # 2. Try free Pollinations endpoint (no API key required)
    try:
        encoded = urllib.parse.quote(prompt)
        url = (
            f"https://image.pollinations.ai/prompt/{encoded}"
            f"?width={width}&height={height}&seed={seed}&nologo=true"
        )
        resp = requests.get(
            url,
            headers={"User-Agent": "RabbitMusicVideoBuilder/1.0"},
            timeout=35,
        )
        if resp.status_code == 200 and "image" in resp.headers.get("Content-Type", ""):
            pil_img = Image.open(io.BytesIO(resp.content)).convert("RGB")
            pil_img = pil_img.resize((width, height), Image.Resampling.LANCZOS)
            time.sleep(0.8)  # Be polite to free API rate limits
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception as e:
        print(f"      Pollinations fallback ({e})")

    # 3. Guaranteed procedural neon fallback
    return make_procedural_scene(width, height, color_bgr, seed)


def build_scenes(features, lyrics, fps, width, height, scene_seconds=12):
    print("[3/4] Generating AI scenes matched to lyrics and song aura...")
    total_frames = features["total_frames"]
    scene_len = max(int(fps * 2), int(scene_seconds * fps))
    num_scenes = max(1, math.ceil(total_frames / scene_len))

    scenes = []
    for i in range(num_scenes):
        f_start = i * scene_len
        f_end = min(total_frames, (i + 1) * scene_len)
        t_start = f_start / fps
        t_end = f_end / fps

        avg_bass = float(np.mean(features["bass"][f_start:f_end]))
        avg_energy = float(
            np.mean((features["bass"][f_start:f_end] + features["mids"][f_start:f_end]) * 0.5)
        )
        avg_bright = float(np.mean(features["brightness"][f_start:f_end]))
        aura_prompt, color_bgr = classify_aura(avg_bass, avg_energy, avg_bright)

        scene_words = " ".join(
            text for (s, e, text) in lyrics if e >= t_start and s <= t_end
        )[:140]
        full_prompt = (
            f"Cinematic music video frame, no text, no watermarks, {aura_prompt}. "
            + (f"Visual mood inspired by: {scene_words}" if scene_words else "")
        )
        print(f"      Scene {i + 1}/{num_scenes} ({t_start:.0f}s-{t_end:.0f}s)")
        img = fetch_ai_scene(full_prompt, width, height, color_bgr, seed=100 + i * 37)
        scenes.append({"image": img, "color": color_bgr})

    return scenes, scene_len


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

    wrapped = textwrap.wrap(text, width=36)[:2]
    line_height = int(height * 0.065)
    y_start = int(height * 0.72) - (len(wrapped) * line_height) // 2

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
    """
    Preserve full original audio format and sample rate:
    - MP3 / AAC / M4A: bit-for-bit stream copy (-c:a copy), ZERO re-encoding,
      ZERO sample-rate change, ZERO bitrate loss.
    - WAV / FLAC / OGG: preserves exact original sample rate & channels at max
      MP4-compatible quality (320k AAC) so Nextdoor & browsers play it reliably.
    """
    codec = audio_meta["codec"]
    sr = audio_meta["sample_rate"]
    channels = audio_meta["channels"]

    mp4_copy_codecs = {"mp3", "aac", "mp4a"}

    if audio_mode == "copy" or (audio_mode == "auto" and codec in mp4_copy_codecs):
        print(f"      Audio mux mode: DIRECT STREAM COPY (-c:a copy) — 100% original {codec.upper()} @ {sr} Hz untouched!")
        return ["-c:a", "copy"]

    # Fallback for WAV/FLAC/OGG or explicit aac320 mode: keep native sample rate & channels
    print(f"      Audio mux mode: High-quality AAC 320k preserving exact original {sr} Hz / {channels}ch")
    return ["-c:a", "aac", "-b:a", "320k", "-ar", str(sr), "-ac", str(channels)]


def sanitize_filename(name):
    """Strip characters that social platforms like Nextdoor reject (e.g. #)."""
    cleaned = re.sub(r"[#<>:\"/\\|?*]+", "", name).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned or "music_video"


def render_video(audio_path, output_path, width=1280, height=720, fps=30, scene_seconds=12, audio_mode="auto"):
    print(f"[0/4] Inspecting original audio track: {audio_path}")
    audio_meta = probe_audio(audio_path)
    exact_duration = audio_meta["duration"]

    features = analyze_audio(audio_path, exact_duration=exact_duration, fps=fps)
    lyrics = transcribe_lyrics(audio_path)
    scenes, scene_len = build_scenes(features, lyrics, fps, width, height, scene_seconds=scene_seconds)

    total_frames = features["total_frames"]
    font = load_font(max(24, int(height * 0.05)))

    # Precompute dark vignette mask
    vy, vx = np.mgrid[0:height, 0:width].astype(np.float32)
    vx = (vx - width / 2) / (width / 2)
    vy = (vy - height / 2) / (height / 2)
    vignette = np.clip(1.0 - 0.45 * (vx ** 2 + vy ** 2), 0.45, 1.0)[:, :, None]

    # Floating ember particles
    rng = np.random.default_rng(42)
    num_particles = 55
    px = rng.uniform(0, width, num_particles)
    py = rng.uniform(0, height, num_particles)
    pspeed = rng.uniform(1.2, 4.0, num_particles)
    psize = rng.integers(2, 5, num_particles)

    audio_args = build_audio_ffmpeg_args(audio_meta, audio_mode=audio_mode)

    # IMPORTANT:
    # - Explicit -map 0:v:0 -map 1:a:0 ignores any embedded MP3 cover art.
    # - NO -shortest flag: guarantees the full audio track is NEVER cut off.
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
        "-preset", "fast",
        "-crf", "20",
        "-pix_fmt", "yuv420p",
        *audio_args,
        "-movflags", "+faststart",
        output_path,
    ]

    print(f"[4/4] Rendering {total_frames} frames ({total_frames / fps:.2f}s) to MP4: {output_path}")
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    fade_frames = int(fps * 1.0)
    lyric_idx = 0

    try:
        for f in range(total_frames):
            t = f / float(fps)
            bass = float(features["bass"][f])
            highs = float(features["highs"][f])
            onset = float(features["onset"][f])
            bars = features["bars"][f]

            # 1. Scene selection + smooth crossfade
            s_idx = min(f // scene_len, len(scenes) - 1)
            base = scenes[s_idx]["image"]
            color = scenes[s_idx]["color"]

            frames_into_scene = f - (s_idx * scene_len)
            if s_idx + 1 < len(scenes) and frames_into_scene > (scene_len - fade_frames):
                alpha = (frames_into_scene - (scene_len - fade_frames)) / float(fade_frames)
                base = cv2.addWeighted(base, 1.0 - alpha, scenes[s_idx + 1]["image"], alpha, 0)

            # 2. Bass-reactive zoom + drum-hit camera shake
            zoom = 1.04 + 0.09 * bass
            crop_w = int(width / zoom)
            crop_h = int(height / zoom)
            max_dx = max(0, (width - crop_w) // 2)
            max_dy = max(0, (height - crop_h) // 2)

            shake_mag = max(0.0, onset - 0.50) * 22.0
            dx = int(np.clip(math.sin(f * 2.7) * shake_mag, -max_dx, max_dx))
            dy = int(np.clip(math.cos(f * 3.1) * shake_mag, -max_dy, max_dy))

            x1 = (width - crop_w) // 2 + dx
            y1 = (height - crop_h) // 2 + dy
            frame = cv2.resize(
                base[y1 : y1 + crop_h, x1 : x1 + crop_w],
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )

            # 3. Chromatic aberration (RGB glitch split) on hard hits
            if bass > 0.62 or onset > 0.68:
                shift = int(max(bass, onset) * 9)
                if shift > 0:
                    b_ch, g_ch, r_ch = cv2.split(frame)
                    r_ch = np.roll(r_ch, -shift, axis=1)
                    b_ch = np.roll(b_ch, shift, axis=1)
                    frame = cv2.merge((b_ch, g_ch, r_ch))

            # 4. Energy pulse + vignette
            boost = 0.88 + 0.28 * bass
            frame = np.clip(frame.astype(np.float32) * boost * vignette, 0, 255).astype(np.uint8)

            # 5. Reactive floating embers
            py -= pspeed * (1.0 + bass * 4.5)
            px += np.sin(f * 0.05 + np.arange(num_particles)) * 0.8
            reset_mask = py < 0
            py[reset_mask] = height
            px[reset_mask] = rng.uniform(0, width, int(np.sum(reset_mask)))
            for p in range(num_particles):
                radius = int(psize[p] + highs * 2)
                cv2.circle(frame, (int(px[p]), int(py[p])), radius, color, -1)

            # 6. Bottom audio-reactive spectrum bars
            num_bars = len(bars)
            bar_area_w = int(width * 0.84)
            start_x = (width - bar_area_w) // 2
            bar_w = max(4, bar_area_w // num_bars - 4)
            base_y = height - 28
            for i in range(num_bars):
                bh = int(bars[i] * (height * 0.22)) + 4
                bx = start_x + i * (bar_w + 4)
                cv2.rectangle(frame, (bx, base_y - bh), (bx + bar_w, base_y), color, -1)
                cv2.rectangle(
                    frame,
                    (bx, base_y - bh - 4),
                    (bx + bar_w, base_y - bh),
                    (255, 255, 255),
                    -1,
                )

            # 7. Synced lyrics overlay
            active_text = ""
            while lyric_idx < len(lyrics) and lyrics[lyric_idx][1] < t:
                lyric_idx += 1
            if lyric_idx < len(lyrics) and lyrics[lyric_idx][0] <= t <= lyrics[lyric_idx][1]:
                active_text = lyrics[lyric_idx][2]
            if active_text:
                frame = draw_lyric_overlay(frame, active_text, font, width, height)

            proc.stdin.write(frame.tobytes())
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait()

    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg exited with code {proc.returncode}")

    # Post-render verification check so logs confirm zero cutoff & untouched sample rate
    print("Verifying final MP4 audio stream...")
    out_meta = probe_audio(output_path)
    diff = abs(out_meta["duration"] - exact_duration)
    print(f"Done! Saved MP4 to: {output_path} (duration diff: {diff:.3f}s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Turn audio into a full-length reactive MP4 music video.")
    parser.add_argument("--input", required=True, help="Input MP3/WAV/M4A/FLAC file")
    parser.add_argument("--output", required=True, help="Output MP4 file")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--scene-seconds", type=int, default=12)
    parser.add_argument(
        "--audio-mode",
        choices=["auto", "copy", "aac320"],
        default="auto",
        help="auto = bit-for-bit copy for MP3/AAC, 320k native-SR AAC for WAV/FLAC",
    )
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
        width=args.width,
        height=args.height,
        fps=args.fps,
        scene_seconds=args.scene_seconds,
        audio_mode=args.audio_mode,
    )
