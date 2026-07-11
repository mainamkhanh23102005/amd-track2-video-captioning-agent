import math
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import requests


MAX_VIDEO_BYTES = 600 * 1024 * 1024
DOWNLOAD_TIMEOUT = (10, 90)


def _run(cmd: list[str], timeout: int = 120) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True)


def _safe_suffix(video_url: str) -> str:
    suffix = Path(urlparse(video_url).path).suffix.lower()
    return suffix if suffix in {".mp4", ".mov", ".m4v", ".webm", ".mkv"} else ".mp4"


def _download_direct(video_url: str, destination: Path) -> None:
    with requests.get(video_url, stream=True, timeout=DOWNLOAD_TIMEOUT) as response:
        response.raise_for_status()
        downloaded = 0
        with destination.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                downloaded += len(chunk)
                if downloaded > MAX_VIDEO_BYTES:
                    raise RuntimeError("video exceeds download size cap")
                handle.write(chunk)
    if destination.stat().st_size == 0:
        raise RuntimeError("downloaded video is empty")


def _download_with_ytdlp(video_url: str, destination: Path) -> None:
    _run(
        [
            "yt-dlp",
            "--no-playlist",
            "--max-filesize",
            str(MAX_VIDEO_BYTES),
            "-f",
            "bv*+ba/b",
            "-o",
            str(destination),
            video_url,
        ],
        timeout=180,
    )
    if not destination.exists() or destination.stat().st_size == 0:
        raise RuntimeError("yt-dlp did not produce a usable video file")


def _probe_duration(video_path: Path) -> float:
    result = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        timeout=30,
    )
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError("could not determine video duration") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise RuntimeError("video duration is not usable")
    return duration


def _extract_frames(video_path: Path, frame_dir: Path, duration: float, num_frames: int) -> list[str]:
    frame_dir.mkdir(parents=True, exist_ok=True)
    usable_start = min(0.4, duration * 0.05)
    usable_end = max(usable_start, duration - min(0.4, duration * 0.05))

    if num_frames == 1:
        timestamps = [(usable_start + usable_end) / 2]
    else:
        span = max(usable_end - usable_start, 0.1)
        timestamps = [usable_start + (span * idx / (num_frames - 1)) for idx in range(num_frames)]

    frames: list[str] = []
    for idx, timestamp in enumerate(timestamps, start=1):
        frame_path = frame_dir / f"frame_{idx:02d}.jpg"
        try:
            _run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-ss",
                    f"{timestamp:.3f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-vf",
                    "scale='min(768,iw)':-2",
                    "-q:v",
                    "4",
                    "-y",
                    str(frame_path),
                ],
                timeout=45,
            )
        except Exception:
            continue
        if frame_path.exists() and frame_path.stat().st_size > 1024:
            frames.append(str(frame_path))

    if not frames:
        raise RuntimeError("zero usable frames extracted")
    return frames


def _extract_audio(video_path: Path, temp_dir: Path) -> str | None:
    audio_path = temp_dir / "audio.wav"
    try:
        _run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-t",
                "180",
                "-y",
                str(audio_path),
            ],
            timeout=90,
        )
    except Exception:
        return None

    if not audio_path.exists() or audio_path.stat().st_size < 4096:
        return None
    return str(audio_path)


def process_video(video_url: str, num_frames: int) -> dict:
    temp_dir = Path(tempfile.mkdtemp(prefix="caption_clip_"))
    try:
        video_path = temp_dir / f"clip{_safe_suffix(video_url)}"
        try:
            _download_direct(video_url, video_path)
        except Exception:
            if video_path.exists():
                video_path.unlink()
            _download_with_ytdlp(video_url, video_path)

        duration = _probe_duration(video_path)
        frames = _extract_frames(video_path, temp_dir / "frames", duration, num_frames)
        audio_path = _extract_audio(video_path, temp_dir)
        return {"temp_dir": str(temp_dir), "frames": frames, "audio_path": audio_path}
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise
