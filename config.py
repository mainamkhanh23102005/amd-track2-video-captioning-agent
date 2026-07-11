import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


load_dotenv(Path(__file__).with_name(".env"))


def _int_env(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer, got {value!r}") from exc


@dataclass(frozen=True)
class Config:
    FIREWORKS_API_KEY: str = os.getenv("FIREWORKS_API_KEY", "")
    FIREWORKS_BASE_URL: str = os.getenv("FIREWORKS_BASE_URL", "https://api.fireworks.ai/inference/v1")
    FIREWORKS_VISION_MODEL: str = os.getenv("FIREWORKS_VISION_MODEL", "accounts/fireworks/models/kimi-k2p6")
    FIREWORKS_FALLBACK_VISION_MODEL: str = os.getenv(
        "FIREWORKS_FALLBACK_VISION_MODEL",
        "accounts/fireworks/models/kimi-k2p6",
    )

    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_BASE_URL: str = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
    GROQ_WHISPER_MODEL: str = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3")

    NUM_KEYFRAMES: int = _int_env("NUM_KEYFRAMES", 8)
    PER_CLIP_TIMEOUT_SECONDS: int = _int_env("PER_CLIP_TIMEOUT_SECONDS", 90)
    MAX_CONCURRENT_CLIPS: int = _int_env("MAX_CONCURRENT_CLIPS", 3)
    HTTP_TIMEOUT_SECONDS: int = _int_env("HTTP_TIMEOUT_SECONDS", 60)
    INPUT_PATH: str = os.getenv("INPUT_PATH", "/input/tasks.json")
    OUTPUT_PATH: str = os.getenv("OUTPUT_PATH", "/output/results.json")

    REQUIRED_STYLES = ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]

    @classmethod
    def validate(cls) -> None:
        missing = []
        if not cls.FIREWORKS_API_KEY:
            missing.append("FIREWORKS_API_KEY")
        if missing:
            raise RuntimeError(f"Missing required environment variable(s): {', '.join(missing)}")

        if cls.NUM_KEYFRAMES <= 0:
            raise RuntimeError("NUM_KEYFRAMES must be greater than 0")
        if cls.PER_CLIP_TIMEOUT_SECONDS <= 0:
            raise RuntimeError("PER_CLIP_TIMEOUT_SECONDS must be greater than 0")
        if cls.MAX_CONCURRENT_CLIPS <= 0:
            raise RuntimeError("MAX_CONCURRENT_CLIPS must be greater than 0")
        if cls.HTTP_TIMEOUT_SECONDS <= 0:
            raise RuntimeError("HTTP_TIMEOUT_SECONDS must be greater than 0")
