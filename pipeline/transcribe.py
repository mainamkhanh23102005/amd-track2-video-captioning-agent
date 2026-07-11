from pathlib import Path

from openai import OpenAI

from config import Config


_JUNK_TRANSCRIPTS = {
    "thank you",
    "thanks",
    "bye",
    "goodbye",
    "you",
    "the end",
    "music",
}


def _clean_transcript(text: str) -> str:
    cleaned = " ".join(text.strip().split())
    normalized = cleaned.lower().strip(" .,!?:;")
    if len(normalized) <= 2 or normalized in _JUNK_TRANSCRIPTS:
        return ""
    return cleaned


def transcribe_audio(audio_path: str | None) -> str:
    if not audio_path or not Config.GROQ_API_KEY:
        return ""

    path = Path(audio_path)
    if not path.exists() or path.stat().st_size < 4096:
        return ""

    try:
        client = OpenAI(
            base_url=Config.GROQ_BASE_URL,
            api_key=Config.GROQ_API_KEY,
            timeout=Config.HTTP_TIMEOUT_SECONDS,
        )
        with path.open("rb") as audio_file:
            result = client.audio.transcriptions.create(model=Config.GROQ_WHISPER_MODEL, file=audio_file)
        return _clean_transcript(getattr(result, "text", "") or "")
    except Exception as exc:
        print(f"transcription skipped: {exc}")
        return ""
