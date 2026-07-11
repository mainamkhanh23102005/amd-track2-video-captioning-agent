import base64
import re
from pathlib import Path

import instructor
from openai import OpenAI

from config import Config
from schemas import CaptionScores, StyledCaptions


REGEN_THRESHOLD = 0.6
CAPTION_WORD_LIMIT = 40
VISION_MAX_TOKENS = 4096
FIREWORKS_REASONING_OFF = {"thinking": {"type": "disabled"}}
GENERIC_TECH_TERMS = {
    "java",
    "javascript",
    "python",
    "api",
    "database",
    "server",
    "cloud",
    "kubernetes",
    "docker",
    "git",
}
VISUAL_TECH_TERMS = {
    "traffic",
    "car",
    "cars",
    "road",
    "lane",
    "light",
    "queue",
    "keyboard",
    "desk",
    "computer",
    "monitor",
    "screen",
    "cable",
    "cables",
    "office",
    "phone",
    "camera",
}


def _new_client():
    openai_client = OpenAI(
        base_url=Config.FIREWORKS_BASE_URL,
        api_key=Config.FIREWORKS_API_KEY,
        timeout=Config.HTTP_TIMEOUT_SECONDS,
    )
    return instructor.from_openai(openai_client, mode=instructor.Mode.JSON)


def _build_prompt(transcript: str = "") -> str:
    transcript_section = (
        f"\nOptional transcript context, use only if it adds real information:\n{transcript}\n"
        if transcript
        else "\nNo transcript context is available.\n"
    )
    return (
        "You are captioning a short video clip from sampled frames shown in chronological order. "
        "Describe only visible or transcript-supported events, avoid inventing facts, and keep every caption under 40 words. "
        "Return all four requested styles exactly as fields in the schema.\n\n"
        "Style requirements:\n"
        "- formal: Professional, objective, factual tone. No jokes, no slang, no exclamation marks.\n"
        "- sarcastic: Dry, ironic, lightly mocking tone. Understated wit and deadpan delivery - clever, not cruel.\n"
        "- humorous_tech: Funny caption with a technology, programming, hardware, or software reference or joke tied to what's actually on screen.\n"
        "- humorous_non_tech: Funny, everyday humour with zero technical jargon - silly, relatable, the kind of joke anyone would get.\n"
        f"{transcript_section}"
    )


def _image_part(frame_path: str) -> dict:
    data = base64.b64encode(Path(frame_path).read_bytes()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}}


def _call_vision(client, model: str, prompt: str, frame_paths: list[str]) -> StyledCaptions:
    content = [{"type": "text", "text": prompt}]
    content.extend(_image_part(frame_path) for frame_path in frame_paths)
    return client.chat.completions.create(
        model=model,
        response_model=StyledCaptions,
        messages=[{"role": "user", "content": content}],
        max_tokens=VISION_MAX_TOKENS,
        extra_body=FIREWORKS_REASONING_OFF,
    )


def _word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text))


def _needs_quality_repair(captions: StyledCaptions) -> list[str]:
    weak: list[str] = []
    data = captions.model_dump()
    for style, caption in data.items():
        if _word_count(caption) > CAPTION_WORD_LIMIT:
            weak.append(style)

    tech_caption = data.get("humorous_tech", "").lower()
    has_generic_tech = any(term in tech_caption for term in GENERIC_TECH_TERMS)
    has_visual_anchor = any(term in tech_caption for term in VISUAL_TECH_TERMS)
    if has_generic_tech and not has_visual_anchor and "humorous_tech" not in weak:
        weak.append("humorous_tech")

    return weak


def _truncate_to_word_limit(text: str, limit: int = CAPTION_WORD_LIMIT) -> str:
    words = re.findall(r"\b[\w'-]+\b|[^\w\s]", text)
    counted = 0
    kept: list[str] = []
    for token in words:
        if re.match(r"\b[\w'-]+\b", token):
            counted += 1
            if counted > limit:
                break
        kept.append(token)

    result = ""
    for token in kept:
        if not result:
            result = token
        elif re.match(r"[^\w\s]", token):
            result += token
        else:
            result += " " + token
    return result.rstrip(" ,;:") + ("." if result and result[-1] not in ".!?" else "")


def _enforce_word_limit(captions: StyledCaptions) -> StyledCaptions:
    data = captions.model_dump()
    for style, caption in data.items():
        if _word_count(caption) > CAPTION_WORD_LIMIT:
            data[style] = _truncate_to_word_limit(caption)
    return StyledCaptions(**data)


def _score_captions(client, model: str, prompt: str, frame_paths: list[str], captions: StyledCaptions) -> CaptionScores:
    score_prompt = (
        f"{prompt}\n\nEvaluate these candidate captions against the video frames. "
        "For each style, score visual accuracy and style match from 0 to 1.\n"
        f"Candidate captions:\n{captions.model_dump_json(indent=2)}"
    )
    content = [{"type": "text", "text": score_prompt}]
    content.extend(_image_part(frame_path) for frame_path in frame_paths)
    return client.chat.completions.create(
        model=model,
        response_model=CaptionScores,
        messages=[{"role": "user", "content": content}],
        max_tokens=VISION_MAX_TOKENS,
        extra_body=FIREWORKS_REASONING_OFF,
    )


def _weak_styles(scores: CaptionScores) -> list[str]:
    weak: list[str] = []
    for style_name, score in scores.model_dump().items():
        if score["accuracy"] < REGEN_THRESHOLD or score["style_match"] < REGEN_THRESHOLD:
            weak.append(style_name)
    return weak


def _regenerate_weak_styles(
    client,
    model: str,
    prompt: str,
    frame_paths: list[str],
    current: StyledCaptions,
    weak_styles: list[str],
) -> StyledCaptions:
    regen_prompt = (
        f"{prompt}\n\nImprove only these weak styles: {', '.join(weak_styles)}. "
        "Preserve acceptable styles unless a small wording fix is necessary. "
        f"Current captions:\n{current.model_dump_json(indent=2)}"
    )
    regenerated = _call_vision(client, model, regen_prompt, frame_paths)
    merged = current.model_dump()
    for style in weak_styles:
        value = getattr(regenerated, style, "")
        if value:
            merged[style] = value
    return StyledCaptions(**merged)


def _repair_caption_quality(
    client,
    model: str,
    prompt: str,
    frame_paths: list[str],
    current: StyledCaptions,
    repair_styles: list[str],
) -> StyledCaptions:
    repair_prompt = (
        f"{prompt}\n\nRepair only these styles: {', '.join(repair_styles)}.\n"
        f"Hard constraints:\n"
        f"- Every caption must be {CAPTION_WORD_LIMIT} words or fewer.\n"
        "- humorous_tech must use a technology joke grounded in visible objects or motion from the clip. "
        "Prefer visual anchors such as traffic queues, latency, deadlocks, keyboards, screens, cables, cameras, or monitors when they fit. "
        "Do not name a random language, framework, or tool unless it is visually justified.\n"
        "- humorous_non_tech must contain no technical jargon.\n"
        "- Keep all unlisted styles unchanged unless required by the schema.\n"
        f"Current captions:\n{current.model_dump_json(indent=2)}"
    )
    repaired = _call_vision(client, model, repair_prompt, frame_paths)
    merged = current.model_dump()
    for style in repair_styles:
        value = getattr(repaired, style, "")
        if value:
            merged[style] = value
    return StyledCaptions(**merged)


def generate_captions(frames: list[str], transcript: str) -> StyledCaptions:
    if not frames:
        raise RuntimeError("cannot generate captions without frames")

    prompt = _build_prompt(transcript)
    last_error: Exception | None = None
    captions: StyledCaptions | None = None
    model_used = Config.FIREWORKS_VISION_MODEL

    for model in [Config.FIREWORKS_VISION_MODEL, Config.FIREWORKS_FALLBACK_VISION_MODEL]:
        try:
            client = _new_client()
            captions = _call_vision(client, model, prompt, frames)
            model_used = model
            break
        except Exception as exc:
            last_error = exc
            print(f"caption generation failed with {model}: {exc}")

    if captions is None:
        raise RuntimeError(f"caption generation failed for all Fireworks models: {last_error}")

    try:
        client = _new_client()
        scores = _score_captions(client, model_used, prompt, frames, captions)
        weak = _weak_styles(scores)
        if weak:
            captions = _regenerate_weak_styles(client, model_used, prompt, frames, captions, weak)
    except Exception as exc:
        print(f"caption self-evaluation skipped: {exc}")

    try:
        repair_styles = _needs_quality_repair(captions)
        if repair_styles:
            client = _new_client()
            captions = _repair_caption_quality(client, model_used, prompt, frames, captions, repair_styles)
    except Exception as exc:
        print(f"caption quality repair skipped: {exc}")

    return _enforce_word_limit(captions)
