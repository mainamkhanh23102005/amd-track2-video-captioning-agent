# AMD Hackathon Track 2 - Video Captioning Agent

This container reads video-captioning tasks from `/input/tasks.json`, samples frames and optional audio, generates four caption styles through Fireworks vision models, and writes `/output/results.json`.

## Architecture

```text
tasks.json -> download video -> extract keyframes + audio
           -> transcribe audio (Groq Whisper, optional)
           -> generate captions (Fireworks vision model, instructor structured output)
           -> self-evaluate caption quality and style match
           -> regenerate weak styles once
           -> results.json
```

The agent processes clips concurrently with `MAX_CONCURRENT_CLIPS`, while each clip is also guarded by `PER_CLIP_TIMEOUT_SECONDS`. A clip failure becomes placeholder captions for that `task_id`; it does not crash the run.

## Models

| Role | Provider | Default model |
| --- | --- | --- |
| Primary vision captioning | Fireworks | `accounts/fireworks/models/kimi-k2p6` |
| Fallback vision captioning | Fireworks | `accounts/fireworks/models/kimi-k2p6` |
| Optional transcription | Groq | `whisper-large-v3` |

## Environment

| Variable | Required | Default | Notes |
| --- | --- | --- | --- |
| `FIREWORKS_API_KEY` | yes | none | Required for caption generation. |
| `FIREWORKS_BASE_URL` | no | `https://api.fireworks.ai/inference/v1` | OpenAI-compatible Fireworks endpoint. |
| `FIREWORKS_VISION_MODEL` | no | `accounts/fireworks/models/kimi-k2p6` | Primary model. |
| `FIREWORKS_FALLBACK_VISION_MODEL` | no | `accounts/fireworks/models/kimi-k2p6` | Retry model. |
| `GROQ_API_KEY` | no | none | Leave unset to skip transcription cleanly. |
| `GROQ_BASE_URL` | no | `https://api.groq.com/openai/v1` | OpenAI-compatible Groq endpoint. |
| `GROQ_WHISPER_MODEL` | no | `whisper-large-v3` | Optional transcript model. |
| `NUM_KEYFRAMES` | no | `8` | Number of sampled frames per clip. |
| `PER_CLIP_TIMEOUT_SECONDS` | no | `90` | Timeout guard per task. |
| `MAX_CONCURRENT_CLIPS` | no | `3` | Number of clips processed concurrently. |
| `HTTP_TIMEOUT_SECONDS` | no | `60` | Timeout for Fireworks and Groq API requests. |
| `INPUT_PATH` | no | `/input/tasks.json` | Input file path inside the container. |
| `OUTPUT_PATH` | no | `/output/results.json` | Output file path inside the container. |

## Build

```bash
./build.sh <dockerhub-user>/video-captioning-agent:latest
```

For a local image without pushing:

```bash
docker build --platform linux/amd64 -t video-captioning-agent:local .
```

## Run

```bash
docker run --rm --env-file .env \
  -v "$(pwd)/examples:/input:ro" \
  -v "$(pwd)/output:/output" \
  <dockerhub-user>/video-captioning-agent:latest
```

PowerShell local image example:

```powershell
New-Item -ItemType Directory -Force -Path .\output | Out-Null
docker run --rm --env-file .env `
  -v "${PWD}\examples:/input:ro" `
  -v "${PWD}\output:/output" `
  video-captioning-agent:local
```

## I/O Contract

Input:

```json
[
  {
    "task_id": "v1",
    "video_url": "https://storage.example.com/clips/clip1.mp4",
    "styles": ["formal", "sarcastic", "humorous_tech", "humorous_non_tech"]
  }
]
```

If `styles` is omitted, all four styles are returned. If a subset is requested, the agent still generates the full schema internally and filters output to the requested keys.

Output:

```json
[
  {
    "task_id": "v1",
    "captions": {
      "formal": "...",
      "sarcastic": "...",
      "humorous_tech": "...",
      "humorous_non_tech": "..."
    }
  }
]
```

Every input `task_id` is preserved, and every requested style is present even when a clip fails. The submission target is a `linux/amd64` image under 10 GB, with total runtime under 10 minutes for the hidden evaluation batch.
