#!/usr/bin/env bash
set -euo pipefail

IMAGE="${1:?usage: ./build.sh <dockerhub-user>/video-captioning-agent:tag}"
docker buildx build --platform linux/amd64 -t "$IMAGE" --push .
