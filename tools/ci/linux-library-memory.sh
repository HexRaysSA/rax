#!/usr/bin/env bash
set -euo pipefail
free -h
df -h "$RUNNER_TEMP"
# The test harness alone can exceed physical RAM on smaller runners.
# Keep the existing swap and use a private file on this ephemeral VM.
if (( $(awk '/^MemTotal:|^SwapTotal:/ { sum += $2 } END { print sum }' /proc/meminfo) < 20971520 )); then
  swap=$(mktemp "$RUNNER_TEMP/rax-swap.XXXXXXXX")
  sudo fallocate -l 8G "$swap"
  sudo mkswap "$swap"
  sudo swapon "$swap"
fi
free -h
echo "CARGO_BUILD_JOBS=1" >> "$GITHUB_ENV"
