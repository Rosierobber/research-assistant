#!/usr/bin/env bash
# Installs everything the app needs. Runs once, when the codespace is made.
set -euo pipefail
cd "$(dirname "$0")/.."

OLLAMA_VERSION=v0.40.26
OLLAMA_SHA256=af4d3fd9162092b20626fcf1c28903d45fffe4b32a58a10343121467122a802d

echo "1/3 Python packages"
python -m pip install --quiet --no-cache-dir --disable-pip-version-check -r requirements.txt

echo "2/3 Ollama (runs the language model)"
if ! command -v ollama > /dev/null; then
  tmp=$(mktemp -d)
  curl -fsSL --retry 5 --retry-all-errors -o "$tmp/ollama.tar.zst" \
    "https://github.com/ollama/ollama/releases/download/${OLLAMA_VERSION}/ollama-linux-amd64.tar.zst"
  echo "${OLLAMA_SHA256}  $tmp/ollama.tar.zst" | sha256sum --check --quiet
  # without the graphics card files (several GB): a codespace has no graphics card
  python .devcontainer/unpack.py "$tmp/ollama.tar.zst" "$tmp/ollama"
  sudo cp -r "$tmp/ollama/." /usr/local/
  rm -r "$tmp"
fi

echo "3/3 Small model for meaning search"
python -c "from research_assistant.embedder import Embedder; Embedder()(['ready'])"
echo "Installed."
