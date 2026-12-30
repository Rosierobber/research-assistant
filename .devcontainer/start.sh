#!/usr/bin/env bash
# Runs at every start of the codespace. Starts the app in the background and returns.
cd "$(dirname "$0")/.."
mkdir -p data/logs
setsid nohup python -m research_assistant.service > data/logs/service.log 2>&1 < /dev/null &
for _ in $(seq 60); do
  curl -fs http://127.0.0.1:8501/_stcore/health > /dev/null && { echo "The app is running."; exit 0; }
  sleep 1
done
echo "The app did not start within a minute. See data/logs/service.log and data/logs/page.log."
exit 1
