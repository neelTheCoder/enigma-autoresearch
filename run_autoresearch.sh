#!/usr/bin/env bash
# Launch the autoresearch agent (Claude Code, Sonnet) on the ENIGMA EEG task.
# Usage:  ./run_autoresearch.sh
#
# Token economy: this uses Sonnet (cheaper/faster than Opus) for the iteration
# loop, as requested. The loop itself is defined by program.md.
set -euo pipefail
cd "$(dirname "$0")"

# Make the project virtualenv's python the default `python` for the agent's runs.
export PATH="$(cd .. && pwd)/venv/bin:$PATH"

echo "python -> $(command -v python)"
python prepare.py --check

# Kick off Claude Code with Sonnet. --permission-mode bypassPermissions lets the
# loop edit/run/commit without stopping to ask between every experiment.
exec claude \
  --model claude-sonnet-4-5 \
  --permission-mode bypassPermissions \
  "Have a look at program.md and let's kick off a new experiment. Do the setup first (run tag based on today's date), then run the loop autonomously. Keep going until I interrupt you."
