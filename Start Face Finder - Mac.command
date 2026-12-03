#!/bin/bash
# Double-click to start Face Finder. Needs uv (https://docs.astral.sh/uv/).
cd "$(dirname "$0")" || exit 1
export PATH="$HOME/.local/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"

wait_and_exit() {
  echo
  if [ -t 0 ]; then
    read -r -p "Press Return to close this window. " _
  fi
  exit "$1"
}

if [ ! -f pyproject.toml ]; then
  echo "Face Finder can't find its files next to this launcher."
  echo "Keep this file inside the Face Finder folder, the one that contains"
  echo "pyproject.toml and a folder named facefinder. Don't move it out."
  echo "If you downloaded the ZIP, unzip it first, then open the unzipped folder."
  wait_and_exit 1
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "Face Finder needs a free tool called uv, and it isn't installed yet."
  echo "Open Terminal, paste this line, press Return, then double-click this file again:"
  echo
  echo "  curl -LsSf https://astral.sh/uv/install.sh | sh"
  echo
  echo "(If you use Homebrew, 'brew install uv' also works.)"
  wait_and_exit 1
fi

echo "Starting Face Finder. The first run takes a minute while it sets up."
echo "Leave this window open while you use it. Close it to stop Face Finder."
echo
uv run facefinder web "$@"
status=$?
echo
if [ "$status" -ne 0 ]; then
  echo "Face Finder stopped with an error (code $status). The message above says why."
fi
wait_and_exit "$status"
