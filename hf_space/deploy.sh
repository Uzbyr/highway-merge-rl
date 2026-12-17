#!/usr/bin/env bash
# Pousse le Space vers le Hub. Usage : ./hf_space/deploy.sh <compte>/<space>
set -euo pipefail

REPO="${1:?usage: deploy.sh <compte>/<nom-du-space>}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp -d)"

# `hf` est la CLI actuelle de huggingface_hub ; `huggingface-cli` est l'ancien nom.
HF=$(command -v hf || command -v huggingface-cli)

"$HF" repo create "$REPO" --repo-type space --space_sdk gradio -y 2>/dev/null || true
git clone "https://huggingface.co/spaces/$REPO" "$WORK"

cp "$ROOT"/hf_space/{app.py,job.py,requirements.txt,packages.txt,README.md} "$WORK/"
rm -rf "$WORK/src" && cp -r "$ROOT/src" "$WORK/src"

cd "$WORK"
git add -A
git commit -m "Grille d'expériences highway-merge" || { echo "Rien à pousser."; exit 0; }
git push
echo "Déployé : https://huggingface.co/spaces/$REPO"
