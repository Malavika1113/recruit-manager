#!/bin/bash
# Builds Talentenza.app in the project folder from scripts/Talentenza.applescript,
# using macOS's built-in osacompile (nothing is downloaded or installed).
#
#   bash scripts/build_app.sh
#
# Optional Desktop shortcut (a symbolic link, delete it any time):
#   ln -s "$PWD/Talentenza.app" ~/Desktop/Talentenza
set -eu
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP="$ROOT/Talentenza.app"
rm -rf "$APP"
/usr/bin/osacompile -o "$APP" "$ROOT/scripts/Talentenza.applescript"
echo "Built $APP"
