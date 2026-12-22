#!/bin/bash
# Talentenza launcher (Claude test mode). The Talentenza app opens it in a Terminal window
# (scripts/Talentenza.command). From a terminal:  bash scripts/launcher.sh
#
#   bash scripts/launcher.sh --check   checks only; prints "ok" or "running", or an error message and exit 1
#
# Starts the API and the web page, opens the browser, and stops both when:
#   - the web page has been closed for TALENTENZA_IDLE_SECONDS (a running evaluation is allowed to finish), or
#   - the page was never opened within TALENTENZA_FIRST_PAGE_SECONDS, or
#   - the "Stop Talentenza" button is pressed, or
#   - its Terminal window is closed (or Ctrl+C is pressed).
# Everything it writes stays inside the project (.local-env/logs and .local-env/run).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=env.sh
source "$ROOT/scripts/env.sh" >/dev/null
set -u
CHECK_ONLY=""
[ "${1:-}" = "--check" ] && CHECK_ONLY=1
IDLE="${TALENTENZA_IDLE_SECONDS:-120}"
FIRST="${TALENTENZA_FIRST_PAGE_SECONDS:-300}"
POLL=5
LOGS="$TA_LOCAL/logs"
RUN="$TA_LOCAL/run"
API="http://127.0.0.1:8000"
PAGE="http://localhost:8501"
PY="$TA_ROOT/.venv/bin/python"
API_PID=""
UI_PID=""

say() { printf '%s  %s\n' "$(date +%H:%M:%S)" "$*"; }

listening() { /usr/sbin/lsof -nP -iTCP:"$1" -sTCP:LISTEN >/dev/null 2>&1; }

STOP_REASON="Stopped."
stop_all() {
  trap - EXIT INT TERM HUP
  for pid in $UI_PID $API_PID; do
    kill -TERM -- "-$pid" 2>/dev/null  # the whole process group, including any Claude process
  done
  for _ in $(seq 1 20); do
    listening 8000 || listening 8501 || break
    sleep 0.5
  done
  for pid in $UI_PID $API_PID; do
    kill -KILL -- "-$pid" 2>/dev/null
  done
  rm -f "$RUN/auth-header" "$RUN/talentenza.pid"
  say "Talentenza stopped ($STOP_REASON) You can close this window."
}

fail() {
  if [ -n "$CHECK_ONLY" ]; then
    echo "$*" >&2
    exit 1
  fi
  say "ERROR: $*"
  if [ -n "$API_PID$UI_PID" ]; then
    STOP_REASON="$*"
    stop_all
  fi
  exit 1
}

# --- checks ------------------------------------------------------------------
if listening 8000 || listening 8501; then
  if [ -f "$RUN/talentenza.pid" ] && kill -0 "$(cat "$RUN/talentenza.pid")" 2>/dev/null; then
    if [ -n "$CHECK_ONLY" ]; then
      echo "running"
      exit 0
    fi
    say "Talentenza is already running. Opening the page."
    [ -z "${TALENTENZA_NO_BROWSER:-}" ] && open "$PAGE"
    exit 0
  fi
  fail "Port 8000 or 8501 is in use by another program. Stop it (for example ta_api / ta_ui) and try again."
fi
_ta_claude_path >/dev/null 2>&1 ||
  fail "The Claude Code program was not found or its signature check failed. Is the Claude Code extension installed in VS Code?"
grep -qE '^CLAUDE_CODE_OAUTH_TOKEN=.+' "$TA_ROOT/.env" ||
  fail "No Claude sign-in yet. In a terminal: source scripts/env.sh, then ta_claude_login."
if [ -z "$(_ta_token_value)" ]; then
  ta_token >/dev/null || fail "Could not create the API password."
fi
if [ -n "$CHECK_ONLY" ]; then
  echo "ok"
  exit 0
fi

echo
echo "  Talentenza (Claude test mode)"
echo "  -----------------------------"
echo "  NOT PRIVATE: job descriptions and resumes in cloud_test_inputs/, and anything you upload,"
echo "  are sent to Anthropic. Use made-up resumes only."
echo

# --- start -------------------------------------------------------------------
mkdir -p "$LOGS" "$RUN"
chmod 700 "$RUN"
(umask 077 && printf 'Authorization: Bearer %s\n' "$(_ta_token_value)" > "$RUN/auth-header")
echo $$ > "$RUN/talentenza.pid"
trap stop_all EXIT
trap 'say "Window closed or interrupted. Stopping ..."; STOP_REASON="Window closed or interrupted."; exit 0' INT TERM HUP

set -m  # each program gets its own process group, so stopping it also stops its children
ta_api_claude > "$LOGS/api.log" 2>&1 </dev/null &
API_PID=$!
disown "$!" 2>/dev/null  # no "Terminated" noise when stopping
ta_ui > "$LOGS/ui.log" 2>&1 </dev/null &
UI_PID=$!
disown "$!" 2>/dev/null  # no "Terminated" noise when stopping
set +m
say "Starting (logs: .local-env/logs/) ..."

for _ in $(seq 1 120); do
  curl -sf -o /dev/null "$API/health" && curl -sf -o /dev/null "http://127.0.0.1:8501/_stcore/health" && break
  kill -0 "$API_PID" 2>/dev/null || { tail -5 "$LOGS/api.log"; fail "The API stopped while starting (see .local-env/logs/api.log)."; }
  kill -0 "$UI_PID" 2>/dev/null || { tail -5 "$LOGS/ui.log"; fail "The web page stopped while starting (see .local-env/logs/ui.log)."; }
  sleep 1
done
curl -sf -o /dev/null "$API/health" || fail "The API did not start within 2 minutes (see .local-env/logs/api.log)."
say "Ready: $PAGE"
[ -z "${TALENTENZA_NO_BROWSER:-}" ] && open "$PAGE"
say "To stop: close this window, close the browser tab, or press Stop Talentenza on the page."

# --- watch -------------------------------------------------------------------
failures=0
said=""
while true; do
  sleep "$POLL"
  kill -0 "$API_PID" 2>/dev/null || { STOP_REASON="The API stopped unexpectedly (see .local-env/logs/api.log)."; say "$STOP_REASON"; break; }
  kill -0 "$UI_PID" 2>/dev/null || { STOP_REASON="The web page stopped unexpectedly (see .local-env/logs/ui.log)."; say "$STOP_REASON"; break; }
  state="$(curl -sf -H @"$RUN/auth-header" "$API/api/v1/session")" || {
    failures=$((failures + 1))
    [ "$failures" -ge 6 ] && { STOP_REASON="The API is not answering."; say "$STOP_REASON"; break; }
    continue
  }
  failures=0
  decision="$(printf '%s' "$state" | "$PY" -I -c '
import json, sys
s = json.load(sys.stdin); idle, first = float(sys.argv[1]), float(sys.argv[2])
if s["stop_requested"]:
    print("stop|Stop button pressed.")
elif not s["page_seen"] and s["seconds_since_start"] > first:
    print(("wait|Page never opened; finishing the evaluation first ...") if s["busy"] else "stop|Page was never opened.")
elif s["page_seen"] and s["seconds_since_page"] > idle:
    print(("wait|Page closed; finishing the evaluation first ...") if s["busy"] else "stop|Web page closed.")
else:
    print("run|")
' "$IDLE" "$FIRST")"
  action="${decision%%|*}"
  message="${decision#*|}"
  if [ "$action" = "stop" ]; then
    STOP_REASON="$message"
    say "$message Stopping ..."
    break
  elif [ "$action" = "wait" ] && [ "$said" != "$message" ]; then
    say "$message"
    said="$message"
  elif [ "$action" = "run" ]; then
    said=""
  fi
done
exit 0  # the EXIT trap stops everything
