# scripts/env.sh: private, self-contained environment for Talent Agent.
#
# Usage (from the project folder):   source scripts/env.sh
#
# Affects ONLY the current terminal window. Close the window and everything is gone.
# Changes nothing on your Mac: no edits to ~/.zshrc, nothing written outside this project folder.

# --- 1. Locate the project folder (works in zsh and bash) -------------------
if [ -n "${ZSH_VERSION:-}" ]; then
  _TA_SCRIPT="${(%):-%x}"
else
  _TA_SCRIPT="${BASH_SOURCE[0]}"
fi
export TA_ROOT="$(cd "$(dirname "$_TA_SCRIPT")/.." && pwd)"
export TA_LOCAL="$TA_ROOT/.local-env"
unset _TA_SCRIPT

# --- 2. Use the uv inside this project, for this terminal only --------------
export PATH="$TA_LOCAL/bin:$PATH"

# --- 3. Keep every uv file inside the project -------------------------------
export UV_CACHE_DIR="$TA_LOCAL/uv-cache"          # downloaded packages
export UV_PYTHON_INSTALL_DIR="$TA_LOCAL/python"   # Python 3.12
export UV_PYTHON_BIN_DIR="$TA_LOCAL/bin"          # python shortcuts
export UV_TOOL_DIR="$TA_LOCAL/tools"
export UV_TOOL_BIN_DIR="$TA_LOCAL/bin"
export UV_PYTHON_PREFERENCE=only-managed          # never use the Mac's system Python
export UV_PYTHON=3.12                             # onnxruntime supports Python 3.11-3.14, not 3.15
export UV_NO_CONFIG=1                             # ignore any uv settings elsewhere on the Mac

# --- 4. Embedding model: stored in the project, offline once downloaded -----
export FASTEMBED_CACHE_PATH="$TA_LOCAL/models"
export HF_HOME="$TA_LOCAL/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
if [ -d "$FASTEMBED_CACHE_PATH" ] && [ -n "$(ls -A "$FASTEMBED_CACHE_PATH" 2>/dev/null)" ]; then
  export HF_HUB_OFFLINE=1                         # model present: never contact Hugging Face
fi

# --- 5. Privacy: switch off tracing and telemetry ---------------------------
export DO_NOT_TRACK=1
export LANGSMITH_TRACING=false
export LANGCHAIN_TRACING_V2=false
unset LANGSMITH_API_KEY LANGCHAIN_API_KEY
export STREAMLIT_BROWSER_GATHER_USAGE_STATS=false
export STREAMLIT_SERVER_HEADLESS=true
# Cloud keys in this terminal would override .env, so remove them here
unset ANTHROPIC_API_KEY OPENAI_API_KEY

# --- 6. Short commands -----------------------------------------------------
_ta_token_value() { grep -E '^AUTH_TOKEN=' "$TA_ROOT/.env" 2>/dev/null | cut -d= -f2-; }

_ta_check_token() {
  if [ -z "$(_ta_token_value)" ]; then
    echo "WARNING: AUTH_TOKEN in .env is empty, so the API has no password. Run ta_token once to create it."
  fi
}

# Create a random AUTH_TOKEN in .env (once). Uses macOS's built-in openssl; nothing is downloaded.
ta_token() {
  if [ -n "$(_ta_token_value)" ]; then
    echo "AUTH_TOKEN already set in .env. Nothing changed."
    return 0
  fi
  local token
  token="$(openssl rand -hex 32)" || return 1
  sed -i '' "s/^AUTH_TOKEN=.*/AUTH_TOKEN=$token/" "$TA_ROOT/.env"
  echo "AUTH_TOKEN created in .env. Restart ta_api and ta_ui if they are running."
}

# Start the API (reads AUTH_TOKEN itself from .env)
ta_api()  { _ta_check_token; (cd "$TA_ROOT" && uv run talent-agent api); }

# Start the web page; the token is passed to this program only, not to the whole terminal
ta_ui()   {
  _ta_check_token
  (cd "$TA_ROOT" && AUTH_TOKEN="$(_ta_token_value)" API_URL="http://127.0.0.1:8000" uv run talent-agent ui)
}

# Set the web page login (username + password). Only a salted hash of the password is saved, in .env.
ta_ui_login() {
  local user pw pw2 hash
  printf "Username: "; read -r user
  user="$(printf '%s' "$user" | tr -d '[:space:]')"
  [ -n "$user" ] || { echo "Empty username. Nothing saved."; return 1; }
  case "$user" in *[!A-Za-z0-9._@-]*) echo "Use letters, digits, . _ - @ only. Nothing saved."; return 1 ;; esac
  printf "Password (hidden): "; read -rs pw; echo
  printf "Repeat password (hidden): "; read -rs pw2; echo
  [ "$pw" = "$pw2" ] || { echo "The passwords differ. Nothing saved."; return 1; }
  [ "${#pw}" -ge 12 ] || { echo "Use at least 12 characters. Nothing saved."; return 1; }
  hash="$(printf '%s' "$pw" | (cd "$TA_ROOT" && uv run python -I -c \
    'import sys; from talent_agent.ui.login import hash_password; print(hash_password(sys.stdin.read()))'))" || return 1
  (
    umask 077
    { grep -v -E '^UI_(USERNAME|PASSWORD_HASH)=' "$TA_ROOT/.env"
      printf 'UI_USERNAME=%s\nUI_PASSWORD_HASH=%s\n' "$user" "$hash"; } > "$TA_LOCAL/env.new" &&
      mv "$TA_LOCAL/env.new" "$TA_ROOT/.env"
  ) && echo "Login saved in .env (the password only as a hash). Restart Talentenza to use it."
}

# --- 7. Claude test mode: NOT private, made-up resumes only -----------------
# Uses the Claude program bundled with the VS Code extension, locked in a macOS sandbox.
# Reads roles only from cloud_test_inputs/, never from my_inputs/. ta_api stays private (Ollama).
_ta_claude_path() {
  local bin
  bin="$(find "$HOME/.vscode/extensions" -maxdepth 4 -type f -name claude \
    -path '*/anthropic.claude-code-*/resources/native-binary/claude' 2>/dev/null | sort -V | tail -1)"
  if [ -z "$bin" ]; then echo "Claude Code extension not found in VS Code." >&2; return 1; fi
  if ! /usr/bin/codesign --verify --strict \
    -R='anchor apple generic and identifier "com.anthropic.claude-code" and certificate leaf[subject.OU] = "Q6L2SF6YDW"' \
    "$bin" 2>/dev/null; then
    echo "Claude program failed its signature check. Not starting." >&2; return 1
  fi
  echo "$bin"
}

# Sign in once. Creates a separate token stored only in .env; your normal Claude login is not touched.
ta_claude_login() {
  local bin token run="$TA_LOCAL/claude"
  bin="$(_ta_claude_path)" || return 1
  mkdir -p "$run/config" "$run/tmp" && chmod 700 "$run"
  CLAUDE_CONFIG_DIR="$run/config" CLAUDE_CODE_TMPDIR="$run/tmp" "$bin" setup-token || return 1
  printf "Paste the token here (it stays hidden), then press Enter: "
  read -rs token; echo
  token="$(printf '%s' "$token" | tr -d '[:space:]')"
  case "$token" in
    sk-ant-oat*) ;;
    *) echo "That does not look like a Claude Code token. Nothing saved."; return 1 ;;
  esac
  case "$token" in *[!A-Za-z0-9_-]*) echo "Unexpected characters. Nothing saved."; return 1 ;; esac
  (
    umask 077
    { grep -v '^CLAUDE_CODE_OAUTH_TOKEN=' "$TA_ROOT/.env"; printf 'CLAUDE_CODE_OAUTH_TOKEN=%s\n' "$token"; } \
      > "$TA_LOCAL/env.new" && mv "$TA_LOCAL/env.new" "$TA_ROOT/.env"
  ) && echo "Token saved in .env. Start the test mode with ta_api_claude."
}

# Start the API in Claude test mode (use ta_ui as usual for the web page)
ta_api_claude() {
  local bin
  bin="$(_ta_claude_path)" || return 1
  _ta_check_token
  echo "NOT PRIVATE: roles in cloud_test_inputs/ and anything uploaded are sent to Anthropic."
  mkdir -p "$TA_LOCAL/tmp"
  (cd "$TA_ROOT" && TMPDIR="$TA_LOCAL/tmp" LLM_PROVIDER=claude_code LLM_MODEL=claude-sonnet-5-5 \
    CLAUDE_CODE_PATH="$bin" MAX_PARALLEL_LLM_CALLS=2 \
    INBOX_DIR=cloud_test_inputs REPORTS_DIR=reports/_claude uv run talent-agent api)
}

# Run the offline test suite (temporary test files stay inside the project, emptied each run)
ta_test() { (cd "$TA_ROOT" && uv run pytest --basetemp="$TA_LOCAL/pytest-tmp" "$@"); }

echo "Talent Agent private environment ON (this terminal only)."
echo "  Commands: ta_api  ·  ta_ui  ·  ta_test  ·  ta_token"
echo "  Claude test mode (not private): ta_claude_login (once)  ·  ta_api_claude"
echo "  Web page: http://localhost:8501"
