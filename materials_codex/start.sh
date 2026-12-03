#!/bin/sh
# Register only the reviewed scientific server for this process. No edits to account config.
set -eu
cd "$(dirname "$0")/.."
case "${MATERIALS_ROUND_LIMIT:-4}" in
  1|2|3|4) rounds=${MATERIALS_ROUND_LIMIT:-4} ;;
  *) echo 'MATERIALS_ROUND_LIMIT must be 1, 2, 3 or 4' >&2; exit 2 ;;
esac
exec /usr/local/bin/codex "$@" \
  -c 'mcp_servers.materials.command="/bin/sh"' \
  -c "mcp_servers.materials.args=['$PWD/materials_codex/serve.sh','--round-limit','$rounds']" \
  -c "mcp_servers.materials.cwd='$PWD'" \
  -c 'mcp_servers.materials.startup_timeout_sec=45' \
  -c 'mcp_servers.materials.tool_timeout_sec=240'
