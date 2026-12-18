#!/bin/sh
# Prints the systeme.io MCP auth header as JSON for Claude Code's headersHelper.
# Reads SYSTEME_IO_MCP from the project's .env so the key never lives in .mcp.json.
DIR="$(cd "$(dirname "$0")/.." && pwd)"
KEY="${SYSTEME_IO_MCP:-$(grep -E '^SYSTEME_IO_MCP=' "$DIR/.env" | head -1 | cut -d= -f2- | tr -d "\"' \r")}"
[ -n "$KEY" ] || { echo "SYSTEME_IO_MCP not set in $DIR/.env" >&2; exit 1; }
printf '{"X-MCP-Key": "%s"}\n' "$KEY"
