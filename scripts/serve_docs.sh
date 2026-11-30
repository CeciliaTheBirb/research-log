#!/usr/bin/env bash
# 本地预览 docs/，端口由 $PORT 决定（供 launch.json 使用）
exec python3 -m http.server "${PORT:-8080}" --directory "$(dirname "$0")/../docs"
