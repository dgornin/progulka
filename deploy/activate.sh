#!/usr/bin/env bash
# Called over SSH in the server checkout, after verifying the selected main commit.
set -euo pipefail
IFS= read -r key
[[ -n "$key" && ! "$key" =~ [[:space:]] ]] || exit 1
compose=(docker compose -f docker-compose.prod.yml)

# Keep the token out of the build context, build arguments and the server's env file.
"${compose[@]}" build progulka
export DEEPSEEK_API_KEY="$key"
unset key
"${compose[@]}" up -d --no-build
# A running container is not enough. Check the effective model without spending tokens.
for attempt in {1..20}; do
    if "${compose[@]}" exec -T progulka python -c '
import json
from urllib.request import urlopen
with urlopen("http://127.0.0.1:8000/api/health", timeout=3) as response:
    health = json.load(response)
if health.get("status") != "ok" or health.get("model") != "deepseek-flash":
    raise SystemExit(1)
' 2>/dev/null; then
        echo 'DeepSeek Flash is configured and the app is healthy.'
        exit 0
    fi
    sleep 2
done
echo 'The deployed app did not pass the DeepSeek health check.' >&2
exit 1
