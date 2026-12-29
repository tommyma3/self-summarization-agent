#!/usr/bin/env bash
# Run on the sandbox host, as the Docker user, after installing the runtime.
set -euo pipefail
cd "$(dirname "$0")"
runtime=${1:-runsc}
case "$runtime" in
    runsc|runc) ;;
    *) echo "Usage: ./setup.sh [runsc|runc]" >&2; exit 2 ;;
esac
docker version --format '{{.Server.Version}}'
if ! docker info --format '{{range $name, $_ := .Runtimes}}{{println $name}}{{end}}' | grep -qx "$runtime"; then
    echo "Docker runtime $runtime missing. Ask the Docker administrator to register it." >&2
    exit 1
fi
docker run --rm --runtime="$runtime" --network=none --security-opt=no-new-privileges hello-world
python3 -I prepare.py --build
