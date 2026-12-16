#!/bin/bash
set -Eeuo pipefail

APP_DIR="/opt/wan2gp-runtime/Wan2GP"
STATE_DIR="/opt/wan2gp-runtime/.wan2gp-state"
VENV_DIR="/opt/wan2gp-venv"
CONTAINER_SUPPORT_DIR="/opt/wan2gp-container"

echo "=== Wan2GP Container Startup ==="

"$VENV_DIR/bin/python" "$CONTAINER_SUPPORT_DIR/storage.py"
export WAN2GP_GLOBAL_STORAGE=false
if [ /opt/wan2gp-runtime -ef /opt/wan2gp-local ]; then
  export WAN2GP_GLOBAL_STORAGE=true
fi

mkdir -p "$STATE_DIR"

# A live update is stored alongside the checkout while the Python environment
# lives on the replaceable container disk. Reapply its compatible non-core
# requirements whenever a new container is created for the same volume.
if [ -f "$STATE_DIR/requirements.filtered.txt" ]; then
  echo "Reconciling dependencies for the persisted live update..."
  # Refilter manifests created by older images, which may still request the
  # CUDA 13 Comfy Kitchen wheel on an R570 host.
  COMPAT_REQUIREMENTS="$(mktemp "$STATE_DIR/requirements.filtered.XXXXXX")"
  "$VENV_DIR/bin/python" "$CONTAINER_SUPPORT_DIR/filter-requirements.py" \
    "$STATE_DIR/requirements.filtered.txt" "$COMPAT_REQUIREMENTS"
  mv "$COMPAT_REQUIREMENTS" "$STATE_DIR/requirements.filtered.txt"
  uv pip install \
    --python "$VENV_DIR/bin/python" \
    --constraint "$CONTAINER_SUPPORT_DIR/core-constraints.txt" \
    --requirement "$STATE_DIR/requirements.filtered.txt"
fi

"$VENV_DIR/bin/python" -m pip check
WAN2GP_APP_DIR="$APP_DIR" "$VENV_DIR/bin/python" "$CONTAINER_SUPPORT_DIR/validate-runtime.py"

WAN2GP_USERNAME="${WAN2GP_USERNAME:-admin}"
WAN2GP_PASSWORD="${WAN2GP_PASSWORD:-gpuPoor2025}"
NGINX_WORKER_USER="www-data"
NGINX_WORKER_GROUP="$(id -gn "$NGINX_WORKER_USER")"
NGINX_AUTH_FILE="/etc/nginx/.wan2gp-htpasswd"

PREVIOUS_UMASK="$(umask)"
umask 027
printf '%s\n' "$WAN2GP_PASSWORD" \
  | htpasswd -ci "$NGINX_AUTH_FILE" "$WAN2GP_USERNAME" >/dev/null
chown "root:$NGINX_WORKER_GROUP" "$NGINX_AUTH_FILE"
chmod 0640 "$NGINX_AUTH_FILE"
umask "$PREVIOUS_UMASK"
if ! runuser -u "$NGINX_WORKER_USER" -- test -r "$NGINX_AUTH_FILE"; then
  echo "ERROR: nginx worker cannot read $NGINX_AUTH_FILE" >&2
  exit 1
fi
nginx -t

if [ -z "${JUPYTER_PASSWORD:-}" ]; then
  JUPYTER_PASSWORD="$(openssl rand -hex 24)"
  export JUPYTER_PASSWORD
  echo "Jupyter token generated. Retrieve it with: jupyter server list"
else
  echo "Using the configured JUPYTER_PASSWORD token."
fi

echo "Wan2GP login user: $WAN2GP_USERNAME"
echo "Authenticated Wan2GP endpoint: port 7862"

# RunPod's service launcher owns nginx, Jupyter, SSH, and web-terminal setup.
# Supervisor remains PID 1 and owns the Wan2GP application lifecycle.
/start.sh &
RUNPOD_SERVICES_PID=$!
sleep 2
if ! kill -0 "$RUNPOD_SERVICES_PID" 2>/dev/null; then
  echo "ERROR: RunPod services failed during startup" >&2
  wait "$RUNPOD_SERVICES_PID"
fi

# WanGP re-launches itself with the same environment on application restarts.
if [ "$WAN2GP_GLOBAL_STORAGE" = true ]; then
  export PYTHONPATH="$CONTAINER_SUPPORT_DIR/global_volume${PYTHONPATH:+:$PYTHONPATH}"
fi

exec /usr/bin/supervisord -n -c /etc/supervisor/wan2gp.conf
