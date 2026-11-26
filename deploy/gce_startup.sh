#!/usr/bin/env bash
# GCE VM bootstrap script for Agentic SWE (v1.0)
# Usage: pass as GCE startup-script metadata with GCS_SYNC_BUCKET=gs://your-bucket/agentic-swe
set -euo pipefail

APP_DIR="/opt/agentic-swe"
DATA_DIR="/var/lib/agentic-swe"
GCS_SYNC_BUCKET="${GCS_SYNC_BUCKET:-}"

mkdir -p "${DATA_DIR}/logs" "${DATA_DIR}/rag" "${DATA_DIR}/global_wiki" "${DATA_DIR}/project_wiki"

if [[ -n "${GCS_SYNC_BUCKET}" ]] && command -v gcloud >/dev/null 2>&1; then
  gcloud storage rsync --recursive "${GCS_SYNC_BUCKET}/global_wiki" "${DATA_DIR}/global_wiki" || true
  gcloud storage rsync --recursive "${GCS_SYNC_BUCKET}/project_wiki" "${DATA_DIR}/project_wiki" || true
fi

cat >/etc/systemd/system/agentic-swe-cockpit.service <<EOF
[Unit]
Description=Agentic SWE Cockpit Dashboard
After=network-online.target docker.service

[Service]
Type=simple
WorkingDirectory=${APP_DIR}
Environment=AGENT_WORKSPACE_ROOT=${DATA_DIR}
EnvironmentFile=-${APP_DIR}/.env
ExecStart=${APP_DIR}/.venv/bin/python -m agentic_swe.dashboard --host 127.0.0.1 --port 8765
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now agentic-swe-cockpit.service
