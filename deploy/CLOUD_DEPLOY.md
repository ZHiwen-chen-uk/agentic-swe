# GCE + GCS Cloud Deployment Guide (Agentic SWE v1.0)

## 1. Storage Split Policy
- **Local / GCE Persistent Disk (`/var/lib/agentic-swe` or `D:\agent_workspace`)**: heavy ephemeral artifacts (`runs/`, `logs/`, `worktrees/`, `rag/`).
- **GCS Lightweight Sync (`gs://<your-bucket>/agentic-swe`)**: ONLY `global_wiki/` (`user_preferences.md`), `project_wiki/`, and config templates (`models.yaml`, `.env.example`). Secret files (`.env`, `*.key`, `*.pem`, `billing_baselines.json`) are excluded by `WorkspaceSyncManager`.

## 2. Create GCE VM & Secure Cockpit Access
```bash
gcloud compute instances create agentic-swe-vm \
  --zone=us-central1-a \
  --machine-type=e2-standard-4 \
  --boot-disk-size=60GB \
  --metadata=GCS_SYNC_BUCKET=gs://YOUR_BUCKET/agentic-swe \
  --metadata-from-file=startup-script=deploy/gce_startup.sh
```

Never expose port `8765` to the public internet. Forward locally over Google Cloud IAP SSH tunnel:
```bash
gcloud compute ssh agentic-swe-vm --zone=us-central1-a -- -L 8765:127.0.0.1:8765
```
Then open `http://127.0.0.1:8765` (or launch via native Edge `--app=http://127.0.0.1:8765`) locally.
