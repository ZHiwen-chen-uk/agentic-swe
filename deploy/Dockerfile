# Agentic SWE Cockpit & Worker Image (v1.0)
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    AGENT_WORKSPACE_ROOT=/data/agent_workspace

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    ripgrep \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml models.yaml .env.example ./
COPY src ./src
COPY docs ./docs

RUN pip install --no-cache-dir -e .

RUN mkdir -p /data/agent_workspace/logs /data/agent_workspace/rag /data/agent_workspace/global_wiki

EXPOSE 8765

# Bind strictly to 127.0.0.1 by default; access remotely via GCE IAP / SSH port-forwarding.
CMD ["python", "-m", "agentic_swe.dashboard", "--host", "127.0.0.1", "--port", "8765"]
