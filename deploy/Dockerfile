# AKI Agent: pi runtime (Node 22) + Python analysis tools + web UI.
# Build from the repository root:  docker build -f deploy/Dockerfile -t aki-agent:0.1.0 .
FROM node:22-bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
# python3 = 3.11 on bookworm; fonts-noto-cjk renders Chinese plot labels; tini forwards signals.
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3 python3-venv ca-certificates fonts-noto-cjk tini \
 && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 aki
WORKDIR /opt/aki-agent

# pinned pi runtime (no install scripts)
COPY package.json package-lock.json ./
RUN npm ci --ignore-scripts --omit=dev && npm cache clean --force

# Python package (tools, MCP server, CLI, web)
COPY pyproject.toml README.md ./
COPY aki_agent ./aki_agent
RUN python3 -m venv /opt/venv && /opt/venv/bin/pip install --upgrade pip && /opt/venv/bin/pip install .

ENV PATH=/opt/venv/bin:$PATH \
    AKI_HOME=/opt/aki-agent \
    AKI_DATA_DIR=/data \
    AKI_AGENT_HOME=/home/aki/.aki-agent/agent \
    AKI_HOST=0.0.0.0 \
    AKI_PORT=8000

RUN mkdir -p /data /home/aki/.aki-agent && chown -R aki:aki /data /home/aki
USER aki
VOLUME ["/data", "/home/aki/.aki-agent"]
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')" || exit 1
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["aki", "serve"]
