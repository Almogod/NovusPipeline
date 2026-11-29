# syntax=docker/dockerfile:1
# NovusPipeline as a shared MCP server over HTTP. See docs/enterprise.md.
#
#   docker build -t novuspipeline .                          # core install
#   docker build --build-arg EXTRAS=gnn -t novuspipeline .   # + structural GNN (CPU torch)
#
#   docker run -p 8000:8000 -v /srv/repos/billing:/workspace \
#     -v /etc/novuspipeline:/etc/xdg/novuspipeline:ro \
#     -e NOVUS_AUTH_TOKENS_FILE=/etc/xdg/novuspipeline/tokens.toml novuspipeline
#
# The server binds all interfaces inside the container, so it refuses to start without
# authentication (API tokens, NOVUS_AUTH_TOKEN or OIDC).

# Base images are pinned by digest (multi-arch index) for reproducible builds; Dependabot
# (.github/dependabot.yml) proposes updates, which also bring Debian security fixes.
FROM ghcr.io/astral-sh/uv:0.13.10@sha256:a3ea1357342c1a4bf9a0c53a3deb1b55379aefa037338d8113d5771efa01774f AS uv

FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7 AS build
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /src
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY src ./src
# The runtime dependencies come from uv.lock, with hashes: the image does not depend on what
# PyPI resolves on the day it is built. --frozen fails if uv.lock is out of date.
RUN uv export --frozen --no-dev --no-emit-project --format requirements-txt --output-file /dist/requirements.txt \
 && uv build --wheel --out-dir /dist

FROM python:3.13-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7
ARG EXTRAS=""
LABEL org.opencontainers.image.title="NovusPipeline" \
      org.opencontainers.image.description="Codebase-aware legacy code modernization MCP server, test-gated" \
      org.opencontainers.image.source="https://github.com/Almogod/NovusPipeline" \
      org.opencontainers.image.licenses="MIT"

# apt-get upgrade applies Debian security fixes published after the base image was built.
RUN apt-get update \
 && apt-get upgrade -y --no-install-recommends \
 && apt-get install -y --no-install-recommends git \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --create-home --uid 10001 --shell /usr/sbin/nologin novus \
 # The mounted repository is usually owned by another uid; trust exactly that path, nothing else.
 && git config --system --add safe.directory /workspace \
 && git config --system user.name "NovusPipeline" \
 && git config --system user.email "novuspipeline@localhost"

# Writable locations, owned by the server's user so that volumes mounted on them (a named
# volume copies this ownership) work without running as root: data (guideline store, models)
# and the audit log (NOVUS_AUDIT_LOG=/var/log/novuspipeline/audit.jsonl).
RUN install -d -o novus -g novus -m 0750 /home/novus/.local/share /var/log/novuspipeline

COPY --from=build /dist /dist
COPY docker/requirements-pip.txt /dist/requirements-pip.txt
# Locked, hash-checked core install; the package itself is installed without resolving anything.
# EXTRAS add CPU torch and the extra's other dependencies on top, resolved at build time (not locked).
RUN pip install --no-cache-dir --require-hashes --no-deps -r /dist/requirements-pip.txt \
 && pip install --no-cache-dir --require-hashes --no-deps -r /dist/requirements.txt \
 && wheel="$(ls /dist/*.whl)" \
 && pip install --no-cache-dir --no-deps "${wheel}" \
 && if [ -n "$EXTRAS" ]; then \
      pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
      && pip install --no-cache-dir "${wheel}[${EXTRAS}]"; \
    fi \
 && pip check \
 && rm -rf /dist

USER novus
ENV PYTHONUNBUFFERED=1 \
    NOVUS_WORKSPACE_ROOT=/workspace \
    NOVUS_LOG_FORMAT=json \
    NOVUS_LOG_LEVEL=INFO \
    NOVUS_LLM_OFFLINE=1
WORKDIR /workspace
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD ["python", "-c", "import sys, urllib.request; sys.exit(urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=4).status != 200)"]
ENTRYPOINT ["novuspipeline", "serve", "--transport", "http", "--host", "0.0.0.0", "--port", "8000"]
