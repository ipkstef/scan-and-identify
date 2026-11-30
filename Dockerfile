# Base image pinned by digest (Python 3.12.16, Debian 13). Bump deliberately.
FROM python:3.12.16-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md constraints.txt ./
COPY src ./src

# constraints.txt fixes every package version; see its header for how to upgrade.
RUN pip install pip==26.3 && pip install -c constraints.txt .

# Catalog is baked in at build time. Set SCAN_AND_IDENTIFY_CATALOG_PATH=/app/catalogs/<file>.npz
COPY catalogs/ ./catalogs/

EXPOSE 8000

CMD ["scan-and-identify", "serve", "--host", "0.0.0.0", "--port", "8000", \
     "--parquet-cache", "/app/data/cache"]
