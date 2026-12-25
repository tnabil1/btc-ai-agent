FROM python:3.13-slim AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml constraints.txt ./
# Version processeur de PyTorch : plusieurs Go de moins que la version par défaut.
RUN pip install --no-cache-dir -c constraints.txt torch --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
COPY src ./src
RUN pip install --no-cache-dir -c constraints.txt . \
 && useradd --uid 1000 --create-home agent && mkdir -p /data && chown agent /data

FROM base AS test
COPY tests ./tests
RUN pip install --no-cache-dir -c constraints.txt pytest
USER agent
CMD ["python", "-W", "ignore", "-m", "pytest", "-q", "-p", "no:cacheprovider"]

FROM base AS runtime
USER agent
VOLUME /data
CMD ["btc-ai", "run"]
