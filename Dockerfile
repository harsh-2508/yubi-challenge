FROM python:3.13.2-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Create dedicated unprivileged runtime user (UID/GID 10001)
RUN groupadd --gid 10001 apms && \
    useradd --uid 10001 --gid 10001 --shell /sbin/nologin --no-create-home apms

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml README.md Makefile ./
COPY src/ ./src/

RUN mkdir -p /app/reports && \
    chmod -R a-w /app/src && \
    chown -R 10001:10001 /app/reports

USER 10001:10001

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=2 \
    CMD python -c "import src.simulation.orchestrator; print('ok')" || exit 1

CMD ["python", "-m", "src.cli", "run", "--accounts", "50", "--days", "504", "--seed", "42", "--output-dir", "reports"]
