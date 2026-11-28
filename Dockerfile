FROM python:3.12-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8765

COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY configs/ ./configs/
COPY scripts/ ./scripts/
COPY site/ ./site/
COPY artifacts/v7_state/ ./artifacts/v7_state/
COPY logs/v7_live_signals_ledger.jsonl ./logs/v7_live_signals_ledger.jsonl

RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -e .

EXPOSE 8765
CMD ["sh", "-c", "python scripts/export_v7_site_data.py || true; python scripts/serve_v7_dashboard.py --host 0.0.0.0 --port ${PORT:-8765}"]
