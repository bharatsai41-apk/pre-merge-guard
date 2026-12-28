FROM python:3.11-slim

WORKDIR /app

# Install system runtime dependencies required by LightGBM & healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install production Python dependencies (excludes Playwright/Chromium for <2 min builds)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code, UI assets, pre-trained artifacts, and benchmark reports
COPY src/ ./src/
COPY static/ ./static/
COPY artifacts/ ./artifacts/
COPY reports/ ./reports/

# Create writable runtime directories for Hugging Face non-root container execution (UID 1000)
RUN mkdir -p data logs artifacts reports && chmod -R 777 data logs

ENV PORT=7860
ENV HOST=0.0.0.0
ENV PYTHONUNBUFFERED=1

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

CMD ["uvicorn", "src.api:app", "--host", "0.0.0.0", "--port", "7860"]
