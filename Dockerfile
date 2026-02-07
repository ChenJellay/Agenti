FROM python:3.11-slim

WORKDIR /app

# Install dependencies first (layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create data directories
RUN mkdir -p data/drift_logs data/approval_queue

# Non-root user
RUN useradd --create-home appuser
USER appuser

# Health check endpoint will be added to main.py in production
HEALTHCHECK --interval=30s --timeout=5s \
    CMD python -c "import core.drift_detect; print('ok')" || exit 1

ENTRYPOINT ["python", "main.py"]
CMD ["--loop"]
