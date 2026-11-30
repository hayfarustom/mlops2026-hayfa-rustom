FROM python:3.11-slim

WORKDIR /app

# Install uv
RUN pip install --no-cache-dir uv

# Copy project dependencies
COPY pyproject.toml uv.lock README.md ./

# Copy application source
COPY src/ ./src/
COPY scripts/ ./scripts/


# Install Python dependencies
ENV UV_HTTP_TIMEOUT=300
ENV UV_HTTP_RETRIES=5
RUN uv sync --frozen --no-dev

# Use the installed Python environment
ENV PATH="/app/.venv/bin:$PATH"

# Configure the portable champion model
ENV MODEL_URI="models:/rental-nightly-price@champion"
ENV DEPLOYED_MODEL_VERSION="5"

# Configure prediction logs
ENV PREDICTION_LOG_PATH="/app/logs/online_predictions.jsonl"

RUN mkdir -p /app/logs

EXPOSE 8000

CMD ["uvicorn", "rental_pricing.api:app", "--host", "0.0.0.0", "--port", "8000"]