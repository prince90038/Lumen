FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8501

WORKDIR /app

# Install Python dependencies first so Docker caches this layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy only the application code (never .env or local SQLite data)
COPY app.py .
COPY src/ ./src/

EXPOSE 8501

# Use shell form so ${PORT} can be overridden by AWS (e.g. App Runner / ECS)
CMD ["sh", "-c", "streamlit run app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true"]
