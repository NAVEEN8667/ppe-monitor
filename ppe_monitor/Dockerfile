# ==============================================================================
# PPE Monitor — Production Dockerfile
# ==============================================================================
# Build:   docker build -t ppe-monitor .
# Run:     docker run -p 5000:5000 -v ppe_data:/app/data ppe-monitor
# ==============================================================================

FROM python:3.11-slim-bookworm

# 1. Install system dependencies for OpenCV and SQLite
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    sqlite3 \
    && rm -rf /var/lib/apt/lists/*

# 2. Set working directory
WORKDIR /app

# 3. Create necessary runtime directories
RUN mkdir -p data/snapshots data/videos reports uploads db

# 4. Copy requirements and install
# We install standard python requirements, using CPU-only torch to keep image small
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# 5. Copy the application code
# Exclude venv, tests, and train data via .dockerignore
COPY . .

# 6. Expose the Flask port
EXPOSE 5000

# 7. Set environment variables
ENV FLASK_DEBUG=false
ENV PYTHONUNBUFFERED=1

# 8. Define the entrypoint
CMD ["python", "app.py"]
