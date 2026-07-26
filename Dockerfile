FROM python:3.10-slim

WORKDIR /app

# Prevent Python from writing .pyc files and ensure stdout/stderr are unbuffered
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
# Fix for OpenMP/FAISS duplicate library issues
ENV KMP_DUPLICATE_LIB_OK=TRUE

# Install system dependencies
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create writable tmp directory for logs (HF Spaces filesystem is read-only outside /tmp)
RUN mkdir -p /tmp/monitoring

# HuggingFace Spaces requires the app to listen on port 7860
EXPOSE 7860

# Run the Gradio app (primary UI entrypoint for HF Spaces)
CMD ["python", "app/gradio_app.py"]
