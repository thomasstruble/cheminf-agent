# Use a Python base image
FROM python:3.11-slim-bookworm

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
    build-essential \
    make \
    libxrender1 \
    libexpat1 \
    libgl1-mesa-glx \
    && rm -rf /var/lib/apt/lists/*

# Install Google Cloud SDK
WORKDIR /usr/local/lib
RUN curl -O https://dl.google.com/dl/cloudsdk/channels/rapid/downloads/google-cloud-cli-linux-x86_64.tar.gz && \
    tar -xf google-cloud-cli-linux-x86_64.tar.gz && \
    sh -c '/bin/echo -e "n\\y\\n~/.bashrc\\n" | ./google-cloud-sdk/install.sh'

# Add gcloud to PATH
ENV PATH=$PATH:/usr/local/lib/google-cloud-sdk/bin

# Install uv for fast dependency management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Set the working directory
WORKDIR /app

# Set venv location outside /app to avoid volume mount conflicts
ENV UV_PROJECT_ENVIRONMENT=/opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy dependency files
COPY pyproject.toml uv.lock ./

# Install dependencies (allow lock update since host lock might be stale)
RUN uv sync --no-install-project

# Copy the rest of the application code
COPY . .

# Expose Streamlit port
EXPOSE 8501

# Default command (run Streamlit app)
RUN uv sync
CMD ["uv", "run", "streamlit", "run", "ui.py"]
