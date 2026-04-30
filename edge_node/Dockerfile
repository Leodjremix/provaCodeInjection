FROM python:3.9-slim

WORKDIR /app

# Install build dependencies for xgboost and other scientific packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY client.py .

CMD ["python", "client.py"]
