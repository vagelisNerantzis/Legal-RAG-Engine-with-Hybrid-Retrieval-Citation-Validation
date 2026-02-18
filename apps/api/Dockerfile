FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for layer caching
COPY environment.yml .
RUN pip install --no-cache-dir \
    langchain>=0.3.0 \
    langchain-community>=0.3.0 \
    langchain-openai>=0.2.0 \
    langchain-anthropic>=0.2.0 \
    langchain-postgres>=0.0.9 \
    pgvector>=0.3.0 \
    "psycopg[binary]>=3.2.0" \
    sqlalchemy>=2.0.0 \
    fastapi>=0.115.0 \
    "uvicorn[standard]>=0.32.0" \
    pydantic-settings>=2.5.0 \
    sentence-transformers>=3.3.0 \
    rank-bm25>=0.2.2 \
    beautifulsoup4>=4.12.0 \
    pdfplumber>=0.11.0 \
    httpx>=0.28.0 \
    lxml>=5.3.0 \
    python-dotenv>=1.0.0 \
    joblib>=1.4.0 \
    tqdm>=4.67.0 \
    tenacity>=9.0.0

COPY . .

EXPOSE 8000

CMD ["uvicorn", "apps.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
