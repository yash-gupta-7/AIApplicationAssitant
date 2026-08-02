FROM python:3.12-slim

# System dependencies: a TeX distribution sufficient for pdflatex (used by
# later tasks to render tailored resumes), plus build tools for Python deps
# that compile C extensions (e.g. psycopg2, bcrypt).
RUN apt-get update && apt-get install -y --no-install-recommends \
    texlive-latex-base \
    texlive-latex-extra \
    texlive-fonts-recommended \
    latexmk \
    build-essential \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml ./
COPY app ./app
COPY alembic ./alembic
COPY alembic.ini ./
COPY tests ./tests

RUN pip install --no-cache-dir -e ".[dev]"

EXPOSE 8000

# Run pending migrations before the API starts serving traffic -- on a cold
# volume there is no other trigger that would ever create the schema (see
# Task 27 review). `depends_on: condition: service_healthy` on `db` in
# docker-compose.yml already guarantees Postgres accepts connections by the
# time this runs, so no wait-for-it polling is needed here.
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload"]
