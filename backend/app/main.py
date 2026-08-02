"""FastAPI application entrypoint."""

from fastapi import FastAPI

from app.config import settings

app = FastAPI(title="AI Resume Tailoring Agent")


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness/readiness check used by Docker Compose and load balancers."""
    return {"status": "ok"}
