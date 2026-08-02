"""FastAPI application entrypoint."""

from fastapi import FastAPI

from app.auth.routes import router as auth_router
from app.config import settings

app = FastAPI(title="AI Resume Tailoring Agent")
app.include_router(auth_router)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness/readiness check used by Docker Compose and load balancers."""
    return {"status": "ok"}
