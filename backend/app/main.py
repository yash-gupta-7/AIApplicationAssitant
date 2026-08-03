"""FastAPI application entrypoint."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.auth.routes import router as auth_router
from app.config import settings
from app.jd.routes import router as jd_router
from app.pipeline.routes import router as pipeline_router
from app.reports.routes import router as reports_router
from app.resumes.routes import router as resumes_router

app = FastAPI(title="AI Resume Tailoring Agent")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(auth_router)
app.include_router(resumes_router)
app.include_router(jd_router)
app.include_router(pipeline_router)
app.include_router(reports_router)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness/readiness check used by Docker Compose and load balancers."""
    return {"status": "ok"}
