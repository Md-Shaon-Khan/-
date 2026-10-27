
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import config
from routers import feedback, predict


BASE_DIR = Path(__file__).resolve().parent
DIST_DIR = BASE_DIR.parent / "Frontend" / "dist"


app = FastAPI(title="Paddy Check API")


# Allow requests from the configured frontend origins.
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# API endpoints
@app.get("/api/health")
def health():
    return {"status": "ok"}


app.include_router(predict.router, prefix="/api")
app.include_router(feedback.router, prefix="/api")


# Serve the React production build when available.
if DIST_DIR.exists():
    app.mount(
        "/assets",
        StaticFiles(directory=DIST_DIR / "assets"),
        name="assets",
    )

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        target = (DIST_DIR / full_path).resolve()

        if target.is_file() and target.is_relative_to(DIST_DIR.resolve()):
            return FileResponse(target)

        return FileResponse(DIST_DIR / "index.html")
