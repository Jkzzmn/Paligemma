from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles


ROOT = Path(__file__).resolve().parents[3]
WEB_DIR = ROOT / "apps" / "web"
RESULTS_DIR = ROOT / "artifacts" / "results"
FIGURES_DIR = ROOT / "docs" / "figures"
MODEL_PATH = os.getenv(
    "PALIGEMMA_MODEL",
    str(ROOT / "artifacts" / "models" / "paligemma-3b-mix-224"),
)
PRECISION = os.getenv("PALIGEMMA_PRECISION", "metal8-mixed")
ALLOWED_PRECISIONS = {"bf16", "metal8-mixed", "metal4-mixed", "metal4-all"}


class LazyPaliGemma:
    """Load the research runtime only when the first inference is requested."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._bundle: tuple[Any, Any, Any] | None = None

    @property
    def loaded(self) -> bool:
        return self._bundle is not None

    def load(self) -> tuple[Any, Any, Any]:
        with self._lock:
            if self._bundle is None:
                from paligemma.runtime import load_model

                self._bundle = load_model(MODEL_PATH, PRECISION)
        return self._bundle

    def caption(self, image_path: Path, prompt: str, max_new_tokens: int) -> dict[str, Any]:
        from paligemma.runtime import generate

        model, processor, info = self.load()
        text, timing = generate(
            model, processor, image_path, prompt, info.device, max_new_tokens
        )
        return {
            "caption": text,
            "timing": timing,
            "runtime": {
                "precision": info.precision,
                "device": info.device,
                "parameter_storage_gib": round(info.parameter_storage_gib, 3),
            },
        }


runtime = LazyPaliGemma()


def load_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=500, detail=f"Cannot read {path.name}: {exc}") from exc


def research_summary() -> dict[str, Any]:
    benchmark = load_json(RESULTS_DIR / "coco22_paper_benchmark.json")
    comparison = load_json(RESULTS_DIR / "compact_vlm_comparison.json")
    return {
        "headline": "PaliGemma 3B quantization on Apple Silicon",
        "sample_count": 22,
        "recommendation": "metal8-mixed",
        "benchmark": benchmark,
        "model_comparison": comparison,
        "figures": sorted(path.name for path in FIGURES_DIR.glob("*.png")),
    }


app = FastAPI(
    title="PaliGemma Research & Demo API",
    description="Experiment artifacts and optional lazy-loaded PaliGemma inference.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv(
        "CORS_ORIGINS", "http://localhost:8000,http://localhost:3000"
    ).split(",")],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.mount("/figures", StaticFiles(directory=FIGURES_DIR), name="figures")
app.mount("/assets", StaticFiles(directory=WEB_DIR / "assets"), name="web-assets")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": runtime.loaded,
        "model_path": MODEL_PATH,
        "precision": PRECISION,
    }


@app.get("/api/research/summary")
def get_research_summary() -> dict[str, Any]:
    return research_summary()


@app.get("/api/research/results/{filename}")
def get_result(filename: str) -> dict[str, Any]:
    path = RESULTS_DIR / Path(filename).name
    if path.suffix != ".json" or not path.is_file():
        raise HTTPException(status_code=404, detail="Result not found")
    return load_json(path)


@app.post("/api/inference/caption")
def caption_image(
    image: Annotated[UploadFile, File(description="JPEG or PNG image")],
    prompt: Annotated[str, Form()] = "caption en",
    max_new_tokens: Annotated[int, Form(ge=1, le=128)] = 64,
) -> dict[str, Any]:
    if PRECISION not in ALLOWED_PRECISIONS:
        raise HTTPException(status_code=500, detail=f"Unsupported precision: {PRECISION}")
    if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Upload a JPEG, PNG, or WebP image")

    suffix = Path(image.filename or "upload.jpg").suffix or ".jpg"
    try:
        with NamedTemporaryFile(suffix=suffix, delete=False) as temporary:
            shutil.copyfileobj(image.file, temporary)
            temporary_path = Path(temporary.name)
        return runtime.caption(temporary_path, prompt, max_new_tokens)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    finally:
        if "temporary_path" in locals():
            temporary_path.unlink(missing_ok=True)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")
