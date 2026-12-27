from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from pocketer.geometry import compute_keepout, create_demo_plate, load_dxf_bytes, serialize_plate
from pocketer.models import Plate2D, PreviewRequest

STATIC_DIR = Path(__file__).parent / "static"
MAX_CACHED_PLATES = 50

app = FastAPI(title="Plate Pocketer", version="0.1.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
_PLATES: OrderedDict[str, Plate2D] = OrderedDict()


def _store_plate(plate: Plate2D) -> None:
    _PLATES[plate.id] = plate
    while len(_PLATES) > MAX_CACHED_PLATES:
        _PLATES.popitem(last=False)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": "0.1.0"}


@app.post("/api/demo")
def load_demo() -> dict:
    plate = create_demo_plate()
    _store_plate(plate)
    return serialize_plate(plate)


@app.post("/api/upload")
async def upload_dxf(file: UploadFile = File(...)) -> dict:
    if not file.filename or not file.filename.lower().endswith(".dxf"):
        raise HTTPException(status_code=400, detail="Încarcă un fișier .dxf valid.")
    data = await file.read()
    try:
        plate = load_dxf_bytes(data, file.filename)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Eroare la parsarea DXF: {exc}") from exc
    _store_plate(plate)
    return serialize_plate(plate)


@app.post("/api/plates/{plate_id}/preview")
def preview_keepout(plate_id: str, req: PreviewRequest) -> dict:
    plate = _PLATES.get(plate_id)
    if not plate:
        raise HTTPException(status_code=404, detail="Placa nu a fost găsită (reîncarcă fișierul).")
    keepout_svg, keepout_pct = compute_keepout(
        plate,
        wall_margin_mm=req.wall_margin_mm,
        default_hole_margin_mm=req.default_hole_margin_mm,
        hole_configs=req.holes,
    )
    return {
        "keepout_svg": keepout_svg,
        "keepout_pct": keepout_pct,
        "warning": (
            f"Keep-out ({keepout_pct}%) depășește masa țintă ({req.target_mass_pct}%)."
            if keepout_pct >= req.target_mass_pct
            else None
        ),
    }


def main() -> None:
    uvicorn.run("pocketer.app:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    main()
