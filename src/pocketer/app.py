from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
import uvicorn

from pocketer.dxf_export import export_pocketed_dxf
from pocketer.geometry import compute_keepout, create_demo_plate, load_dxf_bytes, serialize_plate
from pocketer.materials import MATERIALS
from pocketer.models import OptimizationResult, OptimizeRequest, Plate2D, PreviewRequest
from pocketer.optimizer import optimize_plate

STATIC_DIR = Path(__file__).parent / "static"
MAX_CACHED_PLATES = 50

app = FastAPI(title="Plate Pocketer", version="0.4.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
_PLATES: OrderedDict[str, Plate2D] = OrderedDict()
_RESULTS: dict[str, OptimizationResult] = {}


def _store_plate(plate: Plate2D) -> None:
    _PLATES[plate.id] = plate
    while len(_PLATES) > MAX_CACHED_PLATES:
        old_id, _ = _PLATES.popitem(last=False)
        _RESULTS.pop(old_id, None)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": "0.4.0"}


@app.get("/api/materials")
def list_materials() -> list[dict]:
    return [
        {
            "id": m.id,
            "name": m.name,
            "density_g_cm3": m.density_g_cm3,
            "e_mpa": m.e_mpa,
            "yield_mpa": m.yield_mpa,
        }
        for m in MATERIALS.values()
    ]


@app.post("/api/demo")
def load_demo() -> dict:
    plate = create_demo_plate()
    _store_plate(plate)
    return serialize_plate(plate)


@app.post("/api/upload")
async def upload_dxf(file: UploadFile = File(...)) -> dict:
    if not file.filename or not file.filename.lower().endswith(".dxf"):
        raise HTTPException(status_code=400, detail="Please upload a valid .dxf file.")
    data = await file.read()
    try:
        plate = load_dxf_bytes(data, file.filename)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to parse DXF: {exc}") from exc
    _store_plate(plate)
    return serialize_plate(plate)


@app.post("/api/plates/{plate_id}/preview")
def preview_keepout(plate_id: str, req: PreviewRequest) -> dict:
    plate = _PLATES.get(plate_id)
    if not plate:
        raise HTTPException(status_code=404, detail="Plate not found. Please reload the file.")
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
            f"Keep-out ({keepout_pct}%) exceeds target mass ({req.target_mass_pct}%)."
            if keepout_pct >= req.target_mass_pct
            else None
        ),
    }


@app.post("/api/plates/{plate_id}/optimize")
def run_optimization(plate_id: str, req: OptimizeRequest) -> dict:
    plate = _PLATES.get(plate_id)
    if not plate:
        raise HTTPException(status_code=404, detail="Plate not found. Please reload the file.")
    try:
        res = optimize_plate(plate, req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    _RESULTS[plate_id] = res
    return {
        "pockets_svg": res.pockets_svg,
        "pockets_count": len(res.pockets),
        "final_mass_pct": res.final_mass_pct,
        "mass_saved_pct": res.mass_saved_pct,
        "mass_before_g": res.mass_before_g,
        "mass_after_g": res.mass_after_g,
        "mass_saved_g": res.mass_saved_g,
        "stiffness_retained_pct": res.stiffness_retained_pct,
        "specific_stiffness_gain_pct": res.specific_stiffness_gain_pct,
        "peak_stress_mpa": res.peak_stress_mpa,
        "yield_mpa": res.yield_mpa,
        "safety_factor": res.safety_factor,
        "max_disp_mm": res.max_disp_mm,
        "buckling_sf": res.buckling_sf,
        "buckling_risk_ribs": res.buckling_risk_ribs,
        "buckling_warning": res.buckling_warning,
        "heatmap_png_b64": res.heatmap_png_b64,
        "heatmap_bounds": list(res.heatmap_bounds),
        "iterations": res.iterations,
        "elapsed_s": res.elapsed_s,
        "grid_shape": list(res.grid_shape),
    }


@app.get("/api/plates/{plate_id}/export.dxf")
def download_dxf(plate_id: str) -> Response:
    plate = _PLATES.get(plate_id)
    res = _RESULTS.get(plate_id)
    if not plate or not res:
        raise HTTPException(status_code=404, detail="Run optimization before exporting.")
    dxf_bytes = export_pocketed_dxf(plate, res.pockets)
    return Response(
        content=dxf_bytes,
        media_type="application/dxf",
        headers={"Content-Disposition": f'attachment; filename="{plate.name}_pocketed.dxf"'},
    )


def main() -> None:
    uvicorn.run("pocketer.app:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    main()
