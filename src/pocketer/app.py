from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from pocketer.dxf_export import export_pocketed_dxf
from pocketer.geometry import compute_keepout, create_demo_plate, load_dxf_bytes, serialize_plate
from pocketer.materials import MATERIALS
from pocketer.models import OptimizationResult, OptimizeRequest, Plate2D, PreviewRequest
from pocketer.optimizer import optimize_plate
from pocketer.step_io import (
    STEP_AVAILABLE,
    StepAssemblyContext,
    StepPlateContext,
    cut_pockets_on_solid,
    export_pocketed_assembly_step,
    export_pocketed_plate_step,
    load_step_bytes,
)

STATIC_DIR = Path(__file__).parent / "static"
MAX_CACHED_PLATES = 120

app = FastAPI(title="Plate Pocketer", version="0.5.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_PLATES: OrderedDict[str, Plate2D] = OrderedDict()
_RESULTS: dict[str, OptimizationResult] = {}
_STEP_PLATES: dict[str, StepPlateContext] = {}
_STEP_ASSEMBLIES: dict[str, StepAssemblyContext] = {}


def _store_plate(plate: Plate2D, step_ctx: StepPlateContext | None = None) -> None:
    _PLATES[plate.id] = plate
    if step_ctx is not None:
        _STEP_PLATES[plate.id] = step_ctx
    while len(_PLATES) > MAX_CACHED_PLATES:
        old_id, _ = _PLATES.popitem(last=False)
        _RESULTS.pop(old_id, None)
        _STEP_PLATES.pop(old_id, None)


def _annotate_hole_hints(plate: Plate2D, data: dict) -> None:
    """Sugerează automat roluri fizice: decupaje mari=keepout, rulmenți=500N, șuruburi motor/interioare=load, perimetru=fixed."""
    boundary = plate.outer.exterior
    cutouts = [h for h in plate.holes if 2.0 * h.radius_eq >= 24.0]
    hole_by_id = {h.id: h for h in plate.holes}

    entries: list[tuple[dict, float, float]] = []
    for hd in data.get("holes", []):
        h = hole_by_id.get(hd["id"])
        if h is None:
            continue
        diam = 2.0 * h.radius_eq
        dist_edge = float(boundary.distance(h.polygon))
        near_cutout = diam < 10.0 and any(h.polygon.distance(c.polygon) <= 14.0 for c in cutouts)

        if diam >= 24.0:
            role, force_n, cat = "keepout", 0.0, "clearance"
        elif diam >= 10.0:
            role, force_n, cat = "load_omni", 500.0, "bearing"
        elif near_cutout:
            role, force_n, cat = "mount_load", 180.0, "motor_mount"
        elif dist_edge > 14.0:
            role, force_n, cat = "mount_load", 120.0, "interior_mount"
        else:
            role, force_n, cat = "fixed", 0.0, "frame_mount"

        hd["dist_to_edge_mm"] = round(dist_edge, 1)
        hd["near_cutout"] = near_cutout
        hd["hole_category"] = cat
        hd["suggested_role"] = role
        hd["suggested_force_n"] = force_n
        entries.append((hd, dist_edge, diam))

    # Garanții: minim 2 prinderi Fixed și minim 1 gaură de sarcină
    if entries and not any(hd["suggested_role"] == "fixed" for hd, _, _ in entries):
        small = sorted((e for e in entries if e[2] < 10.0), key=lambda e: e[1]) or sorted(
            entries, key=lambda e: e[1]
        )
        for hd, _, _ in small[: min(4, len(small))]:
            hd["suggested_role"] = "fixed"
            hd["suggested_force_n"] = 0.0
    if entries and not any(hd["suggested_role"] in ("load_omni", "mount_load") for hd, _, _ in entries):
        biggest = max(entries, key=lambda e: e[2])[0]
        biggest["suggested_role"] = "load_omni"
        biggest["suggested_force_n"] = 500.0


def _plate_payload(plate: Plate2D) -> dict:
    data = serialize_plate(plate)
    _annotate_hole_hints(plate, data)
    sctx = _STEP_PLATES.get(plate.id)
    data["is_step"] = sctx is not None
    data["assembly_id"] = sctx.assembly_id if sctx else None
    return data


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": "0.5.0", "step_available": STEP_AVAILABLE}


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
    return {"mode": "single", "plate": _plate_payload(plate), "assembly": None}


@app.post("/api/upload")
async def upload_cad(
    file: UploadFile = File(...),
    name_filter: str = Form(default=""),
) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    ext = Path(file.filename).suffix.lower()
    data = await file.read()

    if ext == ".dxf":
        try:
            plate = load_dxf_bytes(data, file.filename)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Failed to parse DXF: {exc}") from exc
        _store_plate(plate)
        return {"mode": "single", "plate": _plate_payload(plate), "assembly": None}

    if ext in {".step", ".stp"}:
        try:
            extracted, asm_ctx = load_step_bytes(data, file.filename, name_filter=name_filter)
        except RuntimeError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Failed to parse STEP: {exc}") from exc

        _STEP_ASSEMBLIES[asm_ctx.id] = asm_ctx
        plates_meta = []
        for plate, sctx in extracted:
            _store_plate(plate, sctx)
            minx, miny, maxx, maxy = plate.outer.bounds
            plates_meta.append(
                {
                    "id": plate.id,
                    "name": plate.name,
                    "width_mm": round(maxx - minx, 1),
                    "height_mm": round(maxy - miny, 1),
                    "thickness_mm": plate.thickness_mm,
                    "holes_count": len(plate.holes),
                }
            )
        first_plate = extracted[0][0]
        return {
            "mode": "assembly" if len(extracted) > 1 else "single",
            "plate": _plate_payload(first_plate),
            "assembly": {
                "id": asm_ctx.id,
                "filename": asm_ctx.filename,
                "total_solids": len(asm_ctx.all_solids),
                "plates": plates_meta,
            },
        }

    raise HTTPException(status_code=400, detail="Unsupported file type. Upload a .dxf, .step, or .stp file.")


@app.get("/api/plates/{plate_id}")
def get_plate(plate_id: str) -> dict:
    plate = _PLATES.get(plate_id)
    if not plate:
        raise HTTPException(status_code=404, detail="Plate not found.")
    return _plate_payload(plate)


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
            if req.goal == "target_mass" and keepout_pct >= req.target_mass_pct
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
        "z_bending_mpa": res.z_bending_mpa,
        "z_bending_sf": res.z_bending_sf,
        "z_bending_warning": res.z_bending_warning,
        "heatmap_png_b64": res.heatmap_png_b64,
        "heatmap_bounds": list(res.heatmap_bounds),
        "iterations": res.iterations,
        "elapsed_s": res.elapsed_s,
        "grid_shape": list(res.grid_shape),
        "goal_met": res.goal_met,
        "stop_reason": res.stop_reason,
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


@app.get("/api/plates/{plate_id}/export.step")
def download_plate_step(plate_id: str) -> Response:
    plate = _PLATES.get(plate_id)
    sctx = _STEP_PLATES.get(plate_id)
    res = _RESULTS.get(plate_id)
    if not plate or not sctx or not res:
        raise HTTPException(status_code=404, detail="Optimize a STEP plate before exporting 3D STEP.")
    step_bytes = export_pocketed_plate_step(sctx, res.pockets)
    return Response(
        content=step_bytes,
        media_type="application/step",
        headers={"Content-Disposition": f'attachment; filename="{plate.name}_pocketed.step"'},
    )


@app.get("/api/assemblies/{assembly_id}/export.step")
def download_assembly_step(assembly_id: str) -> Response:
    asm = _STEP_ASSEMBLIES.get(assembly_id)
    if not asm:
        raise HTTPException(status_code=404, detail="STEP assembly not found.")
    replacements = {}
    for pid in asm.plate_ids:
        if pid in _RESULTS and pid in _STEP_PLATES:
            sctx = _STEP_PLATES[pid]
            replacements[sctx.solid_index] = cut_pockets_on_solid(sctx, _RESULTS[pid].pockets)
    if not replacements:
        raise HTTPException(status_code=400, detail="Optimize at least one plate in the assembly first.")
    step_bytes = export_pocketed_assembly_step(asm, replacements)
    return Response(
        content=step_bytes,
        media_type="application/step",
        headers={"Content-Disposition": f'attachment; filename="{asm.filename}_pocketed.step"'},
    )


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Plate Pocketer — FEA-driven CNC plate pocketing")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    args = parser.parse_args()
    uvicorn.run("pocketer.app:app", host=args.host, port=args.port, reload=args.reload)


if __name__ == "__main__":
    main()
