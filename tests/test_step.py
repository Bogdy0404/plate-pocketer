import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pocketer.app import app
from pocketer.step_io import STEP_AVAILABLE

client = TestClient(app)


@pytest.mark.skipif(not STEP_AVAILABLE, reason="build123d not installed")
def test_step_assembly_filter_optimize_and_export() -> None:
    from build123d import Box, Compound, Cylinder, Location, export_step, import_step

    # Construim un mini-ansamblu STEP: o placă de 200x80x4mm cu găuri + un bloc cub 30x30x30mm
    plate_solid = Box(200, 80, 4)
    for x, y, r in [(-75, -28, 2.1), (-75, 28, 2.1), (75, -28, 2.1), (75, 28, 2.1), (0, 0, 10.0)]:
        plate_solid = plate_solid - Location((x, y, 0)) * Cylinder(r, 10)
    plate_solid.label = "side_plate_PKT"

    spacer = Location((0, 120, 0)) * Box(30, 30, 30)
    spacer.label = "mounting_block"

    asm = Compound(children=[plate_solid, spacer], label="mini_robot")
    with tempfile.NamedTemporaryFile(suffix=".step", delete=True) as tmp:
        export_step(asm, tmp.name)
        step_bytes = Path(tmp.name).read_bytes()

    # Upload cu filtru de nume "_PKT"
    r = client.post(
        "/api/upload",
        files={"file": ("mini_robot.step", step_bytes, "application/step")},
        data={"name_filter": "_PKT"},
    )
    assert r.status_code == 200, r.text
    payload = r.json()
    plate = payload["plate"]
    assert plate["is_step"] is True
    assert plate["name"] == "side_plate_PKT"
    assert abs(plate["thickness_mm"] - 4.0) < 0.1
    assert len(plate["holes"]) == 5

    holes = [
        {"id": h["id"], "role": "load_omni" if h["diameter_mm"] > 12 else "fixed", "force_n": 500.0}
        for h in plate["holes"]
    ]
    r_opt = client.post(
        f"/api/plates/{plate['id']}/optimize",
        json={
            "thickness_mm": plate["thickness_mm"],
            "material_id": "al_6061",
            "wall_margin_mm": 5.0,
            "default_hole_margin_mm": 4.0,
            "min_rib_mm": 4.0,
            "endmill_diameter_mm": 3.0,
            "target_mass_pct": 50.0,
            "quality": "fast",
            "strategy": "truss",
            "cell_size_mm": 40.0,
            "holes": holes,
        },
    )
    assert r_opt.status_code == 200, r_opt.text
    assert r_opt.json()["pockets_count"] >= 2

    # Export 3D STEP și verificare că volumul plăcii chiar a scăzut
    r_exp = client.get(f"/api/plates/{plate['id']}/export.step")
    assert r_exp.status_code == 200
    assert len(r_exp.content) > 500

    with tempfile.NamedTemporaryFile(suffix=".step", delete=True) as tmp_out:
        Path(tmp_out.name).write_bytes(r_exp.content)
        cut_shape = import_step(tmp_out.name)
        assert cut_shape.volume < plate_solid.volume * 0.85


@pytest.mark.skipif(not STEP_AVAILABLE, reason="build123d not installed")
def test_step_rotated_plate_orientation_and_thickness() -> None:
    from build123d import Box, Cylinder, Location, export_step, import_step

    # Placă 220 x 45 x 4 mm cu 4 găuri, rotită arbitrar în 3D (37°, 28°, 19°)
    plate_solid = Box(220, 45, 4)
    for x, y, r in [(-90, 0, 2.5), (-30, 0, 8.0), (30, 0, 8.0), (90, 0, 2.5)]:
        plate_solid = plate_solid - Location((x, y, 0)) * Cylinder(r, 10)
    plate_solid = Location((50, -30, 100), (37, 28, 19)) * plate_solid
    plate_solid.label = "angled_intake_plate"

    with tempfile.NamedTemporaryFile(suffix=".step", delete=True) as tmp:
        export_step(plate_solid, tmp.name)
        step_bytes = Path(tmp.name).read_bytes()

    r = client.post(
        "/api/upload",
        files={"file": ("angled.step", step_bytes, "application/step")},
    )
    assert r.status_code == 200, r.text
    plate = r.json()["plate"]

    # Trebuie să vadă fața reală (220 x 45 mm, grosime 4 mm), NU cantul dreptunghiular
    assert abs(plate["thickness_mm"] - 4.0) < 0.1
    assert abs(plate["width_mm"] - 220.0) < 1.0
    assert abs(plate["height_mm"] - 45.0) < 1.0
    assert len(plate["holes"]) == 4

    holes = [
        {"id": h["id"], "role": "load_omni" if h["diameter_mm"] > 10 else "fixed", "force_n": 400.0}
        for h in plate["holes"]
    ]
    r_opt = client.post(
        f"/api/plates/{plate['id']}/optimize",
        json={
            "thickness_mm": 4.0,
            "material_id": "al_6061",
            "wall_margin_mm": 4.0,
            "default_hole_margin_mm": 3.0,
            "min_rib_mm": 3.5,
            "endmill_diameter_mm": 3.0,
            "target_mass_pct": 55.0,
            "quality": "fast",
            "strategy": "truss",
            "cell_size_mm": 36.0,
            "holes": holes,
        },
    )
    assert r_opt.status_code == 200, r_opt.text
    r_exp = client.get(f"/api/plates/{plate['id']}/export.step")
    assert r_exp.status_code == 200

    with tempfile.NamedTemporaryFile(suffix=".step", delete=True) as tmp_out:
        Path(tmp_out.name).write_bytes(r_exp.content)
        cut_shape = import_step(tmp_out.name)
        assert cut_shape.volume < plate_solid.volume * 0.90
