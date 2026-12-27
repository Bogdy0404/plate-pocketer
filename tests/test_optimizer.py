import pytest
from fastapi.testclient import TestClient

from pocketer.app import app

client = TestClient(app)


def test_materials_endpoint() -> None:
    r = client.get("/api/materials")
    assert r.status_code == 200
    ids = {m["id"] for m in r.json()}
    assert {"al_6061", "al_7075", "polycarb", "carbon"}.issubset(ids)


@pytest.mark.parametrize("strategy", ["truss", "isogrid"])
def test_optimize_physical_metrics_and_buckling(strategy: str) -> None:
    plate = client.post("/api/demo").json()["plate"]
    holes = [
        {"id": h["id"], "role": "load_omni" if h["diameter_mm"] > 15 else "fixed", "force_n": 500.0}
        for h in plate["holes"]
    ]

    r = client.post(
        f"/api/plates/{plate['id']}/optimize",
        json={
            "thickness_mm": 3.0,
            "material_id": "al_6061",
            "wall_margin_mm": 5.0,
            "default_hole_margin_mm": 4.0,
            "min_rib_mm": 4.0,
            "endmill_diameter_mm": 3.175,
            "target_mass_pct": 50.0,
            "quality": "fast",
            "strategy": strategy,
            "cell_size_mm": 48.0,
            "frame_stiffness": True,
            "holes": holes,
        },
    )
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["mass_before_g"] > res["mass_after_g"] > 0
    assert res["peak_stress_mpa"] > 0
    assert res["safety_factor"] > 1.0
    assert res["max_disp_mm"] > 0
    assert res["buckling_sf"] > 0
    assert res["heatmap_png_b64"].startswith("iVBORw0KGgo")

    r_dxf = client.get(f"/api/plates/{plate['id']}/export.dxf")
    assert r_dxf.status_code == 200
    assert b"POCKETS" in r_dxf.content
