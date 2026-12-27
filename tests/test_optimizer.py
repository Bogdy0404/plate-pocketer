from fastapi.testclient import TestClient

from pocketer.app import app

client = TestClient(app)


def test_optimize_with_fea_verification_and_export() -> None:
    plate = client.post("/api/demo").json()
    holes = [
        {"id": h["id"], "role": "load_omni" if h["diameter_mm"] > 15 else "fixed", "force_n": 500.0}
        for h in plate["holes"]
    ]

    r = client.post(
        f"/api/plates/{plate['id']}/optimize",
        json={
            "wall_margin_mm": 5.0,
            "default_hole_margin_mm": 4.0,
            "min_rib_mm": 4.0,
            "endmill_diameter_mm": 3.175,
            "target_mass_pct": 50.0,
            "quality": "fast",
            "pocket_style": "polygonal",
            "frame_stiffness": True,
            "holes": holes,
        },
    )
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["pockets_count"] >= 2
    assert res["final_mass_pct"] < 85.0
    assert 10.0 <= res["stiffness_retained_pct"] <= 100.0
    assert res["heatmap_png_b64"].startswith("iVBORw0KGgo")
    assert len(res["heatmap_bounds"]) == 4

    r_dxf = client.get(f"/api/plates/{plate['id']}/export.dxf")
    assert r_dxf.status_code == 200
    assert b"POCKETS" in r_dxf.content
