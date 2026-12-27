from fastapi.testclient import TestClient

from pocketer.app import app

client = TestClient(app)


def test_optimize_and_export_dxf() -> None:
    plate = client.post("/api/demo").json()
    holes = []
    for h in plate["holes"]:
        role = "load_omni" if h["diameter_mm"] > 15 else "fixed"
        holes.append({"id": h["id"], "role": role, "force_n": 500.0})

    r = client.post(
        f"/api/plates/{plate['id']}/optimize",
        json={
            "wall_margin_mm": 5.0,
            "default_hole_margin_mm": 4.0,
            "min_rib_mm": 4.0,
            "endmill_diameter_mm": 3.175,
            "target_mass_pct": 50.0,
            "quality": "fast",
            "holes": holes,
        },
    )
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["pockets_count"] >= 2
    assert res["final_mass_pct"] < 85.0
    assert len(res["pockets_svg"]) > 20

    r_dxf = client.get(f"/api/plates/{plate['id']}/export.dxf")
    assert r_dxf.status_code == 200
    assert b"POCKETS" in r_dxf.content
    assert b"LWPOLYLINE" in r_dxf.content
