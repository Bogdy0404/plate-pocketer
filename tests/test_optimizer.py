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


def test_optimize_auto_min_sf_mode() -> None:
    plate = client.post("/api/demo").json()["plate"]
    holes = [
        {"id": h["id"], "role": "load_omni" if h["diameter_mm"] > 15 else "fixed", "force_n": 500.0}
        for h in plate["holes"]
    ]

    # 1. Placă ușor solicitată (Al 6061, 3 mm) -> atinge podeaua fizică și respectă SF >= 3x
    r_light = client.post(
        f"/api/plates/{plate['id']}/optimize",
        json={
            "thickness_mm": 3.0,
            "material_id": "al_6061",
            "goal": "min_sf",
            "min_safety_factor": 3.0,
            "min_buckling_sf": 3.0,
            "wall_margin_mm": 5.0,
            "default_hole_margin_mm": 4.0,
            "min_rib_mm": 4.0,
            "endmill_diameter_mm": 3.175,
            "quality": "fast",
            "strategy": "truss",
            "cell_size_mm": 44.0,
            "fsd_iterations": 2,
            "holes": holes,
        },
    )
    assert r_light.status_code == 200, r_light.text
    res_light = r_light.json()
    assert res_light["goal_met"] is True
    assert res_light["safety_factor"] >= 3.0
    assert res_light["buckling_sf"] >= 3.0
    assert res_light["mass_saved_pct"] > 35.0
    assert res_light["stop_reason"]

    # 2. Placă subțire din policarbonat sub forță mare -> păstrează automat mai mult material sau semnalează limitarea
    heavy_holes = [{**h, "force_n": 1800.0} for h in holes]
    r_heavy = client.post(
        f"/api/plates/{plate['id']}/optimize",
        json={
            "thickness_mm": 2.0,
            "material_id": "polycarb",
            "goal": "min_sf",
            "min_safety_factor": 3.5,
            "min_buckling_sf": 3.5,
            "wall_margin_mm": 5.0,
            "default_hole_margin_mm": 4.0,
            "min_rib_mm": 4.0,
            "endmill_diameter_mm": 3.175,
            "quality": "fast",
            "strategy": "truss",
            "cell_size_mm": 44.0,
            "fsd_iterations": 2,
            "holes": heavy_holes,
        },
    )
    assert r_heavy.status_code == 200, r_heavy.text
    res_heavy = r_heavy.json()
    assert res_heavy["final_mass_pct"] >= res_light["final_mass_pct"]
    assert res_heavy["stop_reason"]


def test_smart_hole_hints_and_z_bending_and_frame_load() -> None:
    from shapely.geometry import Point, Polygon

    from pocketer.app import _plate_payload
    from pocketer.models import HoleGeometry, Plate2D

    # Placă 300x120 cu decupaj motor Ø37mm, 4 șuruburi motor Ø4mm, 1 rulment Ø14mm, 1 șurub interior Ø4mm, 4 șuruburi perimetru Ø4mm
    outer = Polygon([(0, 0), (300, 0), (300, 120), (0, 120)])
    specs = [
        (150.0, 45.0, 18.5),  # motor clearance Ø37mm -> keepout
        (128.0, 45.0, 2.0),  # motor bolt -> load_omni 180N
        (172.0, 45.0, 2.0),  # motor bolt -> load_omni 180N
        (150.0, 23.0, 2.0),  # motor bolt -> load_omni 180N
        (150.0, 67.0, 2.0),  # motor bolt -> load_omni 180N
        (80.0, 80.0, 7.0),  # flanged bearing Ø14mm -> load_omni 500N
        (220.0, 75.0, 2.0),  # interior standoff bolt -> load_omni 120N
        (10.0, 10.0, 2.0),  # perimeter -> fixed
        (10.0, 110.0, 2.0),  # perimeter -> fixed
        (290.0, 10.0, 2.0),  # perimeter -> fixed
        (290.0, 110.0, 2.0),  # perimeter -> fixed
    ]
    holes = [
        HoleGeometry(id=i, cx=x, cy=y, radius_eq=r, polygon=Point(x, y).buffer(r, quad_segs=24))
        for i, (x, y, r) in enumerate(specs)
    ]
    plate = Plate2D(id="test-motor-plate", name="motor_test", outer=outer, holes=holes)
    payload = _plate_payload(plate)
    by_id = {h["id"]: h for h in payload["holes"]}

    assert by_id[0]["suggested_role"] == "keepout"
    assert by_id[1]["suggested_role"] == "mount_load" and by_id[1]["suggested_force_n"] == 180.0
    assert by_id[5]["suggested_role"] == "load_omni" and by_id[5]["suggested_force_n"] == 500.0
    assert by_id[6]["suggested_role"] == "mount_load" and by_id[6]["suggested_force_n"] == 120.0
    assert by_id[7]["suggested_role"] == "fixed"

    # Verifică că Z-bending și frame_load_n returnează valori fizice reale
    demo = client.post("/api/demo").json()["plate"]
    demo_holes = [
        {"id": h["id"], "role": h["suggested_role"], "force_n": h["suggested_force_n"]} for h in demo["holes"]
    ]
    r = client.post(
        f"/api/plates/{demo['id']}/optimize",
        json={
            "thickness_mm": 2.0,
            "material_id": "polycarb",
            "frame_stiffness": True,
            "frame_load_n": 300.0,
            "lateral_load_n": 80.0,
            "wall_margin_mm": 5.0,
            "default_hole_margin_mm": 4.0,
            "min_rib_mm": 4.0,
            "endmill_diameter_mm": 3.175,
            "target_mass_pct": 50.0,
            "quality": "fast",
            "strategy": "truss",
            "cell_size_mm": 44.0,
            "fsd_iterations": 2,
            "holes": demo_holes,
        },
    )
    assert r.status_code == 200, r.text
    res = r.json()
    assert res["z_bending_mpa"] > 0.0
    assert res["z_bending_sf"] < 10.0


def test_perimeter_mount_load_increases_stress() -> None:
    demo = client.post("/api/demo").json()["plate"]
    holes = [
        {"id": h["id"], "role": h["suggested_role"], "force_n": h["suggested_force_n"]} for h in demo["holes"]
    ]
    base_req = {
        "thickness_mm": 3.0,
        "material_id": "al_6061",
        "frame_stiffness": True,
        "lateral_load_n": 0.0,
        "wall_margin_mm": 5.0,
        "default_hole_margin_mm": 4.0,
        "min_rib_mm": 4.0,
        "endmill_diameter_mm": 3.175,
        "target_mass_pct": 50.0,
        "quality": "fast",
        "strategy": "truss",
        "cell_size_mm": 44.0,
        "fsd_iterations": 1,
        "holes": holes,
    }
    r_zero = client.post(f"/api/plates/{demo['id']}/optimize", json={**base_req, "frame_load_n": 0.0})
    r_high = client.post(f"/api/plates/{demo['id']}/optimize", json={**base_req, "frame_load_n": 800.0})
    assert r_zero.status_code == 200 and r_high.status_code == 200
    assert r_high.json()["peak_stress_mpa"] > r_zero.json()["peak_stress_mpa"]
