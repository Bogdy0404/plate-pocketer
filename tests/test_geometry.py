import io

import ezdxf
from fastapi.testclient import TestClient

from pocketer.app import app
from pocketer.geometry import create_demo_plate, load_dxf_bytes

client = TestClient(app)


def test_demo_plate_structure() -> None:
    plate = create_demo_plate()
    assert len(plate.holes) == 11
    minx, miny, maxx, maxy = plate.outer.bounds
    assert round(maxx - minx) == 260
    assert round(maxy - miny) == 80


def test_dxf_parser_roundtrip() -> None:
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    # Dreptunghi din 4 linii separate (exact cum exportă uneori CAD-urile)
    msp.add_line((0, 0), (100, 0))
    msp.add_line((100, 0), (100, 50))
    msp.add_line((100, 50), (0, 50))
    msp.add_line((0, 50), (0, 0))
    # 2 găuri
    msp.add_circle((25, 25), radius=5.0)
    msp.add_circle((75, 25), radius=2.1)

    buf = io.StringIO()
    doc.write(buf)
    plate = load_dxf_bytes(buf.getvalue().encode("utf-8"), "test_plate.dxf")

    assert plate.name == "test_plate"
    assert len(plate.holes) == 2
    diams = sorted(round(2 * h.radius_eq, 1) for h in plate.holes)
    assert diams == [4.2, 10.0]


def test_api_demo_and_preview() -> None:
    r = client.post("/api/demo")
    assert r.status_code == 200
    data = r.json()["plate"]
    assert len(data["diameter_groups"]) == 2
    base_pct = data["keepout_pct"]

    r2 = client.post(
        f"/api/plates/{data['id']}/preview",
        json={"wall_margin_mm": 10.0, "default_hole_margin_mm": 6.0, "target_mass_pct": 40.0},
    )
    assert r2.status_code == 200
    assert r2.json()["keepout_pct"] > base_pct


def test_dxf_arc_bulge_export_roundtrip() -> None:
    import ezdxf
    from ezdxf import path as ezdxf_path
    from shapely.geometry import Polygon

    from pocketer.dxf_arcs import add_arc_lwpolyline

    # Buzunar triunghiular cu colțuri rotunjite (freză Ø4 mm)
    raw_poly = (
        Polygon([(0, 0), (50, 0), (20, 35)])
        .buffer(-2.35, join_style="round", quad_segs=16)
        .buffer(2.35, join_style="round", quad_segs=16)
    )
    raw_n = len(raw_poly.exterior.coords) - 1

    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    ent = add_arc_lwpolyline(msp, list(raw_poly.exterior.coords), dxfattribs={"layer": "POCKETS"})
    assert ent is not None and ent.dxftype() == "LWPOLYLINE"

    pts_xyb = list(ent.get_points("xyb"))
    bulges = [b for _, _, b in pts_xyb if abs(b) > 1e-4]
    assert len(bulges) >= 3, f"Expected real G02/G03 arcs, got bulges={bulges}"
    assert len(pts_xyb) < raw_n * 0.45, f"Expected compact arc polyline, got {len(pts_xyb)} vs {raw_n}"

    # Verificăm acuratețea geometrică după reconstrucția din arce
    rebuilt_pts = [(v.x, v.y) for v in ezdxf_path.make_path(ent).flattening(0.02)]
    rebuilt_poly = Polygon(rebuilt_pts).buffer(0)
    area_err_pct = 100.0 * abs(rebuilt_poly.area - raw_poly.area) / raw_poly.area
    assert area_err_pct < 0.5, f"Arc area mismatch: {area_err_pct:.2f}%"
