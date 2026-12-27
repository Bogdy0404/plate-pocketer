from __future__ import annotations

import tempfile
import uuid
from collections import defaultdict
from pathlib import Path

import ezdxf
from ezdxf import path as ezdxf_path
import numpy as np
from shapely.geometry.base import BaseGeometry
from shapely.geometry import (
    GeometryCollection,
    LineString,
    MultiPolygon,
    Point,
    Polygon,
)
from shapely.ops import polygonize, unary_union

from pocketer.models import HoleConfig, HoleGeometry, Plate2D


def create_demo_plate() -> Plate2D:
    """Placă laterală sintetică (260 x 80 mm) cu 3 rulmenți Ø22 și 8 prinderi Ø4.2."""
    outer = Polygon([(0, 0), (260, 0), (260, 80), (0, 80)]).buffer(-6).buffer(6)
    raw_holes = [
        (45.0, 40.0, 11.0),
        (130.0, 40.0, 11.0),
        (215.0, 40.0, 11.0),
        (12.0, 12.0, 2.1),
        (12.0, 68.0, 2.1),
        (90.0, 12.0, 2.1),
        (90.0, 68.0, 2.1),
        (170.0, 12.0, 2.1),
        (170.0, 68.0, 2.1),
        (248.0, 12.0, 2.1),
        (248.0, 68.0, 2.1),
    ]
    holes = [
        HoleGeometry(
            id=i,
            cx=cx,
            cy=cy,
            radius_eq=r,
            polygon=Point(cx, cy).buffer(r, quad_segs=32),
        )
        for i, (cx, cy, r) in enumerate(raw_holes)
    ]
    return Plate2D(id=str(uuid.uuid4()), name="demo_side_plate", outer=outer, holes=holes)


def _extract_valid_polygons(geom: BaseGeometry) -> list[Polygon]:
    cleaned = geom.buffer(0)
    if isinstance(cleaned, Polygon) and cleaned.area > 1e-2:
        return [cleaned]
    if isinstance(cleaned, (MultiPolygon, GeometryCollection)):
        return [g for g in cleaned.geoms if isinstance(g, Polygon) and g.area > 1e-2]
    return []


def load_dxf_bytes(data: bytes, filename: str, flatness: float = 0.1) -> Plate2D:
    """Încarcă un fișier DXF (ASCII sau Binary) în obiectul standard Plate2D."""
    with tempfile.NamedTemporaryFile(suffix=".dxf", delete=True) as tmp:
        tmp.write(data)
        tmp.flush()
        doc = ezdxf.readfile(tmp.name)

    msp = doc.modelspace()
    closed_polys: list[Polygon] = []
    open_segments: list[LineString] = []

    for e in msp:
        dxftype = e.dxftype()
        if dxftype == "CIRCLE":
            c = e.dxf.center
            closed_polys.append(Point(c.x, c.y).buffer(e.dxf.radius, quad_segs=32))
        elif dxftype in {"LINE", "ARC", "LWPOLYLINE", "POLYLINE", "SPLINE", "ELLIPSE"}:
            p = ezdxf_path.make_path(e)
            pts = [(round(v.x, 3), round(v.y, 3)) for v in p.flattening(flatness)]
            if len(pts) < 2:
                continue
            if getattr(e, "is_closed", False) and pts[0] != pts[-1]:
                pts.append(pts[0])
            if len(pts) >= 4 and pts[0] == pts[-1]:
                closed_polys.extend(_extract_valid_polygons(Polygon(pts)))
            else:
                open_segments.append(LineString(pts))

    if open_segments:
        for poly in polygonize(unary_union(open_segments)):
            closed_polys.extend(_extract_valid_polygons(poly))

    if not closed_polys:
        raise ValueError("Nu am găsit contururi închise valide în fișierul DXF.")

    closed_polys.sort(key=lambda g: g.area, reverse=True)
    outer = closed_polys[0]

    holes: list[HoleGeometry] = []
    for poly in closed_polys[1:]:
        if outer.contains(poly.representative_point()):
            c = poly.centroid
            r_eq = float(np.sqrt(poly.area / np.pi))
            holes.append(HoleGeometry(id=len(holes), cx=c.x, cy=c.y, radius_eq=r_eq, polygon=poly))

    return Plate2D(id=str(uuid.uuid4()), name=Path(filename).stem, outer=outer, holes=holes)


def _ring_to_svg(coords) -> str:
    pts = list(coords)
    if len(pts) < 3:
        return ""
    head = f"M {pts[0][0]:.3f} {-pts[0][1]:.3f}"
    body = " ".join(f"L {x:.3f} {-y:.3f}" for x, y in pts[1:])
    return f"{head} {body} Z"


def geom_to_svg_path(geom: BaseGeometry) -> str:
    """Convertește o geometrie Shapely într-un path SVG (cu Y inversat pt sistem CAD)."""
    if geom.is_empty:
        return ""
    parts: list[str] = []
    if isinstance(geom, Polygon):
        parts.append(_ring_to_svg(geom.exterior.coords))
        for interior in geom.interiors:
            parts.append(_ring_to_svg(interior.coords))
    elif isinstance(geom, (MultiPolygon, GeometryCollection)):
        for sub in geom.geoms:
            p = geom_to_svg_path(sub)
            if p:
                parts.append(p)
    return " ".join(parts)


def compute_keepout(
    plate: Plate2D,
    wall_margin_mm: float,
    default_hole_margin_mm: float,
    hole_configs: list[HoleConfig],
) -> tuple[str, float]:
    """Calculează geometria keep-out și procentul din aria netă a plăcii."""
    cfg_by_id = {c.id: c for c in hole_configs}
    holes_union = unary_union([h.polygon for h in plate.holes]) if plate.holes else Polygon()
    plate_shape = plate.outer.difference(holes_union)

    outer_wall = plate.outer.difference(plate.outer.buffer(-wall_margin_mm))
    boss_geoms = []
    for h in plate.holes:
        cfg = cfg_by_id.get(h.id)
        if cfg and cfg.role == "ignore":
            continue
        margin = cfg.margin_mm if (cfg and cfg.margin_mm is not None) else default_hole_margin_mm
        if margin > 0:
            boss_geoms.append(h.polygon.buffer(margin))

    keepout_geom = unary_union([outer_wall, *boss_geoms]).intersection(plate_shape)
    keepout_pct = 100.0 * keepout_geom.area / max(plate_shape.area, 1e-6)
    return geom_to_svg_path(keepout_geom), round(keepout_pct, 1)


def serialize_plate(plate: Plate2D) -> dict:
    """Serializează placa pentru API/frontend, incluzând gruparea găurilor după Ø."""
    minx, miny, maxx, maxy = plate.outer.bounds
    holes_union = unary_union([h.polygon for h in plate.holes]) if plate.holes else Polygon()
    plate_shape = plate.outer.difference(holes_union)

    groups_map: dict[float, list[int]] = defaultdict(list)
    holes_payload = []
    for h in plate.holes:
        diam = round(2.0 * h.radius_eq, 2)
        group_key = round(round(diam / 0.2) * 0.2, 1)
        groups_map[group_key].append(h.id)
        holes_payload.append(
            {
                "id": h.id,
                "cx": round(h.cx, 3),
                "cy": round(h.cy, 3),
                "diameter_mm": diam,
                "svg_path": geom_to_svg_path(h.polygon),
            }
        )

    diameter_groups = [
        {"diameter_mm": d, "hole_ids": ids, "count": len(ids)}
        for d, ids in sorted(groups_map.items(), reverse=True)
    ]

    keepout_svg, keepout_pct = compute_keepout(plate, 5.0, 4.0, [])

    return {
        "id": plate.id,
        "name": plate.name,
        "bounds": {"minx": minx, "miny": miny, "maxx": maxx, "maxy": maxy},
        "width_mm": round(maxx - minx, 2),
        "height_mm": round(maxy - miny, 2),
        "thickness_mm": plate.thickness_mm,
        "plate_svg": geom_to_svg_path(plate_shape),
        "keepout_svg": keepout_svg,
        "keepout_pct": keepout_pct,
        "holes": holes_payload,
        "diameter_groups": diameter_groups,
    }
