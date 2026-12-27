from __future__ import annotations

import io

import ezdxf
from shapely.geometry import Polygon

from pocketer.models import Plate2D


def _add_ring(msp, coords, layer: str) -> None:
    pts = [(float(x), float(y)) for x, y in coords]
    if len(pts) >= 3 and pts[0] == pts[-1]:
        pts = pts[:-1]
    if len(pts) >= 3:
        msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": layer})


def export_pocketed_dxf(plate: Plate2D, pockets: list[Polygon]) -> bytes:
    """Generează un fișier DXF (unități mm) cu layere separate: OUTER, HOLES, POCKETS."""
    doc = ezdxf.new("R2010")
    doc.units = ezdxf.units.MM
    doc.layers.add("OUTER", color=7)
    doc.layers.add("HOLES", color=1)
    doc.layers.add("POCKETS", color=3)

    msp = doc.modelspace()
    _add_ring(msp, plate.outer.exterior.coords, "OUTER")

    for h in plate.holes:
        _add_ring(msp, h.polygon.exterior.coords, "HOLES")

    for pocket in pockets:
        _add_ring(msp, pocket.exterior.coords, "POCKETS")
        for interior in pocket.interiors:
            _add_ring(msp, interior.coords, "POCKETS")

    buf = io.StringIO()
    doc.write(buf)
    return buf.getvalue().encode("utf-8")
