from __future__ import annotations

import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.ops import polygonize, unary_union

from pocketer.models import HoleGeometry, Plate2D

try:
    from build123d import Compound, Edge, Face, Solid, Vector, Wire, export_step, import_step

    STEP_AVAILABLE = True
except ImportError:
    STEP_AVAILABLE = False


@dataclass
class StepPlateContext:
    solid: Any
    origin: Any
    x_dir: Any
    y_dir: Any
    cut_dir: Any
    thickness_mm: float
    assembly_id: str | None = None
    solid_index: int = 0


@dataclass
class StepAssemblyContext:
    id: str
    filename: str
    all_solids: list[tuple[str, Any]]
    plate_ids: list[str]


def _require_step() -> None:
    if not STEP_AVAILABLE:
        raise RuntimeError("STEP support requires 'build123d'. Install with: uv sync --extra step")


_GENERIC_LABELS = {"", "compound", "solid", "shell", "body", "part", "shape", "none"}


def _clean_label(raw: Any) -> str:
    s = str(raw or "").strip()
    low = s.lower()
    if low in _GENERIC_LABELS or low.isdigit() or low.startswith("open cascade"):
        return ""
    return s


def _iter_named_solids(shape: Any, parent_name: str = "") -> list[tuple[str, Any]]:
    label = _clean_label(getattr(shape, "label", ""))
    cur_name = label or parent_name
    if isinstance(shape, Solid):
        return [(cur_name or "part", shape)]

    children = getattr(shape, "children", None) or []
    if children:
        out: list[tuple[str, Any]] = []
        for child in children:
            out.extend(_iter_named_solids(child, cur_name))
        if out:
            return out

    solids = list(shape.solids())
    return [
        ((_clean_label(getattr(s, "label", "")) or cur_name or f"part_{i + 1}"), s)
        for i, s in enumerate(solids)
    ]


def _raw_basis(normal: Any) -> tuple[Any, Any, Any]:
    n = normal.normalized()
    ref = Vector(0, 0, 1) if abs(n.Z) < 0.9 else Vector(1, 0, 0)
    u = ref.cross(n).normalized()
    v = n.cross(u).normalized()
    return u, v, n


def _sample_solid_points(solid: Any) -> np.ndarray:
    pts = [(float(v.X), float(v.Y), float(v.Z)) for v in solid.vertices()]
    for e in solid.edges():
        if float(e.length) > 1e-3:
            m = e.position_at(0.5)
            pts.append((float(m.X), float(m.Y), float(m.Z)))
    return np.array(pts, dtype=np.float64) if pts else np.empty((0, 3), dtype=np.float64)


def _wire_to_polygon_2d(wire: Any, origin: Any, x_dir: Any, y_dir: Any) -> Polygon | None:
    segs: list[LineString] = []
    closed_polys: list[Polygon] = []

    for edge in wire.edges():
        gname = getattr(edge.geom_type, "name", str(edge.geom_type)).upper()
        length = float(edge.length)
        if length < 1e-4:
            continue
        if "LINE" in gname:
            n_pts = 2
        elif "CIRCLE" in gname:
            n_pts = 49
        else:
            n_pts = max(14, min(64, int(np.ceil(length / 1.5)) + 1))

        pts = []
        for t in np.linspace(0.0, 1.0, n_pts):
            p = edge.position_at(float(t))
            v = p - origin
            pts.append((round(float(v.dot(x_dir)), 3), round(float(v.dot(y_dir)), 3)))

        if len(pts) >= 4 and pts[0] == pts[-1]:
            poly = Polygon(pts).buffer(0)
            if isinstance(poly, Polygon) and poly.area > 1e-2:
                closed_polys.append(poly)
        elif len(pts) >= 2:
            segs.append(LineString(pts))

    if segs:
        for poly in polygonize(unary_union(segs)):
            cleaned = poly.buffer(0)
            if isinstance(cleaned, Polygon) and cleaned.area > 1e-2:
                closed_polys.append(cleaned)

    if not closed_polys:
        return None
    closed_polys.sort(key=lambda g: g.area, reverse=True)
    return closed_polys[0]


def _align_in_plane_basis(face: Any, origin: Any, n: Any) -> tuple[Any, Any, float, float]:
    """Aliniază baza 2D pe muchiile principale ale plăcii, cu latura lungă pe orizontală (X)."""
    u0, v0, n = _raw_basis(n)
    poly0 = _wire_to_polygon_2d(face.outer_wire(), origin, u0, v0)
    if poly0 is None:
        return u0, v0, 0.0, 0.0

    # 1. Căutăm direcția dominantă a muchiilor drepte (modulo 90° via vector complex exp(4j*theta))
    c_acc = 0.0 + 0.0j
    total_len = 0.0
    for edge in face.outer_wire().edges():
        gname = getattr(edge.geom_type, "name", str(edge.geom_type)).upper()
        length = float(edge.length)
        if "LINE" in gname and length > 1.0:
            d = edge.position_at(1.0) - edge.position_at(0.0)
            du, dv = float(d.dot(u0)), float(d.dot(v0))
            if du * du + dv * dv > 1e-6:
                ang = np.arctan2(dv, du)
                c_acc += length * np.exp(4j * ang)
                total_len += length

    if total_len > 1.0 and abs(c_acc) / total_len >= 0.25:
        theta = float(0.25 * np.angle(c_acc))
    else:
        # Fallback: latura cea mai lungă a dreptunghiului minim încadrator
        mrr = poly0.minimum_rotated_rectangle
        coords = list(mrr.exterior.coords)
        best_len, theta = -1.0, 0.0
        for i in range(min(4, len(coords) - 1)):
            dx = coords[i + 1][0] - coords[i][0]
            dy = coords[i + 1][1] - coords[i][1]
            L = float(np.hypot(dx, dy))
            if L > best_len:
                best_len = L
                theta = float(np.arctan2(dy, dx))

    ca, sa = float(np.cos(theta)), float(np.sin(theta))
    x_dir = (u0 * ca + v0 * sa).normalized()
    y_dir = (v0 * ca - u0 * sa).normalized()

    # 2. Calculăm lățimea/înălțimea în noua bază și punem latura lungă pe X
    poly1 = _wire_to_polygon_2d(face.outer_wire(), origin, x_dir, y_dir)
    if poly1 is None:
        return x_dir, y_dir, 0.0, 0.0
    minx, miny, maxx, maxy = poly1.bounds
    w, h = float(maxx - minx), float(maxy - miny)
    if h > w * 1.02:
        x_dir, y_dir = y_dir, -x_dir
        w, h = h, w

    # 3. Pentru plăci verticale în robot, păstrăm +Z în sus pe ecran (+Y)
    if abs(float(n.Z)) < 0.5 and float(y_dir.Z) < -0.1:
        x_dir, y_dir = -x_dir, -y_dir

    return x_dir, y_dir, w, h


def _extract_plate_from_solid(
    solid: Any, name: str, assembly_id: str | None, solid_index: int
) -> tuple[Plate2D, StepPlateContext] | None:
    """Detectează plăcile plane în sistemul lor local (indiferent de rotația 3D în ansamblu)."""
    planar_faces = [
        f for f in solid.faces() if "PLANE" in getattr(f.geom_type, "name", str(f.geom_type)).upper()
    ]
    if len(planar_faces) < 2:
        return None

    solid_pts = _sample_solid_points(solid)
    if len(solid_pts) < 4:
        return None
    solid_vol = float(solid.volume)
    if solid_vol < 50.0:
        return None

    planar_faces.sort(key=lambda f: float(f.area), reverse=True)
    n_cand = min(14, len(planar_faces))
    best = None
    best_score = 0.0

    for i in range(n_cand):
        f1 = planar_faces[i]
        a1 = float(f1.area)
        if a1 < 100.0:
            break
        n1 = f1.normal_at().normalized()
        n1_arr = np.array([float(n1.X), float(n1.Y), float(n1.Z)], dtype=np.float64)
        c1 = f1.center()

        # Extinderea reală a întregului solid de-a lungul normalei n1 (invariant la rotație 3D)
        projs = solid_pts @ n1_arr
        span_n = float(projs.max() - projs.min())
        if not (0.5 <= span_n <= 30.0):
            continue

        for j in range(i + 1, min(n_cand + 6, len(planar_faces))):
            f2 = planar_faces[j]
            a2 = float(f2.area)
            if min(a1, a2) / max(a1, a2) < 0.65:
                continue
            n2 = f2.normal_at().normalized()
            if abs(abs(float(n1.dot(n2))) - 1.0) > 1.5e-2:
                continue

            dist = abs(float((f2.center() - c1).dot(n1)))
            if not (0.5 <= dist <= 30.0):
                continue
            # Cele două fețe trebuie să fie fețele extreme ale solidului pe direcția n1
            if dist < 0.85 * span_n or dist > 1.05 * span_n:
                continue

            # Verificare de volum: arie * grosime trebuie să corespundă cu volumul solidului (elimină L-uri, motoare, canturi)
            vol_ratio = (0.5 * (a1 + a2) * dist) / solid_vol
            if not (0.72 <= vol_ratio <= 1.35):
                continue

            # Aliniem baza 2D pe față și verificăm că ambele dimensiuni în plan sunt > grosime (respinge canturile!)
            x_dir, y_dir, w_in, h_in = _align_in_plane_basis(f1, c1, n1)
            if min(w_in, h_in) < dist * 1.15 or max(w_in, h_in) < dist * 2.0:
                continue

            score = a1 / max(dist, 0.5)
            if score > best_score:
                best_score = score
                best = (f1, f2, dist, n1, x_dir, y_dir)
                break

    if best is None:
        return None

    f1, f2, thickness, n1, x_dir, y_dir = best
    origin = f1.center()
    cut_dir = n1 if float((f2.center() - origin).dot(n1)) > 0 else -n1

    outer = _wire_to_polygon_2d(f1.outer_wire(), origin, x_dir, y_dir)
    if outer is None or outer.area < 100.0:
        return None

    holes: list[HoleGeometry] = []
    for w in f1.inner_wires():
        hp = _wire_to_polygon_2d(w, origin, x_dir, y_dir)
        if hp is not None and outer.contains(hp.representative_point()):
            c = hp.centroid
            r_eq = float(np.sqrt(hp.area / np.pi))
            holes.append(HoleGeometry(id=len(holes), cx=c.x, cy=c.y, radius_eq=r_eq, polygon=hp))

    plate = Plate2D(
        id=str(uuid.uuid4()),
        name=name,
        outer=outer,
        holes=holes,
        thickness_mm=round(thickness, 2),
    )
    ctx = StepPlateContext(
        solid=solid,
        origin=origin,
        x_dir=x_dir,
        y_dir=y_dir,
        cut_dir=cut_dir,
        thickness_mm=thickness,
        assembly_id=assembly_id,
        solid_index=solid_index,
    )
    return plate, ctx


def load_step_bytes(
    data: bytes, filename: str, name_filter: str = ""
) -> tuple[list[tuple[Plate2D, StepPlateContext]], StepAssemblyContext]:
    """Încarcă un fișier STEP (piesă sau ansamblu) și extrage toate plăcile plane potrivite filtrului."""
    _require_step()
    suffix = Path(filename).suffix.lower() or ".step"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
        tmp.write(data)
        tmp.flush()
        root = import_step(tmp.name)

    all_solids = _iter_named_solids(root, parent_name=Path(filename).stem)
    if not all_solids:
        raise ValueError("No 3D solids found in the STEP file.")

    asm_id = str(uuid.uuid4())
    flt = name_filter.strip().lower()
    extracted: list[tuple[Plate2D, StepPlateContext]] = []
    seen_names: dict[str, int] = {}

    for idx, (raw_name, solid) in enumerate(all_solids):
        if flt and flt not in raw_name.lower():
            continue
        res = _extract_plate_from_solid(solid, raw_name, asm_id, idx)
        if res is None:
            continue
        plate, ctx = res
        seen_names[plate.name] = seen_names.get(plate.name, 0) + 1
        if seen_names[plate.name] > 1:
            plate.name = f"{plate.name}_{seen_names[plate.name]}"
        extracted.append((plate, ctx))

    if not extracted:
        hint = f" matching '{name_filter}'" if flt else ""
        raise ValueError(f"No flat plates detected in STEP file{hint} ({len(all_solids)} solids scanned).")

    asm_ctx = StepAssemblyContext(
        id=asm_id,
        filename=Path(filename).stem,
        all_solids=all_solids,
        plate_ids=[p.id for p, _ in extracted],
    )
    return extracted, asm_ctx


def cut_pockets_on_solid(ctx: StepPlateContext, pockets: list[Polygon]) -> Any:
    """Taie buzunarele 2D prin placa 3D originală (boolean cut) și returnează noul Solid."""
    _require_step()
    if not pockets:
        return ctx.solid

    cut_vec = ctx.cut_dir * (ctx.thickness_mm + 2.0)
    cutters = []
    for poly in pockets:
        coords = list(poly.exterior.coords)
        if len(coords) >= 3 and coords[0] == coords[-1]:
            coords = coords[:-1]
        if len(coords) < 3:
            continue
        pts_3d = [
            ctx.origin + ctx.x_dir * float(u) + ctx.y_dir * float(v) - ctx.cut_dir * 1.0 for u, v in coords
        ]
        edges = [Edge.make_line(pts_3d[i], pts_3d[(i + 1) % len(pts_3d)]) for i in range(len(pts_3d))]
        face = Face(Wire(edges))
        cutters.append(Solid.extrude(face, cut_vec))

    if not cutters:
        return ctx.solid

    cut_tool = Compound(children=cutters)
    return ctx.solid - cut_tool


def export_step_bytes(shape: Any) -> bytes:
    _require_step()
    with tempfile.NamedTemporaryFile(suffix=".step", delete=True) as tmp:
        export_step(shape, tmp.name)
        return Path(tmp.name).read_bytes()


def export_pocketed_plate_step(ctx: StepPlateContext, pockets: list[Polygon]) -> bytes:
    pocketed = cut_pockets_on_solid(ctx, pockets)
    return export_step_bytes(pocketed)


def export_pocketed_assembly_step(
    asm: StepAssemblyContext,
    replacements: dict[int, Any],
) -> bytes:
    """Reconstruiește ansamblul STEP înlocuind plăcile optimizate și păstrând restul pieselor."""
    _require_step()
    children = []
    for idx, (name, orig_solid) in enumerate(asm.all_solids):
        part = replacements.get(idx, orig_solid)
        part.label = name
        children.append(part)
    comp = Compound(children=children, label=f"{asm.filename}_pocketed")
    return export_step_bytes(comp)
