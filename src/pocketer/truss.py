from __future__ import annotations

import numpy as np
from scipy.spatial import Delaunay
from shapely import prepare
from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Point, Polygon
from shapely.ops import nearest_points, unary_union

from pocketer.models import OptimizeRequest, Plate2D


def _extract_polygons(geom) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        out: list[Polygon] = []
        for sub in geom.geoms:
            out.extend(_extract_polygons(sub))
        return out
    return []


def _sample_ring_arclength(ring_coords, spacing: float) -> list[tuple[float, float]]:
    """Eșantionează conturul pe lungime de arc (fără aglomerare pe curbe) păstrând colțurile reale."""
    line = LineString(ring_coords)
    total_len = float(line.length)
    if total_len < 1e-3:
        return []

    step = min(2.0, max(0.75, spacing / 12.0))
    n_scan = max(24, int(np.ceil(total_len / step)))
    s_vals = np.linspace(0.0, total_len, n_scan, endpoint=False)
    win = min(3.5, total_len * 0.04)

    angles = np.zeros(n_scan, dtype=np.float64)
    for i, s in enumerate(s_vals):
        p_prev = line.interpolate((s - win) % total_len)
        p_cur = line.interpolate(s)
        p_next = line.interpolate((s + win) % total_len)
        v1 = np.array([p_cur.x - p_prev.x, p_cur.y - p_prev.y])
        v2 = np.array([p_next.x - p_cur.x, p_next.y - p_cur.y])
        n1, n2 = float(np.hypot(*v1)), float(np.hypot(*v2))
        if n1 > 1e-6 and n2 > 1e-6:
            cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
            angles[i] = float(np.degrees(np.arccos(cos_a)))

    min_sep = max(8.0, min(spacing * 0.35, 18.0))
    order = np.argsort(angles)[::-1]
    corner_s: list[float] = []
    for idx in order:
        if angles[idx] < 38.0:
            break
        s_cand = float(s_vals[idx])
        if all(min(abs(s_cand - cs), total_len - abs(s_cand - cs)) >= min_sep for cs in corner_s):
            corner_s.append(s_cand)

    corner_s.sort()
    out_s: list[float] = []
    if not corner_s:
        n_pts = max(6, int(round(total_len / spacing)))
        out_s = list(np.linspace(0.0, total_len, n_pts, endpoint=False))
    else:
        for k, s_start in enumerate(corner_s):
            s_end = corner_s[k + 1] if k + 1 < len(corner_s) else corner_s[0] + total_len
            span = s_end - s_start
            n_sub = max(1, int(round(span / spacing)))
            for j in range(n_sub):
                out_s.append((s_start + span * j / n_sub) % total_len)

    return [(float(p.x), float(p.y)) for p in (line.interpolate(s) for s in out_s)]


def _append_dedup(
    kept_xy: list[tuple[float, float]],
    kept_kind: list[str],
    candidates: list[tuple[float, float]],
    kind: str,
    min_dist: float,
) -> None:
    min_d2 = min_dist**2
    for x, y in candidates:
        if all((x - kx) ** 2 + (y - ky) ** 2 >= min_d2 for kx, ky in kept_xy):
            kept_xy.append((x, y))
            kept_kind.append(kind)


def _sample_edge_stress(
    p1: np.ndarray,
    p2: np.ndarray,
    vm_grid: np.ndarray,
    in_plate: np.ndarray,
    x0: float,
    y0: float,
    res: float,
) -> float:
    nely, nelx = vm_grid.shape
    ts = np.linspace(0.1, 0.9, 9)
    xs = p1[0] + ts * (p2[0] - p1[0])
    ys = p1[1] + ts * (p2[1] - p1[1])
    ix = np.clip(np.floor((xs - x0) / res).astype(int), 0, nelx - 1)
    iy = np.clip(np.floor((ys - y0) / res).astype(int), 0, nely - 1)
    valid = in_plate[iy, ix]
    if not valid.any():
        return 0.0
    return float(np.percentile(vm_grid[iy[valid], ix[valid]], 75.0))


def _trim_pocket_tails(
    poly: Polygon, clean_design: Polygon, endmill_d: float, r_fillet: float
) -> list[Polygon]:
    """Elimină cozile înguste ('cioturile') care ies din buzunare mari în zone strâmte."""
    r_tail = endmill_d * 0.88
    core = poly.buffer(-r_tail)
    if core.is_empty:
        return [poly]
    rebuilt = poly.intersection(core.buffer(r_tail + 0.35, join_style="round", quad_segs=16))
    rebuilt = rebuilt.buffer(-r_fillet, join_style="round", quad_segs=16).buffer(
        r_fillet, join_style="round", quad_segs=16
    )
    rebuilt = rebuilt.intersection(clean_design)
    return _extract_polygons(rebuilt)


def _filter_cnc_pockets(
    raw_void,
    clean_design: Polygon,
    endmill_d: float,
    min_rib_mm: float,
) -> list[Polygon]:
    """Rotunjește colțurile, elimină cioturile și garantează cel puțin min_rib_mm între buzunare."""
    r_fillet = endmill_d / 2.0 + 0.35
    min_inscribed_r = endmill_d * 0.62
    min_pocket_area = max(np.pi * (endmill_d * 1.15) ** 2, 52.0)

    cnc_void = raw_void.buffer(-r_fillet, join_style="round", quad_segs=16).buffer(
        r_fillet, join_style="round", quad_segs=16
    )
    cnc_void = cnc_void.intersection(clean_design)

    candidates: list[Polygon] = []
    for raw_p in _extract_polygons(cnc_void):
        if raw_p.area < min_pocket_area or raw_p.buffer(-min_inscribed_r).is_empty:
            continue
        for p in _trim_pocket_tails(raw_p, clean_design, endmill_d, r_fillet):
            if p.area >= min_pocket_area and not p.buffer(-min_inscribed_r).is_empty:
                candidates.append(p)
    candidates.sort(key=lambda g: g.area, reverse=True)

    kept: list[Polygon] = []
    min_web = max(min_rib_mm * 0.92, 2.5)

    for poly in candidates:
        cur = poly
        close_neighbors = [k for k in kept if k.distance(cur) < min_web]
        if close_neighbors:
            guard = unary_union(
                [k.buffer(min_web, join_style="round", quad_segs=10) for k in close_neighbors]
            )
            trimmed = cur.difference(guard)
            trimmed = trimmed.buffer(-r_fillet, join_style="round", quad_segs=16).buffer(
                r_fillet, join_style="round", quad_segs=16
            )
            trimmed = trimmed.intersection(clean_design)
            sub_polys = [
                p
                for p in _extract_polygons(trimmed)
                if p.area >= min_pocket_area and not p.buffer(-min_inscribed_r).is_empty
            ]
            if not sub_polys:
                continue
            sub_polys.sort(key=lambda g: g.area, reverse=True)
            cur = sub_polys[0]

        valid_holes = [ring for ring in cur.interiors if Polygon(ring).area >= 25.0]
        clean = Polygon(cur.exterior, valid_holes).simplify(0.015, preserve_topology=True)
        for p in _extract_polygons(clean):
            if p.area >= min_pocket_area and not p.buffer(-min_inscribed_r).is_empty:
                kept.append(p)
    return kept


def _max_angular_gap(node_idx: int, eis: list[int], edges, all_pts: np.ndarray) -> float:
    if len(eis) <= 1:
        return 2.0 * np.pi
    p0 = all_pts[node_idx]
    angs = []
    for ei in eis:
        u, v = edges[ei][0], edges[ei][1]
        other = all_pts[v if u == node_idx else u]
        angs.append(float(np.arctan2(other[1] - p0[1], other[0] - p0[0])))
    angs.sort()
    gaps = [angs[i + 1] - angs[i] for i in range(len(angs) - 1)] + [(angs[0] + 2.0 * np.pi) - angs[-1]]
    return float(max(gaps))


def _prune_hub_spokes_and_small_pairs(
    tri: Delaunay,
    all_pts: np.ndarray,
    node_kinds: list[str],
    edges: list[tuple[int, int, LineString, float]],
    s_norm: np.ndarray,
    mandatory_edge_idxs: set[int],
    clean_design: Polygon,
    cell: float,
) -> list[int]:
    """Echilibru între triangulare rigidă și buzunare curate: taie stelele la 4–5 nervuri și unește doar perechile mici reci."""
    vis_lens = np.array(
        [float(seg.intersection(clean_design).length) for _, _, seg, _ in edges],
        dtype=np.float64,
    )
    is_vis = vis_lens >= 2.0

    active = np.ones(len(edges), dtype=bool)
    vis_inc: dict[int, list[int]] = {}
    all_inc: dict[int, list[int]] = {}
    for ei, (u, v, _, _) in enumerate(edges):
        all_inc.setdefault(u, []).append(ei)
        all_inc.setdefault(v, []).append(ei)
        if is_vis[ei]:
            vis_inc.setdefault(u, []).append(ei)
            vis_inc.setdefault(v, []).append(ei)

    def can_drop_edge(ei: int) -> bool:
        if ei in mandatory_edge_idxs or not active[ei]:
            return False
        u, v = edges[ei][0], edges[ei][1]
        if node_kinds[u] == "load" and node_kinds[v] == "load":
            return False
        for node_idx in (u, v):
            kind = node_kinds[node_idx]
            if kind not in ("load", "mount_inner"):
                continue
            rem_all = [k for k in all_inc.get(node_idx, ()) if active[k] and k != ei]
            rem_vis = [k for k in vis_inc.get(node_idx, ()) if active[k] and k != ei]
            if kind == "load":
                if len(rem_vis) < 4 or _max_angular_gap(node_idx, rem_all, edges, all_pts) > np.deg2rad(
                    175.0
                ):
                    return False
            else:
                if len(rem_all) < 4 or _max_angular_gap(node_idx, rem_all, edges, all_pts) > np.deg2rad(
                    185.0
                ):
                    return False
        return True

    # Pasul 1: Limitare la 4–5 nervuri echilibrate (cruce/X) doar pe „stelele” adevărate (>=6 spițe vizibile)
    hubs = [(len(eis), u) for u, eis in vis_inc.items() if node_kinds[u] == "mount_inner" and len(eis) >= 6]
    hubs.sort(reverse=True)

    for _, u in hubs:
        cur_eis = [ei for ei in vis_inc[u] if active[ei]]
        if len(cur_eis) <= 4:
            continue

        p0 = all_pts[u]
        angs: dict[int, float] = {}
        for ei in cur_eis:
            eu, ev = edges[ei][0], edges[ei][1]
            other = ev if eu == u else eu
            angs[ei] = float(np.arctan2(all_pts[other][1] - p0[1], all_pts[other][0] - p0[0]))

        keep: list[int] = [
            ei
            for ei in cur_eis
            if ei in mandatory_edge_idxs
            or float(s_norm[ei]) >= 0.36
            or (
                node_kinds[edges[ei][1] if edges[ei][0] == u else edges[ei][0]]
                in ("load", "perim", "mount_wall")
                and float(s_norm[ei]) >= 0.22
            )
        ]
        if not keep:
            keep.append(max(cur_eis, key=lambda idx: float(s_norm[idx])))

        target_spokes = 5 if len(cur_eis) >= 9 else 4
        while len(keep) < target_spokes:
            best_ei = None
            best_val = -1.0
            for ei in cur_eis:
                if ei in keep:
                    continue
                min_sep = min(abs((angs[ei] - angs[c] + np.pi) % (2.0 * np.pi) - np.pi) for c in keep)
                val = (min_sep / np.pi) * 0.72 + float(s_norm[ei]) * 0.28
                if val > best_val:
                    best_val = val
                    best_ei = ei
            if best_ei is None:
                break
            keep.append(best_ei)

        keep_set = set(keep)
        droppable = sorted(
            [ei for ei in cur_eis if ei not in keep_set],
            key=lambda idx: float(s_norm[idx]),
        )
        for ei in droppable:
            if can_drop_edge(ei):
                active[ei] = False

    # Pasul 2: Unire 2-în-1 strict pe perechile de triunghiuri mici reci (păstrează rigiditatea globală)
    edge_map = {(u, v): ei for ei, (u, v, _, _) in enumerate(edges)}
    tri_vis_areas: list[float] = []
    edge_tris: dict[int, list[int]] = {}

    for a, b, c in tri.simplices:
        pairs = (
            (int(min(a, b)), int(max(a, b))),
            (int(min(b, c)), int(max(b, c))),
            (int(min(c, a)), int(max(c, a))),
        )
        if not all(pair in edge_map and active[edge_map[pair]] for pair in pairs):
            continue
        tri_poly = Polygon([all_pts[a], all_pts[b], all_pts[c]])
        vis_area = float(tri_poly.intersection(clean_design).area)
        if vis_area < 20.0:
            continue
        t_id = len(tri_vis_areas)
        tri_vis_areas.append(vis_area)
        for pair in pairs:
            edge_tris.setdefault(edge_map[pair], []).append(t_id)

    eq_tri_area = 0.4330127 * (cell**2)
    small_lim = 0.32 * eq_tri_area
    max_pair_area = 0.85 * eq_tri_area

    pair_cands: list[tuple[float, int, int, int]] = []
    for ei, adj in edge_tris.items():
        if not active[ei] or not is_vis[ei] or len(adj) != 2:
            continue
        if float(s_norm[ei]) >= 0.28:
            continue
        t1, t2 = adj[0], adj[1]
        a1, a2 = tri_vis_areas[t1], tri_vis_areas[t2]
        if min(a1, a2) > small_lim or (a1 + a2) > max_pair_area:
            continue
        pair_cands.append((min(a1, a2) / max(eq_tri_area, 1.0) + 0.6 * float(s_norm[ei]), ei, t1, t2))

    pair_cands.sort(key=lambda item: item[0])
    merged_tris: set[int] = set()
    for _, ei, t1, t2 in pair_cands:
        if t1 in merged_tris or t2 in merged_tris:
            continue
        if can_drop_edge(ei):
            active[ei] = False
            merged_tris.add(t1)
            merged_tris.add(t2)

    return [ei for ei in range(len(edges)) if active[ei]]


def generate_adaptive_truss_pockets(
    plate: Plate2D,
    req: OptimizeRequest,
    plate_shape: Polygon,
    keepout_geom: Polygon,
    design_geom: Polygon,
    vm_grid: np.ndarray,
    in_plate: np.ndarray,
    x0: float,
    y0: float,
    res: float,
) -> tuple[list[Polygon], list[tuple[np.ndarray, np.ndarray, float]]]:
    """Adaptive Truss ghidat de FEA: limitează spițele pe șuruburile interioare și unește perechile mici reci."""
    minx, miny, maxx, maxy = plate.outer.bounds
    plate_min_dim = min(maxx - minx, maxy - miny)
    cell = min(req.cell_size_mm, max(22.0, plate_min_dim * 0.95))
    cfg_by_id = {c.id: c for c in req.holes}

    r_pre = req.endmill_diameter_mm * 0.65
    clean_design = (
        design_geom.buffer(-r_pre, join_style="round", quad_segs=16)
        .buffer(r_pre, join_style="round", quad_segs=16)
        .intersection(design_geom)
    )
    if clean_design.is_empty:
        clean_design = design_geom

    outer_wall = plate.outer.difference(plate.outer.buffer(-req.wall_margin_mm))
    prepare(outer_wall)
    inner_outer = plate.outer.buffer(-req.wall_margin_mm)
    outer_boundary = plate.outer.exterior

    load_holes = []
    inner_mount_holes = []
    wall_mount_holes = []
    large_holes = []

    for h in plate.holes:
        cfg = cfg_by_id.get(h.id)
        if cfg and cfg.role == "ignore":
            continue
        if h.radius_eq > 9.5:
            large_holes.append(h)
            continue
        if cfg and cfg.role in ("load_omni", "load_dir"):
            load_holes.append(h)
            continue
        margin = cfg.margin_mm if (cfg and cfg.margin_mm is not None) else req.default_hole_margin_mm
        if outer_wall.intersects(h.polygon.buffer(margin + 1.5)):
            wall_mount_holes.append(h)
        else:
            inner_mount_holes.append(h)

    kept_xy: list[tuple[float, float]] = []
    kept_kind: list[str] = []

    _append_dedup(kept_xy, kept_kind, [(h.cx, h.cy) for h in load_holes], "load", min_dist=6.0)
    _append_dedup(kept_xy, kept_kind, [(h.cx, h.cy) for h in inner_mount_holes], "mount_inner", min_dist=9.0)
    _append_dedup(kept_xy, kept_kind, [(h.cx, h.cy) for h in wall_mount_holes], "mount_wall", min_dist=10.0)

    large_union = unary_union([h.polygon for h in large_holes]) if large_holes else None
    if large_union is not None:
        prepare(large_union)
    outer_cov = plate.outer.buffer(1.0)
    prepare(outer_cov)

    wall_tie_dist = max(30.0, cell * 0.68)
    wall_tie_pairs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for h in (*load_holes, *inner_mount_holes):
        pt = Point(h.cx, h.cy)
        d_wall = float(outer_boundary.distance(pt))
        if req.wall_margin_mm + 2.0 <= d_wall <= wall_tie_dist:
            _, p_wall = nearest_points(pt, outer_boundary)
            tie_seg = LineString([(h.cx, h.cy), (float(p_wall.x), float(p_wall.y))])
            if tie_seg.length >= 2.0 and outer_cov.covers(tie_seg):
                if large_union is None or not large_union.intersects(tie_seg):
                    wall_tie_pairs.append(((h.cx, h.cy), (float(p_wall.x), float(p_wall.y))))

    ring_candidates: list[tuple[float, float]] = []
    for h in large_holes:
        cfg = cfg_by_id.get(h.id)
        margin = cfg.margin_mm if (cfg and cfg.margin_mm is not None) else req.default_hole_margin_mm
        ring_r = h.radius_eq + margin
        n_ring = max(6, int(np.ceil(2.0 * np.pi * ring_r / max(cell * 0.85, 22.0))))
        for k in range(n_ring):
            ang = 2.0 * np.pi * k / n_ring
            ring_candidates.append((h.cx + ring_r * np.cos(ang), h.cy + ring_r * np.sin(ang)))
    _append_dedup(kept_xy, kept_kind, ring_candidates, "ring", min_dist=max(14.0, cell * 0.35))

    tie_wall_pts = [pw for _, pw in wall_tie_pairs]
    _append_dedup(kept_xy, kept_kind, tie_wall_pts, "perim", min_dist=8.0)

    perim_candidates: list[tuple[float, float]] = []
    for poly in _extract_polygons(inner_outer):
        perim_candidates.extend(_sample_ring_arclength(poly.exterior.coords, spacing=cell))
    _append_dedup(kept_xy, kept_kind, perim_candidates, "perim", min_dist=max(12.0, min(cell * 0.38, 20.0)))

    base_pts = np.array(kept_xy, dtype=np.float64) if kept_xy else np.empty((0, 2), dtype=np.float64)

    cx_mid, cy_mid = 0.5 * (minx + maxx), 0.5 * (miny + maxy)
    dy = cell * np.sqrt(3.0) / 2.0
    n_rows = int(np.ceil((maxy - miny) / dy)) + 2
    n_cols = int(np.ceil((maxx - minx) / cell)) + 2

    safe_interior = clean_design.buffer(-max(cell * 1.15, 55.0))
    prepare(safe_interior)
    interior_pts: list[tuple[float, float]] = []
    min_sep2 = (max(cell * 1.25, 60.0)) ** 2

    if not safe_interior.is_empty:
        for r_i in range(-n_rows // 2, n_rows // 2 + 1):
            y = cy_mid + r_i * dy
            x_shift = (0.5 * cell) if (r_i % 2 != 0) else 0.0
            for c_i in range(-n_cols // 2, n_cols // 2 + 1):
                x = cx_mid + c_i * cell + x_shift
                if not safe_interior.contains(Point(x, y)):
                    continue
                if len(base_pts) > 0:
                    d2 = np.min((base_pts[:, 0] - x) ** 2 + (base_pts[:, 1] - y) ** 2)
                    if d2 < min_sep2:
                        continue
                interior_pts.append((x, y))

    if interior_pts:
        all_pts = np.vstack([base_pts, np.array(interior_pts, dtype=np.float64)])
        node_kinds = [*kept_kind, *(["interior"] * len(interior_pts))]
    else:
        all_pts = base_pts
        node_kinds = kept_kind

    if len(all_pts) < 4:
        return [], []

    tri = Delaunay(all_pts)
    edge_set: set[tuple[int, int]] = set()
    for a, b, c in tri.simplices:
        for u, v in ((a, b), (b, c), (c, a)):
            edge_set.add((int(min(u, v)), int(max(u, v))))

    mandatory_pairs: set[tuple[int, int]] = set()
    for ph, pw in wall_tie_pairs:
        u = int(np.argmin((all_pts[:, 0] - ph[0]) ** 2 + (all_pts[:, 1] - ph[1]) ** 2))
        v = int(np.argmin((all_pts[:, 0] - pw[0]) ** 2 + (all_pts[:, 1] - pw[1]) ** 2))
        if u != v:
            pair = (min(u, v), max(u, v))
            edge_set.add(pair)
            mandatory_pairs.add(pair)

    sliver_lim = min(
        req.wall_margin_mm + req.min_rib_mm + 1.6 * req.endmill_diameter_mm,
        0.30 * plate_min_dim,
    )

    edges: list[tuple[int, int, LineString, float]] = []
    raw_stresses: list[float] = []
    mandatory_edge_idxs: set[int] = set()

    for u, v in edge_set:
        p1, p2 = all_pts[u], all_pts[v]
        seg = LineString([(p1[0], p1[1]), (p2[0], p2[1])])
        is_mandatory = (u, v) in mandatory_pairs
        if not is_mandatory:
            if seg.length < 1e-2 or seg.length > cell * 2.5:
                continue
            if not outer_cov.covers(seg):
                continue
            if large_union is not None and large_union.contains(seg.interpolate(0.5, normalized=True)):
                continue
            if node_kinds[u] != "load" and node_kinds[v] != "load":
                d_max = max(
                    outer_boundary.distance(Point(p1[0], p1[1])),
                    outer_boundary.distance(Point(p2[0], p2[1])),
                    outer_boundary.distance(seg.interpolate(0.5, normalized=True)),
                )
                if d_max < sliver_lim:
                    continue
        s = _sample_edge_stress(p1, p2, vm_grid, in_plate, x0, y0, res)
        ei = len(edges)
        edges.append((u, v, seg, s))
        raw_stresses.append(s)
        if is_mandatory:
            mandatory_edge_idxs.add(ei)

    if not edges:
        return [], []

    s_arr = np.array(raw_stresses, dtype=np.float64)
    s_hi = max(float(np.percentile(s_arr, 95.0)), float(s_arr.max()), 1e-12)
    s_norm = np.clip(s_arr / s_hi, 0.0, 1.0)

    clean_edge_idxs = _prune_hub_spokes_and_small_pairs(
        tri=tri,
        all_pts=all_pts,
        node_kinds=node_kinds,
        edges=edges,
        s_norm=s_norm,
        mandatory_edge_idxs=mandatory_edge_idxs,
        clean_design=clean_design,
        cell=cell,
    )
    all_edge_idxs = list(range(len(edges)))

    rib_mult = 3.0 if req.target_mass_pct < 70.0 else 5.5
    max_rib = min(req.min_rib_mm * rib_mult, cell * 0.65)
    target_area = (req.target_mass_pct / 100.0) * plate_shape.area

    def build_pockets(
        beta: float,
        active_idxs: list[int],
    ) -> tuple[list[Polygon], float, list[tuple[np.ndarray, np.ndarray, float]]]:
        rib_specs: list[tuple[np.ndarray, np.ndarray, float]] = []
        rib_geoms = []
        for ei in active_idxs:
            _, _, seg, _ = edges[ei]
            sn = float(s_norm[ei])
            w_rib = float(min(max_rib, req.min_rib_mm + beta * (0.25 + 0.75 * (sn**0.75))))
            c0, c1 = seg.coords[0], seg.coords[-1]
            rib_specs.append((np.array(c0, dtype=np.float64), np.array(c1, dtype=np.float64), w_rib))
            rib_geoms.append(seg.buffer(0.5 * w_rib, cap_style="round", quad_segs=8))

        ribs = unary_union(rib_geoms) if rib_geoms else Polygon()
        pockets = _filter_cnc_pockets(
            clean_design.difference(ribs),
            clean_design,
            req.endmill_diameter_mm,
            req.min_rib_mm,
        )
        kept_area = plate_shape.area - sum(p.area for p in pockets)
        return pockets, kept_area, rib_specs

    active = all_edge_idxs if req.target_mass_pct >= 65.0 else clean_edge_idxs
    best_pockets, best_area, best_ribs = build_pockets(0.0, active)

    if best_area < target_area:
        lo, hi = 0.0, max(0.0, (max_rib - req.min_rib_mm) * 1.6)
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            p_cand, a_cand, r_cand = build_pockets(mid, active)
            if abs(a_cand - target_area) < abs(best_area - target_area):
                best_pockets, best_area, best_ribs = p_cand, a_cand, r_cand
            if a_cand < target_area:
                lo = mid
            else:
                hi = mid

    return best_pockets, best_ribs


def generate_fea_isogrid_pockets(
    plate: Plate2D,
    req: OptimizeRequest,
    plate_shape: Polygon,
    design_geom: Polygon,
    vm_grid: np.ndarray,
    in_plate: np.ndarray,
    x0: float,
    y0: float,
    res: float,
) -> tuple[list[Polygon], list[tuple[np.ndarray, np.ndarray, float]]]:
    """Rețea isogrid echilaterală (0°, ±60°) cu grosimea nervurilor adaptată din stresul FEA."""
    s = req.cell_size_mm
    dy = s * np.sqrt(3.0) / 2.0
    minx, miny, maxx, maxy = plate.outer.bounds
    cx_mid, cy_mid = 0.5 * (minx + maxx), 0.5 * (miny + maxy)

    r_pre = req.endmill_diameter_mm * 0.65
    clean_design = (
        design_geom.buffer(-r_pre, join_style="round", quad_segs=16)
        .buffer(r_pre, join_style="round", quad_segs=16)
        .intersection(design_geom)
    )
    if clean_design.is_empty:
        clean_design = design_geom

    n_rows = int(np.ceil((maxy - miny) / dy)) + 4
    n_cols = int(np.ceil((maxx - minx) / s)) + 4
    r_min, r_max = -n_rows // 2, n_rows // 2 + 1
    c_min, c_max = -n_cols // 2, n_cols // 2 + 1

    def node_xy(r: int, c: int) -> np.ndarray:
        x_off = 0.5 * s if (r % 2 != 0) else 0.0
        return np.array([cx_mid + c * s + x_off, cy_mid + r * dy], dtype=np.float64)

    prepare(clean_design)
    edges: list[tuple[LineString, np.ndarray, np.ndarray, float]] = []
    raw_stresses: list[float] = []

    for r in range(r_min, r_max):
        for c in range(c_min, c_max):
            p1 = node_xy(r, c)
            neighbors = [(r, c + 1)]
            if r % 2 == 0:
                neighbors.extend([(r + 1, c - 1), (r + 1, c)])
            else:
                neighbors.extend([(r + 1, c), (r + 1, c + 1)])

            for nr, nc in neighbors:
                p2 = node_xy(nr, nc)
                seg = LineString([(p1[0], p1[1]), (p2[0], p2[1])])
                if not clean_design.intersects(seg):
                    continue
                stress = _sample_edge_stress(p1, p2, vm_grid, in_plate, x0, y0, res)
                edges.append((seg, p1, p2, stress))
                raw_stresses.append(stress)

    if not edges:
        return [], []

    s_arr = np.array(raw_stresses, dtype=np.float64)
    s_hi = max(float(np.percentile(s_arr, 95.0)), float(s_arr.max()), 1e-12)
    s_norm = np.clip(s_arr / s_hi, 0.0, 1.0)

    rib_mult = 2.8 if req.target_mass_pct < 70.0 else 5.0
    max_rib = min(req.min_rib_mm * rib_mult, s * 0.60)
    target_area = (req.target_mass_pct / 100.0) * plate_shape.area

    def build_pockets(
        beta: float,
    ) -> tuple[list[Polygon], float, list[tuple[np.ndarray, np.ndarray, float]]]:
        rib_specs: list[tuple[np.ndarray, np.ndarray, float]] = []
        rib_geoms = []
        for (seg, p1, p2, _), sn in zip(edges, s_norm):
            w_rib = float(min(max_rib, req.min_rib_mm + beta * (0.25 + 0.75 * (float(sn) ** 0.80))))
            rib_specs.append((p1, p2, w_rib))
            rib_geoms.append(seg.buffer(0.5 * w_rib, cap_style="round", quad_segs=8))

        ribs = unary_union(rib_geoms)
        pockets = _filter_cnc_pockets(
            clean_design.difference(ribs),
            clean_design,
            req.endmill_diameter_mm,
            req.min_rib_mm,
        )
        kept_area = plate_shape.area - sum(p.area for p in pockets)
        return pockets, kept_area, rib_specs

    best_pockets, best_area, best_ribs = build_pockets(0.0)
    if best_area < target_area:
        lo, hi = 0.0, max(0.0, (max_rib - req.min_rib_mm) * 1.6)
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            p_cand, a_cand, r_cand = build_pockets(mid)
            if abs(a_cand - target_area) < abs(best_area - target_area):
                best_pockets, best_area, best_ribs = p_cand, a_cand, r_cand
            if a_cand < target_area:
                lo = mid
            else:
                hi = mid

    return best_pockets, best_ribs
