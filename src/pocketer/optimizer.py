from __future__ import annotations

import time

import contourpy
import numpy as np
from scipy.ndimage import convolve, gaussian_filter, label
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from shapely import contains_xy, prepare
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.ops import unary_union

from pocketer.geometry import geom_to_svg_path
from pocketer.models import OptimizationResult, OptimizeRequest, Plate2D

QUALITY_MAX_CELLS = {"fast": 100, "balanced": 140, "fine": 190}


def _q4_stiffness(nu: float = 0.33) -> np.ndarray:
    """Matricea de rigiditate 8x8 Q4 (plane stress, E=1) prin cuadratură Gauss 2x2."""
    d_mat = (1.0 / (1.0 - nu**2)) * np.array(
        [[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, (1.0 - nu) / 2.0]]
    )
    gp = 1.0 / np.sqrt(3.0)
    ke = np.zeros((8, 8), dtype=np.float64)
    for xi in (-gp, gp):
        for eta in (-gp, gp):
            dn_dx = 0.5 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
            dn_dy = 0.5 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
            b_mat = np.zeros((3, 8), dtype=np.float64)
            for i in range(4):
                b_mat[0, 2 * i] = dn_dx[i]
                b_mat[1, 2 * i + 1] = dn_dy[i]
                b_mat[2, 2 * i] = dn_dy[i]
                b_mat[2, 2 * i + 1] = dn_dx[i]
            ke += (b_mat.T @ d_mat @ b_mat) * 0.25
    return ke


def _build_regions(plate: Plate2D, req: OptimizeRequest) -> tuple[Polygon, Polygon, Polygon]:
    cfg_by_id = {c.id: c for c in req.holes}
    holes_union = unary_union([h.polygon for h in plate.holes]) if plate.holes else Polygon()
    plate_shape = plate.outer.difference(holes_union)

    outer_wall = plate.outer.difference(plate.outer.buffer(-req.wall_margin_mm))
    boss_geoms = []
    for h in plate.holes:
        cfg = cfg_by_id.get(h.id)
        if cfg and cfg.role == "ignore":
            continue
        margin = cfg.margin_mm if (cfg and cfg.margin_mm is not None) else req.default_hole_margin_mm
        if margin > 0:
            boss_geoms.append(h.polygon.buffer(margin))

    keepout_geom = unary_union([outer_wall, *boss_geoms]).intersection(plate_shape)
    design_geom = plate_shape.difference(keepout_geom)
    return plate_shape, keepout_geom, design_geom


def _ring_nodes(hole, nx_grid, ny_grid, used_nodes: np.ndarray, res: float) -> np.ndarray:
    mask = contains_xy(hole.polygon.buffer(1.45 * res), nx_grid, ny_grid).ravel() & used_nodes
    nodes = np.flatnonzero(mask)
    if len(nodes) >= 2:
        return nodes
    act = np.flatnonzero(used_nodes)
    d2 = (nx_grid.ravel()[act] - hole.cx) ** 2 + (ny_grid.ravel()[act] - hole.cy) ** 2
    return act[np.argsort(d2)[: min(4, len(act))]]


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


def _extract_cnc_pockets(
    x_phys: np.ndarray,
    active_design: np.ndarray,
    design_geom: Polygon,
    cx: np.ndarray,
    cy: np.ndarray,
    res: float,
    void_frac: float,
    endmill_d: float,
    style: str,
) -> list[Polygon]:
    """Extrage buzunare netede prin Marching Squares și aplică rotunjire CNC."""
    z = np.ones_like(x_phys, dtype=np.float64)
    z[active_design] = x_phys[active_design]
    z_pad = np.pad(z, 1, mode="constant", constant_values=1.0)
    cx_pad = np.concatenate([[cx[0] - res], cx, [cx[-1] + res]])
    cy_pad = np.concatenate([[cy[0] - res], cy, [cy[-1] + res]])

    sigma = 1.35 if style == "organic" else 1.1
    z_smooth = gaussian_filter(z_pad, sigma=sigma)

    # Compensăm ușor pragul pentru materialul readăugat în colțurile rotunjite
    q = float(np.clip(void_frac + 0.04, 0.05, 0.96))
    thr = float(np.clip(np.quantile(z_smooth[1:-1, 1:-1][active_design], q), 0.15, 0.85))

    cg = contourpy.contour_generator(
        x=cx_pad, y=cy_pad, z=z_smooth, fill_type=contourpy.FillType.OuterOffset
    )
    polys_pts, polys_offsets = cg.filled(-1.0, thr)

    raw_polys: list[Polygon] = []
    for pts, offsets in zip(polys_pts, polys_offsets):
        ext = pts[offsets[0] : offsets[1]]
        if len(ext) < 4:
            continue
        interiors = [
            pts[offsets[k] : offsets[k + 1]]
            for k in range(1, len(offsets) - 1)
            if (offsets[k + 1] - offsets[k]) >= 4
        ]
        raw_polys.extend(_extract_polygons(Polygon(ext, interiors).buffer(0)))

    if not raw_polys:
        return []

    raw_void = unary_union(raw_polys).intersection(design_geom)
    r_tool = endmill_d / 2.0 + 0.35
    r_fillet = max(r_tool + 0.6, 2.5)

    if style == "polygonal":
        # 1. Curățăm proeminențele mici, apoi îndreptăm nervurile în segmente curate
        pre = raw_void.buffer(-r_tool, join_style="round", quad_segs=16).buffer(
            r_tool, join_style="round", quad_segs=16
        )
        simp_tol = max(1.8, res * 1.15)
        straight_polys = []
        for p in _extract_polygons(pre):
            straight_polys.extend(_extract_polygons(p.simplify(simp_tol, preserve_topology=True)))
        if not straight_polys:
            return []
        shaped = unary_union(straight_polys).intersection(design_geom)
        # 2. Rotunjim generos colțurile (aspect curat + frezare rapidă fără vibrații)
        cnc_void = shaped.buffer(-r_fillet, join_style="round", quad_segs=20).buffer(
            r_fillet, join_style="round", quad_segs=20
        )
    else:
        cnc_void = raw_void.buffer(-r_fillet, join_style="round", quad_segs=24).buffer(
            r_fillet, join_style="round", quad_segs=24
        )

    # Intersecție strictă cu design_geom + garanție finală de rază minimă pt freză
    cnc_void = cnc_void.intersection(design_geom)
    cnc_void = cnc_void.buffer(-r_tool, join_style="round", quad_segs=20).buffer(
        r_tool, join_style="round", quad_segs=20
    )

    min_pocket_area = max(np.pi * (r_fillet**2) * 2.2, 45.0)
    pockets: list[Polygon] = []
    for poly in _extract_polygons(cnc_void):
        if poly.area < min_pocket_area:
            continue
        valid_holes = [ring for ring in poly.interiors if Polygon(ring).area >= 25.0]
        clean = Polygon(poly.exterior, valid_holes).simplify(0.08, preserve_topology=True)
        for p in _extract_polygons(clean):
            if p.area >= min_pocket_area:
                pockets.append(p)
    return pockets


def optimize_plate(plate: Plate2D, req: OptimizeRequest) -> OptimizationResult:
    """Rulează optimizare topologică SIMP 2D (cu continuation + rigiditate globală) și extrage buzunare CNC."""
    t0 = time.perf_counter()
    cfg_by_id = {c.id: c for c in req.holes}

    fixed_holes = [h for h in plate.holes if cfg_by_id.get(h.id) and cfg_by_id[h.id].role == "fixed"]
    load_holes = [
        h for h in plate.holes
        if cfg_by_id.get(h.id) and cfg_by_id[h.id].role in ("load_omni", "load_dir")
    ]
    if not fixed_holes:
        raise ValueError("Selectează cel puțin o gaură cu rol 'Fixed'.")
    if not load_holes:
        raise ValueError("Selectează cel puțin o gaură cu rol 'Bearing / Load' sau 'Forță direcțională'.")

    plate_shape, keepout_geom, design_geom = _build_regions(plate, req)
    keepout_pct = 100.0 * keepout_geom.area / max(plate_shape.area, 1e-6)
    if keepout_pct >= req.target_mass_pct - 2.0:
        raise ValueError(
            f"Keep-out ({keepout_pct:.1f}%) este prea mare pentru masa țintă ({req.target_mass_pct:.0f}%). "
            "Scade marginile sau crește masa păstrată."
        )

    # 1. Grilă uniformă CENTRATĂ pe placă (garantează simetrie exactă)
    minx, miny, maxx, maxy = plate.outer.bounds
    w, h = maxx - minx, maxy - miny
    res = max(w, h) / QUALITY_MAX_CELLS[req.quality]
    nelx = max(12, int(np.ceil(w / res)))
    nely = max(12, int(np.ceil(h / res)))
    x0 = 0.5 * (minx + maxx) - 0.5 * nelx * res
    y0 = 0.5 * (miny + maxy) - 0.5 * nely * res

    cx = x0 + (np.arange(nelx) + 0.5) * res
    cy = y0 + (np.arange(nely) + 0.5) * res
    ex_grid, ey_grid = np.meshgrid(cx, cy)

    prepare(plate_shape)
    prepare(keepout_geom)
    in_plate = contains_xy(plate_shape, ex_grid, ey_grid)

    labeled, n_comp = label(in_plate)
    if n_comp > 1:
        sizes = np.bincount(labeled.ravel())[1:]
        in_plate = labeled == (int(np.argmax(sizes)) + 1)

    passive_solid = contains_xy(keepout_geom, ex_grid, ey_grid) & in_plate
    active_design = in_plate & ~passive_solid
    if not active_design.any():
        raise ValueError("Nu există zonă optimizabilă în afara keep-out-ului.")

    # 2. Conectivitate noduri Q4
    ey_idx, ex_idx = np.nonzero(in_plate)
    n_act = len(ey_idx)
    n0 = ey_idx * (nelx + 1) + ex_idx
    n1 = n0 + 1
    n2 = n0 + (nelx + 1) + 1
    n3 = n0 + (nelx + 1)
    edof_act = np.column_stack([2 * n0, 2 * n0 + 1, 2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1, 2 * n3, 2 * n3 + 1])

    ndof = 2 * (nelx + 1) * (nely + 1)
    used_dofs = np.unique(edof_act)
    used_nodes = np.zeros((nelx + 1) * (nely + 1), dtype=bool)
    used_nodes[used_dofs[0::2] // 2] = True

    nx_grid, ny_grid = np.meshgrid(x0 + np.arange(nelx + 1) * res, y0 + np.arange(nely + 1) * res)

    # 3. Condiții la limită (user load cases)
    fixed_list = []
    for hole in fixed_holes:
        nodes = _ring_nodes(hole, nx_grid, ny_grid, used_nodes, res)
        fixed_list.extend([2 * nodes, 2 * nodes + 1])
    fixed_dofs = np.unique(np.concatenate(fixed_list))
    free_dofs = np.setdiff1d(used_dofs, fixed_dofs, assume_unique=True)

    load_cols: list[np.ndarray] = []
    dir_col = np.zeros(ndof, dtype=np.float64)
    has_dir = False

    for hole in load_holes:
        cfg = cfg_by_id[hole.id]
        nodes = _ring_nodes(hole, nx_grid, ny_grid, used_nodes, res)
        f_per_node = cfg.force_n / max(len(nodes), 1)
        if cfg.role == "load_omni":
            for deg in (0.0, 45.0, 90.0, 135.0):
                col = np.zeros(ndof, dtype=np.float64)
                rad = np.deg2rad(deg)
                col[2 * nodes] = f_per_node * np.cos(rad)
                col[2 * nodes + 1] = f_per_node * np.sin(rad)
                load_cols.append(col)
        else:
            has_dir = True
            rad = np.deg2rad(cfg.angle_deg)
            dir_col[2 * nodes] += f_per_node * np.cos(rad)
            dir_col[2 * nodes + 1] += f_per_node * np.sin(rad)

    if has_dir:
        load_cols.append(dir_col)
    f_mat = np.column_stack(load_cols)
    f_free = f_mat[free_dofs, :]

    # 3b. Opțional: Rigiditate globală șasiu (încovoiere în 3 puncte + forfecare S, 100% simetric)
    frame_free = None
    f_frame_free = None
    if req.frame_stiffness and len(fixed_holes) >= 3:
        use_x = w >= h
        coords = np.array([hole.cx if use_x else hole.cy for hole in fixed_holes])
        span = float(coords.max() - coords.min())
        if span > 0.45 * max(w, h):
            tol = 0.15 * span
            end_a = [hole for hole, c in zip(fixed_holes, coords) if c <= coords.min() + tol]
            end_b = [hole for hole, c in zip(fixed_holes, coords) if c >= coords.max() - tol]
            end_ids = {hole.id for hole in end_a} | {hole.id for hole in end_b}
            mid_holes = [
                hole for hole in plate.holes
                if hole.id not in end_ids and (not cfg_by_id.get(hole.id) or cfg_by_id[hole.id].role != "ignore")
            ]
            if end_a and end_b and mid_holes:
                f_fix = []
                for hole in (*end_a, *end_b):
                    nodes = _ring_nodes(hole, nx_grid, ny_grid, used_nodes, res)
                    f_fix.extend([2 * nodes, 2 * nodes + 1])
                frame_fixed = np.unique(np.concatenate(f_fix))
                frame_free = np.setdiff1d(used_dofs, frame_fixed, assume_unique=True)

                col_bend = np.zeros(ndof, dtype=np.float64)
                col_shear = np.zeros(ndof, dtype=np.float64)
                mid_c = 0.5 * (coords.min() + coords.max())
                t_off = 1 if use_x else 0

                for hole in mid_holes:
                    nodes = _ring_nodes(hole, nx_grid, ny_grid, used_nodes, res)
                    wn = 1.0 / max(len(nodes), 1)
                    col_bend[2 * nodes + t_off] += wn
                    hc = hole.cx if use_x else hole.cy
                    if abs(hc - mid_c) > 0.05 * span:
                        col_shear[2 * nodes + t_off] += (1.0 if hc < mid_c else -1.0) * wn

                cols = [col_bend]
                if np.linalg.norm(col_shear) > 1e-6:
                    cols.append(col_shear)
                f_frame_free = np.column_stack(cols)[frame_free, :]

    # 4. Filtru de densitate
    r_cells = max(1.6, (req.min_rib_mm * 0.8) / res)
    rad = int(np.ceil(r_cells))
    yy, xx = np.mgrid[-rad : rad + 1, -rad : rad + 1]
    kernel = np.maximum(0.0, r_cells - np.sqrt(xx**2 + yy**2))
    kernel /= kernel.sum()

    hs = convolve(in_plate.astype(np.float64), kernel, mode="constant", cval=0.0)
    hs_safe = np.where(in_plate & (hs > 1e-9), hs, 1.0)

    def apply_filter(arr: np.ndarray) -> np.ndarray:
        out = convolve(arr * in_plate, kernel, mode="constant", cval=0.0) / hs_safe
        out[passive_solid] = 1.0
        out[~in_plate] = 0.0
        return out

    # 5. Bucla SIMP cu continuation (p: 1.5 -> 2.2 -> 3.0)
    ke = _q4_stiffness(nu=0.33)
    ik = np.repeat(edof_act, 8, axis=1).ravel()
    jk = np.tile(edof_act, (1, 8)).ravel()
    act_flat = ey_idx * nelx + ex_idx

    volfrac = float(np.clip(req.target_mass_pct / 100.0, passive_solid.sum() / in_plate.sum() + 0.03, 0.95))
    e_min = 1e-6

    x = np.zeros((nely, nelx), dtype=np.float64)
    x[active_design] = volfrac
    x[passive_solid] = 1.0
    x_phys = apply_filter(x)

    n_iters = 55
    it = 0
    for it in range(1, n_iters + 1):
        penal = 1.5 if it <= 12 else (2.2 if it <= 24 else 3.0)
        x_act = x_phys.ravel()[act_flat]
        e_act = e_min + (x_act**penal) * (1.0 - e_min)
        sk = (e_act[:, None, None] * ke[None, :, :]).ravel()
        k_mat = coo_matrix((sk, (ik, jk)), shape=(ndof, ndof)).tocsc()

        u_mat = np.zeros_like(f_mat)
        u_mat[free_dofs, :] = splu(k_mat[free_dofs, :][:, free_dofs]).solve(f_free)

        ce = np.zeros(n_act, dtype=np.float64)
        for lc in range(f_mat.shape[1]):
            ue = u_mat[edof_act, lc]
            ce += np.sum((ue @ ke) * ue, axis=1)

        if frame_free is not None and f_frame_free is not None:
            u_fr = np.zeros((ndof, f_frame_free.shape[1]), dtype=np.float64)
            u_fr[frame_free, :] = splu(k_mat[frame_free, :][:, frame_free]).solve(f_frame_free)
            ce_fr = np.zeros(n_act, dtype=np.float64)
            for lc in range(f_frame_free.shape[1]):
                ue = u_fr[edof_act, lc]
                ce_fr += np.sum((ue @ ke) * ue, axis=1)
            ce += (0.30 * float(ce.sum()) / max(float(ce_fr.sum()), 1e-12)) * ce_fr

        dc = np.zeros((nely, nelx), dtype=np.float64)
        dc.ravel()[act_flat] = -penal * (1.0 - e_min) * (x_act ** (penal - 1.0)) * ce

        dc_filt = convolve((dc / hs_safe) * active_design, kernel, mode="constant", cval=0.0)
        dv_filt = convolve((1.0 / hs_safe) * active_design, kernel, mode="constant", cval=0.0)

        l1, l2, move = 0.0, 1e9, 0.2
        x_new = x.copy()
        while (l2 - l1) / (l1 + l2 + 1e-12) > 1e-3:
            lmid = 0.5 * (l1 + l2)
            b_val = np.maximum(0.0, -dc_filt / np.maximum(lmid * dv_filt, 1e-12))
            cand = np.clip(x * np.sqrt(b_val), np.maximum(0.0, x - move), np.minimum(1.0, x + move))
            cand[passive_solid] = 1.0
            cand[~in_plate] = 0.0
            cand_phys = apply_filter(cand)
            if cand_phys[in_plate].mean() > volfrac:
                l1 = lmid
            else:
                l2 = lmid
            x_new = cand

        change = float(np.max(np.abs(x_new[active_design] - x[active_design])))
        x = x_new
        x_phys = apply_filter(x)
        if it >= 32 and change < 0.012:
            break

    # 6. Extragere buzunare netede + rotunjire CNC
    void_frac = 1.0 - (volfrac * in_plate.sum() - passive_solid.sum()) / max(active_design.sum(), 1)
    pockets = _extract_cnc_pockets(
        x_phys=x_phys,
        active_design=active_design,
        design_geom=design_geom,
        cx=cx,
        cy=cy,
        res=res,
        void_frac=void_frac,
        endmill_d=req.endmill_diameter_mm,
        style=req.pocket_style,
    )

    pockets_union = unary_union(pockets) if pockets else Polygon()
    final_mass_pct = 100.0 * (plate_shape.area - pockets_union.area) / max(plate_shape.area, 1e-6)
    elapsed = time.perf_counter() - t0

    return OptimizationResult(
        pockets=pockets,
        pockets_svg=geom_to_svg_path(pockets_union),
        final_mass_pct=round(final_mass_pct, 1),
        mass_saved_pct=round(100.0 - final_mass_pct, 1),
        iterations=it,
        elapsed_s=round(elapsed, 2),
        grid_shape=(nelx, nely),
    )
