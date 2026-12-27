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

from pocketer.fea import evaluate_plate_fea, q4_stiffness, render_stress_heatmap
from pocketer.geometry import geom_to_svg_path
from pocketer.materials import get_material
from pocketer.models import OptimizationResult, OptimizeRequest, Plate2D
from pocketer.truss import generate_adaptive_truss_pockets

QUALITY_MAX_CELLS = {"fast": 100, "balanced": 140, "fine": 190}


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


def _cell_material_fraction(geom, cx: np.ndarray, cy: np.ndarray, res: float) -> np.ndarray:
    prepare(geom)
    acc = np.zeros((len(cy), len(cx)), dtype=np.float64)
    for dy in (-res / 3.0, 0.0, res / 3.0):
        for dx in (-res / 3.0, 0.0, res / 3.0):
            gx, gy = np.meshgrid(cx + dx, cy + dy)
            acc += contains_xy(geom, gx, gy)
    return acc / 9.0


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
    organic: bool,
) -> list[Polygon]:
    z = np.ones_like(x_phys, dtype=np.float64)
    z[active_design] = x_phys[active_design]
    z_pad = np.pad(z, 1, mode="constant", constant_values=1.0)
    cx_pad = np.concatenate([[cx[0] - res], cx, [cx[-1] + res]])
    cy_pad = np.concatenate([[cy[0] - res], cy, [cy[-1] + res]])

    z_smooth = gaussian_filter(z_pad, sigma=1.35 if organic else 1.1)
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

    if not organic:
        pre = raw_void.buffer(-r_tool, join_style="round", quad_segs=16).buffer(
            r_tool, join_style="round", quad_segs=16
        )
        simp_tol = max(1.8, res * 1.15)
        straight_polys = [
            p2
            for p in _extract_polygons(pre)
            for p2 in _extract_polygons(p.simplify(simp_tol, preserve_topology=True))
        ]
        if not straight_polys:
            return []
        shaped = unary_union(straight_polys).intersection(design_geom)
        cnc_void = shaped.buffer(-r_fillet, join_style="round", quad_segs=20).buffer(
            r_fillet, join_style="round", quad_segs=20
        )
    else:
        cnc_void = raw_void.buffer(-r_fillet, join_style="round", quad_segs=24).buffer(
            r_fillet, join_style="round", quad_segs=24
        )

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


def _check_buckling(
    rib_specs: list[tuple[np.ndarray, np.ndarray, float]],
    vm_grid: np.ndarray,
    solid_mask: np.ndarray,
    x0: float,
    y0: float,
    res: float,
    thickness_mm: float,
    e_mpa: float,
    fallback_span_mm: float,
    fallback_rib_mm: float,
    peak_stress_mpa: float,
) -> tuple[float, int, str | None]:
    """Verificare flambaj Euler (în afara planului, K_eff = 0.7) pe nervuri."""
    nely, nelx = vm_grid.shape
    min_sf = 99.9
    risk_count = 0

    if rib_specs:
        ts = np.linspace(0.15, 0.85, 7)
        for p1, p2, w_rib in rib_specs:
            length = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
            if length < 12.0:
                continue
            xs = p1[0] + ts * (p2[0] - p1[0])
            ys = p1[1] + ts * (p2[1] - p1[1])
            ix = np.clip(np.floor((xs - x0) / res).astype(int), 0, nelx - 1)
            iy = np.clip(np.floor((ys - y0) / res).astype(int), 0, nely - 1)
            valid = solid_mask[iy, ix]
            if not valid.any():
                continue
            rib_mpa = float(np.percentile(vm_grid[iy[valid], ix[valid]], 75.0))
            d_min = min(w_rib, thickness_mm)
            sigma_cr = (np.pi**2 * e_mpa * (d_min**2)) / (12.0 * (0.7 * length) ** 2)
            sf = sigma_cr / max(rib_mpa, 0.1)
            min_sf = min(min_sf, sf)
            if sf < 2.0:
                risk_count += 1
    else:
        d_min = min(fallback_rib_mm, thickness_mm)
        sigma_cr = (np.pi**2 * e_mpa * (d_min**2)) / (12.0 * (0.7 * max(fallback_span_mm, 15.0)) ** 2)
        min_sf = sigma_cr / max(peak_stress_mpa, 0.1)
        if min_sf < 2.0:
            risk_count = 1

    min_sf = round(float(min(min_sf, 99.9)), 1)
    warning = None
    if min_sf < 2.0:
        warning = (
            f"Out-of-plane buckling risk (SF {min_sf}x on {risk_count} rib(s) at {thickness_mm:.1f} mm). "
            "Increase thickness, reduce Max Span, or use a stiffer material."
        )
    return min_sf, risk_count, warning


def optimize_plate(plate: Plate2D, req: OptimizeRequest) -> OptimizationResult:
    """Optimizează placa și calculează grame, MPa, Factor de Siguranță, deformare și flambaj."""
    t0 = time.perf_counter()
    mat = get_material(req.material_id)
    t_mm = req.thickness_mm
    cfg_by_id = {c.id: c for c in req.holes}

    fixed_holes = [h for h in plate.holes if cfg_by_id.get(h.id) and cfg_by_id[h.id].role == "fixed"]
    load_holes = [
        h for h in plate.holes
        if cfg_by_id.get(h.id) and cfg_by_id[h.id].role in ("load_omni", "load_dir")
    ]
    if not fixed_holes:
        raise ValueError("Assign at least one 'Fixed' mounting hole.")
    if not load_holes:
        raise ValueError("Assign at least one 'Bearing / Load' or 'Directional Load' hole.")

    plate_shape, keepout_geom, design_geom = _build_regions(plate, req)
    keepout_pct = 100.0 * keepout_geom.area / max(plate_shape.area, 1e-6)
    if keepout_pct >= req.target_mass_pct - 2.0:
        raise ValueError(
            f"Keep-out area ({keepout_pct:.1f}%) exceeds target mass ({req.target_mass_pct:.0f}%). "
            "Reduce margins or increase target mass."
        )

    # 1. Grilă uniformă centrată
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
        raise ValueError("No optimizable area outside keep-out zones.")

    # 2. Conectivitate Q4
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

    # 3b. Rigiditate globală șasiu
    frame_free, f_frame_mat = None, None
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
                frame_free = np.setdiff1d(used_dofs, np.unique(np.concatenate(f_fix)), assume_unique=True)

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
                cols = [col_bend] + ([col_shear] if np.linalg.norm(col_shear) > 1e-6 else [])
                f_frame_mat = np.column_stack(cols)

    ke = q4_stiffness(nu=mat.nu)
    ik = np.repeat(edof_act, 8, axis=1).ravel()
    jk = np.tile(edof_act, (1, 8)).ravel()
    act_flat = ey_idx * nelx + ex_idx
    e_min = 1e-6

    # 4. Generare buzunare (Adaptive Truss sau SIMP)
    rib_specs: list[tuple[np.ndarray, np.ndarray, float]] = []
    if req.strategy == "truss":
        _, vm_solid_act, _ = evaluate_plate_fea(
            np.ones(n_act, dtype=np.float64),
            ke, ik, jk, ndof, edof_act, free_dofs, f_mat,
            nu=mat.nu, e_mpa=mat.e_mpa, thickness_mm=t_mm, res_mm=res, compute_vm=True,
        )
        vm_solid_grid = np.zeros((nely, nelx), dtype=np.float64)
        if vm_solid_act is not None:
            vm_u = vm_solid_act / max(float(np.percentile(vm_solid_act, 95.0)), 1e-12)
            if frame_free is not None and f_frame_mat is not None:
                _, vm_fr_act, _ = evaluate_plate_fea(
                    np.ones(n_act, dtype=np.float64),
                    ke, ik, jk, ndof, edof_act, frame_free, f_frame_mat,
                    nu=mat.nu, e_mpa=mat.e_mpa, thickness_mm=t_mm, res_mm=res, compute_vm=True,
                )
                if vm_fr_act is not None:
                    vm_u = vm_u + 0.45 * (vm_fr_act / max(float(np.percentile(vm_fr_act, 95.0)), 1e-12))
            vm_solid_grid.ravel()[act_flat] = vm_u

        pockets, rib_specs = generate_adaptive_truss_pockets(
            plate=plate,
            req=req,
            plate_shape=plate_shape,
            keepout_geom=keepout_geom,
            design_geom=design_geom,
            vm_grid=vm_solid_grid,
            in_plate=in_plate,
            x0=x0,
            y0=y0,
            res=res,
        )
        it = 1
    else:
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

        volfrac = float(np.clip(req.target_mass_pct / 100.0, passive_solid.sum() / in_plate.sum() + 0.03, 0.95))
        x = np.zeros((nely, nelx), dtype=np.float64)
        x[active_design] = volfrac
        x[passive_solid] = 1.0
        x_phys = apply_filter(x)

        f_frame_free = f_frame_mat[frame_free, :] if (frame_free is not None and f_frame_mat is not None) else None
        it = 0
        for it in range(1, 56):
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
                if apply_filter(cand)[in_plate].mean() > volfrac:
                    l1 = lmid
                else:
                    l2 = lmid
                x_new = cand

            change = float(np.max(np.abs(x_new[active_design] - x[active_design])))
            x = x_new
            x_phys = apply_filter(x)
            if it >= 32 and change < 0.012:
                break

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
            organic=(req.strategy == "simp_organic"),
        )

    # 5. Verificare FEA fizică (grame, MPa, SF, mm deformare, flambaj Euler)
    pockets_union = unary_union(pockets) if pockets else Polygon()
    final_geom = plate_shape.difference(pockets_union) if pockets else plate_shape
    final_mass_pct = 100.0 * final_geom.area / max(plate_shape.area, 1e-6)

    mass_before_g = (plate_shape.area * t_mm * mat.density_g_cm3) / 1000.0
    mass_after_g = (final_geom.area * t_mm * mat.density_g_cm3) / 1000.0

    solid_frac = _cell_material_fraction(plate_shape, cx, cy, res)
    final_frac = _cell_material_fraction(final_geom, cx, cy, res)
    final_frac = np.where(passive_solid, solid_frac, final_frac)

    c_solid, _, _ = evaluate_plate_fea(
        np.maximum(e_min, solid_frac.ravel()[act_flat]),
        ke, ik, jk, ndof, edof_act, free_dofs, f_mat,
        nu=mat.nu, e_mpa=mat.e_mpa, thickness_mm=t_mm, res_mm=res, compute_vm=False,
    )
    c_final, vm_act, max_disp_mm = evaluate_plate_fea(
        np.maximum(e_min, final_frac.ravel()[act_flat]),
        ke, ik, jk, ndof, edof_act, free_dofs, f_mat,
        nu=mat.nu, e_mpa=mat.e_mpa, thickness_mm=t_mm, res_mm=res, compute_vm=True,
    )

    stiffness_retained = float(np.clip(100.0 * c_solid / max(c_final, 1e-12), 0.0, 100.0))
    specific_gain = ((stiffness_retained / max(final_mass_pct, 1.0)) - 1.0) * 100.0

    vm_grid = np.zeros((nely, nelx), dtype=np.float64)
    if vm_act is not None:
        vm_grid.ravel()[act_flat] = vm_act

    vis_mask = in_plate & (final_frac > 0.25)
    core_mask = in_plate & (final_frac >= 0.65)
    vals = vm_grid[core_mask] if core_mask.any() else vm_grid[vis_mask]
    peak_stress_mpa = float(np.percentile(vals, 99.0)) if vals.size else 0.0
    safety_factor = min(99.9, mat.yield_mpa / max(peak_stress_mpa, 0.05))

    buckling_sf, buckling_risk_ribs, buckling_warning = _check_buckling(
        rib_specs=rib_specs,
        vm_grid=vm_grid,
        solid_mask=vis_mask,
        x0=x0,
        y0=y0,
        res=res,
        thickness_mm=t_mm,
        e_mpa=mat.e_mpa,
        fallback_span_mm=req.cell_size_mm,
        fallback_rib_mm=req.min_rib_mm,
        peak_stress_mpa=peak_stress_mpa,
    )

    heatmap_b64 = render_stress_heatmap(vm_grid, vis_mask, vmax_mpa=max(peak_stress_mpa, 1.0))
    heatmap_bounds = (float(x0), float(y0), float(nelx * res), float(nely * res))

    return OptimizationResult(
        pockets=pockets,
        pockets_svg=geom_to_svg_path(pockets_union),
        final_mass_pct=round(final_mass_pct, 1),
        mass_saved_pct=round(100.0 - final_mass_pct, 1),
        mass_before_g=round(mass_before_g, 1),
        mass_after_g=round(mass_after_g, 1),
        mass_saved_g=round(mass_before_g - mass_after_g, 1),
        stiffness_retained_pct=round(stiffness_retained, 1),
        specific_stiffness_gain_pct=round(specific_gain, 1),
        peak_stress_mpa=round(peak_stress_mpa, 1),
        yield_mpa=mat.yield_mpa,
        safety_factor=round(safety_factor, 1),
        max_disp_mm=round(max_disp_mm, 3),
        buckling_sf=buckling_sf,
        buckling_risk_ribs=buckling_risk_ribs,
        buckling_warning=buckling_warning,
        heatmap_png_b64=heatmap_b64,
        heatmap_bounds=heatmap_bounds,
        iterations=it,
        elapsed_s=round(time.perf_counter() - t0, 2),
        grid_shape=(nelx, nely),
    )
