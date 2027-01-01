from __future__ import annotations

import time

import numpy as np
from scipy.ndimage import gaussian_filter, label
from shapely import contains_xy, prepare
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from pocketer.fea import evaluate_plate_fea, q4_stiffness, render_stress_heatmap
from pocketer.geometry import geom_to_svg_path
from pocketer.materials import get_material
from pocketer.models import OptimizationResult, OptimizeRequest, Plate2D
from pocketer.truss import generate_adaptive_truss_pockets, generate_fea_isogrid_pockets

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


def _check_buckling(
    rib_specs: list[tuple[np.ndarray, np.ndarray, float]],
    vm_grid: np.ndarray,
    solid_mask: np.ndarray,
    x0: float,
    y0: float,
    res: float,
    thickness_mm: float,
    e_mpa: float,
    min_buckling_sf: float = 2.0,
) -> tuple[float, int, str | None]:
    """Verificare flambaj Euler (în afara planului, K_eff = 0.7) pe nervuri."""
    nely, nelx = vm_grid.shape
    min_sf = 99.9
    risk_count = 0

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
        if sf < min_buckling_sf:
            risk_count += 1

    min_sf = round(float(min(min_sf, 99.9)), 1)
    warning = None
    if min_sf < min_buckling_sf:
        warning = (
            f"Out-of-plane buckling risk (SF {min_sf}x on {risk_count} rib(s) at {thickness_mm:.1f} mm). "
            "Increase thickness, reduce Cell Span, or use a stiffer material."
        )
    return min_sf, risk_count, warning


def _check_z_bending(
    plate: Plate2D,
    req: OptimizeRequest,
    rib_specs: list[tuple[np.ndarray, np.ndarray, float]],
    yield_mpa: float,
    min_z_sf: float = 2.0,
) -> tuple[float, float, str | None, list[tuple[float, float, float]]]:
    """Verificare încovoiere laterală pe axa Z (out-of-plane) pentru găurile interioare de șurub/rulment."""
    f_z = float(req.lateral_load_n)
    if f_z <= 0.0:
        return 0.0, 99.9, None, []

    cfg_by_id = {c.id: c for c in req.holes}
    outer_wall = plate.outer.difference(plate.outer.buffer(-req.wall_margin_mm))
    prepare(outer_wall)
    t_mm = float(req.thickness_mm)

    rib_segs = [(p1, p2, w, LineString([(p1[0], p1[1]), (p2[0], p2[1])])) for p1, p2, w in rib_specs]

    max_sigma_z = 0.0
    hot_holes: list[tuple[float, float, float]] = []

    for h in plate.holes:
        cfg = cfg_by_id.get(h.id)
        if not cfg or cfg.role not in ("fixed", "load_omni", "load_dir"):
            continue
        margin = cfg.margin_mm if cfg.margin_mm is not None else req.default_hole_margin_mm
        # Găurile deja lipite de peretele exterior sunt susținute direct de contur
        if outer_wall.intersects(h.polygon.buffer(margin + 1.5)):
            continue

        pt = Point(h.cx, h.cy)
        reach = h.radius_eq + margin + 6.0
        connected: list[tuple[float, float, float]] = []  # (eff_len, width, angle)

        for p1, p2, w_rib, seg in rib_segs:
            if seg.distance(pt) > reach:
                continue
            d1 = float(np.hypot(p1[0] - h.cx, p1[1] - h.cy))
            d2 = float(np.hypot(p2[0] - h.cx, p2[1] - h.cy))
            far = p2 if d2 >= d1 else p1
            span = max(float(np.hypot(far[0] - h.cx, far[1] - h.cy)) - h.radius_eq, 8.0)
            ang = float(np.arctan2(far[1] - h.cy, far[0] - h.cx))
            connected.append((span, max(w_rib, 1.5), ang))

        if not connected:
            # Fallback dacă gaura nu are nervuri directe în listă (ex. izogrid)
            span_fb = max(min(float(plate.outer.exterior.distance(pt)), req.cell_size_mm), 10.0)
            connected = [(span_fb, req.min_rib_mm, 0.0), (span_fb, req.min_rib_mm, np.pi)]

        # Distribuția forței laterale F_z proporțional cu rigiditatea la încovoiere k_z ~ w / L^3
        ks = np.array([w / (L**3) for L, w, _ in connected], dtype=np.float64)
        k_sum = float(np.sum(ks))
        if k_sum <= 1e-12:
            continue

        # Verificăm distribuția unghiulară: sprijin doar pe o parte => consolă (c_m = 1.0), altfel 0.5
        angs = sorted(a for _, _, a in connected)
        if len(angs) <= 1:
            c_m = 1.0
        else:
            gaps = [angs[i + 1] - angs[i] for i in range(len(angs) - 1)] + [
                (angs[0] + 2.0 * np.pi) - angs[-1]
            ]
            c_m = 1.0 if max(gaps) > np.deg2rad(215.0) else 0.5

        hole_sigma = 0.0
        for (L, w_rib, _), k_val in zip(connected, ks):
            v_k = f_z * (float(k_val) / k_sum)
            sigma_k = (6.0 * c_m * v_k * L) / max(w_rib * (t_mm**2), 1e-6)
            hole_sigma = max(hole_sigma, sigma_k)

        max_sigma_z = max(max_sigma_z, hole_sigma)
        if hole_sigma > 0.0:
            hot_holes.append((h.cx, h.cy, hole_sigma))

    z_sf = round(float(min(99.9, yield_mpa / max(max_sigma_z, 0.05))), 1)
    warning = None
    if z_sf < min_z_sf:
        warning = (
            f"Out-of-plane Z-bending risk on interior bolt(s): {max_sigma_z:.1f} MPa "
            f"(SF {z_sf}x at {f_z:.0f} N lateral, {t_mm:.1f} mm). Increase thickness or Min Rib."
        )
    return round(max_sigma_z, 1), z_sf, warning, hot_holes


def optimize_plate(plate: Plate2D, req: OptimizeRequest) -> OptimizationResult:
    """Generează buzunare through-all ghidate de FEA iterativ (stres în plan + forfecare șasiu + Z-bending)."""
    t0 = time.perf_counter()
    mat = get_material(req.material_id)
    t_mm = req.thickness_mm
    cfg_by_id = {c.id: c for c in req.holes}

    fixed_holes = [h for h in plate.holes if cfg_by_id.get(h.id) and cfg_by_id[h.id].role == "fixed"]
    load_holes = [
        h for h in plate.holes if cfg_by_id.get(h.id) and cfg_by_id[h.id].role in ("load_omni", "load_dir")
    ]
    if not fixed_holes:
        raise ValueError("Assign at least one 'Fixed' mounting hole.")
    if not load_holes:
        raise ValueError("Assign at least one 'Bearing / Load' or 'Directional Load' hole.")

    plate_shape, keepout_geom, design_geom = _build_regions(plate, req)
    keepout_pct = 100.0 * keepout_geom.area / max(plate_shape.area, 1e-6)
    if req.goal == "target_mass" and keepout_pct >= req.target_mass_pct - 2.0:
        raise ValueError(
            f"Keep-out area ({keepout_pct:.1f}%) exceeds target mass ({req.target_mass_pct:.0f}%). "
            "Reduce margins or increase target mass."
        )
    if keepout_pct >= 94.0:
        raise ValueError(
            f"Keep-out area ({keepout_pct:.1f}%) leaves no room for pocketing. Reduce wall or hole margins."
        )

    # 1. Grilă FEA uniformă centrată pe placă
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
    if not (in_plate & ~passive_solid).any():
        raise ValueError("No optimizable area outside keep-out zones.")

    # 2. Conectivitate Q4
    ey_idx, ex_idx = np.nonzero(in_plate)
    n_act = len(ey_idx)
    n0 = ey_idx * (nelx + 1) + ex_idx
    n1 = n0 + 1
    n2 = n0 + (nelx + 1) + 1
    n3 = n0 + (nelx + 1)
    edof_act = np.column_stack(
        [2 * n0, 2 * n0 + 1, 2 * n1, 2 * n1 + 1, 2 * n2, 2 * n2 + 1, 2 * n3, 2 * n3 + 1]
    )

    ndof = 2 * (nelx + 1) * (nely + 1)
    used_dofs = np.unique(edof_act)
    used_nodes = np.zeros((nelx + 1) * (nely + 1), dtype=bool)
    used_nodes[used_dofs[0::2] // 2] = True
    nx_grid, ny_grid = np.meshgrid(x0 + np.arange(nelx + 1) * res, y0 + np.arange(nely + 1) * res)

    # 3. Condiții la limită (cazul principal de sarcină)
    fixed_list = []
    for hole in fixed_holes:
        nodes = _ring_nodes(hole, nx_grid, ny_grid, used_nodes, res)
        fixed_list.extend([2 * nodes, 2 * nodes + 1])
    free_dofs = np.setdiff1d(used_dofs, np.unique(np.concatenate(fixed_list)), assume_unique=True)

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

    # 3b. Cazuri fizice complementare pe găurile de contur (Left<->Right + Bottom->Top)
    frame_cases: list[tuple[np.ndarray, np.ndarray]] = []
    if req.frame_stiffness and req.frame_load_n > 0.0 and len(fixed_holes) >= 2:

        def _make_pair_case(fix_set, load_set) -> tuple[np.ndarray, np.ndarray] | None:
            if not fix_set or not load_set:
                return None
            f_fix = []
            for hole in fix_set:
                nodes = _ring_nodes(hole, nx_grid, ny_grid, used_nodes, res)
                f_fix.extend([2 * nodes, 2 * nodes + 1])
            f_free = np.setdiff1d(used_dofs, np.unique(np.concatenate(f_fix)), assume_unique=True)
            if f_free.size == 0:
                return None

            col_x = np.zeros(ndof, dtype=np.float64)
            col_y = np.zeros(ndof, dtype=np.float64)
            f_per_hole = req.frame_load_n / len(load_set)
            for hole in load_set:
                nodes = _ring_nodes(hole, nx_grid, ny_grid, used_nodes, res)
                fn = f_per_hole / max(len(nodes), 1)
                col_x[2 * nodes] += fn
                col_y[2 * nodes + 1] += fn
            return f_free, np.column_stack([col_x, col_y])

        xs_fix = sorted(fixed_holes, key=lambda hole: hole.cx)
        if (xs_fix[-1].cx - xs_fix[0].cx) > 0.25 * w:
            mid_x = len(xs_fix) // 2
            left_h, right_h = xs_fix[:mid_x], xs_fix[mid_x:]
            for fix_s, load_s in ((left_h, right_h), (right_h, left_h)):
                case = _make_pair_case(fix_s, load_s)
                if case is not None:
                    frame_cases.append(case)

        ys_fix = sorted(fixed_holes, key=lambda hole: hole.cy)
        if len(ys_fix) >= 4 and (ys_fix[-1].cy - ys_fix[0].cy) > 0.30 * h:
            mid_y = len(ys_fix) // 2
            case = _make_pair_case(ys_fix[:mid_y], ys_fix[mid_y:])
            if case is not None:
                frame_cases.append(case)

    ke = q4_stiffness(nu=mat.nu)
    ik = np.repeat(edof_act, 8, axis=1).ravel()
    jk = np.tile(edof_act, (1, 8)).ravel()
    act_flat = ey_idx * nelx + ex_idx
    e_min = 1e-6

    # 4. Referință FEA pe placa plină (caz principal + șasiu fizic)
    solid_frac = _cell_material_fraction(plate_shape, cx, cy, res)
    e_solid = np.maximum(e_min, solid_frac.ravel()[act_flat])
    c_solid, vm_solid_act, _ = evaluate_plate_fea(
        e_solid,
        ke,
        ik,
        jk,
        ndof,
        edof_act,
        free_dofs,
        f_mat,
        nu=mat.nu,
        e_mpa=mat.e_mpa,
        thickness_mm=t_mm,
        res_mm=res,
        compute_vm=True,
    )
    frame_c_solids: list[float] = []
    vm_frame_solid_env: np.ndarray | None = None
    for f_free, f_fr_mat in frame_cases:
        c_fr, vm_fr, _ = evaluate_plate_fea(
            e_solid,
            ke,
            ik,
            jk,
            ndof,
            edof_act,
            f_free,
            f_fr_mat,
            nu=mat.nu,
            e_mpa=mat.e_mpa,
            thickness_mm=t_mm,
            res_mm=res,
            compute_vm=True,
        )
        frame_c_solids.append(c_fr)
        if vm_fr is not None:
            vm_frame_solid_env = (
                vm_fr if vm_frame_solid_env is None else np.maximum(vm_frame_solid_env, vm_fr)
            )

    vm_guide_init = np.zeros((nely, nelx), dtype=np.float64)
    if vm_solid_act is not None:
        vm_u = vm_solid_act / max(float(np.percentile(vm_solid_act, 95.0)), 1e-12)
        if vm_frame_solid_env is not None:
            vm_fr_u = vm_frame_solid_env / max(float(np.percentile(vm_frame_solid_env, 95.0)), 1e-12)
            vm_u = np.maximum(vm_u, 0.85 * vm_fr_u)
        vm_guide_init.ravel()[act_flat] = vm_u

    buckle_warn_thr = req.min_buckling_sf if req.goal == "min_sf" else 2.0
    z_warn_thr = req.min_safety_factor if req.goal == "min_sf" else 2.0
    total_evals = 0

    def is_feasible(st: dict) -> bool:
        z_ok = (req.lateral_load_n <= 0.0) or (st["z_bending_sf"] >= req.min_safety_factor)
        return (
            st["safety_factor"] >= req.min_safety_factor and st["buckling_sf"] >= req.min_buckling_sf and z_ok
        )

    def run_fsd(target_pct: float, n_passes: int) -> dict:
        nonlocal total_evals
        sub_req = req.model_copy(update={"target_mass_pct": float(np.clip(target_pct, 15.0, 90.0))})
        vm_guide = vm_guide_init.copy()
        best_key: tuple | None = None
        best_local: dict | None = None

        for it in range(1, max(1, n_passes) + 1):
            if sub_req.strategy == "isogrid":
                pockets, rib_specs = generate_fea_isogrid_pockets(
                    plate=plate,
                    req=sub_req,
                    plate_shape=plate_shape,
                    design_geom=design_geom,
                    vm_grid=vm_guide,
                    in_plate=in_plate,
                    x0=x0,
                    y0=y0,
                    res=res,
                )
            else:
                pockets, rib_specs = generate_adaptive_truss_pockets(
                    plate=plate,
                    req=sub_req,
                    plate_shape=plate_shape,
                    keepout_geom=keepout_geom,
                    design_geom=design_geom,
                    vm_grid=vm_guide,
                    in_plate=in_plate,
                    x0=x0,
                    y0=y0,
                    res=res,
                )

            pockets_union = unary_union(pockets) if pockets else Polygon()
            final_geom = plate_shape.difference(pockets_union) if pockets else plate_shape
            final_mass_pct = 100.0 * final_geom.area / max(plate_shape.area, 1e-6)

            final_frac = _cell_material_fraction(final_geom, cx, cy, res)
            final_frac = np.where(passive_solid, solid_frac, final_frac)
            e_final = np.maximum(e_min, final_frac.ravel()[act_flat])

            c_final, vm_act, max_disp_mm = evaluate_plate_fea(
                e_final,
                ke,
                ik,
                jk,
                ndof,
                edof_act,
                free_dofs,
                f_mat,
                nu=mat.nu,
                e_mpa=mat.e_mpa,
                thickness_mm=t_mm,
                res_mm=res,
                compute_vm=True,
            )
            total_evals += 1

            stiff_primary = float(np.clip(100.0 * c_solid / max(c_final, 1e-12), 0.0, 100.0))
            stiffness_retained = stiff_primary

            if frame_cases:
                stiff_frames: list[float] = []
                for (f_free, f_fr_mat), c_fr_solid in zip(frame_cases, frame_c_solids):
                    c_fr_final, vm_fr_act, disp_fr_mm = evaluate_plate_fea(
                        e_final,
                        ke,
                        ik,
                        jk,
                        ndof,
                        edof_act,
                        f_free,
                        f_fr_mat,
                        nu=mat.nu,
                        e_mpa=mat.e_mpa,
                        thickness_mm=t_mm,
                        res_mm=res,
                        compute_vm=True,
                    )
                    if vm_act is not None and vm_fr_act is not None:
                        vm_act = np.maximum(vm_act, vm_fr_act)
                    max_disp_mm = max(max_disp_mm, disp_fr_mm)
                    stiff_frames.append(
                        float(np.clip(100.0 * c_fr_solid / max(c_fr_final, 1e-12), 0.0, 100.0))
                    )
                stiffness_retained = 0.65 * stiff_primary + 0.35 * float(np.mean(stiff_frames))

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
                min_buckling_sf=buckle_warn_thr,
            )

            z_mpa, z_sf, z_warn, z_hot_holes = _check_z_bending(
                plate=plate,
                req=sub_req,
                rib_specs=rib_specs,
                yield_mpa=mat.yield_mpa,
                min_z_sf=z_warn_thr,
            )

            st = {
                "pockets": pockets,
                "pockets_union": pockets_union,
                "rib_specs": rib_specs,
                "final_geom": final_geom,
                "final_mass_pct": final_mass_pct,
                "stiffness_retained": stiffness_retained,
                "peak_stress_mpa": peak_stress_mpa,
                "safety_factor": safety_factor,
                "max_disp_mm": max_disp_mm,
                "buckling_sf": buckling_sf,
                "buckling_risk_ribs": buckling_risk_ribs,
                "buckling_warning": buckling_warning,
                "z_bending_mpa": z_mpa,
                "z_bending_sf": z_sf,
                "z_bending_warning": z_warn,
                "vm_grid": vm_grid,
                "vis_mask": vis_mask,
            }

            eff_sf = min(safety_factor, z_sf) if req.lateral_load_n > 0.0 else safety_factor
            if req.goal == "min_sf":
                feas = is_feasible(st)
                margin = min(
                    safety_factor / req.min_safety_factor,
                    buckling_sf / req.min_buckling_sf,
                    (z_sf / req.min_safety_factor) if req.lateral_load_n > 0.0 else 99.9,
                )
                quality = (stiffness_retained / 100.0) * 0.45 + min(eff_sf, 20.0) / 20.0 * 0.55
                key = (1 if feas else 0, quality if feas else margin)
            else:
                key = ((stiffness_retained / 100.0) * 0.45 + min(eff_sf, 20.0) / 20.0 * 0.55,)

            if best_key is None or key > best_key:
                best_key = key
                best_local = st

            if it < n_passes and vals.size > 0:
                norm_scale = max(float(np.percentile(vals, 95.0)), 1e-6)
                vm_cur_norm = np.clip(vm_grid / norm_scale, 0.0, 2.0)
                # Injectează local și semnalul de încovoiere pe Z pentru șuruburile interioare solicitate
                if z_hot_holes and req.lateral_load_n > 0.0:
                    rad_z = max(req.cell_size_mm * 0.45, 16.0)
                    for hx, hy, h_sigma in z_hot_holes:
                        weight = min(1.5, h_sigma / max(norm_scale, 5.0))
                        if weight > 0.25:
                            dist2 = (ex_grid - hx) ** 2 + (ey_grid - hy) ** 2
                            vm_cur_norm = np.maximum(vm_cur_norm, weight * np.exp(-dist2 / (2.0 * rad_z**2)))
                vm_cur_smooth = gaussian_filter(vm_cur_norm, sigma=1.0)
                vm_guide = np.where(
                    in_plate,
                    0.20 * vm_guide_init + 0.30 * vm_guide + 0.50 * vm_cur_smooth,
                    0.0,
                )

        assert best_local is not None
        return best_local

    # 5. Rulăm fie Target Mass (clasic), fie Auto-Min Mass la Target SF (stres + flambaj + Z-bending)
    n_iters = max(1, int(req.fsd_iterations))
    goal_met = True
    stop_reason: str | None = None

    if req.goal == "target_mass":
        best_state = run_fsd(req.target_mass_pct, n_iters)
    else:
        lo_mass = min(90.0, max(15.0, keepout_pct + 2.0))
        hi_mass = 90.0
        search_passes = min(2, n_iters)

        st_lo = run_fsd(lo_mass, search_passes)
        if is_feasible(st_lo):
            best_state = st_lo
            if n_iters > search_passes:
                st_pol = run_fsd(lo_mass, n_iters)
                if is_feasible(st_pol) and st_pol["final_mass_pct"] <= st_lo["final_mass_pct"] + 0.5:
                    best_state = st_pol
            goal_met = True
            stop_reason = (
                f"Auto-Min Mass reached keep-out/CNC floor ({best_state['final_mass_pct']:.1f}% mass) "
                f"while exceeding SF ≥ {req.min_safety_factor:.1f}× & Buckling ≥ {req.min_buckling_sf:.1f}×."
            )
        else:
            st_hi = run_fsd(hi_mass, search_passes)
            if not is_feasible(st_hi):
                best_state = st_hi
                goal_met = False
                stop_reason = (
                    f"Target SF ({req.min_safety_factor:.1f}× stress/Z / {req.min_buckling_sf:.1f}× buckling) "
                    f"not reachable even at {st_hi['final_mass_pct']:.1f}% mass — "
                    "increase plate thickness or choose a stronger material."
                )
            else:
                best_feas = st_hi
                best_t = hi_mass
                lo, hi = lo_mass, hi_mass
                for _ in range(5):
                    if hi - lo < 2.0:
                        break
                    mid = 0.5 * (lo + hi)
                    st_mid = run_fsd(mid, search_passes)
                    if is_feasible(st_mid):
                        hi = mid
                        if st_mid["final_mass_pct"] < best_feas["final_mass_pct"]:
                            best_feas = st_mid
                            best_t = mid
                    else:
                        lo = mid

                if n_iters > search_passes:
                    st_pol = run_fsd(best_t, n_iters)
                    if is_feasible(st_pol):
                        best_feas = st_pol

                best_state = best_feas
                goal_met = True
                ratios = {
                    "stress SF": best_state["safety_factor"] / req.min_safety_factor,
                    "buckling SF": best_state["buckling_sf"] / req.min_buckling_sf,
                }
                if req.lateral_load_n > 0.0:
                    ratios["Z-bending SF"] = best_state["z_bending_sf"] / req.min_safety_factor
                limiter = min(ratios, key=ratios.get)
                stop_reason = (
                    f"Auto-Min Mass converged to {best_state['final_mass_pct']:.1f}% mass "
                    f"(limited by {limiter})."
                )

    mass_before_g = (plate_shape.area * t_mm * mat.density_g_cm3) / 1000.0
    final_geom = best_state["final_geom"]
    final_mass_pct = best_state["final_mass_pct"]
    mass_after_g = (final_geom.area * t_mm * mat.density_g_cm3) / 1000.0
    stiffness_retained = best_state["stiffness_retained"]
    specific_gain = ((stiffness_retained / max(final_mass_pct, 1.0)) - 1.0) * 100.0
    peak_stress_mpa = best_state["peak_stress_mpa"]
    safety_factor = best_state["safety_factor"]

    heatmap_b64 = render_stress_heatmap(
        best_state["vm_grid"], best_state["vis_mask"], vmax_mpa=max(peak_stress_mpa, 1.0)
    )
    heatmap_bounds = (float(x0), float(y0), float(nelx * res), float(nely * res))

    return OptimizationResult(
        pockets=best_state["pockets"],
        pockets_svg=geom_to_svg_path(best_state["pockets_union"]),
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
        max_disp_mm=round(best_state["max_disp_mm"], 3),
        buckling_sf=best_state["buckling_sf"],
        buckling_risk_ribs=best_state["buckling_risk_ribs"],
        buckling_warning=best_state["buckling_warning"],
        z_bending_mpa=best_state["z_bending_mpa"],
        z_bending_sf=best_state["z_bending_sf"],
        z_bending_warning=best_state["z_bending_warning"],
        heatmap_png_b64=heatmap_b64,
        heatmap_bounds=heatmap_bounds,
        iterations=total_evals,
        elapsed_s=round(time.perf_counter() - t0, 2),
        grid_shape=(nelx, nely),
        goal_met=goal_met,
        stop_reason=stop_reason,
    )
