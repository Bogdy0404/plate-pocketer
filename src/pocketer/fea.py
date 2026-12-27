from __future__ import annotations

import base64
import struct
import zlib

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


def q4_stiffness(nu: float = 0.33) -> np.ndarray:
    """Matricea de rigiditate 8x8 Q4 unitară (E*t = 1, plane stress)."""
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


def _q4_stress_matrix(nu: float = 0.33) -> np.ndarray:
    """Matricea D*B unitară (3x8) evaluată în centrul elementului Q4."""
    d_mat = (1.0 / (1.0 - nu**2)) * np.array(
        [[1.0, nu, 0.0], [nu, 1.0, 0.0], [0.0, 0.0, (1.0 - nu) / 2.0]]
    )
    dn_dx = np.array([-0.5, 0.5, 0.5, -0.5])
    dn_dy = np.array([-0.5, -0.5, 0.5, 0.5])
    b_mat = np.zeros((3, 8), dtype=np.float64)
    for i in range(4):
        b_mat[0, 2 * i] = dn_dx[i]
        b_mat[1, 2 * i + 1] = dn_dy[i]
        b_mat[2, 2 * i] = dn_dy[i]
        b_mat[2, 2 * i + 1] = dn_dx[i]
    return d_mat @ b_mat


def evaluate_plate_fea(
    e_act: np.ndarray,
    ke: np.ndarray,
    ik: np.ndarray,
    jk: np.ndarray,
    ndof: int,
    edof_act: np.ndarray,
    free_dofs: np.ndarray,
    f_mat: np.ndarray,
    nu: float = 0.33,
    e_mpa: float = 68_900.0,
    thickness_mm: float = 3.0,
    res_mm: float = 1.0,
    compute_vm: bool = False,
) -> tuple[float, np.ndarray | None, float]:
    """Rezolvă FEA static și returnează (complianță, Von Mises [MPa], deformare maximă [mm])."""
    sk = (e_act[:, None, None] * ke[None, :, :]).ravel()
    k_mat = coo_matrix((sk, (ik, jk)), shape=(ndof, ndof)).tocsc()

    u_unit = np.zeros_like(f_mat)
    u_unit[free_dofs, :] = splu(k_mat[free_dofs, :][:, free_dofs]).solve(f_mat[free_dofs, :])
    compliance = float(np.sum(f_mat * u_unit))

    # Scalare fizică: u_phys [mm] = u_unit / (E [MPa] * t [mm])
    ux = u_unit[0::2, :]
    uy = u_unit[1::2, :]
    max_disp_mm = float(np.max(np.hypot(ux, uy))) / max(e_mpa * thickness_mm, 1e-12)

    if not compute_vm:
        return compliance, None, max_disp_mm

    # Scalare fizică: sigma [MPa] = (D_unit * B_unit * u_unit) / (res [mm] * t [mm])
    s_mat = _q4_stress_matrix(nu=nu)
    stress_scale = 1.0 / max(res_mm * thickness_mm, 1e-12)
    vm_max = np.zeros(len(e_act), dtype=np.float64)
    for lc in range(f_mat.shape[1]):
        ue = u_unit[edof_act, lc]
        sig = (ue @ s_mat.T) * (e_act[:, None] * stress_scale)
        vm = np.sqrt(
            np.maximum(0.0, sig[:, 0] ** 2 - sig[:, 0] * sig[:, 1] + sig[:, 1] ** 2 + 3.0 * sig[:, 2] ** 2)
        )
        vm_max = np.maximum(vm_max, vm)
    return compliance, vm_max, max_disp_mm


def _encode_rgba_png(rgba: np.ndarray) -> str:
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, level=6))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


def render_stress_heatmap(vm_grid: np.ndarray, material_mask: np.ndarray, vmax_mpa: float) -> str:
    """Randează harta Von Mises [MPa] scalată la vmax_mpa ca PNG RGBA transparent."""
    nely, nelx = vm_grid.shape
    rgba = np.zeros((nely, nelx, 4), dtype=np.uint8)
    if not material_mask.any():
        return _encode_rgba_png(rgba)

    hi = max(float(vmax_mpa), 1e-6)
    t = np.clip(vm_grid / hi, 0.0, 1.0)

    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    r = np.interp(t, stops, [30, 6, 34, 250, 239]).astype(np.uint8)
    g = np.interp(t, stops, [64, 182, 197, 204, 68]).astype(np.uint8)
    b = np.interp(t, stops, [175, 212, 94, 21, 68]).astype(np.uint8)

    rgba[..., 0] = r
    rgba[..., 1] = g
    rgba[..., 2] = b
    rgba[..., 3] = np.where(material_mask, 215, 0).astype(np.uint8)
    return _encode_rgba_png(rgba[::-1, :, :])
