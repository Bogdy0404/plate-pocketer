from __future__ import annotations

import base64
import struct
import zlib

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


def q4_stiffness(nu: float = 0.33) -> np.ndarray:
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


def _q4_stress_matrix(nu: float = 0.33) -> np.ndarray:
    """Matricea D*B (3x8) evaluată în centrul elementului Q4 (xi=0, eta=0)."""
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
    compute_vm: bool = False,
) -> tuple[float, np.ndarray | None]:
    """Rezolvă FEA static liniar și returnează complianța totală + (opțional) Von Mises pe element."""
    sk = (e_act[:, None, None] * ke[None, :, :]).ravel()
    k_mat = coo_matrix((sk, (ik, jk)), shape=(ndof, ndof)).tocsc()

    u_mat = np.zeros_like(f_mat)
    u_mat[free_dofs, :] = splu(k_mat[free_dofs, :][:, free_dofs]).solve(f_mat[free_dofs, :])
    compliance = float(np.sum(f_mat * u_mat))

    if not compute_vm:
        return compliance, None

    s_mat = _q4_stress_matrix()
    vm_max = np.zeros(len(e_act), dtype=np.float64)
    for lc in range(f_mat.shape[1]):
        ue = u_mat[edof_act, lc]
        sig = (ue @ s_mat.T) * e_act[:, None]
        vm = np.sqrt(
            np.maximum(0.0, sig[:, 0] ** 2 - sig[:, 0] * sig[:, 1] + sig[:, 1] ** 2 + 3.0 * sig[:, 2] ** 2)
        )
        vm_max = np.maximum(vm_max, vm)
    return compliance, vm_max


def _encode_rgba_png(rgba: np.ndarray) -> str:
    """Encoder PNG RGBA minimal în Python pur (zero dependențe externe)."""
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


def render_stress_heatmap(vm_grid: np.ndarray, material_mask: np.ndarray) -> str:
    """Randează harta de tensiuni Von Mises normalizată (p98) ca PNG RGBA transparent (base64)."""
    nely, nelx = vm_grid.shape
    rgba = np.zeros((nely, nelx, 4), dtype=np.uint8)
    vals = vm_grid[material_mask]
    if vals.size == 0:
        return _encode_rgba_png(rgba)

    hi = float(np.percentile(vals, 98.0))
    hi = max(hi, float(vals.max()), 1e-12)
    t = np.clip(vm_grid / hi, 0.0, 1.0)

    # Paletă FEA clasică: albastru -> cyan -> verde -> galben -> roșu
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0])
    r = np.interp(t, stops, [30, 6, 34, 250, 239]).astype(np.uint8)
    g = np.interp(t, stops, [64, 182, 197, 204, 68]).astype(np.uint8)
    b = np.interp(t, stops, [175, 212, 94, 21, 68]).astype(np.uint8)

    rgba[..., 0] = r
    rgba[..., 1] = g
    rgba[..., 2] = b
    rgba[..., 3] = np.where(material_mask, 215, 0).astype(np.uint8)

    # Inversăm vertical (rândul 0 al PNG-ului = Y maxim în CAD)
    return _encode_rgba_png(rgba[::-1, :, :])
