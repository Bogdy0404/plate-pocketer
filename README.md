# Plate Pocketer

[![CI](https://github.com/Bogdy0404/plate-pocketer/actions/workflows/ci.yml/badge.svg)](https://github.com/Bogdy0404/plate-pocketer/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)

**FEA-driven automatic CNC pocketing for robot & mechanical plates (.DXF and .STEP).**

Instead of cutting uniform pockets by eye, **Plate Pocketer** runs a 2D plane-stress Finite Element Analysis (FEA) on your plate, adapts rib thicknesses along real load paths, guarantees CNC-machinable corner radii for your endmill, and verifies the final geometry with real physical metrics (**grams saved, Von Mises stress in MPa, Safety Factor, max deflection, and Euler out-of-plane buckling**).

| Before (Raw Plate & Keep-Out) | After (FEA-Guided Pocketing & Von Mises Stress) |
| :---: | :---: |
| ![Before](docs/before.png) | ![After](docs/after.png) |

---

## Key Features

- **DXF & 3D STEP Assembly Support:** Upload a 2D `.dxf` plate, a single 3D `.step` part, or a full robot assembly `.step` — flat plates and their exact thicknesses are detected automatically, with live part-name filtering.
- **Two CNC-Ready Strategies:**
  - **Adaptive Truss (FEA):** Hole-anchored Delaunay truss with stress-weighted rib sizing and automatic low-stress rib pruning — ideal for compact, curved, or hole-dense plates.
  - **FEA Isogrid (Equilateral):** Classic 0° / ±60° competition-style isogrid with rib widths dynamically scaled by Von Mises stress.
- **Interactive Browser CAD UI:** Zero frontend build tools — pan/zoom SVG canvas, diameter-based hole grouping, 1-click *Auto-Assign*, live keep-out preview, `mm` / `in` toggle, and endmill/thickness presets.
- **Physical FEA Verification:** Material library (6061-T6, 7075-T6, 5052, Carbon Fiber, Polycarbonate, Delrin, 304 Steel), real weight reduction in grams, Von Mises stress heatmap, peak MPa, Safety Factor, deflection, and Euler buckling checks.
- **Ready-to-Cut Exports:** Clean layered `.DXF` (`OUTER`, `HOLES`, `POCKETS` in mm) or 3D boolean-cut `.STEP` (single plate or full updated assembly).

---

## Quick Start

### Option 1: Using `uv` (recommended)

```bash
git clone https://github.com/Bogdy0404/plate-pocketer.git
cd plate-pocketer

# DXF-only install (fast, lightweight)
uv sync

# Full install with 3D STEP support (OpenCASCADE / build123d)
uv sync --extra step

# Launch the web UI
uv run pocketer
```

Open **`http://127.0.0.1:8000`** in your browser. A pre-configured demo plate loads automatically so you can test optimization in one click.

### Option 2: Using Docker

```bash
docker build -t plate-pocketer .
docker run -p 8000:8000 plate-pocketer
```

---

## Workflow

1. **Upload** a `.dxf` or `.step` file (drag & drop onto the canvas). For `.step` assemblies, filter plates by part name (e.g., `plate`, `_PKT`).
2. **Assign Holes:** Click diameter groups or individual holes (`Shift+Click` for multi-select) to mark **Fixed** mounting bolts and **Bearing / Load** holes (4-way omnidirectional or directional force).
3. **Set Material & CNC Constraints:** Choose material, plate thickness (auto-filled from `.step`), outer wall margin, hole boss margin, minimum rib width, and endmill diameter.
4. **Optimize & Inspect:** Run FEA, inspect the Von Mises stress heatmap and buckling Safety Factor, then download the pocketed `.DXF` or `.STEP`.

---

## Architecture

```text
src/pocketer/
├── app.py          # FastAPI server + CLI entrypoint
├── models.py       # Shared Plate2D contract & Pydantic schemas
├── geometry.py     # DXF parser, hole grouping, keep-out geometry -> SVG
├── step_io.py      # 3D STEP plate detection, alignment, and boolean cut export
├── fea.py          # Q4 plane-stress FEA solver, Von Mises [MPa], PNG heatmap
├── truss.py        # Adaptive Truss & FEA Isogrid generators
├── optimizer.py    # End-to-end optimization, verification & Euler buckling check
├── dxf_export.py   # Layered DXF writer (OUTER / HOLES / POCKETS)
├── materials.py    # Engineering material database
└── static/         # Vanilla HTML/CSS/JS interactive SVG UI
```

---

## Development

```bash
uv sync --dev --extra step
uv run ruff check .
uv run pytest -v
uv run pocketer --reload
```

## License

MIT — see [LICENSE](LICENSE).
