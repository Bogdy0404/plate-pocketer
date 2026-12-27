from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field
from shapely.geometry import Polygon


HoleRole = Literal["none", "fixed", "load_omni", "load_dir", "keepout", "ignore"]
QualityLevel = Literal["fast", "balanced", "fine"]
PocketStyle = Literal["polygonal", "organic"]


@dataclass
class HoleGeometry:
    id: int
    cx: float
    cy: float
    radius_eq: float
    polygon: Polygon


@dataclass
class Plate2D:
    id: str
    name: str
    outer: Polygon
    holes: list[HoleGeometry]
    thickness_mm: float = 3.0


@dataclass
class OptimizationResult:
    pockets: list[Polygon]
    pockets_svg: str
    final_mass_pct: float
    mass_saved_pct: float
    stiffness_retained_pct: float
    specific_stiffness_gain_pct: float
    heatmap_png_b64: str
    heatmap_bounds: tuple[float, float, float, float]
    iterations: int
    elapsed_s: float
    grid_shape: tuple[int, int]


class HoleConfig(BaseModel):
    id: int
    role: HoleRole = "none"
    force_n: float = Field(default=500.0, ge=0.0)
    angle_deg: float = 0.0
    margin_mm: float | None = Field(default=None, ge=0.0)


class PreviewRequest(BaseModel):
    wall_margin_mm: float = Field(default=5.0, ge=0.5, le=50.0)
    default_hole_margin_mm: float = Field(default=4.0, ge=0.0, le=50.0)
    endmill_diameter_mm: float = Field(default=3.175, ge=0.5, le=20.0)
    target_mass_pct: float = Field(default=45.0, ge=15.0, le=90.0)
    holes: list[HoleConfig] = Field(default_factory=list)


class OptimizeRequest(PreviewRequest):
    quality: QualityLevel = "balanced"
    min_rib_mm: float = Field(default=4.0, ge=1.5, le=20.0)
    pocket_style: PocketStyle = "polygonal"
    frame_stiffness: bool = True
