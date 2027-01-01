from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field
from shapely.geometry import Polygon

HoleRole = Literal["none", "fixed", "load_omni", "load_dir", "mount_load", "keepout", "ignore"]
QualityLevel = Literal["fast", "balanced", "fine"]
StrategyType = Literal["truss", "isogrid"]
OptimizationGoal = Literal["target_mass", "min_sf"]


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
    mass_before_g: float
    mass_after_g: float
    mass_saved_g: float
    stiffness_retained_pct: float
    specific_stiffness_gain_pct: float
    peak_stress_mpa: float
    yield_mpa: float
    safety_factor: float
    max_disp_mm: float
    buckling_sf: float
    buckling_risk_ribs: int
    buckling_warning: str | None
    heatmap_png_b64: str
    heatmap_bounds: tuple[float, float, float, float]
    iterations: int
    elapsed_s: float
    grid_shape: tuple[int, int]
    z_bending_mpa: float = 0.0
    z_bending_sf: float = 99.9
    z_bending_warning: str | None = None
    goal_met: bool = True
    stop_reason: str | None = None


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
    thickness_mm: float = Field(default=3.0, ge=0.5, le=50.0)
    material_id: str = "al_6061"
    goal: OptimizationGoal = "target_mass"
    holes: list[HoleConfig] = Field(default_factory=list)


class OptimizeRequest(PreviewRequest):
    quality: QualityLevel = "balanced"
    min_rib_mm: float = Field(default=4.0, ge=1.5, le=20.0)
    strategy: StrategyType = "truss"
    cell_size_mm: float = Field(default=44.0, ge=18.0, le=120.0)
    frame_stiffness: bool = True
    frame_load_n: float = Field(default=250.0, ge=0.0, le=10000.0)
    lateral_load_n: float = Field(default=50.0, ge=0.0, le=2000.0)
    fsd_iterations: int = Field(default=3, ge=1, le=5)
    min_safety_factor: float = Field(default=3.0, ge=1.1, le=20.0)
    min_buckling_sf: float = Field(default=3.0, ge=1.1, le=20.0)
