from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field
from shapely.geometry import Polygon


HoleRole = Literal["none", "fixed", "load_omni", "load_dir", "keepout", "ignore"]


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
    target_mass_pct: float = Field(default=40.0, ge=15.0, le=90.0)
    holes: list[HoleConfig] = Field(default_factory=list)
