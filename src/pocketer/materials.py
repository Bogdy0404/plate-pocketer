from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    id: str
    name: str
    density_g_cm3: float
    e_mpa: float
    nu: float
    yield_mpa: float


MATERIALS: dict[str, Material] = {
    "al_6061": Material("al_6061", "Aluminum 6061-T6", 2.70, 68_900.0, 0.33, 276.0),
    "al_7075": Material("al_7075", "Aluminum 7075-T6", 2.81, 71_700.0, 0.33, 503.0),
    "al_5052": Material("al_5052", "Aluminum 5052-H32", 2.68, 70_300.0, 0.33, 193.0),
    "carbon": Material("carbon", "Carbon Fiber (Quasi-Iso)", 1.55, 55_000.0, 0.30, 450.0),
    "polycarb": Material("polycarb", "Polycarbonate (Lexan)", 1.20, 2_400.0, 0.37, 62.0),
    "delrin": Material("delrin", "Delrin (Acetal / POM)", 1.41, 3_100.0, 0.35, 68.0),
    "steel_304": Material("steel_304", "Stainless Steel 304", 8.00, 193_000.0, 0.29, 215.0),
}


def get_material(material_id: str) -> Material:
    if material_id not in MATERIALS:
        raise ValueError(f"Unknown material '{material_id}'.")
    return MATERIALS[material_id]
