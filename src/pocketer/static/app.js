const ROLE_COLORS = {
  none: "#64748b", fixed: "#3b82f6", load_omni: "#ef4444",
  load_dir: "#f97316", mount_load: "#a855f7", keepout: "#f59e0b", ignore: "#1e293b",
};

let plate = null;
let assembly = null;
let optimizedPlateIds = new Set();
let optResult = null;
let unit = "mm";
let holeConfigs = new Map();
let selectedIds = new Set();
let viewBox = { x: 0, y: 0, w: 300, h: 120 };
let isPanning = false, didPan = false, panStart = { x: 0, y: 0 };
let previewTimer = null;

const svg = document.getElementById("canvas");
const vp = document.getElementById("viewport");
const mmToUnit = mm => (unit === "in" ? mm / 25.4 : mm);
const unitToMm = val => (unit === "in" ? val * 25.4 : val);
const fmtLen = (mm, prec = 1) =>
  unit === "in" ? `${(mm / 25.4).toFixed(3)} in` : `${mm.toFixed(prec)} mm`;

async function loadDemo() {
  const res = await fetch("/api/demo", { method: "POST" });
  const payload = await res.json();
  assembly = null;
  optimizedPlateIds.clear();
  renderAssemblyList();
  setPlate(payload.plate, true);
}

async function uploadFile(file) {
  const fd = new FormData();
  fd.append("file", file);
  const btn = document.getElementById("optimizeBtn");
  btn.textContent = "Parsing CAD file...";
  btn.disabled = true;
  try {
    const res = await fetch("/api/upload", { method: "POST", body: fd });
    if (!res.ok) { alert((await res.json()).detail); return; }
    const payload = await res.json();
    assembly = payload.assembly;
    optimizedPlateIds.clear();
    renderAssemblyList();
    setPlate(payload.plate, false);
  } finally {
    btn.disabled = false;
    btn.textContent = "Optimize Plate";
  }
}

async function selectAssemblyPlate(plateId) {
  const res = await fetch(`/api/plates/${plateId}`);
  if (!res.ok) return;
  setPlate(await res.json(), false);
  renderAssemblyList();
}

function renderAssemblyList() {
  const sec = document.getElementById("asmSection");
  if (!assembly || !assembly.plates || assembly.plates.length <= 1) {
    sec.style.display = "none";
    return;
  }
  sec.style.display = "block";
  const q = (document.getElementById("asmFilter").value || "").trim().toLowerCase();
  const filtered = assembly.plates.filter(p => !q || p.name.toLowerCase().includes(q));
  document.getElementById("asmCount").textContent = `${filtered.length}/${assembly.plates.length}`;
  const list = document.getElementById("asmList");
  list.innerHTML = "";
  filtered.forEach(p => {
    const btn = document.createElement("button");
    btn.className = "group-btn";
    if (plate && plate.id === p.id) btn.style.borderColor = "#38bdf8";
    const done = optimizedPlateIds.has(p.id) ? "✓ " : "";
    btn.innerHTML = `<span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap;max-width:170px;" title="${p.name}">${done}${p.name}</span><span class="badge">${p.thickness_mm}mm</span>`;
    btn.onclick = () => selectAssemblyPlate(p.id);
    list.appendChild(btn);
  });
  document.getElementById("downloadAsmBtn").style.display = optimizedPlateIds.size > 0 ? "block" : "none";
}

function setPlate(data, autoAssign = false) {
  plate = data;
  optResult = null;
  holeConfigs = new Map(
    data.holes.map(h => [h.id, { id: h.id, role: "none", force_n: 500, angle_deg: 0, margin_mm: null }])
  );
  selectedIds.clear();
  if (data.thickness_mm) document.getElementById("thicknessMm").value = data.thickness_mm;
  if (autoAssign) autoAssignHoles(false);
  updateMetaAndSliders();
  document.getElementById("keepoutPct").textContent = `${plate.keepout_pct}%`;
  document.getElementById("warnBox").style.display = "none";
  document.getElementById("resultSection").style.display = "none";
  document.getElementById("downloadBtn").style.display = "none";
  document.getElementById("downloadStepBtn").style.display = "none";
  fitView();
  renderGroups();
  renderSVG();
  syncInspector();
  schedulePreview();
}

function autoAssignHoles(refresh = true) {
  if (!plate || !plate.holes.length) return;
  const hasHints = plate.holes.some(h => h.suggested_role);
  if (hasHints) {
    plate.holes.forEach(h => {
      const role = h.suggested_role || "fixed";
      const force_n = h.suggested_force_n !== undefined ? h.suggested_force_n : (role === "load_omni" ? 500 : 0);
      holeConfigs.set(h.id, { id: h.id, role, force_n, angle_deg: 0, margin_mm: null });
    });
  } else {
    const groups = plate.diameter_groups;
    if (groups.length >= 2) {
      const maxD = groups[0].diameter_mm;
      plate.holes.forEach(h => {
        const isBearing = h.diameter_mm >= Math.max(9.5, maxD * 0.85);
        holeConfigs.set(h.id, { id: h.id, role: isBearing ? "load_omni" : "fixed", force_n: 500, angle_deg: 0, margin_mm: null });
      });
    } else {
      const cx = (plate.bounds.minx + plate.bounds.maxx) / 2;
      const span = plate.bounds.maxx - plate.bounds.minx;
      plate.holes.forEach(h => {
        const isCenter = Math.abs(h.cx - cx) < span * 0.25;
        holeConfigs.set(h.id, { id: h.id, role: isCenter ? "load_omni" : "fixed", force_n: 500, angle_deg: 0, margin_mm: null });
      });
    }
  }
  if (refresh) { renderSVG(); syncInspector(); schedulePreview(); }
}

function updateMetaAndSliders() {
  if (plate) {
    document.getElementById("plateMeta").textContent =
      `${plate.name} • ${fmtLen(plate.width_mm)} × ${fmtLen(plate.height_mm)} • ${plate.holes.length} holes`;
  }
  document.getElementById("frameLoadVal").textContent = `${document.getElementById("frameLoadN").value} N`;
  document.getElementById("latLoadVal").textContent = `${document.getElementById("lateralLoadN").value} N`;
  document.getElementById("minSfVal").textContent = `${parseFloat(document.getElementById("minStressSf").value).toFixed(1)}×`;
  document.getElementById("minBuckleVal").textContent = `${parseFloat(document.getElementById("minBuckleSf").value).toFixed(1)}×`;
  document.getElementById("thickVal").textContent = fmtLen(parseFloat(document.getElementById("thicknessMm").value), 2);
  document.getElementById("wallVal").textContent = fmtLen(parseFloat(document.getElementById("wallMargin").value));
  document.getElementById("bossVal").textContent = fmtLen(parseFloat(document.getElementById("bossMargin").value));
  document.getElementById("ribVal").textContent = fmtLen(parseFloat(document.getElementById("minRib").value));
  document.getElementById("toolVal").textContent = fmtLen(parseFloat(document.getElementById("toolDiam").value), 3);
  document.getElementById("cellVal").textContent = fmtLen(parseFloat(document.getElementById("cellSize").value));
  document.getElementById("massVal").textContent = `${document.getElementById("targetMass").value}%`;
  document.querySelectorAll(".u-lbl").forEach(el => { el.textContent = unit; });
}

function fitView() {
  if (!plate) return;
  const { minx, miny, maxx, maxy } = plate.bounds;
  const pw = maxx - minx, ph = maxy - miny;
  const pad = Math.max(pw, ph) * 0.16;
  let vw = pw + pad * 2, vh = ph + pad * 2;
  const rect = svg.getBoundingClientRect();
  if (rect.width > 0 && rect.height > 0) {
    const aspect = rect.width / rect.height;
    if (vw / vh < aspect) vw = vh * aspect;
    else vh = vw / aspect;
  }
  viewBox = { x: (minx + maxx) / 2 - vw / 2, y: -(miny + maxy) / 2 - vh / 2, w: vw, h: vh };
  applyViewBox();
}

function applyViewBox() {
  svg.setAttribute("viewBox", `${viewBox.x} ${viewBox.y} ${viewBox.w} ${viewBox.h}`);
}

function renderGroups() {
  const box = document.getElementById("groupsList");
  box.innerHTML = "";
  if (!plate.diameter_groups.length) {
    box.innerHTML = `<span style="font-size:12px;color:var(--muted);">No holes detected.</span>`;
    return;
  }
  plate.diameter_groups.forEach(g => {
    const btn = document.createElement("button");
    btn.className = "group-btn";
    btn.innerHTML = `<span>Ø ${fmtLen(g.diameter_mm)}</span><span class="badge">${g.count}×</span>`;
    btn.onclick = () => { selectedIds = new Set(g.hole_ids); renderSVG(); syncInspector(); };
    box.appendChild(btn);
  });
}

function renderSVG() {
  if (!plate) return;
  svg.innerHTML = "";
  const ns = "http://www.w3.org/2000/svg";
  const addEl = (tag, attrs) => {
    const el = document.createElementNS(ns, tag);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, v));
    svg.appendChild(el);
    return el;
  };
  const showHeat = optResult && document.getElementById("showHeatmap").checked;

  addEl("path", {
    d: plate.plate_svg, fill: "#475569", "fill-rule": "evenodd",
    stroke: "#cbd5e1", "stroke-width": 1.6, "vector-effect": "non-scaling-stroke",
  });

  if (showHeat && optResult.heatmap_png_b64) {
    const [x0, y0, w, h] = optResult.heatmap_bounds;
    addEl("image", {
      href: `data:image/png;base64,${optResult.heatmap_png_b64}`,
      x: x0, y: -(y0 + h), width: w, height: h,
      preserveAspectRatio: "none", "pointer-events": "none",
    });
  }

  addEl("path", {
    id: "keepoutLayer", d: plate.keepout_svg, fill: "#2563eb",
    "fill-opacity": showHeat ? 0.0 : (optResult ? 0.2 : 0.45),
    "fill-rule": "evenodd", "pointer-events": "none",
  });

  if (optResult && optResult.pockets_svg) {
    addEl("path", {
      d: optResult.pockets_svg, fill: "#0f172a", "fill-rule": "evenodd",
      stroke: showHeat ? "#f8fafc" : "#34d399", "stroke-width": 1.4,
      "vector-effect": "non-scaling-stroke", "pointer-events": "none",
    });
  }

  plate.holes.forEach(h => {
    const cfg = holeConfigs.get(h.id);
    const path = addEl("path", {
      d: h.svg_path, fill: ROLE_COLORS[cfg.role],
      "fill-opacity": cfg.role === "ignore" ? 0.35 : 0.9,
      stroke: "#f8fafc", "stroke-dasharray": cfg.role === "ignore" ? "4,3" : "",
      "stroke-width": 1.2, "vector-effect": "non-scaling-stroke",
      class: `hole-path ${selectedIds.has(h.id) ? "hole-selected" : ""}`,
    });
    const title = document.createElementNS(ns, "title");
    title.textContent = `Hole #${h.id} • Ø ${fmtLen(h.diameter_mm)} • ${cfg.role}${(cfg.role.startsWith("load") || cfg.role === "mount_load") ? ` (${cfg.force_n} N)` : ""}`;
    path.appendChild(title);
    path.addEventListener("click", ev => {
      ev.stopPropagation();
      if (ev.shiftKey) selectedIds.has(h.id) ? selectedIds.delete(h.id) : selectedIds.add(h.id);
      else selectedIds = new Set([h.id]);
      renderSVG(); syncInspector();
    });

    if (cfg.role === "load_omni" || cfg.role === "load_dir") {
      const angles = cfg.role === "load_omni" ? [0, 90, 180, 270] : [cfg.angle_deg];
      const len = Math.max(h.diameter_mm * 0.65, 4.5);
      angles.forEach(deg => {
        const rad = (deg * Math.PI) / 180;
        addEl("line", {
          x1: h.cx, y1: -h.cy, x2: h.cx + Math.cos(rad) * len, y2: -(h.cy + Math.sin(rad) * len),
          stroke: "#fca5a5", "stroke-width": 2, "vector-effect": "non-scaling-stroke", "pointer-events": "none",
        });
      });
    }
  });
}

function syncInspector() {
  const count = selectedIds.size;
  document.getElementById("selCount").textContent = count;
  const roleEl = document.getElementById("holeRole");
  const marginEl = document.getElementById("holeMargin");
  roleEl.disabled = count === 0;
  marginEl.disabled = count === 0;
  if (count === 0) { document.getElementById("loadControls").style.display = "none"; return; }

  const first = holeConfigs.get([...selectedIds][0]);
  roleEl.value = first.role;
  marginEl.value = first.margin_mm === null ? "" : mmToUnit(first.margin_mm).toFixed(unit === "in" ? 3 : 1);
  document.getElementById("holeForce").value = first.force_n;
  document.getElementById("holeAngle").value = first.angle_deg;
  document.getElementById("loadControls").style.display = (first.role === "load_omni" || first.role === "load_dir" || first.role === "mount_load") ? "block" : "none";
  document.getElementById("angleRow").style.display = first.role === "load_dir" ? "flex" : "none";
}

function updateSelectedHoles() {
  const role = document.getElementById("holeRole").value;
  const force = parseFloat(document.getElementById("holeForce").value) || 500;
  const angle = parseFloat(document.getElementById("holeAngle").value) || 0;
  const rawM = document.getElementById("holeMargin").value;
  const margin = rawM === "" ? null : unitToMm(parseFloat(rawM));
  selectedIds.forEach(id => holeConfigs.set(id, { id, role, force_n: force, angle_deg: angle, margin_mm: margin }));
  syncInspector(); renderSVG(); schedulePreview();
}

function buildPayload() {
  return {
    thickness_mm: parseFloat(document.getElementById("thicknessMm").value),
    material_id: document.getElementById("materialId").value,
    goal: document.getElementById("optGoal").value,
    wall_margin_mm: parseFloat(document.getElementById("wallMargin").value),
    default_hole_margin_mm: parseFloat(document.getElementById("bossMargin").value),
    min_rib_mm: parseFloat(document.getElementById("minRib").value),
    endmill_diameter_mm: parseFloat(document.getElementById("toolDiam").value),
    target_mass_pct: parseFloat(document.getElementById("targetMass").value),
    quality: document.getElementById("quality").value,
    strategy: document.getElementById("strategy").value,
    cell_size_mm: parseFloat(document.getElementById("cellSize").value),
    frame_stiffness: document.getElementById("frameStiff").checked,
      frame_load_n: parseFloat(document.getElementById("frameLoadN").value),
      lateral_load_n: parseFloat(document.getElementById("lateralLoadN").value),
      fsd_iterations: parseInt(document.getElementById("fsdIterations").value, 10),
      min_safety_factor: parseFloat(document.getElementById("minStressSf").value),
      min_buckling_sf: parseFloat(document.getElementById("minBuckleSf").value),
    holes: [...holeConfigs.values()],
  };
}

function schedulePreview() {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(async () => {
    if (!plate) return;
    const res = await fetch(`/api/plates/${plate.id}/preview`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(buildPayload()),
    });
    if (!res.ok) return;
    const data = await res.json();
    plate.keepout_svg = data.keepout_svg;
    plate.keepout_pct = data.keepout_pct;
    document.getElementById("keepoutPct").textContent = `${data.keepout_pct}%`;
    const warn = document.getElementById("warnBox");
    warn.style.display = data.warning ? "block" : "none";
    warn.textContent = data.warning || "";
    const layer = document.getElementById("keepoutLayer");
    if (layer) layer.setAttribute("d", data.keepout_svg);
  }, 100);
}

async function runOptimization() {
  if (!plate) return;
  const btn = document.getElementById("optimizeBtn");
  btn.disabled = true; btn.textContent = "Running FEA...";
  try {
    const res = await fetch(`/api/plates/${plate.id}/optimize`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(buildPayload()),
    });
    const data = await res.json();
    if (!res.ok) { alert(data.detail || "Optimization failed."); return; }
    optResult = data;
    renderSVG();
    document.getElementById("resultSection").style.display = "block";
    document.getElementById("kpiMass").textContent = `-${data.mass_saved_g} g`;
    document.getElementById("kpiMassSub").textContent = `${data.mass_before_g}g → ${data.mass_after_g}g (-${data.mass_saved_pct}%)`;
    const sfCol = data.safety_factor < 1.5 ? "#ef4444" : (data.safety_factor < 2.5 ? "#facc15" : "#34d399");
    document.getElementById("kpiStress").style.color = sfCol;
    document.getElementById("kpiStress").textContent = `${data.peak_stress_mpa} MPa`;
    document.getElementById("kpiSfSub").textContent = `SF ${data.safety_factor}× (Yield ${data.yield_mpa} MPa)`;
    document.getElementById("kpiDisp").textContent = unit === "in" ? `${(data.max_disp_mm / 25.4).toFixed(4)} in` : `${data.max_disp_mm} mm`;
    const bCol = data.buckling_sf < 2.0 ? "#ef4444" : (data.buckling_sf < 4.0 ? "#facc15" : "#34d399");
    document.getElementById("kpiBuckle").style.color = bCol;
    document.getElementById("kpiBuckle").textContent = data.buckling_sf >= 99 ? ">99×" : `${data.buckling_sf}×`;
    const bw = document.getElementById("buckleWarn");
    const warns = [data.buckling_warning, data.z_bending_warning].filter(Boolean);
    bw.style.display = warns.length ? "block" : "none";
    bw.textContent = warns.join(" | ");
    const gs = document.getElementById("goalStatus");
    if (data.stop_reason) {
      gs.style.display = "block";
      gs.textContent = data.stop_reason;
      gs.style.background = data.goal_met ? "rgba(52,211,153,0.12)" : "rgba(239,68,68,0.15)";
      gs.style.borderColor = data.goal_met ? "rgba(52,211,153,0.35)" : "rgba(239,68,68,0.45)";
      gs.style.color = data.goal_met ? "#a7f3d0" : "#fecaca";
    } else {
      gs.style.display = "none";
    }
    document.getElementById("kpiFooter").textContent = `${data.pockets_count} pockets • ${data.elapsed_s}s • Stiffness kept: ${data.stiffness_retained_pct}% • Z-Bend SF: ${data.z_bending_sf >= 99 ? ">99×" : data.z_bending_sf + "×"}`;
    document.getElementById("cbarPeak").textContent = `${data.peak_stress_mpa} MPa`;
    optimizedPlateIds.add(plate.id);
    document.getElementById("downloadBtn").style.display = "block";
    document.getElementById("downloadStepBtn").style.display = plate.is_step ? "block" : "none";
    renderAssemblyList();
  } finally {
    btn.disabled = false; btn.textContent = "Optimize Plate";
  }
}

function setUnit(u) {
  unit = u;
  document.getElementById("unitMmBtn").classList.toggle("active", u === "mm");
  document.getElementById("unitInBtn").classList.toggle("active", u === "in");
  updateMetaAndSliders();
  if (plate) { renderGroups(); renderSVG(); syncInspector(); }
}

document.getElementById("unitMmBtn").onclick = () => setUnit("mm");
document.getElementById("unitInBtn").onclick = () => setUnit("in");
document.getElementById("demoBtn").onclick = loadDemo;
document.getElementById("autoAssignBtn").onclick = () => autoAssignHoles(true);
document.getElementById("resetViewBtn").onclick = fitView;
document.getElementById("optimizeBtn").onclick = runOptimization;
document.getElementById("downloadBtn").onclick = () => plate && (window.location.href = `/api/plates/${plate.id}/export.dxf`);
document.getElementById("downloadStepBtn").onclick = () => plate && (window.location.href = `/api/plates/${plate.id}/export.step`);
document.getElementById("downloadAsmBtn").onclick = () => assembly && (window.location.href = `/api/assemblies/${assembly.id}/export.step`);
document.getElementById("asmFilter").addEventListener("input", renderAssemblyList);
document.getElementById("showHeatmap").onchange = () => {
  document.getElementById("cbarWrap").style.display = document.getElementById("showHeatmap").checked ? "block" : "none";
  renderSVG();
};
document.getElementById("dxfInput").onchange = e => e.target.files[0] && uploadFile(e.target.files[0]);
document.querySelectorAll(".chip:not(.thick-chip)").forEach(btn => {
  btn.onclick = () => {
    document.getElementById("toolDiam").value = btn.dataset.tool;
    updateMetaAndSliders(); schedulePreview();
  };
});
document.querySelectorAll(".thick-chip").forEach(btn => {
  btn.onclick = () => {
    document.getElementById("thicknessMm").value = btn.dataset.thick;
    updateMetaAndSliders();
  };
});
["holeRole", "holeForce", "holeAngle", "holeMargin"].forEach(id =>
  document.getElementById(id).addEventListener("change", updateSelectedHoles)
);
["thicknessMm", "wallMargin", "bossMargin", "minRib", "toolDiam", "cellSize", "targetMass"].forEach(id =>
  document.getElementById(id).addEventListener("input", () => { updateMetaAndSliders(); schedulePreview(); })
);

vp.addEventListener("dragover", e => { e.preventDefault(); vp.classList.add("drag-over"); });
vp.addEventListener("dragleave", () => vp.classList.remove("drag-over"));
vp.addEventListener("drop", e => { e.preventDefault(); vp.classList.remove("drag-over"); if (e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]); });
vp.addEventListener("wheel", e => {
  e.preventDefault();
  const scale = e.deltaY > 0 ? 1.12 : 0.89;
  const rect = svg.getBoundingClientRect();
  const mx = viewBox.x + ((e.clientX - rect.left) / rect.width) * viewBox.w;
  const my = viewBox.y + ((e.clientY - rect.top) / rect.height) * viewBox.h;
  viewBox.w *= scale; viewBox.h *= scale;
  viewBox.x = mx - ((e.clientX - rect.left) / rect.width) * viewBox.w;
  viewBox.y = my - ((e.clientY - rect.top) / rect.height) * viewBox.h;
  applyViewBox();
}, { passive: false });
vp.addEventListener("mousedown", e => { isPanning = true; didPan = false; panStart = { x: e.clientX, y: e.clientY }; });
window.addEventListener("mouseup", () => { isPanning = false; });
window.addEventListener("mousemove", e => {
  if (!isPanning) return;
  const dx = e.clientX - panStart.x, dy = e.clientY - panStart.y;
  if (Math.abs(dx) > 2 || Math.abs(dy) > 2) didPan = true;
  const rect = svg.getBoundingClientRect();
  viewBox.x -= (dx / rect.width) * viewBox.w;
  viewBox.y -= (dy / rect.height) * viewBox.h;
  panStart = { x: e.clientX, y: e.clientY };
  applyViewBox();
});
svg.addEventListener("click", () => { if (didPan) return; selectedIds.clear(); renderSVG(); syncInspector(); });
window.addEventListener("resize", fitView);



loadDemo();

function syncGoalVisibility() {
  const isAuto = document.getElementById("optGoal").value === "min_sf";
  document.getElementById("targetMassRow").style.display = isAuto ? "none" : "flex";
  document.getElementById("minSfRow").style.display = isAuto ? "flex" : "none";
  document.getElementById("minBuckleRow").style.display = isAuto ? "flex" : "none";
}
document.getElementById("optGoal").addEventListener("change", () => {
  syncGoalVisibility();
  schedulePreview();
});
["minStressSf", "minBuckleSf"].forEach(id => {
  document.getElementById(id).addEventListener("input", updateMetaAndSliders);
});
syncGoalVisibility();

["frameLoadN", "lateralLoadN"].forEach(id => {
  document.getElementById(id).addEventListener("input", updateMetaAndSliders);
});
document.getElementById("frameStiff").addEventListener("change", () => {
  document.getElementById("frameLoadRow").style.display = document.getElementById("frameStiff").checked ? "flex" : "none";
});
