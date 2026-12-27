const ROLE_COLORS = {
  none: "#64748b", fixed: "#3b82f6", load_omni: "#ef4444",
  load_dir: "#f97316", keepout: "#f59e0b", ignore: "#1e293b",
};

let plate = null;
let pocketsSvg = "";
let holeConfigs = new Map();
let selectedIds = new Set();
let viewBox = { x: 0, y: 0, w: 300, h: 120 };
let isPanning = false, didPan = false, panStart = { x: 0, y: 0 };
let previewTimer = null;

const svg = document.getElementById("canvas");
const vp = document.getElementById("viewport");

async function loadDemo() {
  const res = await fetch("/api/demo", { method: "POST" });
  setPlate(await res.json());
}

async function uploadFile(file) {
  const fd = new FormData();
  fd.append("file", file);
  const res = await fetch("/api/upload", { method: "POST", body: fd });
  if (!res.ok) { alert((await res.json()).detail); return; }
  setPlate(await res.json());
}

function setPlate(data) {
  plate = data;
  pocketsSvg = "";
  holeConfigs = new Map(
    data.holes.map(h => [h.id, { id: h.id, role: "none", force_n: 500, angle_deg: 0, margin_mm: null }])
  );
  selectedIds.clear();
  document.getElementById("plateMeta").textContent =
    `${plate.name} • ${plate.width_mm} × ${plate.height_mm} mm • ${plate.holes.length} găuri`;
  document.getElementById("keepoutPct").textContent = `${plate.keepout_pct}%`;
  document.getElementById("warnBox").style.display = "none";
  document.getElementById("resultSection").style.display = "none";
  document.getElementById("downloadBtn").style.display = "none";
  fitView();
  renderGroups();
  renderSVG();
  syncInspector();
  schedulePreview();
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
  const cx = (minx + maxx) / 2, cy = -(miny + maxy) / 2;
  viewBox = { x: cx - vw / 2, y: cy - vh / 2, w: vw, h: vh };
  applyViewBox();
}

function applyViewBox() {
  svg.setAttribute("viewBox", `${viewBox.x} ${viewBox.y} ${viewBox.w} ${viewBox.h}`);
}

function renderGroups() {
  const box = document.getElementById("groupsList");
  box.innerHTML = "";
  if (!plate.diameter_groups.length) {
    box.innerHTML = `<span style="font-size:12px;color:var(--muted);">Nicio gaură detectată.</span>`;
    return;
  }
  plate.diameter_groups.forEach(g => {
    const btn = document.createElement("button");
    btn.className = "group-btn";
    btn.innerHTML = `<span>Ø ${g.diameter_mm.toFixed(1)} mm</span><span class="badge">${g.count} buc</span>`;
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

  addEl("path", {
    d: plate.plate_svg, fill: "#475569", "fill-rule": "evenodd",
    stroke: "#cbd5e1", "stroke-width": 1.6, "vector-effect": "non-scaling-stroke",
  });

  addEl("path", {
    id: "keepoutLayer", d: plate.keepout_svg, fill: "#2563eb",
    "fill-opacity": pocketsSvg ? 0.22 : 0.45, "fill-rule": "evenodd", "pointer-events": "none",
  });

  if (pocketsSvg) {
    addEl("path", {
      d: pocketsSvg, fill: "#0f172a", "fill-rule": "evenodd",
      stroke: "#34d399", "stroke-width": 1.5, "vector-effect": "non-scaling-stroke", "pointer-events": "none",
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
    title.textContent = `Gaură #${h.id} • Ø ${h.diameter_mm} mm • rol: ${cfg.role}`;
    path.appendChild(title);

    path.addEventListener("click", ev => {
      ev.stopPropagation();
      if (ev.shiftKey) selectedIds.has(h.id) ? selectedIds.delete(h.id) : selectedIds.add(h.id);
      else selectedIds = new Set([h.id]);
      renderSVG();
      syncInspector();
    });

    if (cfg.role === "load_omni" || cfg.role === "load_dir") {
      const angles = cfg.role === "load_omni" ? [0, 90, 180, 270] : [cfg.angle_deg];
      const len = Math.max(h.diameter_mm * 0.75, 8);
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
  const loadCtrl = document.getElementById("loadControls");
  roleEl.disabled = count === 0;
  marginEl.disabled = count === 0;
  if (count === 0) { loadCtrl.style.display = "none"; return; }

  const first = holeConfigs.get([...selectedIds][0]);
  roleEl.value = first.role;
  marginEl.value = first.margin_mm ?? "";
  document.getElementById("holeForce").value = first.force_n;
  document.getElementById("holeAngle").value = first.angle_deg;
  loadCtrl.style.display = (first.role === "load_omni" || first.role === "load_dir") ? "block" : "none";
  document.getElementById("angleRow").style.display = first.role === "load_dir" ? "flex" : "none";
}

function updateSelectedHoles() {
  const role = document.getElementById("holeRole").value;
  const force = parseFloat(document.getElementById("holeForce").value) || 500;
  const angle = parseFloat(document.getElementById("holeAngle").value) || 0;
  const marginRaw = document.getElementById("holeMargin").value;
  const margin = marginRaw === "" ? null : parseFloat(marginRaw);
  selectedIds.forEach(id => holeConfigs.set(id, { id, role, force_n: force, angle_deg: angle, margin_mm: margin }));
  syncInspector();
  renderSVG();
  schedulePreview();
}

function buildPayload() {
  return {
    wall_margin_mm: parseFloat(document.getElementById("wallMargin").value),
    default_hole_margin_mm: parseFloat(document.getElementById("bossMargin").value),
    min_rib_mm: parseFloat(document.getElementById("minRib").value),
    endmill_diameter_mm: parseFloat(document.getElementById("toolDiam").value),
    target_mass_pct: parseFloat(document.getElementById("targetMass").value),
    quality: document.getElementById("quality").value,
    pocket_style: document.getElementById("pocketStyle").value,
    frame_stiffness: document.getElementById("frameStiff").checked,
    holes: [...holeConfigs.values()],
  };
}

function schedulePreview() {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(async () => {
    if (!plate) return;
    const res = await fetch(`/api/plates/${plate.id}/preview`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildPayload()),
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
  btn.disabled = true;
  btn.textContent = "Se calculează FEA + SIMP...";
  try {
    const res = await fetch(`/api/plates/${plate.id}/optimize`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildPayload()),
    });
    const data = await res.json();
    if (!res.ok) { alert(data.detail || "Eroare la optimizare."); return; }
    pocketsSvg = data.pockets_svg;
    renderSVG();
    document.getElementById("resultSection").style.display = "block";
    document.getElementById("resultStats").innerHTML =
      `Masă finală: <b style="color:#34d399">${data.final_mass_pct}%</b> (−${data.mass_saved_pct}% greutate)<br>` +
      `Buzunare CNC: <b>${data.pockets_count}</b> • Grilă: ${data.grid_shape[0]}×${data.grid_shape[1]}<br>` +
      `Convergență: ${data.iterations} iterații în <b>${data.elapsed_s}s</b>`;
    document.getElementById("downloadBtn").style.display = "block";
  } finally {
    btn.disabled = false;
    btn.textContent = "Optimizează Placa (SIMP)";
  }
}

document.getElementById("demoBtn").onclick = loadDemo;
document.getElementById("resetViewBtn").onclick = fitView;
document.getElementById("optimizeBtn").onclick = runOptimization;
document.getElementById("downloadBtn").onclick = () => {
  if (plate) window.location.href = `/api/plates/${plate.id}/export.dxf`;
};
document.getElementById("dxfInput").onchange = e => e.target.files[0] && uploadFile(e.target.files[0]);
["holeRole", "holeForce", "holeAngle", "holeMargin"].forEach(id =>
  document.getElementById(id).addEventListener("change", updateSelectedHoles)
);
[
  ["wallMargin", "wallVal"], ["bossMargin", "bossVal"], ["minRib", "ribVal"],
  ["toolDiam", "toolVal"], ["targetMass", "massVal"],
].forEach(([inId, outId]) => {
  document.getElementById(inId).addEventListener("input", e => {
    document.getElementById(outId).textContent = e.target.value;
    schedulePreview();
  });
});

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
