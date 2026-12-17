"use strict";

// Call the API on the same host:port that served this page (VPS :8019, local
// :8000, nginx :80, SSH tunnel, …). Only Live Server / Vite on localhost need
// a hardcoded backend, because those are a different origin from uvicorn.
const API_BASE = (() => {
  const { hostname, port } = window.location;
  const local = hostname === "localhost" || hostname === "127.0.0.1";
  const livePreview = new Set(["5500", "5501", "5173", "3000", "8080"]);
  if (local && livePreview.has(port)) {
    return "http://127.0.0.1:8000";
  }
  return "";
})();

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const previewRow = document.getElementById("preview-row");
const previewImg = document.getElementById("preview-img");
const previewName = document.getElementById("preview-name");
const previewSize = document.getElementById("preview-size");
const analyzeBtn = document.getElementById("analyze-btn");
const clearBtn = document.getElementById("clear-btn");
const loader = document.getElementById("loader");
const loaderText = document.getElementById("loader-text");
const errorBox = document.getElementById("error-box");
const resultsSection = document.getElementById("results");

let selectedFile = null;
let lastRequestId = null;
let lastDetections = [];
let lastGallery = [];
let lastTimingsMs = null;
let skuCatalog = [];
let productFilter = null;
let cropFilter = "all";
let reviewTab = "crops";
let catalogQuery = "";
let hoveredDetId = null;

const PACKAGING_TYPES = ["bottle", "can", "carton"];
const NEW_SKU_VALUE = "__new__";
const SHELF_REASONS = [
  ["missing_products", "Missing products"],
  ["extra_detections", "False detections"],
  ["bad_boxes", "Boxes poorly fitted"],
  ["wrong_counts", "Wrong facing counts"],
  ["other", "Other"],
];
const CROP_REASONS = [
  ["wrong_sku", "Wrong SKU match"],
  ["should_be_unknown", "Should be unknown"],
  ["should_be_recognized", "Should be recognized"],
  ["not_a_product", "Not a product"],
  ["other", "Other"],
];

let lastSourceFilename = "";
let reportedCropIds = new Set();
let shelfReportCount = 0;
let reportTarget = null;
let reportReason = "";

/* ---------------- upload handling ---------------- */

dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") fileInput.click();
});

["dragenter", "dragover"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  })
);
["dragleave", "drop"].forEach((evt) =>
  dropzone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
  })
);
dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer.files[0];
  if (file) setFile(file);
});
fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) setFile(fileInput.files[0]);
});

function setFile(file) {
  if (!file.type.startsWith("image/")) {
    showError("Please choose an image file (JPG or PNG).");
    return;
  }
  selectedFile = file;
  lastSourceFilename = file.name || "";
  hideError();
  previewImg.src = URL.createObjectURL(file);
  previewName.textContent = file.name;
  previewSize.textContent = formatBytes(file.size);
  previewRow.classList.remove("hidden");
  resultsSection.classList.add("hidden");
}

clearBtn.addEventListener("click", () => {
  selectedFile = null;
  lastSourceFilename = "";
  fileInput.value = "";
  previewRow.classList.add("hidden");
  resultsSection.classList.add("hidden");
  hideError();
});

/* ---------------- analyze ---------------- */

analyzeBtn.addEventListener("click", async () => {
  if (!selectedFile) return;

  analyzeBtn.disabled = true;
  loader.classList.remove("hidden");
  loaderText.textContent = "Analyzing shelf\u2026";
  hideError();
  resultsSection.classList.add("hidden");

  const form = new FormData();
  form.append("file", selectedFile);

  try {
    const resp = await fetch(`${API_BASE}/api/analyze`, {
      method: "POST",
      body: form,
    });
    if (!resp.ok) {
      const detail = await resp.json().catch(() => ({}));
      throw new Error(detail.detail || `Server error (${resp.status})`);
    }
    const data = await resp.json();
    skuCatalog = await loadSkus();
    renderResults(data);
  } catch (err) {
    showError(err.message || "Something went wrong.");
  } finally {
    analyzeBtn.disabled = false;
    loader.classList.add("hidden");
  }
});

/* ---------------- rendering ---------------- */

function renderResults(data) {
  lastRequestId = data.request_id || null;
  lastDetections = (data.detections || []).map((d) => ({
    ...d,
    origSkuId: d.sku_id || null,
    origPackaging: d.packaging || null,
    origStatus: d.status,
  }));
  lastGallery = (data.gallery || []).map((g) => ({ ...g }));
  lastTimingsMs = data.timings_ms || null;
  reportedCropIds = new Set();
  shelfReportCount = 0;
  showShelfReportStatus("");
  productFilter = null;
  cropFilter = "all";
  reviewTab = "crops";
  catalogQuery = "";
  hoveredDetId = null;
  hideShelfTooltip();
  const catalogSearch = document.getElementById("catalog-search");
  if (catalogSearch) catalogSearch.value = "";
  showSaveStatus("");
  setReviewTab("crops");

  const plainUrl = apiUrl(data.image.plain_url || data.image.annotated_url) + "?t=" + Date.now();
  const annotatedUrl = apiUrl(data.image.annotated_url) + "?t=" + Date.now();
  const shelfImg = document.getElementById("annotated-img");
  shelfImg.onload = () => drawBoxes();
  shelfImg.src = plainUrl;
  document.getElementById("annotated-link").href = annotatedUrl;

  renderStats();
  renderGallery();
  applyView();

  resultsSection.classList.remove("hidden");
  resultsSection.scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderStats() {
  const recognized = lastDetections.filter((d) => d.status === "recognized").length;
  const unknown = lastDetections.length - recognized;
  const changed = lastDetections.filter(isDirty).length;
  const seconds =
    lastTimingsMs && lastTimingsMs.total != null
      ? (lastTimingsMs.total / 1000).toFixed(1) + "s"
      : "\u2014";
  document.getElementById("stats-row").innerHTML = `
    ${statCard(lastDetections.length, "Products detected", "", "all")}
    ${statCard(recognized, "Recognized", "stat-green", "recognized")}
    ${statCard(unknown, "Unknown", "stat-orange", "unknown")}
    ${statCard(changed, "Changed", "stat-blue", "changed")}
    ${statCard(seconds, "Processing time", "")}
  `;

  const unknownBtn = document.getElementById("unknown-summary");
  unknownBtn.disabled = unknown === 0;
  unknownBtn.innerHTML = unknown
    ? `<strong>${unknown}</strong> unmatched product${unknown === 1 ? "" : "s"}`
    : "No unmatched products.";
}

function skuMetaOf(skuId, packaging) {
  if (!skuId) return null;
  if (packaging) {
    const exact = skuCatalog.find((s) => s.sku_id === skuId && s.packaging_type === packaging);
    if (exact) return exact;
    const gal = lastGallery.find((g) => g.sku_id === skuId && g.packaging_type === packaging);
    if (gal) return gal;
  }
  return (
    skuCatalog.find((s) => s.sku_id === skuId) ||
    lastGallery.find((g) => g.sku_id === skuId) ||
    null
  );
}

function displayNameOf(skuId, packaging, directDisplay) {
  if (directDisplay) return directDisplay;
  if (!skuId) return "";
  const m = skuMetaOf(skuId, packaging);
  return (m && m.display_name) || skuId;
}

function extIdOf(skuId, packaging, directExt) {
  if (directExt) return directExt;
  if (!skuId) return "";
  const m = skuMetaOf(skuId, packaging);
  return (m && m.external_id) || "";
}

function slugifyDesignation(text) {
  return String(text || "")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 64);
}

function renderGallery() {
  const galleryList = document.getElementById("gallery-list");
  const q = catalogQuery.trim().toLowerCase();
  const items = lastGallery.filter((g) => {
    if (g.count <= 0) return false;
    if (!q) return true;
    const hay = `${displayNameOf(g.sku_id, g.packaging_type, g.display_name)} ${g.external_id || ""} ${g.sku_id} ${g.packaging_type}`.toLowerCase();
    return hay.includes(q);
  });
  if (!items.length) {
    galleryList.innerHTML = `<p class="card-sub">No matching catalog SKUs with facings on this shelf.</p>`;
    return;
  }
  galleryList.innerHTML = items
    .map((g) => {
      const disp = displayNameOf(g.sku_id, g.packaging_type, g.display_name);
      const ext = extIdOf(g.sku_id, g.packaging_type, g.external_id);
      return `
      <div class="gallery-item clickable"
           data-sku="${escapeAttr(g.sku_id)}"
           data-pack="${escapeAttr(g.packaging_type)}"
           role="button" tabindex="0">
        <img class="gallery-thumb" src="${apiUrl(g.image_url)}" alt="${escapeAttr(disp)}" loading="lazy" />
        <div class="gallery-info">
          <div class="gallery-sku">${escapeHtml(disp)}</div>
          <div class="gallery-pack">${escapeHtml(g.packaging_type)}${ext ? `<span class="ext-badge">${escapeHtml(ext)}</span>` : ""}</div>
        </div>
        <span class="count-badge">\u00d7 ${g.count}</span>
      </div>`;
    })
    .join("");
}

function statCard(value, label, cls, filter) {
  const extra = filter ? ` clickable" data-filter="${filter}` : "";
  return `
    <div class="stat ${cls}${extra}">
      <div class="stat-value">${value}</div>
      <div class="stat-label">${label}</div>
    </div>`;
}

function scopedDetections() {
  if (!productFilter) return lastDetections;
  return lastDetections.filter(
    (d) =>
      d.status === "recognized" &&
      d.sku_id === productFilter.sku_id &&
      d.packaging === productFilter.packaging
  );
}

function filteredDetections() {
  const scoped = scopedDetections();
  if (cropFilter === "all") return scoped;
  if (cropFilter === "changed") return scoped.filter(isDirty);
  return scoped.filter((d) => d.status === cropFilter);
}

function applyView() {
  const scoped = scopedDetections();
  const counts = {
    all: scoped.length,
    recognized: scoped.filter((d) => d.status === "recognized").length,
    unknown: scoped.filter((d) => d.status !== "recognized").length,
    changed: scoped.filter(isDirty).length,
  };
  document.querySelectorAll("#crop-filters .chip").forEach((btn) => {
    const key = btn.dataset.filter;
    const label = key.charAt(0).toUpperCase() + key.slice(1);
    btn.innerHTML = `${label} <span class="chip-count">${counts[key]}</span>`;
    btn.classList.toggle("chip-active", key === cropFilter);
  });

  document.querySelectorAll(".gallery-item").forEach((el) => {
    const on =
      productFilter &&
      el.dataset.sku === productFilter.sku_id &&
      el.dataset.pack === productFilter.packaging;
    el.classList.toggle("selected", Boolean(on));
  });
  document
    .getElementById("unknown-summary")
    .classList.toggle("selected", !productFilter && cropFilter === "unknown");

  const note = document.getElementById("shelf-filter-note");
  if (productFilter) {
    note.classList.remove("hidden");
    const filterName = displayNameOf(productFilter.sku_id, productFilter.packaging);
    note.innerHTML = `Showing <strong>${escapeHtml(filterName)}</strong> \u00b7 ${escapeHtml(productFilter.packaging)} <button type="button" id="clear-shelf-filter">Show all</button>`;
  } else if (cropFilter === "unknown") {
    note.classList.remove("hidden");
    note.innerHTML = `Showing unknown products <button type="button" id="clear-shelf-filter">Show all</button>`;
  } else if (cropFilter === "recognized") {
    note.classList.remove("hidden");
    note.innerHTML = `Showing recognized products <button type="button" id="clear-shelf-filter">Show all</button>`;
  } else if (cropFilter === "changed") {
    note.classList.remove("hidden");
    note.innerHTML = `Showing changed crops <button type="button" id="clear-shelf-filter">Show all</button>`;
  } else {
    note.classList.add("hidden");
    note.innerHTML = "";
  }

  const shown = filteredDetections();
  document.getElementById("crop-count").textContent = shown.length;
  renderCrops(shown);
  updateSaveBar();
  drawBoxes();
}

function drawBoxes() {
  const img = document.getElementById("annotated-img");
  const canvas = document.getElementById("box-canvas");
  if (!img.naturalWidth) return;
  if (canvas.width !== img.naturalWidth) canvas.width = img.naturalWidth;
  if (canvas.height !== img.naturalHeight) canvas.height = img.naturalHeight;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const thick = Math.max(2, Math.round(Math.min(canvas.width, canvas.height) / 400));
  const dets = filteredDetections();
  let hoveredDet = null;

  ctx.lineWidth = thick;
  for (const det of dets) {
    if (det.id === hoveredDetId) {
      hoveredDet = det;
      continue;
    }
    const [x1, y1, x2, y2] = det.box;
    ctx.strokeStyle = det.status === "recognized" ? "rgb(80, 175, 76)" : "rgb(255, 152, 0)";
    ctx.strokeRect(x1 + thick / 2, y1 + thick / 2, x2 - x1 - thick, y2 - y1 - thick);
  }

  if (hoveredDet) {
    const [x1, y1, x2, y2] = hoveredDet.box;
    const hiThick = Math.max(thick + 2, Math.round(thick * 1.9));
    const isRec = hoveredDet.status === "recognized";
    ctx.fillStyle = isRec ? "rgba(80, 175, 76, 0.20)" : "rgba(255, 152, 0, 0.22)";
    ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
    ctx.lineWidth = hiThick;
    ctx.strokeStyle = isRec ? "rgb(34, 197, 94)" : "rgb(249, 115, 22)";
    ctx.strokeRect(x1 + hiThick / 2, y1 + hiThick / 2, x2 - x1 - hiThick, y2 - y1 - hiThick);
  }
}

function hideShelfTooltip() {
  const tip = document.getElementById("shelf-tooltip");
  const stage = document.getElementById("annotated-link");
  if (tip) {
    tip.classList.add("hidden");
    tip.setAttribute("aria-hidden", "true");
  }
  if (stage) stage.classList.remove("hovering-box");
}

function hitTestShelfDetection(clientX, clientY) {
  const img = document.getElementById("annotated-img");
  if (!img || !img.naturalWidth) return null;
  const rect = img.getBoundingClientRect();
  if (rect.width <= 0 || rect.height <= 0) return null;
  const ix = ((clientX - rect.left) / rect.width) * img.naturalWidth;
  const iy = ((clientY - rect.top) / rect.height) * img.naturalHeight;
  let best = null;
  let bestArea = Infinity;
  for (const det of filteredDetections()) {
    const [x1, y1, x2, y2] = det.box;
    if (ix >= x1 && ix <= x2 && iy >= y1 && iy <= y2) {
      const area = (x2 - x1) * (y2 - y1);
      if (area < bestArea) {
        bestArea = area;
        best = det;
      }
    }
  }
  return best;
}

function renderShelfTooltip(det, clientX, clientY) {
  const tip = document.getElementById("shelf-tooltip");
  const stage = document.getElementById("annotated-link");
  if (!tip || !stage) return;

  const dirty = isDirty(det);
  const recognized = det.status === "recognized";
  const pillClass = dirty ? "changed" : recognized ? "match" : "unknown";
  const pillText = dirty ? "changed" : recognized ? "match" : "unknown";
  const label = cropLabel(det);
  const ext = recognized ? extIdOf(det.sku_id, det.packaging, det.external_id) : "";
  const parts = [];
  if (!recognized && det.reason) parts.push(det.reason);
  if (det.similarity != null) parts.push(`sim ${(det.similarity * 100).toFixed(0)}%`);
  if (det.det_conf != null) parts.push(`conf ${(det.det_conf * 100).toFixed(0)}%`);

  tip.innerHTML = `
    <div class="shelf-tooltip-head">
      <span class="shelf-tooltip-pill ${pillClass}">${pillText}</span>
      ${ext ? `<span class="shelf-tooltip-ext">${escapeHtml(ext)}</span>` : ""}
    </div>
    <div class="shelf-tooltip-name">${escapeHtml(label)}</div>
    <div class="shelf-tooltip-meta">${escapeHtml(parts.join(" \u00b7 "))}</div>
    <div class="shelf-tooltip-hint">Click to jump to crop</div>
  `;
  tip.classList.remove("hidden");
  tip.setAttribute("aria-hidden", "false");
  stage.classList.add("hovering-box");

  const stageRect = stage.getBoundingClientRect();
  const offset = 14;
  let left = clientX - stageRect.left + offset;
  let top = clientY - stageRect.top + offset;
  const tipW = tip.offsetWidth || 220;
  const tipH = tip.offsetHeight || 84;
  if (left + tipW > stageRect.width - 8) {
    left = Math.max(8, clientX - stageRect.left - tipW - offset);
  }
  if (top + tipH > stageRect.height - 8) {
    top = Math.max(8, clientY - stageRect.top - tipH - offset);
  }
  tip.style.left = `${Math.round(left)}px`;
  tip.style.top = `${Math.round(top)}px`;
}

(function bindShelfHover() {
  const stage = document.getElementById("annotated-link");
  if (!stage) return;

  stage.addEventListener("mousemove", (e) => {
    const det = hitTestShelfDetection(e.clientX, e.clientY);
    const nextId = det ? det.id : null;
    if (nextId !== hoveredDetId) {
      hoveredDetId = nextId;
      drawBoxes();
    }
    if (det) {
      renderShelfTooltip(det, e.clientX, e.clientY);
    } else {
      hideShelfTooltip();
    }
  });

  stage.addEventListener("mouseleave", () => {
    if (hoveredDetId !== null) {
      hoveredDetId = null;
      drawBoxes();
    }
    hideShelfTooltip();
  });

  stage.addEventListener("click", (e) => {
    const det = hitTestShelfDetection(e.clientX, e.clientY);
    if (!det) return;
    e.preventDefault();
    setReviewTab("crops");
    const card = document.querySelector(`#crops-grid .crop-card[data-det-id="${det.id}"]`);
    if (card) {
      card.scrollIntoView({ behavior: "smooth", block: "center" });
      card.classList.add("crop-flash");
      setTimeout(() => card.classList.remove("crop-flash"), 1400);
    }
  });
})();

function selectProduct(sku, packaging) {
  if (
    productFilter &&
    productFilter.sku_id === sku &&
    productFilter.packaging === packaging
  ) {
    productFilter = null;
  } else {
    productFilter = { sku_id: sku, packaging: packaging };
    cropFilter = "all";
    setReviewTab("crops");
  }
  applyView();
}

document.getElementById("gallery-list").addEventListener("click", (e) => {
  const item = e.target.closest(".gallery-item.clickable");
  if (!item) return;
  selectProduct(item.dataset.sku, item.dataset.pack);
});
document.getElementById("gallery-list").addEventListener("keydown", (e) => {
  if (e.key !== "Enter" && e.key !== " ") return;
  const item = e.target.closest(".gallery-item.clickable");
  if (!item) return;
  e.preventDefault();
  selectProduct(item.dataset.sku, item.dataset.pack);
});

document.getElementById("unknown-summary").addEventListener("click", () => {
  if (document.getElementById("unknown-summary").disabled) return;
  productFilter = null;
  cropFilter = cropFilter === "unknown" ? "all" : "unknown";
  setReviewTab("crops");
  applyView();
});

document.getElementById("stats-row").addEventListener("click", (e) => {
  const stat = e.target.closest(".stat.clickable");
  if (!stat) return;
  productFilter = null;
  cropFilter = stat.dataset.filter || "all";
  setReviewTab("crops");
  applyView();
});

document.getElementById("results").addEventListener("click", (e) => {
  if (e.target.id !== "clear-shelf-filter") return;
  productFilter = null;
  cropFilter = "all";
  applyView();
});

function cropLabel(d) {
  if (isDirty(d)) {
    const { pack, sku, displayName, creating } = intendedAssignment(d);
    const name = creating
      ? displayName || sku || "new SKU"
      : sku
        ? displayNameOf(sku, pack)
        : "unassigned";
    return pack ? `${name} \u00b7 ${pack}` : name;
  }
  const recognized = d.status === "recognized";
  if (recognized) {
    const disp = displayNameOf(d.sku_id, d.packaging, d.display_name);
    return d.packaging ? `${disp} \u00b7 ${d.packaging}` : disp;
  }
  const best = d.sku_id ? displayNameOf(d.sku_id, d.packaging, d.best_display_name) : "";
  return best ? `unknown \u00b7 best ${best}` : "unknown";
}

function editorPackaging(d) {
  return d.editPackaging != null ? d.editPackaging : d.packaging || "";
}

function editorSku(d) {
  if (d.editSku != null) return d.editSku;
  return d.status === "recognized" && d.sku_id ? d.sku_id : "";
}

function detectionById(id) {
  return lastDetections.find((d) => d.id === id);
}

function skuOptionsFor(packaging) {
  const seen = new Map();
  for (const s of skuCatalog) {
    if (s.packaging_type !== packaging) continue;
    if (!seen.has(s.sku_id)) {
      seen.set(s.sku_id, {
        sku_id: s.sku_id,
        display_name: s.display_name || s.sku_id,
        external_id: s.external_id || "",
      });
    }
  }
  return [...seen.values()].sort((a, b) => a.display_name.localeCompare(b.display_name));
}

function skuMenuHtml(packaging, query, selected) {
  const q = (query || "").trim().toLowerCase();
  const options = skuOptionsFor(packaging).filter((opt) => {
    if (!q) return true;
    return (
      opt.display_name.toLowerCase().includes(q) ||
      opt.external_id.toLowerCase().includes(q) ||
      opt.sku_id.toLowerCase().includes(q)
    );
  });
  const items = [
    `<button type="button" class="sku-option sku-option-new${selected === NEW_SKU_VALUE ? " selected" : ""}" data-sku="${NEW_SKU_VALUE}">Create new SKU\u2026</button>`,
  ];
  for (const opt of options.slice(0, 80)) {
    const sel = opt.sku_id === selected ? " selected" : "";
    items.push(
      `<button type="button" class="sku-option${sel}" data-sku="${escapeAttr(opt.sku_id)}">${escapeHtml(opt.display_name)}${opt.external_id ? `<span class="sku-option-sub">${escapeHtml(opt.external_id)}</span>` : ""}</button>`
    );
  }
  if (!options.length) {
    items.push(`<div class="sku-empty">No SKU matches</div>`);
  }
  return items.join("");
}

function packagingOptionsHtml(selected) {
  const opts = [
    `<option value=""${selected ? "" : " selected"}>Select</option>`,
  ];
  for (const pack of PACKAGING_TYPES) {
    const sel = pack === selected ? " selected" : "";
    opts.push(`<option value="${pack}"${sel}>${pack}</option>`);
  }
  return opts.join("");
}

function renderCrops(items) {
  const grid = document.getElementById("crops-grid");
  grid.innerHTML = items.map((d) => cropCardHtml(d)).join("");
}

function intendedAssignment(d) {
  const pack = editorPackaging(d);
  let sku = editorSku(d);
  const creating = sku === NEW_SKU_VALUE;
  const displayName = creating ? (d.editNewDisplay || "").trim() : "";
  const externalId = creating ? (d.editNewExt || "").trim() : "";
  if (creating) {
    sku = (d.editNewSku || "").trim() || slugifyDesignation(displayName);
  }
  return { pack, sku, displayName, externalId, creating };
}

function isDirty(d) {
  const { pack, sku, displayName, creating } = intendedAssignment(d);
  if (creating) return Boolean(pack || sku || displayName || editorSku(d) === NEW_SKU_VALUE);
  const origSku = d.origStatus === "recognized" ? d.origSkuId || "" : "";
  const origPack = d.origStatus === "recognized" ? d.origPackaging || "" : "";
  if (!pack && !sku) return false;
  return sku !== origSku || pack !== origPack;
}

function isReadyToSave(d) {
  if (!isDirty(d)) return false;
  const { pack, sku } = intendedAssignment(d);
  return Boolean(pack && sku);
}

function cropCardHtml(d) {
  const recognized = d.status === "recognized";
  const label = cropLabel(d);
  const ext = recognized ? extIdOf(d.sku_id, d.packaging, d.external_id) : "";
  const sim =
    d.similarity != null ? `sim ${d.similarity.toFixed(2)} \u00b7 ` : "";
  const why = !recognized && d.reason ? `${d.reason} \u00b7 ` : "";
  const pack = editorPackaging(d);
  const sku = editorSku(d);
  const isNew = sku === NEW_SKU_VALUE;
  const dirty = isDirty(d);
  const saved = Boolean(d.saved) && !dirty;
  const searchValue =
    d.skuMenuOpen && d.editSkuQuery != null
      ? d.editSkuQuery
      : sku && sku !== NEW_SKU_VALUE
        ? displayNameOf(sku, pack, d.display_name)
        : "";
  let tagClass = "tag-unknown";
  let tagText = "unknown";
  if (saved) {
    tagClass = "tag-saved";
    tagText = "saved";
  } else if (dirty) {
    tagClass = "tag-changed";
    tagText = "changed";
  } else if (recognized) {
    tagClass = "tag-recognized";
    tagText = "match";
  }
  const cardClass = [
    "crop-card",
    dirty ? "crop-dirty" : "",
    saved ? "crop-saved" : "",
    d.saveError ? "crop-error" : "",
    d.skuMenuOpen ? "crop-picking" : "",
    reportedCropIds.has(d.id) ? "crop-reported" : "",
  ]
    .filter(Boolean)
    .join(" ");
  return `
    <div class="${cardClass}" data-det-id="${d.id}">
      <img class="crop-img" src="${apiUrl(d.crop_url)}" alt="${escapeAttr(label)}" loading="lazy" title="Click to enlarge" />
      <div class="crop-body">
        <span class="tag ${tagClass}">${tagText}</span>${ext ? `<span class="ext-badge">${escapeHtml(ext)}</span>` : ""}
        <div class="crop-label">${escapeHtml(label)}</div>
        <div class="crop-sim">${escapeHtml(why)}${escapeHtml(sim)}conf ${d.det_conf.toFixed(2)}</div>
        <div class="crop-editor">
          <label class="crop-field">
            <span>Packaging</span>
            <select class="crop-pack">${packagingOptionsHtml(pack)}</select>
          </label>
          <label class="crop-field">
            <span>Product</span>
            <div class="sku-picker">
              <input class="sku-search" type="search" autocomplete="off" spellcheck="false"
                     placeholder="${pack ? "Search product or ID\u2026" : "Pick packaging first"}"
                     ${pack ? "" : " disabled"} value="${escapeAttr(searchValue)}" />
              <div class="sku-menu${d.skuMenuOpen ? "" : " hidden"}">${skuMenuHtml(pack, d.editSkuQuery || "", sku)}</div>
            </div>
          </label>
          <input class="crop-new-sku crop-new-display${isNew ? "" : " hidden"}" type="text"
                 placeholder="Product designation (e.g. Ifri Orange 1.25L)" value="${escapeAttr(d.editNewDisplay || "")}" />
          <input class="crop-new-sku crop-new-ext${isNew ? "" : " hidden"}" type="text" spellcheck="false"
                 placeholder="External ID / barcode (optional)" value="${escapeAttr(d.editNewExt || "")}" />
          ${dirty ? `<button type="button" class="crop-reset">Reset</button>` : ""}
          <button type="button" class="crop-report">${reportedCropIds.has(d.id) ? "Reported \u2014 report again" : "Report crop"}</button>
          <p class="crop-save-msg${d.saveError ? "" : " hidden"}">${escapeHtml(d.saveError || "")}</p>
        </div>
      </div>
    </div>`;
}

document.getElementById("crop-filters").addEventListener("click", (e) => {
  const btn = e.target.closest(".chip");
  if (!btn) return;
  cropFilter = btn.dataset.filter;
  if (cropFilter === "unknown") productFilter = null;
  applyView();
});

/* ---------------- crop lightbox ---------------- */

const cropLightbox = document.getElementById("crop-lightbox");
const lightboxImg = document.getElementById("lightbox-img");
const lightboxCaption = document.getElementById("lightbox-caption");

document.getElementById("crops-grid").addEventListener("click", (e) => {
  const reportBtn = e.target.closest(".crop-report");
  if (reportBtn) {
    const card = reportBtn.closest(".crop-card");
    const det = card ? detectionById(Number(card.dataset.detId)) : null;
    if (det) openReportModal("crop", det);
    return;
  }

  const resetBtn = e.target.closest(".crop-reset");
  if (resetBtn) {
    const card = resetBtn.closest(".crop-card");
    const det = card ? detectionById(Number(card.dataset.detId)) : null;
    if (det) {
      resetDetection(det);
      refreshAfterCorrection();
    }
    return;
  }

  const option = e.target.closest(".sku-option");
  if (option) {
    const card = option.closest(".crop-card");
    const det = card ? detectionById(Number(card.dataset.detId)) : null;
    if (det) {
      det.editSku = option.dataset.sku;
      det.skuMenuOpen = false;
      det.editSkuQuery = null;
      det.saveError = "";
      applyLocalAssignment(det);
      refreshAfterCorrection();
    }
    return;
  }

  if (!e.target.closest(".crop-img")) return;
  const card = e.target.closest(".crop-card");
  if (!card) return;
  const d = detectionById(Number(card.dataset.detId));
  if (!d) return;

  const recognized = d.status === "recognized";
  const label = cropLabel(d);
  const sim =
    d.similarity != null ? `similarity ${d.similarity.toFixed(2)} · ` : "";
  const margin =
    d.margin != null ? `margin ${d.margin.toFixed(4)} · ` : "";
  const why = !recognized && d.reason ? `${d.reason} · ` : "";

  lightboxImg.src = apiUrl(d.crop_url);
  lightboxImg.alt = label;
  lightboxCaption.innerHTML = `
    <strong>${escapeHtml(label)}</strong><br>
    ${recognized ? "Recognized match" : "Unknown"} · ${escapeHtml(why)}${escapeHtml(sim)}${escapeHtml(margin)}confidence ${d.det_conf.toFixed(2)}`;
  cropLightbox.classList.remove("hidden");
  document.body.style.overflow = "hidden";
});

document.getElementById("crops-grid").addEventListener("change", (e) => {
  const card = e.target.closest(".crop-card");
  if (!card) return;
  const det = detectionById(Number(card.dataset.detId));
  if (!det) return;

  if (e.target.classList.contains("crop-pack")) {
    det.editPackaging = e.target.value;
    det.editSku = "";
    det.editSkuQuery = "";
    det.skuMenuOpen = Boolean(det.editPackaging);
    det.saveError = "";
    applyLocalAssignment(det);
    refreshAfterCorrection();
  }
});

document.getElementById("crops-grid").addEventListener("input", (e) => {
  const card = e.target.closest(".crop-card");
  const det = card ? detectionById(Number(card.dataset.detId)) : null;
  if (!det) return;
  if (e.target.classList.contains("crop-new-display")) {
    det.editNewDisplay = e.target.value;
    det.editNewSku = slugifyDesignation(e.target.value);
    applyLocalAssignment(det);
    updateSaveBar();
    return;
  }
  if (e.target.classList.contains("crop-new-ext")) {
    det.editNewExt = e.target.value;
    applyLocalAssignment(det);
    updateSaveBar();
    return;
  }
  if (e.target.classList.contains("crop-new-sku")) {
    det.editNewSku = e.target.value;
    applyLocalAssignment(det);
    updateSaveBar();
    return;
  }
  if (e.target.classList.contains("sku-search")) {
    det.editSkuQuery = e.target.value;
    det.skuMenuOpen = true;
    const menu = card.querySelector(".sku-menu");
    menu.classList.remove("hidden");
    menu.innerHTML = skuMenuHtml(
      editorPackaging(det),
      det.editSkuQuery,
      editorSku(det)
    );
  }
});

document.getElementById("crops-grid").addEventListener("keydown", (e) => {
  if (e.key !== "Enter" || !e.target.classList.contains("sku-search")) return;
  e.preventDefault();
  const card = e.target.closest(".crop-card");
  const first =
    card.querySelector(".sku-option:not(.sku-option-new)") ||
    card.querySelector(".sku-option-new");
  if (first) first.click();
});

document.getElementById("crops-grid").addEventListener("focusin", (e) => {
  if (!e.target.classList.contains("sku-search")) return;
  const card = e.target.closest(".crop-card");
  const det = card ? detectionById(Number(card.dataset.detId)) : null;
  if (!det || !editorPackaging(det)) return;
  lastDetections.forEach((item) => {
    item.skuMenuOpen = item.id === det.id;
  });
  det.editSkuQuery = "";
  det.skuMenuOpen = true;
  e.target.select();
  document.querySelectorAll(".crop-card").forEach((el) => {
    el.classList.toggle("crop-picking", el === card);
  });
  const menu = card.querySelector(".sku-menu");
  menu.classList.remove("hidden");
  menu.innerHTML = skuMenuHtml(editorPackaging(det), "", editorSku(det));
});

document.addEventListener("click", (e) => {
  if (e.target.closest(".sku-picker")) return;
  let closed = false;
  for (const det of lastDetections) {
    if (det.skuMenuOpen) {
      det.skuMenuOpen = false;
      det.editSkuQuery = null;
      closed = true;
    }
  }
  if (closed) {
    document.querySelectorAll(".sku-menu").forEach((menu) => menu.classList.add("hidden"));
    document.querySelectorAll(".crop-card").forEach((el) => el.classList.remove("crop-picking"));
  }
});

function closeLightbox() {
  cropLightbox.classList.add("hidden");
  lightboxImg.src = "";
  document.body.style.overflow = "";
}

document.getElementById("lightbox-close").addEventListener("click", closeLightbox);
cropLightbox.addEventListener("click", (e) => {
  if (e.target === cropLightbox) closeLightbox();
});
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  if (!document.getElementById("report-modal").classList.contains("hidden")) {
    closeReportModal();
    return;
  }
  if (!cropLightbox.classList.contains("hidden")) {
    closeLightbox();
    return;
  }
  if (lastDetections.some((d) => d.skuMenuOpen)) {
    lastDetections.forEach((d) => {
      d.skuMenuOpen = false;
      d.editSkuQuery = null;
    });
    document.querySelectorAll(".sku-menu").forEach((menu) => menu.classList.add("hidden"));
  }
});

/* ---------------- crop correction ---------------- */

async function loadSkus() {
  try {
    const resp = await fetch(`${API_BASE}/api/skus`);
    if (!resp.ok) return skuCatalog;
    const data = await resp.json();
    return data.skus || [];
  } catch {
    return skuCatalog;
  }
}

function upsertSkuCatalog(skuId, packagingType, displayName, externalId) {
  const existing = skuCatalog.find(
    (s) => s.sku_id === skuId && s.packaging_type === packagingType
  );
  if (existing) {
    if (displayName) existing.display_name = displayName;
    if (externalId) existing.external_id = externalId;
    return;
  }
  skuCatalog.push({
    sku_id: skuId,
    packaging_type: packagingType,
    display_name: displayName || skuId,
    external_id: externalId || "",
  });
}

function cropNameFromUrl(url) {
  const path = String(url || "").split("?")[0];
  return decodeURIComponent(path.split("/").pop() || "");
}

function apiErrorDetail(data, status, fallback) {
  const detail = data && data.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail[0] && detail[0].msg) return detail[0].msg;
  return fallback || `Request failed (${status})`;
}

function recountGallery() {
  const counts = new Map();
  for (const d of lastDetections) {
    if (d.status !== "recognized" || !d.sku_id || !d.packaging) continue;
    const key = `${d.sku_id}\0${d.packaging}`;
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  for (const g of lastGallery) {
    g.count = counts.get(`${g.sku_id}\0${g.packaging_type}`) || 0;
  }
  for (const [key, n] of counts) {
    const [skuId, packaging] = key.split("\0");
    if (
      lastGallery.some(
        (g) => g.sku_id === skuId && g.packaging_type === packaging
      )
    ) {
      continue;
    }
    const det = lastDetections.find(
      (d) => d.sku_id === skuId && d.packaging === packaging
    );
    lastGallery.push({
      sku_id: skuId,
      packaging_type: packaging,
      display_name: displayNameOf(skuId, packaging, det && det.display_name),
      external_id: extIdOf(skuId, packaging, det && det.external_id),
      image_url: det ? det.crop_url : "",
      count: n,
    });
  }
  lastGallery.sort((a, b) => {
    if (b.count !== a.count) return b.count - a.count;
    const skuCmp = displayNameOf(a.sku_id, a.packaging_type, a.display_name).localeCompare(
      displayNameOf(b.sku_id, b.packaging_type, b.display_name)
    );
    return skuCmp !== 0 ? skuCmp : a.packaging_type.localeCompare(b.packaging_type);
  });
}

function refreshAfterCorrection() {
  recountGallery();
  renderStats();
  renderGallery();
  applyView();
}

function applyLocalAssignment(d) {
  const { pack, sku, displayName, externalId, creating } = intendedAssignment(d);
  if (pack && sku) {
    d.sku_id = sku;
    d.packaging = pack;
    d.display_name = creating ? displayName || sku : displayNameOf(sku, pack);
    d.external_id = creating ? externalId || "" : extIdOf(sku, pack);
    d.status = "recognized";
    return;
  }
  d.sku_id = d.origSkuId;
  d.packaging = d.origPackaging;
  d.display_name = displayNameOf(d.origSkuId, d.origPackaging);
  d.external_id = extIdOf(d.origSkuId, d.origPackaging);
  d.status = d.origStatus;
}

function resetDetection(d) {
  d.editPackaging = d.origPackaging || "";
  d.editSku = d.origStatus === "recognized" ? d.origSkuId || "" : "";
  d.editNewSku = "";
  d.editNewDisplay = "";
  d.editNewExt = "";
  d.editSkuQuery = null;
  d.skuMenuOpen = false;
  d.saveError = "";
  d.sku_id = d.origSkuId;
  d.packaging = d.origPackaging;
  d.display_name = displayNameOf(d.origSkuId, d.origPackaging);
  d.external_id = extIdOf(d.origSkuId, d.origPackaging);
  d.status = d.origStatus;
}

function setReviewTab(tab) {
  reviewTab = tab;
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    const on = btn.dataset.tab === tab;
    btn.classList.toggle("tab-active", on);
    btn.setAttribute("aria-selected", on ? "true" : "false");
  });
  document.getElementById("tab-crops").classList.toggle("hidden", tab !== "crops");
  document.getElementById("tab-catalog").classList.toggle("hidden", tab !== "catalog");
}

function updateSaveBar() {
  const ready = lastDetections.filter(isReadyToSave);
  const incomplete = lastDetections.filter((d) => isDirty(d) && !isReadyToSave(d));
  const btn = document.getElementById("save-corrections");
  const summary = document.getElementById("save-summary");
  if (!btn || !summary) return;
  btn.disabled = ready.length === 0;
  btn.textContent =
    ready.length === 1 ? "Save 1 correction" : `Save ${ready.length} corrections`;
  if (ready.length === 0 && incomplete.length === 0) {
    summary.textContent = "No SKU changes yet";
  } else if (ready.length === 0) {
    summary.textContent = `${incomplete.length} crop${incomplete.length === 1 ? "" : "s"} need a packaging and SKU`;
  } else if (incomplete.length) {
    summary.textContent = `${ready.length} ready to save \u00b7 ${incomplete.length} incomplete`;
  } else {
    summary.textContent = `${ready.length} crop${ready.length === 1 ? "" : "s"} will be copied to gallery folders`;
  }
}

function showSaveStatus(msg, isError) {
  const el = document.getElementById("save-status");
  if (!el) return;
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  el.textContent = msg;
  el.classList.toggle("error", Boolean(isError));
  el.classList.remove("hidden");
}

async function saveDirtyCorrections() {
  const ready = lastDetections.filter(isReadyToSave);
  const btn = document.getElementById("save-corrections");
  if (!ready.length) return;
  if (!lastRequestId) {
    showSaveStatus("Missing request id. Analyze again.", true);
    return;
  }

  btn.disabled = true;
  btn.textContent = "Saving\u2026";
  showSaveStatus("");
  let saved = 0;
  let failed = 0;

  for (const det of ready) {
    const { pack, sku, displayName, externalId, creating } = intendedAssignment(det);
    try {
      const payload = {
        request_id: lastRequestId,
        det_id: det.id,
        crop_name: det.crop_name || cropNameFromUrl(det.crop_url),
        sku_id: sku,
        packaging_type: pack,
      };
      if (creating && displayName) payload.display_name = displayName;
      if (creating && externalId) payload.external_id = externalId;
      const resp = await fetch(`${API_BASE}/api/save-crop`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(apiErrorDetail(data, resp.status, "Save failed."));
      }
      det.status = "recognized";
      det.sku_id = data.sku_id;
      det.packaging = data.packaging_type;
      det.display_name = data.display_name || displayName || data.sku_id;
      det.external_id = data.external_id || externalId || "";
      det.origSkuId = data.sku_id;
      det.origPackaging = data.packaging_type;
      det.origStatus = "recognized";
      det.editPackaging = data.packaging_type;
      det.editSku = data.sku_id;
      det.editNewSku = "";
      det.editNewDisplay = "";
      det.editNewExt = "";
      det.saved = true;
      det.saveError = "";
      upsertSkuCatalog(data.sku_id, data.packaging_type, det.display_name, det.external_id);
      saved += 1;
    } catch (err) {
      det.saveError = err.message || "Save failed.";
      failed += 1;
    }
  }

  refreshAfterCorrection();
  if (failed && saved) {
    showSaveStatus(`Saved ${saved}, ${failed} failed.`, true);
  } else if (failed) {
    showSaveStatus(`Could not save ${failed} crop${failed === 1 ? "" : "s"}.`, true);
  } else {
    showSaveStatus(`Saved ${saved} crop${saved === 1 ? "" : "s"} and updated live gallery.`);
  }
}

document.querySelector(".review-tabs").addEventListener("click", (e) => {
  const btn = e.target.closest(".tab-btn");
  if (!btn) return;
  setReviewTab(btn.dataset.tab);
});

document.getElementById("catalog-search").addEventListener("input", (e) => {
  catalogQuery = e.target.value;
  renderGallery();
});

document.getElementById("save-corrections").addEventListener("click", () => {
  saveDirtyCorrections();
});

/* ---------------- mistake reports ---------------- */

const reportModal = document.getElementById("report-modal");
const reportReasonsEl = document.getElementById("report-reasons");
const reportNoteEl = document.getElementById("report-note");
const reportExpectedWrap = document.getElementById("report-expected-wrap");
const reportExpectedEl = document.getElementById("report-expected-sku");
const reportModalError = document.getElementById("report-modal-error");
const reportSubmitBtn = document.getElementById("report-submit");

function originalPrediction(d) {
  return {
    status: d.origStatus || d.status || null,
    sku_id: d.origSkuId || null,
    packaging: d.origPackaging || null,
    similarity: d.similarity ?? null,
    margin: d.margin ?? null,
    reason: d.reason || null,
    det_conf: d.det_conf ?? null,
    runner_up: d.runner_up || null,
    box: d.box || null,
  };
}

function originalSummary() {
  const recognized = lastDetections.filter((d) => d.origStatus === "recognized").length;
  return {
    total_detections: lastDetections.length,
    recognized,
    unknown: lastDetections.length - recognized,
  };
}

function showShelfReportStatus(msg) {
  const el = document.getElementById("report-shelf-status");
  if (!el) return;
  if (!msg) {
    el.classList.add("hidden");
    el.textContent = "";
    return;
  }
  el.textContent = msg;
  el.classList.remove("hidden");
}

function showReportModalError(msg) {
  if (!msg) {
    reportModalError.classList.add("hidden");
    reportModalError.textContent = "";
    return;
  }
  reportModalError.textContent = msg;
  reportModalError.classList.remove("hidden");
}

function renderReportReasons(kind) {
  const items = kind === "crop" ? CROP_REASONS : SHELF_REASONS;
  reportReasonsEl.innerHTML = items
    .map(
      ([id, label]) =>
        `<button type="button" class="chip${id === reportReason ? " chip-active" : ""}" data-reason="${id}">${escapeHtml(label)}</button>`
    )
    .join("");
}

function openReportModal(kind, det) {
  if (!lastRequestId) {
    showError("Analyze a photo before reporting.");
    return;
  }
  reportTarget = { kind, det: det || null };
  reportReason = kind === "crop" ? "wrong_sku" : "missing_products";
  reportNoteEl.value = "";
  reportExpectedEl.value = "";
  showReportModalError("");
  document.getElementById("report-modal-title").textContent =
    kind === "crop" ? "Report this crop" : "Report this shelf photo";
  document.getElementById("report-modal-sub").textContent =
    kind === "crop"
      ? "Use this when the embedding model matched the wrong SKU, or should have left it unknown."
      : "Use this when the detector missed products, added extra boxes, or the overall result looks wrong.";
  const preview = document.getElementById("report-crop-preview");
  if (kind === "crop" && det) {
    document.getElementById("report-crop-img").src = apiUrl(det.crop_url);
    const pred = originalPrediction(det);
    const predDisp = pred.sku_id
      ? displayNameOf(pred.sku_id, pred.packaging, det.display_name || det.best_display_name)
      : "";
    const sku = predDisp
      ? pred.status === "recognized"
        ? `${predDisp} \u00b7 ${pred.packaging || "?"}`
        : `unknown \u00b7 best ${predDisp}`
      : "unknown";
    const sim = pred.similarity != null ? ` \u00b7 sim ${pred.similarity.toFixed(2)}` : "";
    document.getElementById("report-crop-meta").textContent = `Model: ${sku}${sim}`;
    preview.classList.remove("hidden");
    reportExpectedWrap.classList.remove("hidden");
  } else {
    preview.classList.add("hidden");
    reportExpectedWrap.classList.add("hidden");
  }
  renderReportReasons(kind);
  reportModal.classList.remove("hidden");
  document.body.style.overflow = "hidden";
}

function closeReportModal() {
  reportModal.classList.add("hidden");
  reportTarget = null;
  reportReason = "";
  showReportModalError("");
  if (cropLightbox.classList.contains("hidden")) {
    document.body.style.overflow = "";
  }
}

async function submitReport() {
  if (!reportTarget || !lastRequestId) return;
  const note = reportNoteEl.value.trim();
  if (!reportReason) {
    showReportModalError("Pick a reason.");
    return;
  }
  if (reportReason === "other" && !note) {
    showReportModalError("Write a short reason.");
    return;
  }

  const body = {
    kind: reportTarget.kind,
    request_id: lastRequestId,
    reason: reportReason,
    note,
    source_filename: lastSourceFilename || null,
  };
  if (reportTarget.kind === "shelf") {
    body.summary = originalSummary();
  } else if (reportTarget.det) {
    const det = reportTarget.det;
    body.crop_name = det.crop_name || cropNameFromUrl(det.crop_url);
    body.crop_id = det.id;
    body.predicted = originalPrediction(det);
    body.expected_sku = reportExpectedEl.value.trim() || null;
    body.summary = originalSummary();
  }

  reportSubmitBtn.disabled = true;
  reportSubmitBtn.textContent = "Sending\u2026";
  showReportModalError("");
  try {
    const resp = await fetch(`${API_BASE}/api/reports`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      throw new Error(apiErrorDetail(data, resp.status, "Could not save the report."));
    }
    if (reportTarget.kind === "crop" && reportTarget.det) {
      reportedCropIds.add(reportTarget.det.id);
      applyView();
    } else {
      shelfReportCount += 1;
      showShelfReportStatus(
        shelfReportCount === 1
          ? "Report saved. You can review it on the data dashboard."
          : `${shelfReportCount} reports saved for this photo.`
      );
    }
    closeReportModal();
  } catch (err) {
    showReportModalError(err.message || "Could not save the report.");
  } finally {
    reportSubmitBtn.disabled = false;
    reportSubmitBtn.textContent = "Submit report";
  }
}

document.getElementById("report-shelf-btn").addEventListener("click", () => {
  openReportModal("shelf");
});
reportReasonsEl.addEventListener("click", (e) => {
  const btn = e.target.closest("[data-reason]");
  if (!btn || !reportTarget) return;
  reportReason = btn.dataset.reason;
  renderReportReasons(reportTarget.kind);
});
document.getElementById("report-cancel").addEventListener("click", closeReportModal);
reportModal.addEventListener("click", (e) => {
  if (e.target === reportModal) closeReportModal();
});
reportSubmitBtn.addEventListener("click", () => {
  submitReport();
});

/* ---------------- helpers ---------------- */

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function escapeAttr(value) {
  return escapeHtml(value).replaceAll('"', "&quot;");
}

function apiUrl(path) {
  return path.startsWith("http") ? path : `${API_BASE}${path}`;
}

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(0) + " KB";
  return (bytes / (1024 * 1024)).toFixed(1) + " MB";
}

function showError(msg) {
  errorBox.textContent = msg;
  errorBox.classList.remove("hidden");
}

function hideError() {
  errorBox.classList.add("hidden");
}
