(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const esc = (s) =>
    String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (v, d = 1) => (v == null ? "-" : (v * 100).toFixed(d) + "%");
  const num = (v) => (v == null ? "-" : Number(v).toLocaleString());
  const key = (r) => `${r.packaging_type}/${r.sku_id}`;

  const HOT = 0.85;   // nearest other SKU at least this similar = confusable
  const WARM = 0.75;
  const REASON_LABELS = {
    missing_products: "Missing products",
    extra_detections: "False detections",
    bad_boxes: "Boxes poorly fitted",
    wrong_counts: "Wrong facing counts",
    wrong_sku: "Wrong SKU match",
    should_be_unknown: "Should be unknown",
    should_be_recognized: "Should be recognized",
    not_a_product: "Not a product",
    other: "Other",
  };

  const FLAG_INFO = {
    unreviewed: ["info", "needs review"],
    single: ["bad", "1 image"],
    few: ["warn", "< 3 images"],
    empty: ["bad", "empty folder"],
    no_eval: ["info", "no eval"],
    dup: ["bad", "duplicate photo"],
    leak: ["warn", "eval = gallery copy"],
    tiny: ["warn", "tiny image"],
    confusable: ["warn", "confusable"],
  };

  const state = {
    overview: null,
    metaByKey: new Map(),
    metaBySku: new Map(),
    sim: null,
    simByKey: new Map(),
    search: "",
    pack: "all",
    flag: "all",
    sortKey: "display_name",
    sortDir: 1,
    expanded: new Set(),
    minGood: 3,
    reports: null,
    reportKind: "all",
    reportReason: "all",
    csvFile: null,
    csvPreviewOk: false,
  };

  function rebuildMetaMaps(o) {
    state.metaByKey = new Map();
    state.metaBySku = new Map();
    for (const r of o?.skus || []) {
      const m = {
        display_name: r.display_name || r.sku_id,
        external_id: r.external_id || "",
        metadata_reviewed: Boolean(r.metadata_reviewed),
      };
      state.metaByKey.set(key(r), m);
      if (!state.metaBySku.has(r.sku_id)) state.metaBySku.set(r.sku_id, m);
    }
  }

  function labelFor(skuId, packaging, fallbackDisplay) {
    if (fallbackDisplay) return fallbackDisplay;
    if (!skuId) return "";
    if (packaging) {
      const hit = state.metaByKey.get(`${packaging}/${skuId}`);
      if (hit?.display_name) return hit.display_name;
    }
    const anyHit = state.metaBySku.get(skuId);
    return anyHit?.display_name || skuId;
  }

  function extFor(skuId, packaging, fallbackExt) {
    if (fallbackExt) return fallbackExt;
    if (!skuId) return "";
    if (packaging) {
      const hit = state.metaByKey.get(`${packaging}/${skuId}`);
      if (hit?.external_id) return hit.external_id;
    }
    return state.metaBySku.get(skuId)?.external_id || "";
  }

  async function getJSON(url) {
    const res = await fetch(url);
    if (!res.ok) {
      let detail = res.statusText;
      try { detail = (await res.json()).detail || detail; } catch (_) {}
      throw new Error(detail);
    }
    return res.json();
  }

  // ------------------------------------------------------------ KPIs
  function kpi(value, label, sub, tone) {
    return `<div class="kpi tone-${tone}">
      <div class="kpi-value">${value}</div>
      <div class="kpi-label">${esc(label)}</div>
      <div class="kpi-sub">${sub}</div></div>`;
  }

  function renderKpis(o) {
    const k = o.kpis;
    const ip = k.images_per_sku;
    const bp = k.by_packaging;
    const dup = o.duplicates.counts.cross_sku + o.duplicates.counts.label_conflict;
    const idx = o.index;
    const cards = [
      kpi(num(k.n_skus), "SKUs in the gallery",
        Object.entries(bp).map(([p, v]) => `${p} ${v.skus}`).join(" &middot; "), "info"),
      kpi(num(k.n_images), "Gallery images",
        `median ${ip.median} / SKU &middot; max ${ip.max} &middot; min ${ip.min}`, "info"),
      kpi(num(k.singletons), "SKUs with one image",
        "need at least 3 views to be trusted", k.singletons ? "bad" : "ok"),
      kpi(num(k.below_min), `SKUs below ${o.min_good_images} images`,
        `${num(k.at_least_10)} SKUs have 10+`, k.below_min ? "warn" : "ok"),
      kpi(num(k.n_eval_known), "Eval crops (known)",
        `across ${num(k.skus_with_eval)} SKUs`, "info"),
      kpi(pct(k.eval_coverage, 0), "SKUs covered by eval",
        `${num(k.n_skus - k.skus_with_eval)} SKUs have no eval crop`,
        k.eval_coverage >= 0.8 ? "ok" : k.eval_coverage >= 0.5 ? "warn" : "bad"),
      kpi(num(k.n_eval_unknown), "Eval crops (unknown)",
        "products that are not in the catalog", k.n_eval_unknown ? "info" : "warn"),
      kpi(num(dup), "Duplicate photos across SKUs",
        `${num(o.duplicates.counts.eval_overlap)} eval crops copy a gallery photo`, dup ? "bad" : "ok"),
      kpi(k.imbalance_ratio == null ? "-" : `${k.imbalance_ratio}x`, "Imbalance (max / median)",
        "largest SKU vs typical SKU", k.imbalance_ratio > 5 ? "warn" : "ok"),
      kpi(num(k.unreviewed_metadata ?? 0), "Needs ID / designation review",
        "auto-generated defaults not yet edited", (k.unreviewed_metadata ?? 0) ? "warn" : "ok"),
      kpi(idx.exists ? (idx.stale ? "Stale" : "Fresh") : "Missing", "Gallery index",
        idx.exists
          ? `${num(idx.num_vectors)} vectors &middot; ${esc(idx.model || "")}`
          : "run embed_gallery.py",
        !idx.exists || idx.stale ? "bad" : "ok"),
    ];
    $("kpis").innerHTML = cards.join("");
  }

  function renderChecks(o) {
    const label = { ok: "OK", warn: "WARN", bad: "FIX" };
    $("checks").innerHTML = o.checks.map((c) =>
      `<li class="${c.status}"><span class="check-badge">${label[c.status]}</span>
        <span><span class="check-label">${esc(c.label)}.</span>
        <span class="check-detail"> ${esc(c.detail)}</span></span></li>`).join("");
  }

  function renderCharts(o) {
    const maxSkus = Math.max(1, ...o.distribution.map((d) => d.skus));
    const tone = (label) => (label === "0" || label === "1" ? "bad" : label === "2" ? "warn" : label === "3-4" ? "" : "ok");
    $("dist-chart").innerHTML = o.distribution.map((d) =>
      `<div class="bar-row"><span>${esc(d.label)}</span>
        <div class="bar-track"><div class="bar-fill ${tone(d.label)}" style="width:${(d.skus / maxSkus) * 100}%"></div></div>
        <span class="bar-value">${d.skus}</span></div>`).join("");

    const bp = o.kpis.by_packaging;
    $("pack-table").innerHTML =
      `<tr><th>Packaging</th><th>SKUs</th><th>Gallery images</th><th>Eval crops</th><th>Images / SKU</th></tr>` +
      Object.entries(bp).map(([p, v]) =>
        `<tr><td>${esc(p)}</td><td>${v.skus}</td><td>${v.images}</td><td>${v.eval_crops}</td>
         <td>${v.skus ? (v.images / v.skus).toFixed(1) : "-"}</td></tr>`).join("");

    const i = o.index;
    $("index-box").innerHTML = i.exists
      ? `<b>Index</b>: ${esc(i.model || "?")} &middot; ${i.embedding_dim}-d &middot; ${num(i.num_vectors)} vectors<br>
         <b>Built</b>: ${esc(i.built_at)}
         ${i.stale ? `<br><b style="color:var(--red)">${i.new_on_disk} new and ${i.missing_on_disk} removed images since then. Re-run embed_gallery.py.</b>` : ""}`
      : "No gallery index found.";
  }

  // ------------------------------------------------------------ similarity
  function simClass(v) { return v >= HOT ? "hot" : v >= WARM ? "warm" : ""; }

  function renderHistogram(h) {
    const W = 560, H = 190, padL = 30, padB = 26, padT = 8;
    const n = h.intra.length;
    const maxV = Math.max(0.0001, ...h.intra, ...h.inter);
    const bw = (W - padL - 6) / n;
    const bar = (vals, color) => vals.map((v, i) => {
      const bh = (v / maxV) * (H - padB - padT);
      return `<rect x="${(padL + i * bw + 1).toFixed(1)}" y="${(H - padB - bh).toFixed(1)}"
        width="${(bw - 2).toFixed(1)}" height="${bh.toFixed(1)}" fill="${color}" opacity="0.6"/>`;
    }).join("");
    const ticks = [0, 0.2, 0.4, 0.6, 0.8, 1.0].map((t) => {
      const i = (t - h.edges[0]) / (h.edges[1] - h.edges[0]);
      const x = padL + i * bw;
      return `<line x1="${x}" x2="${x}" y1="${H - padB}" y2="${H - padB + 4}" stroke="#98a2b3"/>
        <text x="${x}" y="${H - 8}" font-size="10" fill="#667085" text-anchor="middle">${t.toFixed(1)}</text>`;
    }).join("");
    $("sim-hist").innerHTML = `<svg class="hist-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Similarity histogram">
        <line x1="${padL}" x2="${W - 6}" y1="${H - padB}" y2="${H - padB}" stroke="#98a2b3"/>
        ${bar(h.inter, "#e53935")}${bar(h.intra, "#4caf50")}${ticks}
        <text x="${padL}" y="12" font-size="11" fill="#4caf50">&#9632; same SKU</text>
        <text x="${padL + 80}" y="12" font-size="11" fill="#e53935">&#9632; different SKU</text>
        <text x="${W - 6}" y="${H - 8}" font-size="10" fill="#98a2b3" text-anchor="end">cosine similarity</text>
      </svg>`;
  }

  function pairCard(p) {
    const side = (s) => {
      const name = labelFor(s.sku_id, s.packaging_type, s.display_name);
      const ext = extFor(s.sku_id, s.packaging_type, s.external_id);
      return `<div class="pair-side">
        ${s.image_url ? `<a href="${s.image_url}" target="_blank" rel="noopener"><img loading="lazy" src="${s.image_url}" alt=""></a>` : ""}
        <div class="sku">${esc(name)}</div>
        <div class="meta">${esc(s.packaging_type)} &middot; ${s.n_images} img${ext ? ` <span class="ext-badge">${esc(ext)}</span>` : ""}</div></div>`;
    };
    return `<div class="pair">${side(p.a)}
      <div class="pair-score ${simClass(p.similarity)}">${pct(p.similarity)}<small>similar</small></div>
      ${side(p.b)}</div>`;
  }

  function renderSimilarity(s) {
    const top = s.pairs[0];
    $("sim-headline").innerHTML = top
      ? `<span class="big">${pct(top.similarity)}</span>
         <b>${esc(labelFor(top.a.sku_id, top.a.packaging_type, top.a.display_name))}</b> vs
         <b>${esc(labelFor(top.b.sku_id, top.b.packaging_type, top.b.display_name))}</b>
         <span class="muted"> &mdash; the two most alike different SKUs in the gallery</span>`
      : "No pairs match these filters.";

    renderHistogram(s.hist);
    const m = s.summary;
    const confusable = s.products.filter((p) => p.nearest_sim != null && p.nearest_sim >= HOT).length;
    const negSep = s.products.filter((p) => p.separation != null && p.separation < 0).length;
    $("sim-kpis").innerHTML = [
      ["Highest cross-SKU similarity", pct(m.inter_max)],
      [`SKUs with a neighbor &ge; ${(HOT * 100).toFixed(0)}%`, `${confusable} / ${s.n_products}`],
      ["SKUs closer to another SKU than to themselves", `${negSep}`],
      ["Same-SKU p5 vs different-SKU p95", `${m.intra_p5 ?? "-"} vs ${m.inter_p95 ?? "-"}`],
    ].map(([l, v]) => `<div class="mini-kpi"><div class="v">${v}</div><div class="l">${l}</div></div>`).join("");

    const notes = [];
    if (m.gap_p5_p95 != null) {
      notes.push(m.gap_p5_p95 >= 0.05
        ? "Same-SKU views sit clearly above almost all different-SKU pairs."
        : m.gap_p5_p95 >= 0
          ? "The gap between same-SKU and lookalike pairs is razor-thin."
          : "The distributions overlap: some different SKUs look more alike than some views of the same SKU.");
    }
    notes.push("Gallery photos are cleaner than shelf crops, so treat this as an upper bound.");
    notes.push(`Pairs shown use the saved index (${esc(s.model || "?")}); rebuild it after adding images.`);
    $("sim-notes").innerHTML = notes.map((n) => `<li>${n}</li>`).join("");

    $("sim-pairs").innerHTML = s.pairs.map(pairCard).join("");
    $("sim-result").classList.remove("hidden");
  }

  async function runSimilarity() {
    const btn = $("sim-btn");
    const status = $("sim-status");
    btn.disabled = true;
    status.className = "dash-status";
    status.textContent = "Computing similarities from the gallery index…";
    try {
      const q = new URLSearchParams({
        top: $("sim-top").value,
        same_packaging: $("sim-same-pack").checked ? "true" : "false",
      });
      const s = await getJSON(`/api/dashboard/similarity?${q}`);
      state.sim = s;
      state.simByKey = new Map(s.products.map((p) => [key(p), p]));
      status.classList.add("hidden");
      renderSimilarity(s);
      renderTable();
    } catch (err) {
      status.className = "dash-status error";
      status.textContent = `Could not compute similarity: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  }

  // ------------------------------------------------------------ SKU table
  function nearestOf(r) { return state.simByKey.get(key(r)) || null; }

  function isConfusable(r) {
    const n = nearestOf(r);
    return !!n && ((n.nearest_sim != null && n.nearest_sim >= HOT) || (n.separation != null && n.separation < 0));
  }

  function flagsOf(r) {
    const f = [...r.flags];
    if (isConfusable(r)) f.push("confusable");
    return f;
  }

  function visibleRows() {
    const q = state.search.trim().toLowerCase();
    let rows = state.overview.skus.filter((r) => {
      if (state.pack !== "all" && r.packaging_type !== state.pack) return false;
      if (q) {
        const hay = `${r.display_name || ""} ${r.external_id || ""} ${r.sku_id || ""} ${r.packaging_type || ""}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      if (state.flag !== "all" && !flagsOf(r).includes(state.flag)) return false;
      return true;
    });
    const k = state.sortKey;
    const val = (r) => {
      if (k === "nearest_sim") return nearestOf(r)?.nearest_sim ?? -1;
      if (k === "nearest_sku") {
        const n = nearestOf(r);
        return n ? labelFor(n.nearest_sku, n.nearest_packaging, n.nearest_display_name).toLowerCase() : "";
      }
      if (k === "display_name") return (r.display_name || r.sku_id || "").toLowerCase();
      if (k === "external_id") return (r.external_id || "").toLowerCase();
      return r[k];
    };
    rows = rows.slice().sort((a, b) => {
      const x = val(a), y = val(b);
      if (x < y) return -1 * state.sortDir;
      if (x > y) return 1 * state.sortDir;
      return (a.display_name || a.sku_id).localeCompare(b.display_name || b.sku_id);
    });
    return rows;
  }

  function countCell(n) {
    const cls = n <= 1 ? "low" : n < state.minGood ? "mid" : "good";
    return `<div class="count-cell"><span class="num">${n}</span>
      <span class="count-bar ${cls}" style="width:${Math.min(n, 20) * 6}px"></span></div>`;
  }

  function thumbs(title, items) {
    if (!items.length) return `<div class="thumb-section"><div class="thumb-title">${title}</div><span class="muted">none</span></div>`;
    return `<div class="thumb-section"><div class="thumb-title">${title}</div><div class="thumbs">` +
      items.map((i) => `<a class="thumb" href="${i.url}" target="_blank" rel="noopener" title="${esc(i.name)}">
        <img loading="lazy" src="${i.url}" alt=""><span>${esc(i.name)}</span></a>`).join("") +
      `</div></div>`;
  }

  function renderTable() {
    const rows = visibleRows();
    $("sku-count").textContent = `${rows.length} / ${state.overview.skus.length}`;
    const out = [];
    for (const r of rows) {
      const n = nearestOf(r);
      const sim = n?.nearest_sim;
      const nearestLabel = n ? labelFor(n.nearest_sku, n.nearest_packaging, n.nearest_display_name) : null;
      out.push(`<tr class="row" data-key="${esc(key(r))}" data-sku="${esc(r.sku_id)}" data-pack="${esc(r.packaging_type)}">
        <td>
          <input type="text" class="inline-edit-input inline-display-input" value="${esc(r.display_name || r.sku_id)}" data-orig="${esc(r.display_name || r.sku_id)}" aria-label="Designation for ${esc(r.sku_id)}" />
          <div class="sku-folder-sub">folder: ${esc(r.sku_id)}</div>
        </td>
        <td>
          <input type="text" class="inline-edit-input inline-ext-input" value="${esc(r.external_id || "")}" data-orig="${esc(r.external_id || "")}" aria-label="External ID for ${esc(r.sku_id)}" />
        </td>
        <td>${esc(r.packaging_type)}</td>
        <td class="expand-trigger" title="Click to view gallery &amp; eval photos">${countCell(r.n_images)}</td>
        <td class="expand-trigger" title="Click to view gallery &amp; eval photos">${countCell(r.n_eval)}</td>
        <td>${nearestLabel ? esc(nearestLabel) : '<span class="muted">run similarity</span>'}</td>
        <td>${sim == null ? "-" : `<span class="sim-val ${simClass(sim)}">${pct(sim)}</span>`}</td>
        <td>${flagsOf(r).map((f) => `<span class="flag ${FLAG_INFO[f][0]}">${FLAG_INFO[f][1]}</span>`).join("")}</td>
        <td><button type="button" class="btn btn-primary btn-sm row-save-btn" disabled>Save</button></td>
      </tr>`);
      if (state.expanded.has(key(r))) {
        out.push(`<tr class="detail"><td colspan="9">
          ${thumbs(`Gallery images (${r.images.length})`, r.images)}
          ${thumbs(`Eval crops (${r.eval_images.length})`, r.eval_images)}</td></tr>`);
      }
    }
    $("sku-body").innerHTML = out.join("") || `<tr><td colspan="9" class="muted" style="padding:16px">No SKUs match.</td></tr>`;

    document.querySelectorAll("#sku-table th[data-sort]").forEach((th) => {
      th.classList.toggle("sorted", th.dataset.sort === state.sortKey);
      th.classList.toggle("desc", th.dataset.sort === state.sortKey && state.sortDir < 0);
    });
  }

  function showSkuSaveStatus(msg, isError) {
    const el = $("sku-save-status");
    if (!el) return;
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.className = isError ? "dash-status error" : "dash-status";
    el.textContent = msg;
    el.classList.remove("hidden");
  }

  async function saveInlineRow(tr) {
    const skuId = tr.dataset.sku;
    const pack = tr.dataset.pack;
    const dispInput = tr.querySelector(".inline-display-input");
    const extInput = tr.querySelector(".inline-ext-input");
    const btn = tr.querySelector(".row-save-btn");
    const display_name = dispInput.value.trim();
    const external_id = extInput.value.trim();
    if (!display_name || !external_id) {
      showSkuSaveStatus("Designation and External ID cannot be empty.", true);
      return;
    }
    btn.disabled = true;
    btn.textContent = "Saving…";
    showSkuSaveStatus("");
    try {
      const res = await fetch(
        `/api/catalog/skus/${encodeURIComponent(pack)}/${encodeURIComponent(skuId)}`,
        {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ display_name, external_id }),
        }
      );
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || res.statusText);
      const row = state.overview.skus.find((r) => r.sku_id === skuId && r.packaging_type === pack);
      if (row) {
        row.display_name = data.display_name || display_name;
        row.external_id = data.external_id || external_id;
        row.metadata_reviewed = true;
        row.flags = (row.flags || []).filter((f) => f !== "unreviewed");
      }
      state.overview.kpis.unreviewed_metadata = state.overview.skus.filter((r) => !r.metadata_reviewed).length;
      rebuildMetaMaps(state.overview);
      renderKpis(state.overview);
      renderTable();
      if (state.reports) renderReports();
      if (state.sim) renderSimilarity(state.sim);
      showSkuSaveStatus(`Saved "${row ? row.display_name : display_name}" (${row ? row.external_id : external_id}).`, false);
    } catch (err) {
      btn.disabled = false;
      btn.textContent = "Save";
      showSkuSaveStatus(`Could not save: ${err.message}`, true);
    }
  }

  function renderChips() {
    const packs = ["all", ...Object.keys(state.overview.kpis.by_packaging)];
    $("pack-chips").innerHTML = packs.map((p) =>
      `<button class="chip ${p === state.pack ? "chip-active" : ""}" data-pack="${p}" type="button">${p === "all" ? "All" : p}</button>`).join("");
  }

  // ------------------------------------------------------------ quality
  const KIND_INFO = {
    cross_sku: ["bad", "Same photo under different SKUs", "One of these is filed wrong, or the SKUs are really one product."],
    label_conflict: ["bad", "Eval label disagrees with gallery", "The eval crop is identical to a gallery photo of a different SKU."],
    eval_overlap: ["warn", "Eval crop copies a gallery photo", "It will always match itself at 100%, inflating accuracy. Replace it with a different shelf photo."],
    same_sku: ["info", "Duplicate inside one SKU", "Harmless but wasted. Delete the extra copy."],
    eval_dup: ["info", "Duplicate inside the eval set", "Counted twice in the eval numbers."],
  };

  function renderQuality(o) {
    const where = { gallery: "gallery", eval_known: "eval known", eval_unknown: "eval unknown" };
    const groups = o.duplicates.groups.map((g) => {
      const [tone, title, hint] = KIND_INFO[g.kind];
      return `<div class="q-group"><div class="q-head"><span class="flag ${tone} kind">${esc(title)}</span>
        <span class="muted">${g.files.length} identical files (md5 ${esc(g.md5)})</span></div>
        <div class="q-sub">${esc(hint)}</div>
        <div class="q-files">${g.files.map((f) => `<a class="q-file" href="${f.url}" target="_blank" rel="noopener">
          <img loading="lazy" src="${f.url}" alt="">
          <div class="where">${where[f.where]}</div>
          <div class="sku">${f.sku_id ? esc(labelFor(f.sku_id, f.packaging_type, f.display_name)) : "-"}</div>
          <div class="muted">${esc(f.name)}</div></a>`).join("")}</div></div>`;
    }).join("");

    const orphan = o.orphan_eval.length
      ? `<div class="q-section-title">Eval folders with no gallery folder (skipped by eval)</div>
         <ul class="notes">${o.orphan_eval.map((x) =>
           `<li><code>${esc(x.packaging_type)}/${esc(x.sku_id)}</code> &mdash; ${x.n_images} image(s). Rename it to match a gallery SKU or add the SKU.</li>`).join("")}</ul>`
      : "";
    const tiny = o.tiny.length
      ? `<div class="q-section-title">Tiny gallery images (short side &lt; 64 px)</div>
         <div class="q-files">${o.tiny.map((t) => `<a class="q-file" href="${t.url}" target="_blank" rel="noopener">
           <img loading="lazy" src="${t.url}" alt=""><div class="sku">${esc(labelFor(t.sku_id, t.packaging_type, t.display_name))}</div>
           <div class="muted">${t.w}x${t.h}</div></a>`).join("")}</div>`
      : "";
    $("quality").innerHTML =
      (groups || `<p class="q-empty">No duplicate files found.</p>`) + orphan + tiny;
  }

  // ------------------------------------------------------------ reports
  function reasonLabel(id) {
    return REASON_LABELS[id] || id || "Unknown";
  }

  function fmtWhen(iso) {
    if (!iso) return "";
    return iso.replace("T", " ").replace("+00:00", " UTC").replace("Z", " UTC");
  }

  function predictedLine(r) {
    const p = r.predicted || {};
    if (r.kind !== "crop") {
      const s = r.summary || {};
      if (s.total_detections == null) return "";
      return `${s.total_detections} detections \u00b7 ${s.recognized ?? 0} recognized \u00b7 ${s.unknown ?? 0} unknown`;
    }
    const dispName = p.sku_id ? labelFor(p.sku_id, p.packaging, p.display_name) : null;
    const sku = dispName
      ? p.status === "recognized"
        ? `${dispName} \u00b7 ${p.packaging || "?"}`
        : `unknown \u00b7 best ${dispName}`
      : (p.status || "unknown");
    const sim = p.similarity != null ? ` \u00b7 sim ${Number(p.similarity).toFixed(2)}` : "";
    const expLabel = r.expected_sku ? labelFor(r.expected_sku, r.expected_packaging) : "";
    const expected = r.expected_sku
      ? `<div class="report-line">Expected: <b>${esc(expLabel)}</b>${r.expected_packaging ? " \u00b7 " + esc(r.expected_packaging) : ""}</div>`
      : "";
    return `Model: <b>${esc(sku)}</b>${esc(sim)}${expected}`;
  }

  function visibleReports() {
    const items = state.reports?.reports || [];
    return items.filter((r) => {
      if (state.reportKind !== "all" && r.kind !== state.reportKind) return false;
      if (state.reportReason !== "all" && r.reason !== state.reportReason) return false;
      return true;
    });
  }

  function renderReportFilters() {
    const counts = state.reports?.counts || { total: 0, shelf: 0, crop: 0, by_reason: {} };
    const kinds = [
      ["all", `All (${counts.total})`],
      ["shelf", `Shelf photos (${counts.shelf})`],
      ["crop", `Crops (${counts.crop})`],
    ];
    $("report-kind-chips").innerHTML = kinds
      .map(
        ([id, label]) =>
          `<button class="chip ${id === state.reportKind ? "chip-active" : ""}" data-kind="${id}" type="button">${label}</button>`
      )
      .join("");

    const reasons = Object.keys(counts.by_reason || {}).sort();
    const sel = $("report-reason-filter");
    const current = state.reportReason;
    sel.innerHTML =
      `<option value="all">All reasons</option>` +
      reasons
        .map(
          (id) =>
            `<option value="${esc(id)}"${id === current ? " selected" : ""}>${esc(reasonLabel(id))} (${counts.by_reason[id]})</option>`
        )
        .join("");
  }

  function renderReports() {
    const counts = state.reports?.counts || { total: 0 };
    $("report-count").textContent = String(counts.total || 0);
    renderReportFilters();
    const items = visibleReports();
    if (!counts.total) {
      $("reports-list").innerHTML =
        `<p class="report-empty">No reports yet. On a shelf result, use <b>Report this photo</b> or <b>Report crop</b>.</p>`;
      return;
    }
    if (!items.length) {
      $("reports-list").innerHTML = `<p class="report-empty">No reports match these filters.</p>`;
      return;
    }
    $("reports-list").innerHTML = items
      .map((r) => {
        const shelf = r.shelf_url
          ? `<a href="${esc(r.shelf_url)}" target="_blank" rel="noopener" title="Shelf photo"><img loading="lazy" src="${esc(r.shelf_url)}" alt=""></a>`
          : `<div></div>`;
        const crop = r.crop_url
          ? `<a href="${esc(r.crop_url)}" target="_blank" rel="noopener" title="Reported crop"><img loading="lazy" src="${esc(r.crop_url)}" alt=""></a>`
          : r.kind === "shelf" && r.annotated_url
            ? `<a href="${esc(r.annotated_url)}" target="_blank" rel="noopener" title="Annotated shelf"><img loading="lazy" src="${esc(r.annotated_url)}" alt=""></a>`
            : `<div></div>`;
        return `<div class="report-card" data-id="${esc(r.id)}">
          ${shelf}${crop}
          <div class="report-meta">
            <div class="report-title">
              <span class="flag ${r.kind === "crop" ? "warn" : "info"}">${r.kind === "crop" ? "Crop" : "Shelf"}</span>
              ${esc(r.reason_label || reasonLabel(r.reason))}
            </div>
            <div class="report-line">${predictedLine(r)}</div>
            ${r.note ? `<div class="report-note">${esc(r.note)}</div>` : ""}
            <div class="report-when">${esc(fmtWhen(r.created_at))}${r.source_filename ? " \u00b7 " + esc(r.source_filename) : ""}</div>
          </div>
          <div class="report-actions">
            <button type="button" class="btn btn-danger btn-sm report-delete">Delete</button>
          </div>
        </div>`;
      })
      .join("");
  }

  async function loadReports() {
    const status = $("reports-status");
    try {
      state.reports = await getJSON("/api/reports");
      status.classList.add("hidden");
      renderReports();
    } catch (err) {
      status.className = "dash-status error";
      status.textContent = `Could not load reports: ${err.message}`;
      status.classList.remove("hidden");
    }
  }

  async function deleteReport(id) {
    if (!window.confirm("Delete this report and its saved photos?")) return;
    try {
      const res = await fetch(`/api/reports/${encodeURIComponent(id)}`, { method: "DELETE" });
      if (!res.ok) {
        let detail = res.statusText;
        try { detail = (await res.json()).detail || detail; } catch (_) {}
        throw new Error(detail);
      }
      await loadReports();
    } catch (err) {
      $("reports-status").className = "dash-status error";
      $("reports-status").textContent = `Could not delete: ${err.message}`;
      $("reports-status").classList.remove("hidden");
    }
  }

  // ------------------------------------------------------------ embedder benchmark
  const BENCH_GROUPS = [
    {
      title: "Recognition",
      rows: [
        ["Top-1 accuracy", "Nearest gallery SKU is correct, before the accept rule", ["accuracy", "top1"], "pct", true],
        ["Top-5 accuracy", "Right SKU is among the five nearest", ["accuracy", "top5"], "pct", true],
        ["Recognized correctly", "Accepted, and the accepted SKU is the right one", ["accuracy", "recognized_ok_rate"], "pct", true],
        ["Accepted as the wrong SKU", "Named a different product with enough confidence", ["accuracy", "misidentified_accept_rate"], "pct", false],
        ["Known rejected", "Right product was closest, but the score or margin was too weak", ["accuracy", "known_rejected_rate"], "pct", false],
        ["Top-1 errors", "Known crops whose nearest SKU is wrong", ["accuracy", "top1_errors"], "int", false],
      ],
    },
    {
      title: "What the wrong answers are",
      rows: [
        ["Size-sibling errors", "Same flavor, other volume (1.25L vs 2L)", ["errors_by_type", "size_sibling"], "int", false],
        ["Flavor-sibling errors", "Same volume, other flavor", ["errors_by_type", "flavor_sibling"], "int", false],
        ["Other errors", "Same brand, other line, packaging, or another brand", null, "int", false],
      ],
    },
    {
      title: "How far lookalikes sit",
      rows: [
        ["Margin when correct (median)", "Gap between the right SKU and the runner-up", ["distributions", "margin_when_correct", "p50"], "dec", true],
        ["Margin when correct (weakest 10%)", "The tight correct matches", ["distributions", "margin_when_correct", "p10"], "dec", true],
        ["Known correct cosine (weakest 10%)", "How similar a correct match still is", ["distributions", "known_correct_sim", "p10"], "dec", true],
        ["Flavor-sibling cosine (strongest 10%)", "How alike same-size flavors stay in the gallery", ["gallery_cones", "proto_flavor_sibling_cosine", "p90"], "dec", false],
        ["Size-sibling cosine (strongest 10%)", "How alike same-flavor sizes stay in the gallery", ["gallery_cones", "proto_size_sibling_cosine", "p90"], "dec", false],
        ["Gap vs flavor siblings", "Same-SKU p10 minus flavor-sibling p90. Positive means they separate", ["gallery_cones", "gap_intra_p10_vs_flavor_sib_p90"], "dec", true],
        ["Gap vs size siblings", "Same-SKU p10 minus size-sibling p90. Positive means they separate", ["gallery_cones", "gap_intra_p10_vs_size_sib_p90"], "dec", true],
      ],
    },
    {
      title: "Unknown products",
      rows: [
        ["Unknown false-accept", "A product that is not in the catalog was accepted", ["accuracy", "unknown_false_accept_rate"], "pct", false],
        ["Unknown best cosine (median)", "Typical similarity of an unknown crop to its nearest SKU", ["distributions", "unknown_sim", "p50"], "dec", false],
        ["Unknown best cosine (strongest 10%)", "The unknowns that look most like a catalog SKU", ["distributions", "unknown_sim", "p90"], "dec", false],
      ],
    },
  ];

  const OTHER_ERROR_KEYS = [
    "same_brand_line_other",
    "same_brand_other_line",
    "same_brand_other_packaging",
    "other_brand",
  ];

  const REL_LABEL = {
    size_sibling: "size sibling",
    flavor_sibling: "flavor sibling",
    duplicate_sku_folder: "duplicate folder",
    same_brand_line_other: "same line",
    same_brand_other_line: "other line",
    same_brand_other_packaging: "other packaging",
    other_brand: "other brand",
  };

  function dig(obj, path) {
    let cur = obj;
    for (const key of path) {
      if (cur == null) return null;
      cur = cur[key];
    }
    return cur == null ? null : cur;
  }

  function otherErrors(row) {
    const errors = row.errors_by_type || {};
    return OTHER_ERROR_KEYS.reduce((sum, key) => sum + (Number(errors[key]) || 0), 0);
  }

  function benchValue(row, spec) {
    if (spec[2] == null) return otherErrors(row);
    const value = dig(row, spec[2]);
    return value == null || Number.isNaN(Number(value)) ? null : Number(value);
  }

  function benchText(value, fmt) {
    if (value == null) return "-";
    if (fmt === "pct") return pct(value);
    if (fmt === "dec") return Number(value).toFixed(3);
    return String(Math.round(value));
  }

  function probeRows(results) {
    const names = [];
    for (const row of results) {
      for (const name of Object.keys(row.hard_unknown_probes || {})) {
        if (!names.includes(name)) names.push(name);
      }
    }
    return names.map((name) => {
      const sample = results
        .map((row) => (row.hard_unknown_probes || {})[name])
        .find(Boolean);
      return {
        label: `Probe ${name}`,
        hint: sample ? sample.description : "Hard unknown that should stay rejected",
        get: (row) => {
          const probe = (row.hard_unknown_probes || {})[name];
          return probe && probe.similarity != null ? Number(probe.similarity) : null;
        },
        extra: (row) => {
          const probe = (row.hard_unknown_probes || {})[name];
          if (!probe) return "";
          return `${probe.status} · nearest ${probe.nearest_sku}`;
        },
        fmt: "dec",
        higher: false,
      };
    });
  }

  function metricRows(results) {
    const groups = BENCH_GROUPS.map((group) => ({
      title: group.title,
      rows: group.rows.map(([label, hint, path, fmt, higher]) => ({
        label, hint, fmt, higher,
        get: (row) => benchValue(row, [label, hint, path, fmt, higher]),
        extra: () => "",
      })),
    }));
    const probes = probeRows(results);
    if (probes.length) groups[groups.length - 1].rows.push(...probes);
    return groups;
  }

  function bestIndexes(results, getter, higher) {
    let best = null;
    const indexes = new Set();
    results.forEach((row, index) => {
      const value = getter(row);
      if (value == null || Number.isNaN(value)) return;
      if (best == null || (higher ? value > best : value < best)) {
        best = value;
        indexes.clear();
        indexes.add(index);
      } else if (value === best) {
        indexes.add(index);
      }
    });
    if (indexes.size === results.length) indexes.clear();
    return indexes;
  }

  function renderVerdict(results) {
    const scored = results.filter((row) => row.accuracy && row.accuracy.recognized_ok_rate != null);
    if (!scored.length) return "";
    const ranked = [...scored].sort(
      (a, b) => b.accuracy.recognized_ok_rate - a.accuracy.recognized_ok_rate
    );
    const best = ranked[0];
    const rest = ranked.slice(1);
    if (!rest.length) {
      return `<div class="bench-verdict"><b>${esc(best.label)}</b> is the only checkpoint in this run. It recognizes ${pct(best.accuracy.recognized_ok_rate)} of known crops correctly.</div>`;
    }
    const lead = best.accuracy.recognized_ok_rate - rest[0].accuracy.recognized_ok_rate;
    const lines = [];
    if (lead > 0.0001) {
      lines.push(`<b>${esc(best.label)}</b> recognizes ${pct(best.accuracy.recognized_ok_rate)} of known crops correctly, ${(lead * 100).toFixed(1)} points ahead of ${rest.map((row) => esc(row.label)).join(" and ")}.`);
    } else {
      lines.push(`These checkpoints recognize the same share of known crops (${pct(best.accuracy.recognized_ok_rate)}).`);
    }
    const extras = [];
    if (rest.every((row) => best.accuracy.misidentified_accept_rate < row.accuracy.misidentified_accept_rate)) {
      extras.push(`fewer wrong accepts (${pct(best.accuracy.misidentified_accept_rate)})`);
    }
    if (rest.every((row) => best.accuracy.unknown_false_accept_rate < row.accuracy.unknown_false_accept_rate)) {
      extras.push(`fewer unknown products accepted (${pct(best.accuracy.unknown_false_accept_rate)})`);
    }
    if (extras.length) lines.push(`It also has ${extras.join(" and ")}.`);
    const strongerTop5 = rest.filter((row) => row.accuracy.top5 > best.accuracy.top5 + 0.0001);
    if (strongerTop5.length) {
      lines.push(`${strongerTop5.map((row) => `<b>${esc(row.label)}</b> still places the right SKU in the top 5 more often (${pct(row.accuracy.top5)} vs ${pct(best.accuracy.top5)})`).join(". ")}.`);
    }
    $("bench-winner").textContent = lead > 0.0001 ? `${best.label} ahead` : "tie";
    return `<div class="bench-verdict">${lines.join(" ")}</div>`;
  }

  function renderConfusions(results) {
    const cards = results.map((row) => {
      const pairs = Object.entries(row.top_confusions || {});
      const items = pairs.length
        ? pairs.map(([pair, count]) => {
            const match = /^(.*) -> (.*) \(([^)]+)\)$/.exec(pair);
            const left = match ? match[1] : pair;
            const right = match ? match[2] : "";
            const rel = match ? (REL_LABEL[match[3]] || match[3]) : "";
            return `<li><span class="confusion-count">${count}×</span><span><code>${esc(left)}</code> <span class="confusion-arrow">→</span> <code>${esc(right)}</code> <span class="flag warn">${esc(rel)}</span></span></li>`;
          }).join("")
        : `<li class="muted">No top-1 mistakes.</li>`;
      return `<div><h3 class="sub-title">${esc(row.label)}</h3><ul class="confusion-list">${items}</ul></div>`;
    }).join("");
    return `<h3 class="sub-title">Top confusions</h3>
      <p class="bench-note">Each line is a known crop whose nearest SKU was wrong. The count is how many crops made that same mistake.</p>
      <div class="two-col">${cards}</div>`;
  }

  function renderBenchmark(data) {
    const results = data.results || [];
    const body = $("bench-body");
    if (!results.length) {
      $("bench-winner").textContent = "";
      body.innerHTML = `<p class="muted">The saved report has no models.</p>`;
      return;
    }
    const first = results[0];
    const when = data.saved_at ? data.saved_at.replace("T", " ") : "unknown time";
    $("bench-sub").innerHTML = `Held-out shelf crops scored with the production matcher
      (threshold ${esc(plainNum(data.threshold))}, margin ${esc(plainNum(data.margin))}, ${esc(plainNum(data.k_search))} neighbors).
      Saved ${esc(when)} from <code>${esc(data.source || "tmp/benchmark_stage2.json")}</code>.
      ${num(first.n_known_eval)} known crops, ${num(first.n_unknown_eval)} unknown crops,
      ${num(first.n_gallery_skus)} gallery SKUs.
      ${num(first.n_known_missing_gallery)} known crops were skipped because that SKU is not in the gallery.
      ${num(first.self_matches_removed)} gallery photos that were byte-identical to an eval crop were left out of that query.`;

    const head = `<tr><th>Metric</th>${results.map((row) =>
      `<th class="num"><span class="bench-model">${esc(row.label)}</span><span class="bench-model-sub">${esc(row.model)}</span></th>`
    ).join("")}</tr>`;
    const groups = metricRows(results).map((group) => {
      const title = `<tr class="bench-group"><td colspan="${results.length + 1}">${esc(group.title)}</td></tr>`;
      const rows = group.rows.map((spec) => {
        const winners = bestIndexes(results, spec.get, spec.higher);
        const cells = results.map((row, index) => {
          const value = spec.get(row);
          const extra = spec.extra(row);
          const mark = winners.has(index) ? " metric-best" : "";
          return `<td class="num${mark}">${benchText(value, spec.fmt)}${extra ? `<span class="bench-extra">${esc(extra)}</span>` : ""}</td>`;
        }).join("");
        return `<tr><td>${esc(spec.label)}<span class="bench-hint">${esc(spec.hint)}</span></td>${cells}</tr>`;
      }).join("");
      return title + rows;
    }).join("");

    body.innerHTML = `${renderVerdict(results)}
      <div class="table-wrap"><table class="bench-table"><thead>${head}</thead><tbody>${groups}</tbody></table></div>
      <p class="bench-note">Green cells are the better value in that row. Higher is better for accuracy, margin, and gaps. Lower is better for errors, lookalike cosine, and unknown accepts.</p>
      ${renderConfusions(results)}`;
  }

  function plainNum(value) {
    return value == null ? "-" : String(value);
  }

  async function loadBenchmark() {
    const status = $("bench-status");
    try {
      const data = await getJSON("/api/dashboard/benchmark");
      status.classList.add("hidden");
      renderBenchmark(data);
    } catch (err) {
      $("bench-body").innerHTML = "";
      $("bench-winner").textContent = "";
      const missingRoute = err.message === "Not Found";
      status.className = missingRoute ? "dash-status" : "dash-status error";
      status.textContent = missingRoute
        ? "This server was started before the benchmark view existed. Restart it, then refresh."
        : `Could not load the benchmark: ${err.message}`;
      status.classList.remove("hidden");
    }
  }

  // ------------------------------------------------------------ load + wire
  async function load() {
    const status = $("status");
    status.className = "dash-status";
    status.textContent = "Loading data…";
    try {
      const o = await getJSON("/api/dashboard/overview");
      state.overview = o;
      rebuildMetaMaps(o);
      state.minGood = o.min_good_images;
      status.classList.add("hidden");
      $("generated").textContent = `updated ${o.generated_at.replace("T", " ")}`;
      renderKpis(o);
      renderChecks(o);
      renderCharts(o);
      renderChips();
      renderTable();
      renderQuality(o);
      await loadReports();
      await loadBenchmark();
    } catch (err) {
      status.className = "dash-status error";
      status.textContent = `Could not load the dashboard: ${err.message}`;
    }
  }

  $("sim-btn").addEventListener("click", runSimilarity);
  $("refresh-btn").addEventListener("click", async () => {
    state.sim = null;
    state.simByKey = new Map();
    $("sim-result").classList.add("hidden");
    await load();
  });
  $("sku-search").addEventListener("input", (e) => { state.search = e.target.value; renderTable(); });
  $("flag-filter").addEventListener("change", (e) => { state.flag = e.target.value; renderTable(); });
  $("pack-chips").addEventListener("click", (e) => {
    const b = e.target.closest("[data-pack]");
    if (!b) return;
    state.pack = b.dataset.pack;
    renderChips();
    renderTable();
  });
  document.querySelector("#sku-table thead").addEventListener("click", (e) => {
    const th = e.target.closest("th[data-sort]");
    if (!th) return;
    if (state.sortKey === th.dataset.sort) state.sortDir *= -1;
    else {
      state.sortKey = th.dataset.sort;
      state.sortDir = ["display_name", "external_id", "sku_id", "packaging_type"].includes(th.dataset.sort) ? 1 : -1;
    }
    renderTable();
  });
  $("report-kind-chips").addEventListener("click", (e) => {
    const b = e.target.closest("[data-kind]");
    if (!b) return;
    state.reportKind = b.dataset.kind;
    renderReports();
  });
  $("report-reason-filter").addEventListener("change", (e) => {
    state.reportReason = e.target.value;
    renderReports();
  });
  $("reports-list").addEventListener("click", (e) => {
    const btn = e.target.closest(".report-delete");
    if (!btn) return;
    const card = btn.closest(".report-card");
    if (card) deleteReport(card.dataset.id);
  });

  $("sku-body").addEventListener("input", (e) => {
    if (!e.target.classList.contains("inline-edit-input")) return;
    const tr = e.target.closest("tr.row");
    if (!tr) return;
    const disp = tr.querySelector(".inline-display-input");
    const ext = tr.querySelector(".inline-ext-input");
    const dirty = disp.value.trim() !== disp.dataset.orig || ext.value.trim() !== ext.dataset.orig;
    tr.classList.toggle("row-dirty", dirty);
    const btn = tr.querySelector(".row-save-btn");
    if (btn) btn.disabled = !dirty;
  });

  $("sku-body").addEventListener("keydown", (e) => {
    if (e.key !== "Enter" || !e.target.classList.contains("inline-edit-input")) return;
    e.preventDefault();
    const tr = e.target.closest("tr.row");
    if (tr && !tr.querySelector(".row-save-btn")?.disabled) saveInlineRow(tr);
  });

  $("sku-body").addEventListener("click", (e) => {
    const saveBtn = e.target.closest(".row-save-btn");
    if (saveBtn) {
      const tr = saveBtn.closest("tr.row");
      if (tr) saveInlineRow(tr);
      return;
    }
    if (e.target.closest("a, input, button, select")) return;
    const tr = e.target.closest("tr.row");
    if (!tr) return;
    const k = tr.dataset.key;
    if (state.expanded.has(k)) state.expanded.delete(k); else state.expanded.add(k);
    renderTable();
  });

  // ------------------------------------------------------------ CSV Bulk Import Modal
  function setCsvModal(open) {
    $("csv-modal").classList.toggle("hidden", !open);
    if (!open) {
      state.csvFile = null;
      state.csvPreviewOk = false;
      $("csv-file-input").value = "";
      $("csv-preview-btn").disabled = true;
      $("csv-apply-btn").disabled = true;
      $("csv-preview-body").classList.add("hidden");
      $("csv-preview-body").innerHTML = "";
      $("csv-status").classList.add("hidden");
    }
  }

  async function runCsvImport(dryRun) {
    if (!state.csvFile) return;
    const status = $("csv-status");
    const preview = $("csv-preview-body");
    status.className = "dash-status";
    status.textContent = dryRun ? "Validating CSV…" : "Applying bulk import…";
    status.classList.remove("hidden");
    $("csv-preview-btn").disabled = true;
    $("csv-apply-btn").disabled = true;

    const body = new FormData();
    body.append("file", state.csvFile);
    try {
      const res = await fetch(`/api/catalog/metadata/import-csv?dry_run=${dryRun ? "true" : "false"}`, {
        method: "POST",
        body,
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || res.statusText);

      if (!data.ok && data.errors?.length) {
        state.csvPreviewOk = false;
        status.className = "dash-status error";
        status.textContent = `Found ${data.errors.length} error(s). Fix the CSV and preview again — nothing was saved.`;
        preview.innerHTML = `<ul class="csv-err-list">${data.errors
          .map((e) => `<li>Row ${e.row || "?"} (${esc(e.packaging_type || "")}/${esc(e.sku_id || "")}): ${esc(e.error)}</li>`)
          .join("")}</ul>`;
        preview.classList.remove("hidden");
        return;
      }

      if (dryRun) {
        state.csvPreviewOk = (data.updated || 0) > 0;
        status.textContent = data.updated
          ? `Ready to update ${data.updated} SKU(s) (${data.unchanged} unchanged). Review below and click Apply import.`
          : `No changes detected (${data.unchanged} SKU(s) already match).`;
        if (data.changes?.length) {
          preview.innerHTML = `<table class="csv-preview-table">
            <thead><tr><th>Folder</th><th>External ID</th><th>Designation</th></tr></thead>
            <tbody>${data.changes
              .map(
                (c) => `<tr>
                  <td><code>${esc(c.packaging_type)}/${esc(c.sku_id)}</code></td>
                  <td>${c.old_external_id !== c.external_id ? `<span class="muted">${esc(c.old_external_id)}</span> &rarr; <b>${esc(c.external_id)}</b>` : esc(c.external_id)}</td>
                  <td>${c.old_display_name !== c.display_name ? `<span class="muted">${esc(c.old_display_name)}</span> &rarr; <b>${esc(c.display_name)}</b>` : esc(c.display_name)}</td>
                </tr>`
              )
              .join("")}</tbody></table>`;
          preview.classList.remove("hidden");
        } else {
          preview.classList.add("hidden");
        }
        $("csv-apply-btn").disabled = !state.csvPreviewOk;
      } else {
        setCsvModal(false);
        await load();
        showSkuSaveStatus(`Imported ${data.updated} SKU metadata update(s) successfully.`, false);
      }
    } catch (err) {
      status.className = "dash-status error";
      status.textContent = `CSV error: ${err.message}`;
    } finally {
      $("csv-preview-btn").disabled = !state.csvFile;
    }
  }

  $("csv-import-btn").addEventListener("click", () => setCsvModal(true));
  $("csv-modal-close").addEventListener("click", () => setCsvModal(false));
  $("csv-cancel-btn").addEventListener("click", () => setCsvModal(false));
  $("csv-modal").addEventListener("click", (e) => { if (e.target.id === "csv-modal") setCsvModal(false); });
  $("csv-file-input").addEventListener("change", (e) => {
    state.csvFile = e.target.files?.[0] || null;
    state.csvPreviewOk = false;
    $("csv-preview-btn").disabled = !state.csvFile;
    $("csv-apply-btn").disabled = true;
    if (state.csvFile) runCsvImport(true);
  });
  $("csv-preview-btn").addEventListener("click", () => runCsvImport(true));
  $("csv-apply-btn").addEventListener("click", () => runCsvImport(false));

  load();
})();
