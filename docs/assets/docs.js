/* ==========================================================================
   AI Shelf Recognition · Documentation Shell, Search, Lightbox & Utilities
   Zero external dependencies; works over file:// and http:// alike.
   ========================================================================== */

(() => {
  "use strict";

  const NAV_SECTIONS = [
    {
      title: "Start",
      items: [
        { href: "index.html", label: "Overview", badge: "Start" },
        { href: "architecture.html", label: "System Architecture" },
      ],
    },
    {
      title: "Core Engine",
      items: [
        { href: "ml-pipeline.html", label: "ML & Counting Pipeline", badge: "2-Stage" },
        { href: "data-storage.html", label: "Database & Storage", badge: "SQLite/S3" },
        { href: "api-security.html", label: "API & Security", badge: "Auth" },
      ],
    },
    {
      title: "Engineering",
      items: [
        { href: "codebase.html", label: "Codebase Map" },
        { href: "deployment.html", label: "Deploy & Performance", badge: "2.6s" },
        { href: "contributing.html", label: "Roadmap & Contributing" },
      ],
    },
  ];

  const SEARCH_INDEX = [
    { page: "Overview", href: "index.html", title: "What AI Shelf Recognition Does", desc: "High-level mental model, live production metrics (2.61s / 128 bottles), video walkthrough, and navigation hub." },
    { page: "Overview", href: "index.html#video-walkthrough", title: "End-to-End Video Walkthrough", desc: "Visual shelf-to-counts walkthrough slot and Google Veo prompt." },
    { page: "Architecture", href: "architecture.html", title: "Split VPS + RunPod GPU Architecture", desc: "Why FAISS/SQLite stay on CPU VPS while YOLO + DINOv3 run statelessly on RunPod GPU." },
    { page: "Architecture", href: "architecture.html#request-lifecycle", title: "Step-by-Step Request Lifecycle", desc: "Upload, OpenCV pre-resize, GPU RPC, IoA dedup, prototype scoring, size tie-breaker, single original save." },
    { page: "Architecture", href: "architecture.html#concurrency", title: "Lock-Free Multi-Worker Concurrency", desc: "Immutable GallerySnapshot, gallery_meta.version reloading, and why --workers 2..4 works safely." },
    { page: "Architecture", href: "architecture.html#gpu-modes", title: "GPU Backends: Local, Pod & Serverless", desc: "Switching GPU_BACKEND=local|pod|serverless, retries, cold-start polling, and model_id drift guard." },
    { page: "ML Pipeline", href: "ml-pipeline.html", title: "Stage 1: 1-Class YOLO Detector", desc: "SKU-110K fine-tuned detector, imgsz=1024, max_det=700, half=True FP16, multi-shape warmup." },
    { page: "ML Pipeline", href: "ml-pipeline.html#ioa-dedup", title: "Nested-Box IoA Deduplication", desc: "Intersection-over-Smaller-Area (>=0.85) dropping inner label/cap boxes to prevent double-counting." },
    { page: "ML Pipeline", href: "ml-pipeline.html#stage2", title: "Stage 2: Fine-Tuned DINOv3 Embedder", desc: "runs/dinov3_sampler on 224x640 portrait canvas, BF16/FP16 AMP, PyTorch SDPA, fast OpenCV/GPU preprocessing." },
    { page: "ML Pipeline", href: "ml-pipeline.html#prototypes", title: "Direct Vectorized Prototype Scoring", desc: "1-3 k-means prototypes per SKU, exact BLAS matrix multiply fixing the 32-image margin bypass bug." },
    { page: "ML Pipeline", href: "ml-pipeline.html#size-siblings", title: "Shelf-Row & Box-Height Size Tie-Breaker", desc: "Resolving 1.25L vs 2L same-flavor confusion using horizontal shelf rows, neighbor continuity, and relative height." },
    { page: "ML Pipeline", href: "ml-pipeline.html#training", title: "Training & Evaluation Workflow", desc: "train_yolo.py, train_embedder.py, embed_gallery.py, eval_similarity.py, and EXIF normalization." },
    { page: "Data & Storage", href: "data-storage.html", title: "Unified SQLite WAL Database (data/app.db)", desc: "Entity-relationship schema for users, sessions, api_keys, skus, gallery_images, gallery_meta, scans, scan_detections." },
    { page: "Data & Storage", href: "data-storage.html#external-id", title: "Stable External Product IDs & Catalog Editing", desc: "Decoupling API external_id / barcodes from legacy folder slugs and inline editing in catalog.html." },
    { page: "Data & Storage", href: "data-storage.html#storage-backends", title: "Storage Backends: local, s3, and cold-storage", desc: "Parametrable STORAGE_BACKEND=local|s3|cold-storage (HTTPS photo URLs, mount, S3, SFTP) and OnDemandCropper LRU." },
    { page: "Data & Storage", href: "data-storage.html#migration", title: "Idempotent Migration & Pending Reconciliation", desc: "migrate_to_db.py, pending_embed queue on GPU downtime, and POST /api/catalog/reconcile." },
    { page: "API & Security", href: "api-security.html", title: "Dual Auth: Admin Cookies & Scoped API Keys", desc: "PBKDF2-SHA256 sessions, SHA-256 Bearer/X-API-Key keys, analyze vs admin scope 403 enforcement." },
    { page: "API & Security", href: "api-security.html#security-hardening", title: "Security Hardening Controls", desc: "Trusted-proxy X-Forwarded-For rate limiting, bounded streaming uploads, 40MP bomb guard, CORS, is_relative_to." },
    { page: "API & Security", href: "api-security.html#analyze-api", title: "POST /api/analyze Contract", desc: "Full JSON response schema: counts, external_id, avg_confidence, needs_review, quality, detections, timings_ms." },
    { page: "API & Security", href: "api-security.html#endpoints", title: "Complete REST Endpoint Reference", desc: "/api/scans, /api/scans/{id}/crops/{det_id}, /api/admin/stats, /api/catalog/*, /api/reports/*, /api/auth/keys." },
    { page: "Codebase Map", href: "codebase.html", title: "Repository Layout & Module Guide", desc: "Interactive filterable map of every Python module, web UI file, and test suite with exact responsibilities." },
    { page: "Deploy & Perf", href: "deployment.html", title: "Latency Breakdown: 6.77s to 2.61s", desc: "Live production perf.jsonl waterfall showing L1-L4 GPU/VPS optimizations and SSH tunnel speedup." },
    { page: "Deploy & Perf", href: "deployment.html#env-reference", title: "Complete .env & RunPod Environment Reference", desc: "Every VPS and GPU worker environment variable explained with defaults and kill-switches." },
    { page: "Deploy & Perf", href: "deployment.html#runpod-pod", title: "RunPod Pod + Persistent SSH Tunnel", desc: "systemd runpod-tunnel.service bypassing proxy.runpod.net's 950ms tax." },
    { page: "Deploy & Perf", href: "deployment.html#runpod-serverless", title: "RunPod Serverless Deployment (Dockerfile.gpu)", desc: "Network Volume setup, Docker build/push, min_workers=0 vs 1, and rp_handler.py." },
    { page: "Roadmap", href: "contributing.html", title: "Testing & Coding Conventions", desc: "41 unit/integration tests, strict VPS import isolation (no torch/ultralytics), and local dev workflow." },
    { page: "Roadmap", href: "contributing.html#improvements", title: "Future Improvements & Contribution Ideas", desc: "Apache-2.0 RT-DETR migration, SAHI far-aisle recall, OCR size verification, Postgres scale-out, active learning." },
  ];

  // ---- Theme management (light / dark) ----
  const THEME_KEY = "shelf_docs_theme";
  const applyTheme = (theme) => {
    document.documentElement.setAttribute("data-theme", theme);
    const btn = document.getElementById("theme-toggle");
    if (btn) {
      btn.setAttribute("aria-label", theme === "dark" ? "Switch to light mode" : "Switch to dark mode");
      btn.title = theme === "dark" ? "Switch to light mode" : "Switch to dark mode";
      btn.innerHTML = theme === "dark"
        ? '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32 1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41m11.32-11.32 1.41-1.41"/></svg>'
        : '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';
    }
  };

  const savedTheme = localStorage.getItem(THEME_KEY);
  const initialTheme = savedTheme || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
  applyTheme(initialTheme);

  // ---- Render shared topbar + left sidebar ----
  function currentFilename() {
    const seg = window.location.pathname.split("/").pop() || "index.html";
    return seg === "" ? "index.html" : seg;
  }

  function renderChrome() {
    const activeFile = currentFilename();
    const headerHost = document.getElementById("docs-header");
    if (headerHost) {
      headerHost.innerHTML = `
        <header class="topbar">
          <div class="topbar-inner">
            <div class="topbar-left">
              <button type="button" class="icon-btn menu-btn" id="menu-toggle" aria-label="Toggle navigation">
                <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M3 6h18M3 12h18M3 18h18"/></svg>
              </button>
              <a class="brand" href="index.html">
                <span class="brand-mark">SR</span>
                <span>Shelf Recognition</span>
                <span class="brand-ver">v2 · prod</span>
              </a>
            </div>
            <div class="topbar-right">
              <a class="top-link" href="api-security.html#analyze-api">API</a>
              <a class="top-link" href="deployment.html#env-reference">.env</a>
              <button type="button" class="search-trigger" id="search-open">
                <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/></svg>
                <span>Search docs</span>
                <span class="kbd">Ctrl K</span>
              </button>
              <button type="button" class="icon-btn" id="theme-toggle" aria-label="Toggle theme"></button>
            </div>
          </div>
        </header>
      `;
    }

    const sidebarHost = document.getElementById("docs-sidebar");
    if (sidebarHost) {
      sidebarHost.innerHTML = NAV_SECTIONS.map((sec) => {
        const links = sec.items
          .map((item) => {
            const current = item.href === activeFile ? ' aria-current="page"' : "";
            const badge = item.badge ? `<span class="nav-badge">${item.badge}</span>` : "";
            return `<li><a href="${item.href}"${current}><span>${item.label}</span>${badge}</a></li>`;
          })
          .join("");
        return `<div class="nav-group"><div class="nav-group-title">${sec.title}</div><ul class="nav-list">${links}</ul></div>`;
      }).join("");
    }

    applyTheme(document.documentElement.getAttribute("data-theme") || initialTheme);

    document.getElementById("theme-toggle")?.addEventListener("click", () => {
      const next = document.documentElement.getAttribute("data-theme") === "dark" ? "light" : "dark";
      localStorage.setItem(THEME_KEY, next);
      applyTheme(next);
    });

    const menuBtn = document.getElementById("menu-toggle");
    menuBtn?.addEventListener("click", () => {
      sidebarHost?.classList.toggle("open");
    });
    document.addEventListener("click", (ev) => {
      if (
        sidebarHost?.classList.contains("open") &&
        !sidebarHost.contains(ev.target) &&
        !menuBtn?.contains(ev.target)
      ) {
        sidebarHost.classList.remove("open");
      }
    });
  }

  // ---- Auto-build Right TOC + Scrollspy ----
  function buildToc() {
    const tocHost = document.getElementById("docs-toc");
    const main = document.querySelector(".content");
    if (!tocHost || !main) return;
    const headings = [...main.querySelectorAll("h2[id], h3[id]")];
    if (!headings.length) {
      tocHost.innerHTML = "";
      return;
    }
    tocHost.innerHTML = `
      <div class="toc-title">On this page</div>
      <ul class="toc-list">
        ${headings
          .map((h) => {
            const indent = h.tagName === "H3" ? ' style="padding-left:22px;font-size:0.78rem"' : "";
            return `<li><a href="#${h.id}"${indent}>${h.textContent.trim()}</a></li>`;
          })
          .join("")}
      </ul>
    `;
    const links = new Map([...tocHost.querySelectorAll("a")].map((a) => [a.getAttribute("href").slice(1), a]));
    const observer = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          if (entry.isIntersecting) {
            links.forEach((el) => el.classList.remove("active"));
            links.get(entry.target.id)?.classList.add("active");
          }
        }
      },
      { rootMargin: "-76px 0px -72% 0px", threshold: 0 }
    );
    headings.forEach((h) => observer.observe(h));
  }

  // ---- Native <dialog> Quick Search (Ctrl+K / /) ----
  function initSearch() {
    const dlg = document.createElement("dialog");
    dlg.className = "docs-dialog";
    dlg.setAttribute("aria-label", "Search documentation");
    dlg.innerHTML = `
      <div class="search-box">
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/></svg>
        <input type="search" id="docs-search-input" placeholder="Search architecture, endpoints, modules, env vars..." autocomplete="off" />
        <span class="kbd">ESC</span>
      </div>
      <div class="search-results" id="docs-search-results"></div>
    `;
    document.body.appendChild(dlg);

    const input = dlg.querySelector("#docs-search-input");
    const resultsEl = dlg.querySelector("#docs-search-results");
    let activeIdx = 0;
    let currentMatches = [];

    function renderMatches(query) {
      const q = (query || "").trim().toLowerCase();
      currentMatches = q
        ? SEARCH_INDEX.filter(
            (row) =>
              row.title.toLowerCase().includes(q) ||
              row.desc.toLowerCase().includes(q) ||
              row.page.toLowerCase().includes(q)
          )
        : SEARCH_INDEX.slice(0, 10);
      activeIdx = 0;
      if (!currentMatches.length) {
        resultsEl.innerHTML = `<div class="search-empty">No matching sections for "${q.replace(/</g, "&lt;")}"</div>`;
        return;
      }
      resultsEl.innerHTML = currentMatches
        .map(
          (row, idx) => `
          <a class="search-item${idx === 0 ? " active" : ""}" href="${row.href}" data-idx="${idx}">
            <div class="search-item-head">
              <span class="search-item-title">${row.title}</span>
              <span class="search-item-page">${row.page}</span>
            </div>
            <div class="search-item-desc">${row.desc}</div>
          </a>`
        )
        .join("");
    }

    function openSearch() {
      renderMatches(input.value);
      dlg.showModal();
      input.focus();
      input.select();
    }

    document.getElementById("search-open")?.addEventListener("click", openSearch);
    input.addEventListener("input", () => renderMatches(input.value));
    input.addEventListener("keydown", (ev) => {
      if (!currentMatches.length) return;
      if (ev.key === "ArrowDown") {
        ev.preventDefault();
        activeIdx = (activeIdx + 1) % currentMatches.length;
      } else if (ev.key === "ArrowUp") {
        ev.preventDefault();
        activeIdx = (activeIdx - 1 + currentMatches.length) % currentMatches.length;
      } else if (ev.key === "Enter") {
        ev.preventDefault();
        window.location.href = currentMatches[activeIdx].href;
        dlg.close();
        return;
      } else {
        return;
      }
      resultsEl.querySelectorAll(".search-item").forEach((el, idx) => {
        el.classList.toggle("active", idx === activeIdx);
        if (idx === activeIdx) el.scrollIntoView({ block: "nearest" });
      });
    });

    dlg.addEventListener("click", (ev) => {
      if (ev.target === dlg) dlg.close();
    });

    document.addEventListener("keydown", (ev) => {
      if ((ev.ctrlKey || ev.metaKey) && ev.key.toLowerCase() === "k") {
        ev.preventDefault();
        openSearch();
      } else if (
        ev.key === "/" &&
        !dlg.open &&
        !["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName || "")
      ) {
        ev.preventDefault();
        openSearch();
      }
    });
  }

  // ---- Native <dialog> Lightbox for Schemas & Illustrations ----
  function initLightbox() {
    const dlg = document.createElement("dialog");
    dlg.className = "lightbox-dialog";
    dlg.setAttribute("aria-label", "Expanded diagram");
    dlg.innerHTML = `
      <div class="lightbox-head">
        <span id="lightbox-title">Diagram</span>
        <button type="button" class="zoom-btn" id="lightbox-close">Close (ESC)</button>
      </div>
      <div class="lightbox-body" id="lightbox-body"></div>
    `;
    document.body.appendChild(dlg);

    const titleEl = dlg.querySelector("#lightbox-title");
    const bodyEl = dlg.querySelector("#lightbox-body");

    function openFigure(fig) {
      const title = fig.querySelector(".figure-bar span")?.textContent || "Diagram";
      const media = fig.querySelector(".figure-body svg, .figure-body img");
      if (!media) return;
      titleEl.textContent = title;
      bodyEl.innerHTML = "";
      bodyEl.appendChild(media.cloneNode(true));
      dlg.showModal();
    }

    document.querySelectorAll(".figure").forEach((fig) => {
      fig.querySelector(".zoom-btn")?.addEventListener("click", () => openFigure(fig));
      fig.querySelector(".figure-body svg, .figure-body img")?.addEventListener("click", () => openFigure(fig));
    });

    dlg.querySelector("#lightbox-close")?.addEventListener("click", () => dlg.close());
    dlg.addEventListener("click", (ev) => {
      if (ev.target === dlg) dlg.close();
    });
  }

  // ---- Copy buttons for code blocks & Veo prompt boxes ----
  function initCopyButtons() {
    document.querySelectorAll("[data-copy-target]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const selector = btn.getAttribute("data-copy-target");
        const target = selector === "code"
          ? btn.closest(".code-block")?.querySelector("pre code")
          : btn.closest(".video-fallback")?.querySelector(".video-prompt-box");
        if (!target) return;
        try {
          await navigator.clipboard.writeText(target.textContent.trim());
          const orig = btn.textContent;
          btn.textContent = "Copied";
          btn.classList.add("copied");
          setTimeout(() => {
            btn.textContent = orig;
            btn.classList.remove("copied");
          }, 1500);
        } catch {
          btn.textContent = "Select & copy";
        }
      });
    });
  }

  // ---- Graceful Video Slot Fallback ----
  function initVideoSlots() {
    document.querySelectorAll(".video-slot").forEach((slot) => {
      const video = slot.querySelector("video");
      if (!video) return;
      const markMissing = () => slot.classList.add("is-missing");
      const markReady = () => slot.classList.remove("is-missing");

      video.addEventListener("loadedmetadata", markReady);
      video.addEventListener("loadeddata", markReady);
      video.addEventListener("canplay", markReady);
      video.addEventListener("error", markMissing);
      const src = video.querySelector("source");
      src?.addEventListener("error", markMissing);

      if (video.readyState >= 1) {
        markReady();
      } else if (video.error || video.networkState === HTMLMediaElement.NETWORK_NO_SOURCE) {
        markMissing();
      }
    });
  }

  // ---- Module Filter Chips (Codebase Map page) ----
  function initModuleFilters() {
    const bar = document.querySelector("[data-filter-bar]");
    if (!bar) return;
    const rows = [...document.querySelectorAll("[data-layer]")];
    bar.addEventListener("click", (ev) => {
      const chip = ev.target.closest(".filter-chip");
      if (!chip) return;
      const layer = chip.getAttribute("data-filter");
      bar.querySelectorAll(".filter-chip").forEach((c) => c.classList.toggle("active", c === chip));
      rows.forEach((r) => {
        r.style.display = layer === "all" || r.getAttribute("data-layer") === layer ? "" : "none";
      });
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    renderChrome();
    buildToc();
    initSearch();
    initLightbox();
    initCopyButtons();
    initVideoSlots();
    initModuleFilters();
  });
})();
