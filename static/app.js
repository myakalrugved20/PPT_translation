/* PPTX Translator - Frontend with Fabric.js Editor */
"use strict";

// ── State ──────────────────────────────────────────────────────────────
let sessionId = null;
let sessionData = null;
let currentSlideNum = 1;
let currentSlideData = null;
let currentTab = "overview";
let showRegions = true;
let sseSource = null;

// Autosave
let autosavePending = {};
let autosaveTimer = null;

// Fabric.js canvas for Image Text editor
let fc = null;            // fabric.Canvas instance (Image Text)
let fcBaseScale = 1;      // scale factor to fit image in workspace
let fcImgW = 0;           // original image width
let fcImgH = 0;           // original image height
let fcCurrentImageId = null;

// Fabric.js canvas for Overview slide editor
let overviewFc = null;
let overviewBaseScale = 1;

// EMU conversion
const EMU_PER_INCH = 914400;
const SLIDE_DPI = 96;
function emuToPx(emu) { return Math.round((emu / EMU_PER_INCH) * SLIDE_DPI); }

// Match server-side font selection (image_ops.get_font) so the on-canvas
// preview matches the rendered PPTX output.
const CJK_LANGS = new Set(["zh", "zh-cn", "zh-tw", "ja", "ko"]);
const ARABIC_LANGS = new Set(["ar", "fa", "ur"]);
function fabricFontFamily(text) {
  const lang = (sessionData && sessionData.target_lang) || "";
  if (CJK_LANGS.has(lang) || /[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]/.test(text || "")) {
    return "NotoSansCJK, NotoSans, sans-serif";
  }
  if (ARABIC_LANGS.has(lang) || /[\u0600-\u06ff]/.test(text || "")) {
    return "NotoSansArabic, NotoSans, sans-serif";
  }
  return "NotoSans, sans-serif";
}

// Trigger font loading early so Fabric picks up correct glyph metrics.
async function ensureCanvasFonts() {
  if (!document.fonts) return;
  try {
    await Promise.all([
      document.fonts.load("16px NotoSans"),
      document.fonts.load("bold 16px NotoSans"),
      document.fonts.load("italic 16px NotoSans"),
      document.fonts.load("16px NotoSansCJK"),
      document.fonts.load("16px NotoSansArabic"),
    ]);
  } catch (_) { /* non-fatal */ }
}

// ── DOM refs ───────────────────────────────────────────────────────────
const $  = (s) => document.querySelector(s);
const $$ = (s) => document.querySelectorAll(s);

// ── Init ───────────────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  ensureCanvasFonts();
  loadLanguages();
  setupUpload();
  setupTabs();
  setupPropsPanel();
});

// ── Languages ──────────────────────────────────────────────────────────
async function loadLanguages() {
  try {
    const resp = await fetch("/languages");
    const langs = await resp.json();
    const sel = $("#target-lang");
    sel.innerHTML = "";
    // langs dict is {name: code} e.g. {"english": "en"}
    const sorted = Object.entries(langs).sort(([a],[b]) => a.localeCompare(b));
    for (const [name, code] of sorted) {
      const opt = document.createElement("option");
      opt.value = code;
      opt.textContent = `${name} (${code})`;
      if (code === "en") opt.selected = true;
      sel.appendChild(opt);
    }
  } catch (e) {
    console.warn("Failed to load languages:", e);
  }
}

// ── Upload ─────────────────────────────────────────────────────────────
function setupUpload() {
  const dropZone = $("#drop-zone");
  const fileInput = $("#file-input");
  const uploadBtn = $("#upload-btn");

  dropZone.addEventListener("click", () => fileInput.click());
  dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("drag-over"); });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    if (e.dataTransfer.files.length) selectFile(e.dataTransfer.files[0]);
  });
  fileInput.addEventListener("change", () => { if (fileInput.files.length) selectFile(fileInput.files[0]); });
  $("#file-clear").addEventListener("click", clearFile);
  uploadBtn.addEventListener("click", doUpload);
}

let selectedFile = null;
function selectFile(f) {
  if (!f.name.endsWith(".pptx")) { alert("Please select a .pptx file"); return; }
  selectedFile = f;
  $("#file-name").textContent = f.name;
  $("#file-info").classList.remove("hidden");
  $("#upload-btn").disabled = false;
}
function clearFile() {
  selectedFile = null;
  $("#file-info").classList.add("hidden");
  $("#upload-btn").disabled = true;
  $("#file-input").value = "";
}

async function doUpload() {
  if (!selectedFile) return;
  $("#upload-btn").disabled = true;
  $("#upload-loading").classList.remove("hidden");
  const fd = new FormData();
  fd.append("file", selectedFile);
  fd.append("source_lang", $("#source-lang").value);
  fd.append("target_lang", $("#target-lang").value);
  try {
    const resp = await fetch("/api/upload", { method: "POST", body: fd });
    if (!resp.ok) throw new Error(await resp.text());
    const data = await resp.json();
    sessionId = data.session_id;
    sessionData = data;
    enterWorkspace();
  } catch (e) { alert("Upload failed: " + e.message); }
  finally { $("#upload-loading").classList.add("hidden"); $("#upload-btn").disabled = false; }
}

// ── Workspace ──────────────────────────────────────────────────────────
function enterWorkspace() {
  $("#upload-view").classList.add("hidden");
  $("#workspace").classList.remove("hidden");
  $("#session-info").classList.remove("hidden");
  $("#session-filename").textContent = sessionData.original_filename;
  buildFilmstrip();
  selectSlide(1);
  $("#btn-process").addEventListener("click", startProcessing);
  $("#btn-export").addEventListener("click", doExport);
}

function buildFilmstrip() {
  const list = $("#filmstrip-list");
  list.innerHTML = "";
  for (const s of sessionData.slides) {
    const item = document.createElement("div");
    item.className = "filmstrip-item" + (s.slide_num === 1 ? " active" : "");
    item.dataset.slide = s.slide_num;
    item.innerHTML = `
      <img src="/api/session/${sessionId}/slide/${s.slide_num}/thumbnail" alt="Slide ${s.slide_num}" loading="lazy"/>
      <div class="filmstrip-label">
        <span class="slide-num">${s.slide_num}</span>
        <span class="slide-badge" id="badge-${s.slide_num}"></span>
      </div>`;
    item.addEventListener("click", () => selectSlide(s.slide_num));
    list.appendChild(item);
  }
  $("#slide-counter").textContent = `1 / ${sessionData.slide_count}`;
}

async function selectSlide(num) {
  // Save Fabric state first (schedules autosave), THEN flush so edits reach
  // disk before we fetch the new slide.
  saveFabricState();
  await flushAutosave();

  currentSlideNum = num;
  $("#slide-counter").textContent = `${num} / ${sessionData.slide_count}`;
  $$(".filmstrip-item").forEach(el => el.classList.toggle("active", parseInt(el.dataset.slide) === num));
  try {
    const resp = await fetch(`/api/session/${sessionId}/slide/${num}`);
    currentSlideData = await resp.json();
  } catch (e) { console.error("Failed to load slide:", e); return; }
  updateTab(currentTab);
}

// ── Tabs ───────────────────────────────────────────────────────────────
function setupTabs() {
  $$(".stage-tab").forEach(btn => {
    btn.addEventListener("click", () => {
      const tab = btn.dataset.tab;
      $$(".stage-tab").forEach(b => b.classList.toggle("active", b === btn));
      currentTab = tab;
      updateTab(tab);
    });
  });
}

function updateTab(tab) {
  $$(".tab-content").forEach(el => el.classList.add("hidden"));
  $(`#tab-${tab}`).classList.remove("hidden");
  if (!currentSlideData) return;
  if (tab === "overview") renderOverview();
  else if (tab === "text-edit") renderTextEditor();
  else if (tab === "image-edit") renderImageEditor();
}

// ── Overview Tab ───────────────────────────────────────────────────────
function isSlideProcessed(d) {
  if (!d) return false;
  if (d.stage === "translated" || d.stage === "text_translated") return true;
  // Fallback: check if any text has been translated
  return d.editable_texts.some(p => p.status === "success" || p.status === "edited");
}

function renderOverview() {
  const d = currentSlideData;
  if (!d) return;

  // Always show the plain thumbnail + stats view.
  $("#overview-sbs-view").classList.add("hidden");
  $("#overview-simple-view").classList.remove("hidden");
  destroyOverviewCanvas();
  $("#overview-thumbnail").src = `/api/session/${sessionId}/slide/${currentSlideNum}/thumbnail`;
  $("#stat-text-count").textContent = d.editable_texts.length;
  $("#stat-image-count").textContent = d.images.length;
  const textDone = d.editable_texts.filter(p => p.status === "success" || p.status === "edited").length;
  const textFail = d.editable_texts.filter(p => p.status === "failed").length;
  $("#stat-text-status").textContent = d.editable_texts.length === 0 ? "No text" :
    `${textDone} done, ${textFail} failed, ${d.editable_texts.length - textDone - textFail} pending`;
  const imgDone = d.images.filter(i => i.ocr_status === "completed").length;
  $("#stat-image-status").textContent = d.images.length === 0 ? "No images" :
    `${imgDone} / ${d.images.length} processed`;
}

function destroyOverviewCanvas() {
  if (overviewFc) { overviewFc.dispose(); overviewFc = null; }
}

function buildOverviewEditor() {
  destroyOverviewCanvas();

  const d = currentSlideData;
  const thumbUrl = `/api/session/${sessionId}/slide/${currentSlideNum}/thumbnail`;

  // Set the original side image
  $("#overview-original-thumb").src = thumbUrl;

  // Determine slide dimensions in pixels (from EMU, slide native pixel size)
  const slideWEmu = (d.slide_dimensions_emu && d.slide_dimensions_emu.width) || 9144000;
  const slideHEmu = (d.slide_dimensions_emu && d.slide_dimensions_emu.height) || 6858000;
  const slideWPx = emuToPx(slideWEmu);
  const slideHPx = emuToPx(slideHEmu);

  // Load thumbnail to get actual rendered size and use as background
  const probe = new Image();
  probe.crossOrigin = "anonymous";
  probe.onload = () => {
    const thumbW = probe.naturalWidth;
    const thumbH = probe.naturalHeight;

    // Scale: slide EMU coordinates -> thumbnail pixel coordinates
    // The thumbnail represents the entire slide so we map slide_w_px -> thumb_w
    const slideToThumbScale = thumbW / slideWPx;

    // Fit canvas to wrapper
    const wrap = $("#overview-canvas-wrap");
    const maxW = wrap.clientWidth - 20;
    const maxH = wrap.clientHeight - 20;
    const fitScale = Math.min(maxW / thumbW, maxH / thumbH, 1);
    const dispW = Math.round(thumbW * fitScale);
    const dispH = Math.round(thumbH * fitScale);

    overviewBaseScale = fitScale;

    // Init Fabric canvas
    overviewFc = new fabric.Canvas("overview-fabric-canvas", {
      selection: true,
      preserveObjectStacking: true,
      backgroundColor: "#fff",
    });
    overviewFc.setWidth(dispW);
    overviewFc.setHeight(dispH);
    overviewFc.setZoom(fitScale);

    // Plain white canvas — the original slide (with Japanese baked in) is NOT
    // used as a backdrop; only rendered images + translated textboxes show up.
    addOverviewImageObjects(slideToThumbScale).then(() => {
      addOverviewTextObjects(slideToThumbScale);
    });

    // Wire events
    overviewFc.on("selection:created", onFabricSelect);
    overviewFc.on("selection:updated", onFabricSelect);
    overviewFc.on("selection:cleared", onFabricDeselect);
    overviewFc.on("object:modified", onFabricModified);
    overviewFc.on("text:changed", onFabricTextChanged);
  };
  probe.onerror = () => { console.error("Failed to load slide thumbnail"); };
  probe.src = thumbUrl;
}

function addOverviewTextObjects(slideToThumbScale) {
  if (!overviewFc) return;
  const d = currentSlideData;
  for (const para of d.editable_texts) {
    const bounds = para.shape_bounds_emu;
    if (!bounds || !bounds.width || !bounds.height) continue;

    // Convert EMU to thumbnail-pixel coords
    const x = emuToPx(bounds.left) * slideToThumbScale;
    const y = emuToPx(bounds.top) * slideToThumbScale;
    const w = emuToPx(bounds.width) * slideToThumbScale;
    const h = emuToPx(bounds.height) * slideToThumbScale;

    const text = para.translated_text || "";
    const fmt = para.formatting || {};
    const fontSizePt = fmt.font_size_pt || 18;
    // Pt to thumbnail px (1 pt = 1/72 inch, thumbnail @ thumbW pixels = slide width)
    const fontPx = Math.max(8, Math.round(fontSizePt * (SLIDE_DPI / 72) * slideToThumbScale));

    const t = new fabric.Textbox(text, {
      left: x,
      top: y,
      width: Math.max(w, 20),
      fontSize: fontPx,
      fill: fmt.color_hex || "#000000",
      fontWeight: fmt.bold ? "bold" : "normal",
      fontStyle: fmt.italic ? "italic" : "normal",
      fontFamily: fabricFontFamily(text),
      textAlign: "left",
      editable: true,
      backgroundColor: "rgba(255,255,255,0.85)",
      // Custom data
      _paraId: para.para_id,
      _isOverviewBox: true,
      _originalText: para.original_text,
      _slideToThumbScale: slideToThumbScale,
      // Styling
      borderColor: "#89b4fa",
      cornerColor: "#89b4fa",
      cornerStyle: "circle",
      cornerSize: 8,
      transparentCorners: false,
      padding: 2,
    });
    t.setControlsVisibility({ mt: false, mb: false });
    overviewFc.add(t);
  }
  overviewFc.renderAll();
}

async function addOverviewImageObjects(slideToThumbScale) {
  if (!overviewFc) return;
  const d = currentSlideData;
  for (const img of (d.images || [])) {
    const pos = img.position_emu;
    if (!pos || !pos.width || !pos.height) continue;

    const x = emuToPx(pos.left) * slideToThumbScale;
    const y = emuToPx(pos.top) * slideToThumbScale;
    const w = emuToPx(pos.width) * slideToThumbScale;
    const h = emuToPx(pos.height) * slideToThumbScale;

    // Resolve the image to display: prefer freshly-rendered (with current layers)
    // so image-text edits made in the other tab show up here.
    const src = await fetchOverviewImageUrl(img);
    await new Promise((resolve) => {
      fabric.Image.fromURL(src, (fImg) => {
        if (!fImg || !fImg.width) { resolve(); return; }
        fImg.set({
          left: x, top: y,
          scaleX: w / fImg.width,
          scaleY: h / fImg.height,
          lockUniScaling: false,
          _imageId: img.image_id,
          _isOverviewImage: true,
          _slideToThumbScale: slideToThumbScale,
          borderColor: "#f9e2af",
          cornerColor: "#f9e2af",
          cornerStyle: "circle",
          cornerSize: 8,
          transparentCorners: false,
        });
        overviewFc.add(fImg);
        fImg.sendToBack();
        resolve();
      }, { crossOrigin: 'anonymous' });
    });
  }
  overviewFc.renderAll();
}

async function fetchOverviewImageUrl(img) {
  // If there are translated regions, render them on the clean image so the
  // Overview reflects the same output the user sees in the Image Text tab.
  const layers = (img.regions || [])
    .filter(r => r.translated_text)
    .map(r => ({
      text: r.translated_text,
      x: r.x, y: r.y, width: r.width, height: r.height,
      fontSize: r.fontSize, color: r.color,
      fontWeight: r.fontWeight, fontStyle: r.fontStyle,
      fontFamily: r.fontFamily || "sans-serif",
      alignment: r.alignment || "center",
      angle: r.angle || 0, opacity: r.opacity || 1.0,
      underline: r.underline || false,
      styleSpans: r.styleSpans || null,
    }));

  if (layers.length === 0) {
    // No OCR translations — just show whichever bitmap we already have.
    const which = img.ocr_status === "completed" ? "clean" : "original";
    return `/api/session/${sessionId}/image/${img.image_id}/${which}`;
  }

  try {
    const resp = await fetch(
      `/api/session/${sessionId}/slide/${currentSlideNum}/image/${img.image_id}/render-preview`,
      { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ layers }) }
    );
    const data = await resp.json();
    return data.preview || `/api/session/${sessionId}/image/${img.image_id}/original`;
  } catch (e) {
    console.warn("Overview render-preview failed:", e);
    return `/api/session/${sessionId}/image/${img.image_id}/original`;
  }
}

// ── Editable Text Tab ──────────────────────────────────────────────────
function renderTextEditor() {
  const texts = currentSlideData.editable_texts;
  $("#text-edit-count").textContent = `${texts.length} paragraphs`;
  const origList = $("#text-original-list");
  const transList = $("#text-translated-list");
  origList.innerHTML = "";
  transList.innerHTML = "";
  if (texts.length === 0) {
    origList.innerHTML = '<div class="empty-msg">No translatable text on this slide</div>';
    transList.innerHTML = '<div class="empty-msg">-</div>';
    return;
  }
  for (const para of texts) {
    const origRow = document.createElement("div");
    origRow.className = `text-row status-${para.status}`;
    origRow.innerHTML = `
      <div class="text-meta">
        <span class="shape-name">${esc(para.shape_name)}</span>
        <span class="format-info">${formatInfo(para.formatting)}</span>
      </div>
      <div class="text-content">${esc(para.original_text)}</div>`;
    origList.appendChild(origRow);

    const transRow = document.createElement("div");
    transRow.className = `text-row status-${para.status}`;
    transRow.innerHTML = `
      <div class="text-meta">
        <span class="status-badge ${para.status}">${statusIcon(para.status)}</span>
        <button class="btn-retranslate btn-xs" data-para-id="${para.para_id}" title="Re-translate">&#8635;</button>
      </div>
      <textarea class="para-translated" data-para-id="${para.para_id}"
        rows="${Math.max(2, Math.ceil(para.original_text.length / 60))}"
      >${esc(para.translated_text || "")}</textarea>`;
    transList.appendChild(transRow);
  }
  // Textarea autosave
  transList.querySelectorAll(".para-translated").forEach(ta => {
    ta.addEventListener("input", () => {
      scheduleAutosave("text", ta.dataset.paraId, {
        slide_num: currentSlideNum, para_id: ta.dataset.paraId, translated_text: ta.value,
      });
    });
  });
  // Retranslate buttons
  transList.querySelectorAll(".btn-retranslate").forEach(btn => {
    btn.addEventListener("click", async () => {
      btn.disabled = true; btn.textContent = "...";
      try {
        const resp = await fetch(`/api/session/${sessionId}/slide/${currentSlideNum}/retranslate-text`,
          { method: "POST", headers: {"Content-Type": "application/json"},
            body: JSON.stringify({ para_id: btn.dataset.paraId }) });
        const data = await resp.json();
        const ta = transList.querySelector(`textarea[data-para-id="${btn.dataset.paraId}"]`);
        if (ta) ta.value = data.translated_text;
        const para = currentSlideData.editable_texts.find(p => p.para_id === btn.dataset.paraId);
        if (para) { para.translated_text = data.translated_text; para.status = data.status; }
      } catch (e) { console.error("Retranslate failed:", e); }
      btn.disabled = false; btn.textContent = "\u21BB";
    });
  });
  // Scroll sync
  let syncing = false;
  origList.addEventListener("scroll", () => { if (!syncing) { syncing=true; transList.scrollTop=origList.scrollTop; syncing=false; }});
  transList.addEventListener("scroll", () => { if (!syncing) { syncing=true; origList.scrollTop=transList.scrollTop; syncing=false; }});
}

function formatInfo(fmt) {
  if (!fmt) return "";
  let p = [];
  if (fmt.font_name) p.push(fmt.font_name);
  if (fmt.font_size_pt) p.push(fmt.font_size_pt + "pt");
  if (fmt.bold) p.push("B");
  if (fmt.italic) p.push("I");
  return p.join(" ");
}
function statusIcon(s) {
  if (s === "success") return "\u2713";
  if (s === "edited") return "\u270E";
  if (s === "failed") return "\u2717";
  return "\u23F3";
}

// ═══════════════════════════════════════════════════════════════════════
// ── Image Text Tab — Fabric.js Editor ──────────────────────────────────
// ═══════════════════════════════════════════════════════════════════════

function renderImageEditor() {
  const images = currentSlideData.images;
  const sel = $("#image-select");
  sel.innerHTML = "";
  if (images.length === 0) {
    sel.innerHTML = '<option>No images on this slide</option>';
    $("#layer-list").innerHTML = '<div class="empty-msg">No image text regions</div>';
    $("#props-panel").classList.add("hidden");
    destroyFabricCanvas();
    return;
  }
  for (const img of images) {
    const opt = document.createElement("option");
    opt.value = img.image_id;
    opt.textContent = `${img.shape_name} (${img.pixel_width}x${img.pixel_height}) - ${img.regions.length} regions`;
    sel.appendChild(opt);
  }
  sel.onchange = onImageSelect;
  $("#btn-toggle-regions").onclick = () => { showRegions = !showRegions; toggleRegionVisibility(); };
  $("#btn-render-preview").onclick = doRenderPreview;
  onImageSelect();
}

async function onImageSelect() {
  saveFabricState();
  await flushAutosave();
  const imgData = getCurrentImageData();
  if (!imgData) return;
  fcCurrentImageId = imgData.image_id;
  // Set the original side image
  $("#image-original-img").src = `/api/session/${sessionId}/image/${imgData.image_id}/original`;
  buildFabricCanvas(imgData);
  buildLayerList(imgData);
}

function getCurrentImageData() {
  if (!currentSlideData) return null;
  const imgId = $("#image-select").value;
  return currentSlideData.images.find(i => i.image_id === imgId) || null;
}

function destroyFabricCanvas() {
  if (fc) { fc.dispose(); fc = null; }
}

function buildFabricCanvas(imgData) {
  destroyFabricCanvas();

  const container = $("#image-preview-panel");
  const maxW = container.clientWidth - 20;
  const maxH = container.clientHeight - 20;

  // Determine image URL: clean first, fall back to original
  const cleanUrl = `/api/session/${sessionId}/image/${imgData.image_id}/clean`;
  const origUrl = `/api/session/${sessionId}/image/${imgData.image_id}/original`;

  // Create Fabric canvas
  const canvasEl = $("#fabric-canvas");
  fc = new fabric.Canvas("fabric-canvas", {
    selection: true,
    preserveObjectStacking: true,
    backgroundColor: "#111",
  });

  // Load background image — try clean, fall back to original
  const setupCanvas = (bgImg) => {
    fcImgW = bgImg.width;
    fcImgH = bgImg.height;
    fcBaseScale = Math.min(maxW / fcImgW, maxH / fcImgH, 1);

    const dw = Math.round(fcImgW * fcBaseScale);
    const dh = Math.round(fcImgH * fcBaseScale);
    fc.setWidth(dw);
    fc.setHeight(dh);
    fc.setZoom(fcBaseScale);

    fc.setBackgroundImage(bgImg, fc.renderAll.bind(fc), {
      originX: 'left', originY: 'top', scaleX: 1, scaleY: 1,
    });

    addRegionTextObjects(imgData);
  };

  // Use a plain Image element to test if URL is valid before Fabric loads it
  const testImg = new Image();
  testImg.crossOrigin = "anonymous";
  testImg.onload = () => {
    fabric.Image.fromURL(testImg.src, (bgImg) => {
      if (bgImg && bgImg.width) setupCanvas(bgImg);
    }, { crossOrigin: 'anonymous' });
  };
  testImg.onerror = () => {
    // Clean image not available, try original
    const testImg2 = new Image();
    testImg2.crossOrigin = "anonymous";
    testImg2.onload = () => {
      fabric.Image.fromURL(origUrl, (bgImg) => {
        if (bgImg && bgImg.width) setupCanvas(bgImg);
      }, { crossOrigin: 'anonymous' });
    };
    testImg2.onerror = () => { console.error("Both clean and original image failed to load"); };
    testImg2.src = origUrl;
  };
  testImg.src = cleanUrl;

  // Canvas events
  fc.on("selection:created", onFabricSelect);
  fc.on("selection:updated", onFabricSelect);
  fc.on("selection:cleared", onFabricDeselect);
  fc.on("object:modified", onFabricModified);
  fc.on("text:changed", onFabricTextChanged);
}

function addRegionTextObjects(imgData) {
  if (!fc) return;
  for (let i = 0; i < imgData.regions.length; i++) {
    const r = imgData.regions[i];
    const text = r.translated_text || r.original_text || "";
    const isBold = r.fontWeight === "bold";
    const isItalic = r.fontStyle === "italic";

    const t = new fabric.Textbox(text, {
      left: r.x,
      top: r.y,
      width: r.width,
      fontSize: r.fontSize || 14,
      fill: r.color || "#000000",
      fontWeight: isBold ? "bold" : "normal",
      fontStyle: isItalic ? "italic" : "normal",
      underline: r.underline || false,
      fontFamily: fabricFontFamily(text),
      textAlign: r.alignment || "center",
      editable: true,
      // Custom data
      _layerId: r.layer_id,
      _regionIdx: i,
      _originalText: r.original_text,
      _imageId: imgData.image_id,
      // Styling
      borderColor: "#89b4fa",
      cornerColor: "#89b4fa",
      cornerStyle: "circle",
      cornerSize: 8,
      transparentCorners: false,
      padding: 2,
    });

    // Constrain minimum size
    t.setControlsVisibility({ mt: false, mb: false });
    fc.add(t);
  }
  fc.renderAll();
}

function toggleRegionVisibility() {
  if (!fc) return;
  fc.getObjects().forEach(obj => {
    if (obj._layerId) {
      obj.visible = showRegions;
      obj.selectable = showRegions;
    }
  });
  fc.renderAll();
}

// ── Fabric events → Props panel sync ───────────────────────────────────
function onFabricSelect(e) {
  const obj = e.selected && e.selected.length === 1 ? e.selected[0] : null;
  if (obj && (obj._layerId || obj._paraId)) {
    syncPropsFromObject(obj);
    if (obj._layerId) highlightLayerItem(obj._layerId);
  } else {
    $("#props-panel").classList.add("hidden");
  }
}

function onFabricDeselect() {
  $("#props-panel").classList.add("hidden");
  highlightLayerItem(null);
}

function onFabricModified(e) {
  const obj = e.target;
  if (!obj) return;
  if (obj._layerId) {
    syncPropsFromObject(obj);
    saveObjectToRegion(obj);
  } else if (obj._paraId) {
    syncPropsFromObject(obj);
    saveOverviewObjectToParagraph(obj);
  } else if (obj._imageId) {
    saveOverviewObjectToImage(obj);
  }
}

function onFabricTextChanged(e) {
  const obj = e.target;
  if (!obj) return;
  if (obj._layerId) saveObjectToRegion(obj);
  else if (obj._paraId) saveOverviewObjectToParagraph(obj);
}

function syncPropsFromObject(obj) {
  $("#props-panel").classList.remove("hidden");
  $("#prop-original").textContent = obj._originalText || "";
  $("#prop-text").value = obj.text || "";
  $("#prop-fontsize").value = Math.round(obj.fontSize);
  $("#prop-color").value = obj.fill || "#000000";
  $("#prop-x").value = Math.round(obj.left);
  $("#prop-y").value = Math.round(obj.top);
  $("#prop-bold").classList.toggle("active", obj.fontWeight === "bold");
  $("#prop-italic").classList.toggle("active", obj.fontStyle === "italic");
  $("#prop-underline").classList.toggle("active", !!obj.underline);
  $("#prop-align-left").classList.toggle("active", obj.textAlign === "left");
  $("#prop-align-center").classList.toggle("active", obj.textAlign === "center");
  $("#prop-align-right").classList.toggle("active", obj.textAlign === "right");
}

function saveObjectToRegion(obj) {
  const imgData = getCurrentImageData();
  if (!imgData) return;
  const region = imgData.regions.find(r => r.layer_id === obj._layerId);
  if (!region) return;

  // Read position accounting for scale
  region.translated_text = obj.text;
  region.x = Math.round(obj.left);
  region.y = Math.round(obj.top);
  region.width = Math.round(obj.width * (obj.scaleX || 1));
  region.height = Math.round(obj.getScaledHeight());
  region.fontSize = Math.round(obj.fontSize);
  region.color = obj.fill;
  region.fontWeight = obj.fontWeight || "normal";
  region.fontStyle = obj.fontStyle || "normal";
  region.underline = obj.underline || false;
  region.alignment = obj.textAlign || "center";

  scheduleAutosave("image_layer", region.layer_id, {
    slide_num: currentSlideNum,
    image_id: imgData.image_id,
    layer_id: region.layer_id,
    data: {
      translated_text: region.translated_text,
      x: region.x, y: region.y,
      width: region.width, height: region.height,
      fontSize: region.fontSize, color: region.color,
      fontWeight: region.fontWeight, fontStyle: region.fontStyle,
      alignment: region.alignment,
    },
  });
}

function saveOverviewObjectToParagraph(obj) {
  if (!currentSlideData) return;
  const para = currentSlideData.editable_texts.find(p => p.para_id === obj._paraId);
  if (!para) return;

  para.translated_text = obj.text;
  para.user_edited = true;
  if (para.status !== "edited") para.status = "edited";

  scheduleAutosave("text", para.para_id, {
    slide_num: currentSlideNum,
    para_id: para.para_id,
    translated_text: obj.text,
  });

  // Also persist position/size whenever the box is dragged or resized.
  const scale = obj._slideToThumbScale || 1;
  const thumbPxPerEmu = (SLIDE_DPI / EMU_PER_INCH) * scale;
  const leftEmu = Math.round(obj.left / thumbPxPerEmu);
  const topEmu = Math.round(obj.top / thumbPxPerEmu);
  const widthEmu = Math.round((obj.width * (obj.scaleX || 1)) / thumbPxPerEmu);
  const heightEmu = Math.round(obj.getScaledHeight() / thumbPxPerEmu);
  para.shape_bounds_emu = {
    left: leftEmu, top: topEmu, width: widthEmu, height: heightEmu,
  };
  scheduleAutosave("editable_text_position", `pos:${para.para_id}`, {
    slide_num: currentSlideNum,
    para_id: para.para_id,
    data: {
      left_emu: leftEmu, top_emu: topEmu,
      width_emu: widthEmu, height_emu: heightEmu,
    },
  });
}

function saveOverviewObjectToImage(obj) {
  if (!currentSlideData) return;
  const img = (currentSlideData.images || []).find(i => i.image_id === obj._imageId);
  if (!img) return;

  const scale = obj._slideToThumbScale || 1;
  const thumbPxPerEmu = (SLIDE_DPI / EMU_PER_INCH) * scale;
  const leftEmu = Math.round(obj.left / thumbPxPerEmu);
  const topEmu = Math.round(obj.top / thumbPxPerEmu);
  const widthEmu = Math.round((obj.width * (obj.scaleX || 1)) / thumbPxPerEmu);
  const heightEmu = Math.round((obj.height * (obj.scaleY || 1)) / thumbPxPerEmu);
  img.position_emu = {
    left: leftEmu, top: topEmu, width: widthEmu, height: heightEmu,
  };

  scheduleAutosave("image_position", `pos:${img.image_id}`, {
    slide_num: currentSlideNum,
    image_id: img.image_id,
    data: {
      left_emu: leftEmu, top_emu: topEmu,
      width_emu: widthEmu, height_emu: heightEmu,
    },
  });
}

function saveFabricState() {
  // Save all current Fabric objects back to regions/paragraphs before switching
  if (!currentSlideData) return;
  if (fc) {
    fc.getObjects().forEach(obj => {
      if (obj._layerId) saveObjectToRegion(obj);
    });
  }
  if (overviewFc) {
    overviewFc.getObjects().forEach(obj => {
      if (obj._paraId) saveOverviewObjectToParagraph(obj);
      else if (obj._imageId) saveOverviewObjectToImage(obj);
    });
  }
}

// ── Props panel controls ───────────────────────────────────────────────
// Returns the canvas that owns the currently selected object
function getActiveCanvas() {
  if (overviewFc && overviewFc.getActiveObject()) return overviewFc;
  if (fc && fc.getActiveObject()) return fc;
  return null;
}

function getActiveObject() {
  const canvas = getActiveCanvas();
  return canvas ? canvas.getActiveObject() : null;
}

// Save the active object via the appropriate path (image region or text paragraph)
function saveActiveObject(obj) {
  if (!obj) return;
  if (obj._layerId) saveObjectToRegion(obj);
  else if (obj._paraId) saveOverviewObjectToParagraph(obj);
}

function setupPropsPanel() {
  const renderActive = () => {
    const c = getActiveCanvas();
    if (c) c.renderAll();
  };

  $("#prop-text").addEventListener("input", () => {
    const obj = getActiveObject();
    if (obj) { obj.set("text", $("#prop-text").value); renderActive(); saveActiveObject(obj); }
  });
  $("#prop-fontsize").addEventListener("input", () => {
    const obj = getActiveObject();
    if (obj) {
      obj.set("fontSize", parseInt($("#prop-fontsize").value) || 14);
      obj.set({ scaleX: 1, scaleY: 1 });
      renderActive(); saveActiveObject(obj);
    }
  });
  $("#prop-color").addEventListener("input", () => {
    const obj = getActiveObject();
    if (obj) { obj.set("fill", $("#prop-color").value); renderActive(); saveActiveObject(obj); }
  });
  $("#prop-x").addEventListener("input", () => {
    const obj = getActiveObject();
    if (obj) { obj.set("left", parseInt($("#prop-x").value) || 0); renderActive(); saveActiveObject(obj); }
  });
  $("#prop-y").addEventListener("input", () => {
    const obj = getActiveObject();
    if (obj) { obj.set("top", parseInt($("#prop-y").value) || 0); renderActive(); saveActiveObject(obj); }
  });
  $("#prop-bold").addEventListener("click", () => {
    const obj = getActiveObject();
    if (obj) {
      const v = obj.fontWeight === "bold" ? "normal" : "bold";
      obj.set("fontWeight", v); renderActive(); syncPropsFromObject(obj); saveActiveObject(obj);
    }
  });
  $("#prop-italic").addEventListener("click", () => {
    const obj = getActiveObject();
    if (obj) {
      const v = obj.fontStyle === "italic" ? "normal" : "italic";
      obj.set("fontStyle", v); renderActive(); syncPropsFromObject(obj); saveActiveObject(obj);
    }
  });
  $("#prop-underline").addEventListener("click", () => {
    const obj = getActiveObject();
    if (obj) {
      obj.set("underline", !obj.underline); renderActive(); syncPropsFromObject(obj); saveActiveObject(obj);
    }
  });
  ["left", "center", "right"].forEach(align => {
    $(`#prop-align-${align}`).addEventListener("click", () => {
      const obj = getActiveObject();
      if (obj) {
        obj.set("textAlign", align); renderActive(); syncPropsFromObject(obj); saveActiveObject(obj);
      }
    });
  });
  $("#prop-retranslate").addEventListener("click", async () => {
    const obj = getActiveObject();
    if (!obj) return;
    const btn = $("#prop-retranslate");
    btn.disabled = true; btn.textContent = "Translating...";
    try {
      let resp, data;
      if (obj._layerId) {
        resp = await fetch(`/api/session/${sessionId}/slide/${currentSlideNum}/retranslate-image-region`,
          { method: "POST", headers: {"Content-Type": "application/json"},
            body: JSON.stringify({ image_id: obj._imageId, layer_id: obj._layerId }) });
        data = await resp.json();
        obj.set("text", data.translated_text);
        if (data.fontSize) obj.set("fontSize", data.fontSize);
        obj.set({ scaleX: 1, scaleY: 1 });
      } else if (obj._paraId) {
        resp = await fetch(`/api/session/${sessionId}/slide/${currentSlideNum}/retranslate-text`,
          { method: "POST", headers: {"Content-Type": "application/json"},
            body: JSON.stringify({ para_id: obj._paraId }) });
        data = await resp.json();
        obj.set("text", data.translated_text);
      }
      renderActive();
      syncPropsFromObject(obj);
      saveActiveObject(obj);
    } catch (e) { console.error(e); }
    btn.disabled = false; btn.textContent = "Re-translate";
  });
}

// ── Layer list (sidebar) ───────────────────────────────────────────────
function buildLayerList(imgData) {
  const list = $("#layer-list");
  list.innerHTML = "";
  if (!imgData.regions.length) {
    list.innerHTML = '<div class="empty-msg">No text detected</div>';
    return;
  }
  for (let i = 0; i < imgData.regions.length; i++) {
    const r = imgData.regions[i];
    const item = document.createElement("div");
    item.className = "layer-item";
    item.dataset.layerId = r.layer_id;
    item.innerHTML = `
      <div class="layer-header">
        <span class="layer-idx">${i + 1}</span>
        <span class="layer-orig" title="${esc(r.original_text)}">${esc((r.translated_text || r.original_text || "").substring(0, 35))}</span>
      </div>`;
    item.addEventListener("click", () => {
      // Select corresponding Fabric object
      if (!fc) return;
      const obj = fc.getObjects().find(o => o._layerId === r.layer_id);
      if (obj) { fc.setActiveObject(obj); fc.renderAll(); syncPropsFromObject(obj); }
      highlightLayerItem(r.layer_id);
    });
    list.appendChild(item);
  }
}

function highlightLayerItem(layerId) {
  $$(".layer-item").forEach(el => el.classList.toggle("selected", el.dataset.layerId === layerId));
}

// ── Render Preview (server-side) ───────────────────────────────────────
async function doRenderPreview() {
  saveFabricState();
  const imgData = getCurrentImageData();
  if (!imgData) return;
  const btn = $("#btn-render-preview");
  btn.disabled = true; btn.textContent = "Rendering...";

  const layers = imgData.regions.filter(r => r.translated_text).map(r => ({
    text: r.translated_text,
    x: r.x, y: r.y, width: r.width, height: r.height,
    fontSize: r.fontSize, color: r.color,
    fontWeight: r.fontWeight, fontStyle: r.fontStyle,
    fontFamily: r.fontFamily || "sans-serif",
    alignment: r.alignment || "center",
    angle: r.angle || 0, opacity: r.opacity || 1.0,
    underline: r.underline || false,
    styleSpans: r.styleSpans || null,
  }));

  try {
    const resp = await fetch(
      `/api/session/${sessionId}/slide/${currentSlideNum}/image/${imgData.image_id}/render-preview`,
      { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({ layers }) });
    const data = await resp.json();
    if (data.preview && fc) {
      // Replace Fabric background with rendered preview
      fabric.Image.fromURL(data.preview, (img) => {
        fc.setBackgroundImage(img, fc.renderAll.bind(fc), {
          originX: 'left', originY: 'top', scaleX: 1, scaleY: 1,
        });
        // Hide text objects (rendered into background now)
        fc.getObjects().forEach(o => { if (o._layerId) { o.visible = false; o.selectable = false; } });
        fc.renderAll();
      }, { crossOrigin: 'anonymous' });
    }
  } catch (e) { console.error("Render preview failed:", e); }
  btn.disabled = false; btn.textContent = "Render Preview";
}

// ── Batch Processing ───────────────────────────────────────────────────
async function startProcessing() {
  const btn = $("#btn-process");
  btn.disabled = true; btn.textContent = "Processing...";
  $("#batch-progress").classList.remove("hidden");
  try { await fetch(`/api/session/${sessionId}/process`, { method: "POST" }); }
  catch (e) { console.error(e); btn.disabled=false; btn.textContent="Process All"; return; }

  sseSource = new EventSource(`/api/session/${sessionId}/progress`);
  sseSource.addEventListener("slide_progress", (e) => {
    const d = JSON.parse(e.data);
    updateProgress(d.progress.current, d.progress.total);
    updateBadge(d.slide_num, d.stage, d.status);
  });
  sseSource.addEventListener("text_translated", (e) => {
    const d = JSON.parse(e.data);
    if (d.slide_num === currentSlideNum && currentSlideData) {
      const para = currentSlideData.editable_texts.find(p => p.para_id === d.para_id);
      if (para) { para.translated_text = d.translated; para.status = d.status; }
      if (currentTab === "text-edit") renderTextEditor();
    }
  });
  sseSource.addEventListener("image_processed", (e) => {
    const d = JSON.parse(e.data);
    updateBadge(d.slide_num, "image", d.status);
  });
  sseSource.addEventListener("batch_complete", () => {
    btn.textContent = "Done!";
    $("#btn-export").classList.remove("hidden");
    if (sseSource) sseSource.close();
    selectSlide(currentSlideNum);
  });
  sseSource.addEventListener("done", () => { if (sseSource) sseSource.close(); });
  sseSource.onerror = () => { if (sseSource) sseSource.close(); btn.disabled=false; btn.textContent="Process All"; };
}

function updateProgress(current, total) {
  const pct = Math.round((current / total) * 100);
  $("#progress-fill").style.width = pct + "%";
  $("#progress-text").textContent = `${current} / ${total}`;
}
function updateBadge(slideNum, stage, status) {
  const badge = $(`#badge-${slideNum}`);
  if (!badge) return;
  if (status === "completed") { badge.textContent="\u2713"; badge.className="slide-badge done"; }
  else if (status === "started") { badge.textContent="\u23F3"; badge.className="slide-badge processing"; }
  else if (status === "failed") { badge.textContent="\u2717"; badge.className="slide-badge failed"; }
}

// ── Export ──────────────────────────────────────────────────────────────
async function doExport() {
  saveFabricState();
  await flushAutosave();
  const modal = $("#export-modal");
  modal.classList.remove("hidden");
  $("#export-status").classList.remove("hidden");
  $("#export-done").classList.add("hidden");
  try {
    const resp = await fetch(`/api/session/${sessionId}/export`, { method: "POST" });
    if (!resp.ok) throw new Error(await resp.text());
    $("#export-status").classList.add("hidden");
    $("#export-done").classList.remove("hidden");
    $("#download-link").href = `/api/session/${sessionId}/download`;
  } catch (e) { alert("Export failed: " + e.message); modal.classList.add("hidden"); }
  $("#export-close").onclick = () => modal.classList.add("hidden");
}

// ── Autosave ───────────────────────────────────────────────────────────
function scheduleAutosave(type, key, data) {
  autosavePending[key] = { type, ...data };
  if (autosaveTimer) clearTimeout(autosaveTimer);
  autosaveTimer = setTimeout(flushAutosave, 1500);
}

async function flushAutosave() {
  const changes = Object.values(autosavePending);
  if (changes.length === 0) return;
  autosavePending = {};
  if (autosaveTimer) { clearTimeout(autosaveTimer); autosaveTimer = null; }
  showSaveIndicator("saving");
  try {
    const resp = await fetch(`/api/session/${sessionId}/autosave`, {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ changes }),
    });
    if (resp.ok) showSaveIndicator("saved"); else showSaveIndicator("error");
  } catch (e) { showSaveIndicator("error"); }
}

function showSaveIndicator(state) {
  const el = $("#save-indicator");
  el.classList.remove("hidden");
  if (state === "saving") { el.textContent="Saving..."; el.className="save-ind saving"; }
  else if (state === "saved") { el.textContent="Saved"; el.className="save-ind saved"; setTimeout(()=>el.classList.add("hidden"),2000); }
  else { el.textContent="Save failed"; el.className="save-ind error"; }
}
window.addEventListener("beforeunload", () => { flushAutosave(); });

// ── Helpers ────────────────────────────────────────────────────────────
function esc(s) {
  if (!s) return "";
  return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
}
