/* MuscleDecode lightbox. Plain JS, no external libraries (works offline). Everything shown here is
   what the pipelines generate; this file only draws it. */
"use strict";

// ---------------------------------------------------------------- constants
var CODES = ["RF", "VL", "VI", "VM", "SA", "GR", "AM", "SM", "ST", "BL", "BB", "AL", "AB",
  "GMX", "GMD", "GMN", "TFL", "IL", "TA", "EDL", "PER", "SOL", "MG", "LG", "TP", "FDL", "FHL"]; // muscledecode.labels order
var NAMES = {
  RF: "rectus femoris", VL: "vastus lateralis", VI: "vastus intermedius", VM: "vastus medialis", SA: "sartorius",
  GR: "gracilis", AM: "adductor magnus", AL: "adductor longus", AB: "adductor brevis", SM: "semimembranosus",
  ST: "semitendinosus", BL: "biceps femoris, long", BB: "biceps femoris, short", GMX: "gluteus maximus",
  GMD: "gluteus medius", GMN: "gluteus minimus", TFL: "tensor fasciae latae", IL: "iliacus", TA: "tibialis anterior",
  EDL: "ext. digitorum longus", PER: "peroneus longus", SOL: "soleus", MG: "gastrocnemius, medial",
  LG: "gastrocnemius, lateral", TP: "tibialis posterior", FDL: "flexor digitorum longus", FHL: "flexor hallucis longus"
};
var GROUPS = [
  ["Thigh · anterior", ["RF", "VL", "VI", "VM", "SA"]], ["Thigh · medial", ["GR", "AM", "AL", "AB"]],
  ["Thigh · posterior", ["SM", "ST", "BL", "BB"]], ["Pelvis", ["GMX", "GMD", "GMN", "TFL", "IL"]],
  ["Lower leg", ["TA", "EDL", "PER", "SOL", "MG", "LG", "TP", "FDL", "FHL"]]
];
var REGIONS = { thigh: CODES.slice(0, 13), pelvis: CODES.slice(13, 18), leg: CODES.slice(18) };
var REGION_NAMES = { thigh: "Thigh", pelvis: "Pelvis", leg: "Lower leg" };
var GRADE_RGB = [[23, 87, 172], [35, 112, 205], [51, 140, 237], [106, 171, 241], [182, 213, 248]];
var NA_RGB = [110, 110, 110];
var KNOWN_CHOICES = ["COL6", "DMD", "LAMA2", "LMNA", "RYR1", "SEPN1", "SMA", "TK2", "TPM3", "TTN", "HEALTHY"];
var SOURCE_NAMES = { hybrid: "Hybrid", unet: "UNet v1", musclemap: "MuscleMap" };
var MATCH = {
  known_pattern: ["good", "✓", "Known pattern"], ambiguous: ["warning", "!", "Ambiguous (top-2 close)"],
  low_coverage: ["warning", "!", "Low coverage (<50 % of checks)"], not_catalogued: ["serious", "?", "Not catalogued"],
  normal: ["good", "✓", "Within normal range"], normal_or_early: ["good", "✓", "No disease pattern"],
  not_matchable: ["neutral", "–", "Not matchable"], unable_to_assess: ["critical", "×", "Unable to assess"],
  unable_tirm: ["critical", "×", "TIRM/STIR: fat not gradable"]
};
var NORMAL = { normal: ["good", "✓", "Normal range"], borderline: ["warning", "!", "Borderline"],
  outside_normal_range: ["serious", "!", "Outside normal range"] };

// ---------------------------------------------------------------- state
var S = {
  source: "hybrid", view: "case", cases: [], sel: null, caseSig: "", segSource: null, region: "thigh",
  overlay: "grade", slices: [], sliceIdx: 0, hl: null, statusSig: "", status: null, loadToken: 0,
  frames: {}, lastCasesFetch: 0
};

function $(id) { return document.getElementById(id); }
function el(tag, attrs, html) {
  var e = document.createElement(tag);
  if (attrs) for (var k in attrs) { if (k === "class") e.className = attrs[k]; else e.setAttribute(k, attrs[k]); }
  if (html != null) e.innerHTML = html;
  return e;
}
function esc(s) { return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); }
function fmt(v, d) { return v == null || isNaN(v) ? "–" : Number(v).toFixed(d == null ? 2 : d); }
function api(path, body, method) {
  var opt = body === undefined ? {} : { method: method || "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  if (method === "DELETE") opt = { method: "DELETE" };
  return fetch(path, opt).then(function (r) { return r.json(); });
}
function labelOf(code, side) { return CODES.indexOf(code) + 1 + (side === "L" ? CODES.length : 0); }
function codeOfLabel(l) { return l <= CODES.length ? [CODES[l - 1], "R"] : [CODES[l - 1 - CODES.length], "L"]; }

// ---------------------------------------------------------------- data helpers
function current() { for (var i = 0; i < S.cases.length; i++) if (S.cases[i].key === S.sel) return S.cases[i]; return null; }
function part(c, src) { return (c && c.case.sources && c.case.sources[src || S.source]) || null; }
function rowsOf(c, src) { var p = part(c, src); return p ? p.rows : []; }
function rowMap(c, src) {
  var m = {}; rowsOf(c, src).forEach(function (r) { m[r.code + r.side] = r; }); return m;
}
function tableB(c, src) { var p = part(c, src); return p ? p.table_b : null; }
function gradeClass(r) { return r && r.assessable && r.grade != null ? "g" + r.grade : "na"; }
function verdict(c, src) {
  var tb = tableB(c, src), known = c.known;
  if (!known || !tb) return null;
  var top3 = (tb.top3 || []).map(function (t) { return t.disease; });
  if (known === "HEALTHY") return tb.top1 ? ["miss", "✗ disease suggested"] : ["ok", "✓ no disease suggested"];
  if (["unable_tirm", "unable_to_assess", "not_matchable"].indexOf(tb.match_status) >= 0) return ["near", "– not evaluable"];
  if (tb.top1 === known) return ["ok", "✓ top-1"];
  if (top3.indexOf(known) >= 0) return ["near", "~ in top-3"];
  return ["miss", "✗ missed"];
}

// ---------------------------------------------------------------- polling
function poll() {
  api("/api/status").then(function (st) {
    S.status = st;
    renderEngine(st);
    renderJobs(st.jobs);
    var running = st.jobs.some(function (j) { return j.state === "running" || j.state === "queued"; });
    var sig = st.jobs.map(function (j) { return j.id + j.state + j.finished + (j.current ? j.current.key : ""); }).join("|");
    if (sig !== S.statusSig || (running && Date.now() - S.lastCasesFetch > 2500)) { S.statusSig = sig; refreshCases(); }
  }).catch(function () { renderEngine({ worker: "stopped", error: "server not reachable" }); })
    .then(function () { setTimeout(poll, 1000); });
}

function refreshCases() {
  S.lastCasesFetch = Date.now();
  return api("/api/cases").then(function (cs) {
    S.cases = cs;
    if (!S.sel && cs.length) S.sel = cs[0].key;
    if (S.sel && !current()) S.sel = cs.length ? cs[0].key : null;
    renderRail();
    var c = current();
    var sig = c ? c.key + c.final + Object.keys(c.case.sources).join(",") + c.known + c.revealed : "";
    var showEmpty = !cs.length && !(S.status && S.status.jobs.length);
    $("empty").hidden = !showEmpty;
    $("caseView").hidden = showEmpty || S.view !== "case" || !c;
    $("overview").hidden = showEmpty || S.view !== "overview";
    if (S.view === "overview") renderOverview();
    else if (sig !== S.caseSig) { S.caseSig = sig; renderCase(true); }
  });
}

// ---------------------------------------------------------------- top bar, rail, jobs
function renderEngine(st) {
  var e = $("engine"), info = st.info || {};
  e.className = "engine " + (st.worker || "");
  var txt = st.worker === "stopped" ? "analysis stopped" : st.worker === "starting" ? "loading models…" :
    "UNet v1 " + (info.unet ? "✓" : "✗") + " · MuscleMap " + (info.musclemap ? "✓" : "✗") + " · " + (info.device || "") + (info.blind ? " · blind" : "");
  e.lastChild.textContent = txt;
  e.title = st.error || ("UNet v1: " + (info.unet || "weights not found") + "\nMuscleMap: " + (info.musclemap || "weights not found") +
    "\nNormality: " + (info.normality || "public controls cache not found"));
}

function renderJobs(jobs) {
  var box = $("jobs"); box.innerHTML = "";
  jobs.filter(function (j) { return j.state !== "done" || j.errors.length; }).forEach(function (j) {
    var d = el("div", { class: "job" });
    var frac = j.current ? (j.current.n - 1) / j.current.of : j.state === "done" ? 1 : 0;
    var last = j.log && j.log.length ? j.log[j.log.length - 1].text : "";
    d.innerHTML = "<b>" + esc(j.title) + "</b><div class='step'>" + esc(j.state === "queued" ? "Queued" : j.step) +
      "</div>" + (last && j.state === "running" ? "<div class='step'>" + esc(last) + "</div>" : "") +
      (j.state === "running" ? "<div class='bar'><b style='width:" + Math.round(frac * 100) + "%'></b></div>" : "") +
      j.errors.map(function (e) { return "<div class='err'>" + esc(e) + "</div>"; }).join("");
    box.appendChild(d);
  });
}

function renderRail() {
  var ol = $("caseList"); ol.innerHTML = "";
  $("caseCount").textContent = S.cases.length ? "· " + S.cases.length : "";
  S.cases.forEach(function (c) {
    var tb = tableB(c), li = el("li", { class: "case-card" + (c.key === S.sel ? " sel" : "") });
    var top = tb && tb.top1 ? tb.top1 : tb ? (MATCH[tb.match_status] || ["", "", tb.match_status])[2] : "–";
    var cov = (part(c) || {}).coverage || {};
    var meta = c.revealed ? (c.known || "unknown") + " · " + c.case.label : "diagnosis hidden";
    if (!c.final) meta = "processing… · " + meta;
    li.innerHTML = "<div class='row1'><span class='id'>Case " + c.id + "</span><span class='top1'>" + esc(top) + "</span></div>" +
      "<div class='meta'>" + esc(meta) + "</div><div class='minicov'>" +
      ["thigh", "pelvis", "leg"].map(function (r) {
        var v = cov[r] || { assessed: 0, total: 1 };
        return "<span title='" + REGION_NAMES[r] + " " + v.assessed + "/" + v.total + "'><b style='width:" + Math.round(100 * v.assessed / v.total) + "%'></b></span>";
      }).join("") + "</div>";
    li.onclick = function () { selectCase(c.key); };
    ol.appendChild(li);
  });
}

function selectCase(key) {
  S.sel = key; S.view = "case"; setSeg("viewSwitch", "view", "case");
  S.caseSig = ""; refreshCases();
}

// ---------------------------------------------------------------- case view
function renderCase(resetViewer) {
  var c = current(); if (!c) return;
  $("caseTitle").textContent = "Case " + c.id;
  var srcs = Object.keys(c.case.sources).filter(function (s) { return s !== "hybrid"; }).map(function (s) { return SOURCE_NAMES[s]; });
  $("caseSub").textContent = (c.case.kind === "marenostrum" ? "MareNostrum segmentations" : "DICOM, segmented here") +
    " · " + (srcs.join(" + ") || "no model output") + (c.revealed ? " · " + c.case.label : "") + (c.final ? "" : " · processing…");
  renderBoard(c); renderHypo(c); renderNotes(c); renderTableA(c);
  if (resetViewer) setupViewer(c);
  else drawSlice();
}

function renderBoard(c) {
  var m = rowMap(c), b = $("board"), hybrid = S.source === "hybrid";
  var html = "<div class='legend'>" + [0, 1, 2, 3, 4].map(function (g) {
    return "<span class='sw'><i class='g" + g + "'>" + g + "</i></span>";
  }).join("") + "<span class='sw'><i class='chip na' style='width:14px;height:14px'>–</i> not assessed</span>" +
    (hybrid ? "<span class='sw'>U = UNet v1 · M = MuscleMap</span>" : "") + "<span class='sw'>Mercuri-like grade · " + SOURCE_NAMES[S.source] + "</span></div>";
  GROUPS.forEach(function (g) {
    html += "<h4>" + g[0] + "</h4><div class='sidehdr'><span></span><span>R</span><span>L</span></div>";
    g[1].forEach(function (code) {
      html += "<div class='mrow' data-code='" + code + "'><div class='nm'><b>" + code + "</b><span>" + NAMES[code] + "</span></div>" +
        ["R", "L"].map(function (s) {
          var r = m[code + s], gc = gradeClass(r);
          var sup = hybrid && r && r.source ? "<sup>" + (r.source === "unet" ? "U" : "M") + "</sup>" : "";
          return "<div class='chip " + gc + "' title='" + esc(code + " " + s + ": " + (r && r.assessable ? "grade " + r.grade +
            ", fat " + fmt(r.ff) + (r.source ? " (" + SOURCE_NAMES[r.source] + ")" : "") : (r && r.status) || "not found")) + "'>" +
            (gc === "na" ? "–" : r.grade) + sup + "</div>";
        }).join("") + "</div>";
    });
  });
  b.innerHTML = html;
  Array.prototype.forEach.call(b.querySelectorAll(".mrow"), function (row) {
    row.onmouseenter = function () { highlight([row.getAttribute("data-code")]); };
    row.onmouseleave = function () { highlight(null); };
  });
}

function statusChip(map, key) {
  var v = map[key] || ["neutral", "·", key || "–"];
  return "<span class='status " + v[0] + "'><i>" + v[1] + "</i>" + esc(v[2]) + "</span>";
}

function renderHypo(c) {
  var h = $("hypo"), p = part(c), tb = p && p.table_b, html = "<h3>Pattern match · " + SOURCE_NAMES[S.source] + "</h3>";
  if (!p) {
    html += "<p class='muted'>" + (c.final ? "No " + SOURCE_NAMES[S.source] + " output for this case." : "Still processing…") + "</p>";
  } else {
    html += statusChip(MATCH, tb.match_status);
    if (S.source === "unet" && p.normality) {
      html += statusChip(NORMAL, p.normality.status);
      var flags = p.normality.flags || [];
      if (flags.length) {
        html += "<div class='normflags'><b>Normality flags</b><ul>" + flags.slice(0, 6).map(function (f) {
          return "<li>" + esc(f.muscle) + " · " + esc(f.feature) + " = " + fmt(f.value, 3) + " (threshold " + esc(f.threshold) + ")</li>";
        }).join("") + "</ul>" + (flags.length > 6 ? "<div class='muted'>+" + (flags.length - 6) + " more</div>" : "") + "</div>";
      }
    }
    if (tb.note) html += "<p class='muted'>" + esc(tb.note) + "</p>";
    var v = c.revealed ? verdict(c) : null;
    (tb.top3 || []).forEach(function (t, i) {
      var hit = c.revealed && c.known === t.disease;
      html += "<div class='hcard" + (hit ? " hit" : "") + "'><div class='hd'><span class='rk'>" + (i + 1) + "</span><span class='dz'>" +
        esc(t.disease) + "</span><span class='dn'>" + esc(t.name || "") + "</span></div>" +
        "<div class='bar'><b style='width:" + Math.max(0, Math.min(100, Math.round(t.score * 100))) + "%'></b></div>" +
        "<div class='kv'><span>score <b>" + fmt(t.score) + "</b></span><span>checks <b>" + Math.round(t.coverage * 100) +
        "%</b></span>" + (t.false_first != null ? "<span title='How often this disease comes first in patients who do not have it (public data)'>false 1st <b>" +
        Math.round(t.false_first * 100) + "%</b></span>" : "") + "</div><ul class='ev'>" +
        t.supporting.slice(0, 4).map(function (e) { return "<li class='for' data-m='" + (e.muscles || []).join(",") + "'><i>✓</i>" + esc(e.text) + "</li>"; }).join("") +
        t.against.slice(0, 3).map(function (e) { return "<li class='against' data-m='" + (e.muscles || []).join(",") + "'><i>✗</i>" + esc(e.text) + "</li>"; }).join("") +
        "</ul></div>";
    });
    if (!(tb.top3 || []).length && !tb.note) html += "<p class='muted'>No candidate.</p>";
  }
  html += "<div class='reveal'>";
  var blind = !!(S.status && S.status.info && S.status.info.blind);
  if (blind) html += "<p class='muted'>Blind mode: diagnosis and folder names are hidden.</p>";
  else if (!c.revealed) html += "<button class='btn primary' id='revealBtn'>Reveal diagnosis</button><p class='muted'>The analysis above is blind to it.</p>";
  else {
    var vv = verdict(c);
    html += "<div class='known'>Known diagnosis <select id='knownSel'><option value=''>unknown</option>" +
      KNOWN_CHOICES.map(function (k) { return "<option" + (k === c.known ? " selected" : "") + ">" + k + "</option>"; }).join("") +
      "</select>" + (vv ? "<span class='verdict " + vv[0] + "'>" + vv[1] + "</span>" : "") + "</div>" +
      "<p class='muted'>Folder: " + esc(c.case.label) + " · <a href='#' id='hideBtn'>hide again</a></p>";
  }
  html += "</div>";
  h.innerHTML = html;
  Array.prototype.forEach.call(h.querySelectorAll(".ev li"), function (li) {
    li.onmouseenter = function () { var m = li.getAttribute("data-m"); highlight(m ? m.split(",") : null); };
    li.onmouseleave = function () { highlight(null); };
  });
  if ($("revealBtn")) $("revealBtn").onclick = function () { setKnown(c, c.known, true); };
  if ($("hideBtn")) $("hideBtn").onclick = function (e) { e.preventDefault(); setKnown(c, c.known, false); };
  if ($("knownSel")) $("knownSel").onchange = function () { setKnown(c, this.value, true); };
}

function setKnown(c, known, revealed) {
  api("/api/cases/" + c.key + "/known", { known: known || null, revealed: revealed }).then(function () { S.caseSig = ""; refreshCases(); });
}

function renderNotes(c) {
  var n = [], mm = part(c, "musclemap"), un = part(c, "unet");
  (c.case.notes || []).forEach(function (t) { n.push(["warn", t]); });
  if (un) {
    n.push(["", "UNet v1 series: " + un.series + " (" + un.sequence + ")"]);
    if (un.quality !== "ok") n.push(["warn", "UNet v1 quality: " + un.quality]);
  }
  if (mm) {
    Object.keys(mm.regions || {}).forEach(function (r) {
      var v = mm.regions[r];
      if (!v) return;
      if (v.fat_suppressed) n.push(["warn", REGION_NAMES[r] + ": only a fat-suppressed series (not graded)"]);
      else if (v.low_contrast) n.push(["warn", REGION_NAMES[r] + ": fat/muscle contrast too low (not graded)"]);
      else n.push(["", "MuscleMap " + REGION_NAMES[r].toLowerCase() + ": " + v.series + " · " + v.assessed + " muscles"]);
    });
    if (mm.scale && mm.scale !== 1) n.push(["", "Image enlarged ×" + mm.scale + " for segmentation (small child)"]);
    (mm.warnings || []).forEach(function (w) { n.push(["warn", w]); });
  }
  $("notes").innerHTML = n.map(function (x) { return "<span class='note " + x[0] + "'>" + esc(x[1]) + "</span>"; }).join("");
}

function renderTableA(c) {
  var rows = rowsOf(c).filter(function (r) { return !$("onlyAssessed").checked || r.assessable; });
  var all = rowsOf(c);
  $("tableACount").textContent = SOURCE_NAMES[S.source] + " · " + all.filter(function (r) { return r.assessable; }).length + " of " + all.length + " assessed";
  var cols = [["Muscle", function (r) { return "<b>" + r.code + "</b> " + esc(NAMES[r.code] || ""); }], ["Side", function (r) { return r.side; }],
    ["Region", function (r) { return r.region; }],
    ["Grade", function (r) { var g = gradeClass(r); return "<span class='chip " + g + "'>" + (g === "na" ? "–" : r.grade) + "</span>"; }],
    ["Fat", function (r) { return fmt(r.ff); }], ["Distribution", function (r) { return esc(r.distribution || "–"); }],
    ["Volume", function (r) { return esc(r.volume || "–"); }], ["Gradient", function (r) { return esc(r.gradient || "–"); }],
    ["CSA mm²", function (r) { return fmt(r.csa_mm2, 0); }], ["Asym.", function (r) { return fmt(r.asymmetry); }],
    ["Status", function (r) { return esc(r.status || "–"); }], ["Conf.", function (r) { return fmt(r.confidence); }],
    ["Source", function (r) { return r.source ? "<span class='src'>" + SOURCE_NAMES[r.source] + "</span>" : "–"; }]];
  $("tableAGrid").innerHTML = "<thead><tr>" + cols.map(function (x) { return "<th>" + x[0] + "</th>"; }).join("") + "</tr></thead><tbody>" +
    rows.map(function (r) { return "<tr data-code='" + r.code + "'>" + cols.map(function (x) { return "<td>" + x[1](r) + "</td>"; }).join("") + "</tr>"; }).join("") +
    "</tbody>";
  Array.prototype.forEach.call($("tableAGrid").querySelectorAll("tbody tr"), function (tr) {
    tr.onmouseenter = function () { highlight([tr.getAttribute("data-code")]); };
    tr.onmouseleave = function () { highlight(null); };
  });
}

function highlight(codes) {
  S.hl = codes && codes.length ? codes : null;
  Array.prototype.forEach.call(document.querySelectorAll(".mrow, #tableAGrid tbody tr"), function (r) {
    r.classList.toggle("hl", !!S.hl && S.hl.indexOf(r.getAttribute("data-code")) >= 0);
  });
  drawSlice();
}

// ---------------------------------------------------------------- viewer
function viewerOptions(c) {
  var opts = [], un = part(c, "unet"), mm = part(c, "musclemap");
  if (un) opts.push(["unet", ["thigh"]]);
  if (mm) opts.push(["musclemap", ["thigh", "pelvis", "leg"].filter(function (r) { return mm.regions && mm.regions[r]; })]);
  return opts;
}

function setupViewer(c) {
  var opts = viewerOptions(c), seg = $("segSource"), reg = $("regionSwitch");
  var names = opts.map(function (o) { return o[0]; });
  if (names.indexOf(S.segSource) < 0) S.segSource = null;
  if (!S.segSource) {
    if (S.source !== "hybrid" && names.indexOf(S.source) >= 0) S.segSource = S.source;
    else {  // hybrid: the mask of the model that gives most of the rows
      var cov = (part(c, "hybrid") || {}).coverage || {}, nU = 0, nM = 0;
      Object.keys(cov).forEach(function (r) { nU += cov[r].unet; nM += cov[r].musclemap; });
      S.segSource = nU >= nM && names.indexOf("unet") >= 0 ? "unet" : names.indexOf("musclemap") >= 0 ? "musclemap" : names[0] || null;
    }
  }
  seg.innerHTML = opts.map(function (o) { return "<button data-seg='" + o[0] + "'" + (o[0] === S.segSource ? " class='on'" : "") + ">" + SOURCE_NAMES[o[0]] + " mask</button>"; }).join("");
  var regions = []; opts.forEach(function (o) { if (o[0] === S.segSource) regions = o[1]; });
  if (regions.indexOf(S.region) < 0) S.region = regions[0] || "thigh";
  reg.innerHTML = regions.map(function (r) { return "<button data-region='" + r + "'" + (r === S.region ? " class='on'" : "") + ">" + REGION_NAMES[r] + "</button>"; }).join("");
  Array.prototype.forEach.call(seg.children, function (b) { b.onclick = function () { S.segSource = b.getAttribute("data-seg"); setupViewer(current()); }; });
  Array.prototype.forEach.call(reg.children, function (b) { b.onclick = function () { S.region = b.getAttribute("data-region"); setupViewer(current()); }; });
  loadSlices(c);
}

function loadSlices(c) {
  var token = ++S.loadToken, msg = $("viewerMsg");
  S.slices = []; S.frames = {};
  if (!S.segSource) { msg.textContent = c.final ? "No segmentation to show." : "Segmenting…"; clearCanvas(); return; }
  msg.textContent = "Loading slices…";
  api("/api/cases/" + c.key + "/slices?source=" + S.segSource + "&region=" + S.region).then(function (sl) {
    if (token !== S.loadToken) return;
    S.slices = sl;
    msg.textContent = sl.length ? "" : (c.final ? "No segmented slice for this region." : "Segmenting…");
    var used = sl.map(function (s, i) { return s.used ? i : -1; }).filter(function (i) { return i >= 0; });
    var r = $("slice"); r.max = Math.max(0, sl.length - 1);
    S.sliceIdx = used.length ? used[Math.floor(used.length / 2)] : Math.floor(sl.length / 2);
    r.value = S.sliceIdx;
    if (!sl.length) clearCanvas(); else drawSlice();
  });
}

function clearCanvas() { var cv = $("canvas"); cv.width = 1; cv.height = 1; $("sliceInfo").textContent = ""; }

function frame(i) {
  if (S.frames[i]) return S.frames[i];
  var s = S.slices[i], token = S.loadToken;
  var img = new Image(); img.src = s.img;
  var bytes = Uint8Array.from(atob(s.mask), function (ch) { return ch.charCodeAt(0); });
  var mask = new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer();
  S.frames[i] = Promise.all([img.decode().then(function () { return img; }), mask]).then(function (v) {
    return { img: v[0], mask: new Uint8Array(v[1]), token: token };
  });
  return S.frames[i];
}

function drawSlice() {
  if (!S.slices.length) return;
  var i = S.sliceIdx, s = S.slices[i], c = current();
  frame(i).then(function (f) {
    if (f.token !== S.loadToken || i !== S.sliceIdx) return;
    var cv = $("canvas"), ctx = cv.getContext("2d"), box = $("viewer").getBoundingClientRect();
    cv.width = s.w; cv.height = s.h;
    var aspect = (s.h * s.spacing[0]) / (s.w * s.spacing[1]);
    var W = box.width - 24, H = box.height - 24, w = W, h = W * aspect;
    if (h > H) { h = H; w = H / aspect; }
    cv.style.width = Math.max(1, Math.floor(w)) + "px"; cv.style.height = Math.max(1, Math.floor(h)) + "px";
    ctx.drawImage(f.img, 0, 0);
    if (S.overlay !== "off") ctx.drawImage(overlayCanvas(f.mask, s.w, s.h, rowMap(c)), 0, 0);
    $("sliceInfo").textContent = "slice " + (i + 1) + " / " + S.slices.length + (s.z != null ? " · z " + fmt(s.z, 0) + " mm" : "") +
      (s.used ? " · measured" : "");
  });
}

function overlayCanvas(mask, w, h, rows) {
  var oc = document.createElement("canvas"); oc.width = w; oc.height = h;
  var octx = oc.getContext("2d"), im = octx.createImageData(w, h), d = im.data;
  var lut = {}, hl = S.hl;
  for (var l = 1; l <= 2 * CODES.length; l++) {
    var cs = codeOfLabel(l), r = rows[cs[0] + cs[1]], rgb = r && r.assessable && r.grade != null ? GRADE_RGB[r.grade] : NA_RGB;
    lut[l] = { rgb: rgb, dim: !!hl && hl.indexOf(cs[0]) < 0 };
  }
  var outline = S.overlay === "outline";
  for (var y = 0; y < h; y++) {
    for (var x = 0; x < w; x++) {
      var p = y * w + x, v = mask[p];
      if (!v) continue;
      var e = lut[v]; if (!e) continue;
      var edge = (x + 1 < w && mask[p + 1] !== v) || (x > 0 && mask[p - 1] !== v) || (y + 1 < h && mask[p + w] !== v) || (y > 0 && mask[p - w] !== v);
      var o = p * 4, a;
      if (edge) { d[o] = 239; d[o + 1] = 239; d[o + 2] = 239; a = e.dim ? 40 : 220; }
      else { d[o] = e.rgb[0]; d[o + 1] = e.rgb[1]; d[o + 2] = e.rgb[2]; a = outline ? 0 : (e.dim ? 25 : 150); }
      d[o + 3] = a;
    }
  }
  octx.putImageData(im, 0, 0);
  return oc;
}

function canvasHover(ev) {
  var tip = $("tip"), s = S.slices[S.sliceIdx], cv = $("canvas");
  if (!s) return;
  var rect = cv.getBoundingClientRect();
  var x = Math.floor((ev.clientX - rect.left) / rect.width * s.w), y = Math.floor((ev.clientY - rect.top) / rect.height * s.h);
  frame(S.sliceIdx).then(function (f) {
    var v = x >= 0 && y >= 0 && x < s.w && y < s.h ? f.mask[y * s.w + x] : 0;
    if (!v) { tip.hidden = true; if (S.hl && S.hoverHl) { S.hoverHl = false; highlight(null); } return; }
    var cs = codeOfLabel(v), r = rowMap(current())[cs[0] + cs[1]];
    tip.innerHTML = "<b>" + cs[0] + " · " + NAMES[cs[0]] + " · " + (cs[1] === "R" ? "right" : "left") + "</b>" +
      (r && r.assessable ? "<span>grade " + r.grade + " · fat " + fmt(r.ff) + " · " + esc(r.distribution || "") + "</span><br><span>" +
        (r.source ? SOURCE_NAMES[r.source] : "") + "</span>" : "<span>not assessed" + (r && r.status ? " (" + esc(r.status) + ")" : "") + "</span>");
    var vb = $("viewer").getBoundingClientRect();
    tip.style.left = Math.min(ev.clientX - vb.left + 14, vb.width - 190) + "px";
    tip.style.top = (ev.clientY - vb.top + 14) + "px";
    tip.hidden = false;
    if (!S.hl || S.hl[0] !== cs[0]) { S.hoverHl = true; highlight([cs[0]]); }
  });
}

// ---------------------------------------------------------------- overview
function renderOverview() {
  var cs = S.cases, src = S.source;
  var rev = cs.filter(function (c) { return c.revealed && c.known; });
  var dis = rev.filter(function (c) { return c.known !== "HEALTHY"; }), healthy = rev.filter(function (c) { return c.known === "HEALTHY"; });
  var evals = dis.filter(function (c) { var tb = tableB(c); return tb && ["unable_tirm", "unable_to_assess", "not_matchable"].indexOf(tb.match_status) < 0; });
  var t1 = evals.filter(function (c) { return tableB(c).top1 === c.known; }).length;
  var t3 = evals.filter(function (c) { return (tableB(c).top3 || []).some(function (t) { return t.disease === c.known; }); }).length;
  var hok = healthy.filter(function (c) { var tb = tableB(c); return tb && !tb.top1; }).length;
  function tile(v, l) { return "<div class='tile'><div class='v'>" + v + "</div><div class='l'>" + l + "</div></div>"; }
  $("tiles").innerHTML = tile(cs.length, "cases loaded") + tile(rev.length + "<small> / " + cs.length + "</small>", "diagnosis revealed") +
    tile(evals.length ? t1 + "<small> / " + evals.length + "</small>" : "–", "top-1 correct · " + SOURCE_NAMES[src]) +
    tile(evals.length ? t3 + "<small> / " + evals.length + "</small>" : "–", "true disease in top-3") +
    tile(healthy.length ? hok + "<small> / " + healthy.length + "</small>" : "–", "healthy without a disease") +
    "<div class='tile' style='flex:1;min-width:240px'><div class='l'>Only revealed cases count. Evaluable = a disease case that Table B could match " +
    "(not TIRM-only or without muscles). Chance: 10 % top-1, 30 % top-3.</div></div>";
  renderCoverage(cs); renderConfusion(rev); renderHeatmap(cs); renderPca(cs);
}

function covCell(v) {
  if (!v) return "–";
  return "<span class='cv'><span><b style='width:" + Math.round(100 * v.assessed / v.total) + "%'></b></span>" + v.assessed + "/" + v.total + "</span>";
}

function renderCoverage(cs) {
  var t = $("coverageTable");
  t.innerHTML = "<thead><tr><th>Case</th><th>Diagnosis</th><th>Thigh</th><th>Pelvis</th><th>Leg</th><th title='Rows taken from each model (hybrid)'>UNet / MM rows</th>" +
    "<th>Match</th><th>Top-1</th><th>Result</th></tr></thead><tbody>" + cs.map(function (c) {
      var p = part(c) || {}, cov = p.coverage || {}, tb = p.table_b || {}, v = c.revealed ? verdict(c) : null;
      var nU = 0, nM = 0; ["thigh", "pelvis", "leg"].forEach(function (r) { if (cov[r]) { nU += cov[r].unet; nM += cov[r].musclemap; } });
      var m = MATCH[tb.match_status];
      return "<tr class='clickrow' data-key='" + c.key + "'><td><b>" + c.id + "</b></td><td>" + (c.revealed ? esc(c.known || "unknown") : "<span class='muted'>hidden</span>") +
        "</td><td>" + covCell(cov.thigh) + "</td><td>" + covCell(cov.pelvis) + "</td><td>" + covCell(cov.leg) + "</td><td>" + nU + " / " + nM +
        "</td><td>" + (m ? "<span class='status " + m[0] + "' style='margin:0'><i>" + m[1] + "</i>" + m[2] + "</span>" : "–") + "</td><td>" + esc(tb.top1 || "–") +
        "</td><td>" + (v ? "<span class='verdict " + v[0] + "'>" + v[1] + "</span>" : "") + "</td></tr>";
    }).join("") + "</tbody>";
  Array.prototype.forEach.call(t.querySelectorAll("tr.clickrow"), function (tr) { tr.onclick = function () { selectCase(tr.getAttribute("data-key")); }; });
}

function rampStep(frac) { var i = Math.min(4, Math.floor(frac * 5)); return "rgb(" + GRADE_RGB[i].join(",") + ")"; }

function renderConfusion(rev) {
  var box = $("confusion");
  if (!rev.length) { box.innerHTML = "<p class='muted'>Reveal diagnoses (case view) to fill this matrix.</p>"; return; }
  var rowsK = [], colsK = [], n = {};
  rev.forEach(function (c) {
    var tb = tableB(c), pred = tb && tb.top1 ? tb.top1 : "none";
    if (rowsK.indexOf(c.known) < 0) rowsK.push(c.known);
    if (colsK.indexOf(pred) < 0) colsK.push(pred);
    n[c.known + "|" + pred] = (n[c.known + "|" + pred] || 0) + 1;
  });
  rowsK.sort(); colsK.sort(function (a, b) { return a === "none" ? 1 : b === "none" ? -1 : a < b ? -1 : 1; });
  var cell = 34, L = 78, T = 74, W = Math.max(L + colsK.length * cell + 30, 260), H = T + rowsK.length * cell + 4, max = 1;
  for (var k in n) max = Math.max(max, n[k]);
  var s = "<svg class='svgchart' width='" + W + "' height='" + H + "'><text x='" + L + "' y='12'>top-1 predicted →</text>";
  colsK.forEach(function (cK, j) { s += "<text transform='translate(" + (L + j * cell + cell / 2 + 4) + "," + (T - 6) + ") rotate(-55)'>" + esc(cK) + "</text>"; });
  rowsK.forEach(function (rK, i) {
    s += "<text x='" + (L - 8) + "' y='" + (T + i * cell + cell / 2 + 4) + "' text-anchor='end' class='ink'>" + esc(rK) + "</text>";
    colsK.forEach(function (cK, j) {
      var v = n[rK + "|" + cK] || 0, fill = v ? rampStep((v / max) * 0.999) : "#222222", diag = rK === cK || (rK === "HEALTHY" && cK === "none");
      s += "<rect class='cell' x='" + (L + j * cell + 1) + "' y='" + (T + i * cell + 1) + "' width='" + (cell - 2) + "' height='" + (cell - 2) +
        "' rx='4' fill='" + fill + "'" + (diag ? " stroke='#efefef' stroke-width='1'" : "") + "><title>" + rK + " → " + cK + ": " + v + "</title></rect>";
      if (v) s += "<text x='" + (L + j * cell + cell / 2) + "' y='" + (T + i * cell + cell / 2 + 4) + "' text-anchor='middle' style='fill:" +
        (v / max > 0.6 ? "#0b0b0b" : "#ffffff") + ";font-weight:700'>" + v + "</text>";
    });
  });
  box.innerHTML = s + "</svg><p class='muted'>Outlined cells are correct (a healthy case is correct with no suggestion).</p>";
}

function meanGrade(c, code) {
  var g = rowsOf(c).filter(function (r) { return r.code === code && r.assessable && r.grade != null; }).map(function (r) { return r.grade; });
  return g.length ? g.reduce(function (a, b) { return a + b; }, 0) / g.length : null;
}

function renderHeatmap(cs) {
  var box = $("heatmap");
  if (!cs.length) { box.innerHTML = ""; return; }
  var cell = 28, gap = 10, L = 64, T = 34, x = L, colX = {};
  ["thigh", "pelvis", "leg"].forEach(function (r) { REGIONS[r].forEach(function (code) { colX[code] = x; x += cell; }); x += gap; });
  var W = x, H = T + cs.length * cell + 6;
  var s = "<svg class='svgchart' width='" + W + "' height='" + H + "'>";
  ["thigh", "pelvis", "leg"].forEach(function (r) { s += "<text x='" + colX[REGIONS[r][0]] + "' y='11'>" + REGION_NAMES[r] + "</text>"; });
  CODES.forEach(function (code) { s += "<text x='" + (colX[code] + cell / 2) + "' y='" + (T - 6) + "' text-anchor='middle' style='font-size:10px'>" + code + "</text>"; });
  cs.forEach(function (c, i) {
    var y = T + i * cell;
    s += "<text x='" + (L - 8) + "' y='" + (y + cell / 2 + 4) + "' text-anchor='end' class='ink clickrow' data-key='" + c.key + "'>" + c.id +
      (c.revealed && c.known ? " " + esc(c.known) : "") + "</text>";
    CODES.forEach(function (code) {
      var g = meanGrade(c, code);
      s += "<rect class='cell clickrow' data-key='" + c.key + "' x='" + (colX[code] + 1) + "' y='" + (y + 1) + "' width='" + (cell - 2) + "' height='" + (cell - 2) +
        "' rx='3' fill='" + (g == null ? "#191919" : "rgb(" + GRADE_RGB[Math.round(g)].join(",") + ")") + "'" +
        (g == null ? " stroke='#303030'" : "") + "><title>Case " + c.id + " · " + code + " " + NAMES[code] + ": " + (g == null ? "not assessed" : "grade " + fmt(g, 1)) + "</title></rect>";
    });
  });
  box.innerHTML = "<div style='overflow:auto'>" + s + "</svg></div>";
  Array.prototype.forEach.call(box.querySelectorAll(".clickrow"), function (e) { e.onclick = function () { selectCase(e.getAttribute("data-key")); }; });
}

function renderPca(cs) {
  var box = $("pca");
  api("/api/pca?source=" + S.source).then(function (d) {
    if (!d.points || !d.points.length) { box.innerHTML = "<p class='muted'>" + esc(d.note) + "</p>"; return; }
    var W = 380, H = 300, P = 34, xs = d.points.map(function (p) { return p.x; }), ys = d.points.map(function (p) { return p.y; });
    var x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs), y0 = Math.min.apply(null, ys), y1 = Math.max.apply(null, ys);
    var sx = function (v) { return P + (v - x0) / ((x1 - x0) || 1) * (W - 2 * P); };
    var sy = function (v) { return H - P - (v - y0) / ((y1 - y0) || 1) * (H - 2 * P); };
    var byKey = {}; cs.forEach(function (c) { byKey[c.key] = c; });
    var s = "<svg class='svgchart' width='" + W + "' height='" + H + "'>" +
      "<line x1='" + P + "' x2='" + (W - P) + "' y1='" + sy(0) + "' y2='" + sy(0) + "' stroke='#303030'/>" +
      "<line y1='" + P + "' y2='" + (H - P) + "' x1='" + sx(0) + "' x2='" + sx(0) + "' stroke='#303030'/>" +
      "<text x='" + (W - P) + "' y='" + (H - 8) + "' text-anchor='end'>PC1 · " + Math.round(d.explained[0] * 100) + " %</text>" +
      "<text x='6' y='16'>PC2 · " + Math.round((d.explained[1] || 0) * 100) + " %</text>";
    d.points.forEach(function (p) {
      var c = byKey[p.key]; if (!c) return;
      var X = sx(p.x), Y = sy(p.y), sel = c.key === S.sel, healthy = c.revealed && c.known === "HEALTHY";
      var label = "Case " + c.id + (c.revealed && c.known ? " · " + c.known : "") + (tableB(c) && tableB(c).top1 ? " · top-1 " + tableB(c).top1 : "");
      var shape = healthy ? "<path d='M" + X + "," + (Y - 7) + " L" + (X + 6.5) + "," + (Y + 5) + " L" + (X - 6.5) + "," + (Y + 5) + " Z'" :
        "<circle cx='" + X + "' cy='" + Y + "' r='6'";
      s += "<g class='clickrow' data-key='" + c.key + "'><circle cx='" + X + "' cy='" + Y + "' r='13' fill='transparent'/>" + shape +
        " class='pt' fill='#338ced' stroke='" + (sel ? "#efefef" : "#191919") + "' stroke-width='2'><title>" + esc(label) + "</title>" +
        (healthy ? "</path>" : "</circle>") + (sel ? "<text x='" + (X + 10) + "' y='" + (Y - 8) + "' class='ink'>" + c.id + "</text>" : "") + "</g>";
    });
    box.innerHTML = s + "</svg><p class='muted'>" + esc(d.note) + " ▲ = revealed healthy. " + d.muscles.length + " muscles used.</p>";
    Array.prototype.forEach.call(box.querySelectorAll(".clickrow"), function (e) { e.onclick = function () { selectCase(e.getAttribute("data-key")); }; });
  });
}

// ---------------------------------------------------------------- folder picker
var P = { mode: "dicom", path: "", slots: { nifti: null, dseg: null }, active: "dseg", data: null };
var EXT = { kind: "dicom", mode: "single" };

function setExtKind(kind) {
  EXT.kind = kind;
  Array.prototype.forEach.call($("extKind").children, function (b) { b.classList.toggle("on", b.getAttribute("data-kind") === kind); });
  $("extDicom").hidden = kind !== "dicom";
  $("extMn").hidden = kind !== "marenostrum";
  $("extError").textContent = "";
}
function setExtMode(mode) {
  EXT.mode = mode;
  Array.prototype.forEach.call($("extMode").children, function (b) { b.classList.toggle("on", b.getAttribute("data-mode") === mode); });
}

function openPicker(mode) {
  P.mode = mode; P.slots = { nifti: null, dseg: null }; P.active = "dseg";
  $("pickTitle").textContent = mode === "dicom" ? "Add DICOM — choose a folder" : "Add MareNostrum results — images + segmentations";
  browse(P.path || "");
  $("picker").showModal();
}

function browse(path) {
  api("/api/browse?path=" + encodeURIComponent(path)).then(function (d) {
    if (d.error) return;
    P.path = d.path; P.data = d;
    var crumbs = d.crumbs || [{ name: (S.status && S.status.data_root) || "data", path: "" }];
    $("crumbs").innerHTML = crumbs.map(function (c) {
      return c.path === "" ? "<a data-p=''>" + esc(c.name) + "</a>" :
        " / <a data-p='" + esc(c.path) + "'>" + esc(c.name) + "</a>";
    }).join("");
    Array.prototype.forEach.call($("crumbs").querySelectorAll("a"), function (a) { a.onclick = function () { browse(a.getAttribute("data-p")); }; });
    $("folders").innerHTML = d.dirs.map(function (x) {
      var k = x.kind === "dicom" ? "DICOM · " + x.dicom + (x.capped ? "+" : "") + " files" : x.kind === "segmentations" ? x.dseg + " _dseg · " + x.nifti + " NIfTI" :
        x.kind === "nifti" ? x.nifti + " NIfTI" : x.kind;
      return "<li data-p='" + esc(x.path) + "'><span class='fn'>" + esc(x.name) + "</span><span class='kind " + x.kind + "'>" + esc(k) + "</span></li>";
    }).join("") || "<li class='muted'>No subfolders.</li>";
    Array.prototype.forEach.call($("folders").querySelectorAll("li[data-p]"), function (li) { li.onclick = function () { browse(li.getAttribute("data-p")); }; });
    renderPickerActions();
  });
}

function renderPickerActions() {
  var d = P.data, f = $("pickActions"), slots = $("slots"), here = d.display || d.path || "(data folder)";
  if (P.mode === "dicom") {
    slots.innerHTML = "";
    f.innerHTML = "<span class='muted'>" + esc(here) + " · " + (d.hint.dicom ? d.hint.dicom + (d.hint.capped ? "+" : "") + " DICOM-like files" : "no DICOM files") + "</span>" +
      "<button type='button' class='btn' id='pkEach'" + (d.dirs.length ? "" : " disabled") + ">Each subfolder is a case</button>" +
      "<button type='button' class='btn primary' id='pkOne'" + (d.hint.dicom ? "" : " disabled") + ">Analyse as one case</button>";
    $("pkOne").onclick = function () { submit({ kind: "dicom", path: d.path, mode: "single" }); };
    $("pkEach").onclick = function () { submit({ kind: "dicom", path: d.path, mode: "each" }); };
    return;
  }
  slots.innerHTML = ["dseg", "nifti"].map(function (k) {
    return "<div class='slot" + (P.active === k ? " on" : "") + "' data-k='" + k + "'><b>" + (k === "dseg" ? "1 · Segmentations (*_dseg.nii.gz)" : "2 · Images given to mm_segment (NIfTI)") +
      "</b><span class='p'>" + esc(P.slots[k] == null ? "not chosen" : ((S.status && S.status.blind) ? "selected" : (P.slots[k] || "(data folder)"))) + "</span></div>";
  }).join("");
  Array.prototype.forEach.call(slots.children, function (sl) { sl.onclick = function () { P.active = sl.getAttribute("data-k"); renderPickerActions(); }; });
  var fits = P.active === "dseg" ? d.hint.dseg > 0 : d.hint.nifti > 0;
  f.innerHTML = "<span class='muted'>" + esc(here) + " · " + d.hint.dseg + " _dseg, " + d.hint.nifti + " NIfTI</span>" +
    "<button type='button' class='btn' id='pkUse'" + (fits ? "" : " disabled") + ">Use this folder as " + (P.active === "dseg" ? "segmentations" : "images") + "</button>" +
    "<button type='button' class='btn primary' id='pkLoad'" + (P.slots.nifti != null && P.slots.dseg != null ? "" : " disabled") + ">Load results</button>";
  $("pkUse").onclick = function () {
    var k = P.active, other = k === "dseg" ? "nifti" : "dseg";
    P.slots[k] = d.path;
    P.active = other;
    if (P.slots[other] == null) {
      api("/api/suggest?path=" + encodeURIComponent(d.path) + "&want=" + other).then(function (r) {
        if (r.path != null) { P.slots[other] = r.path; }
        renderPickerActions();
      });
    } else renderPickerActions();
  };
  $("pkLoad").onclick = function () { submit({ kind: "marenostrum", nifti: P.slots.nifti, dseg: P.slots.dseg }); };
}

function submit(spec) {
  api("/api/jobs", spec).then(function () { $("picker").close(); S.statusSig = ""; });
}

// ---------------------------------------------------------------- wiring
function setSeg(id, attr, value) {
  Array.prototype.forEach.call($(id).children, function (b) { b.classList.toggle("on", b.getAttribute("data-" + attr) === value); });
}

function init() {
  Array.prototype.forEach.call($("sourceSwitch").children, function (b) {
    b.onclick = function () {
      S.source = b.getAttribute("data-source"); setSeg("sourceSwitch", "source", S.source);
      renderRail(); if (S.view === "overview") renderOverview(); else if (current()) renderCase(false);
    };
  });
  Array.prototype.forEach.call($("viewSwitch").children, function (b) {
    b.onclick = function () { S.view = b.getAttribute("data-view"); setSeg("viewSwitch", "view", S.view); S.caseSig = ""; refreshCases(); };
  });
  Array.prototype.forEach.call($("overlaySwitch").children, function (b) {
    b.onclick = function () { S.overlay = b.getAttribute("data-overlay"); setSeg("overlaySwitch", "overlay", S.overlay); drawSlice(); };
  });
  $("addDicom").onclick = function () { openPicker("dicom"); };
  $("addMn").onclick = function () { openPicker("mn"); };
  $("addExternal").onclick = function () { $("extError").textContent = ""; setExtKind("dicom"); setExtMode("single"); $("externalDialog").showModal(); };
  Array.prototype.forEach.call($("extKind").children, function (b) { b.onclick = function () { setExtKind(b.getAttribute("data-kind")); }; });
  Array.prototype.forEach.call($("extMode").children, function (b) { b.onclick = function () { setExtMode(b.getAttribute("data-mode")); }; });
  $("extGo").onclick = function () {
    var spec;
    if (EXT.kind === "dicom") {
      var p = $("extPath").value.trim();
      if (!p) { $("extError").textContent = "Paste a folder path."; return; }
      spec = { kind: "dicom", path: p, mode: EXT.mode };
    } else {
      var n = $("extNifti").value.trim(), d = $("extDseg").value.trim();
      if (!n || !d) { $("extError").textContent = "Paste both NIfTI and DSEG folders."; return; }
      spec = { kind: "marenostrum", nifti: n, dseg: d };
    }
    api("/api/jobs", spec).then(function (r) {
      if (r && r.error) { $("extError").textContent = r.error; return; }
      $("externalDialog").close(); S.statusSig = "";
    }).catch(function (e) { $("extError").textContent = String(e); });
  };
  Array.prototype.forEach.call(document.querySelectorAll("[data-open]"), function (b) {
    b.onclick = function () { openPicker(b.getAttribute("data-open")); };
  });
  $("slice").oninput = function () { S.sliceIdx = +this.value; drawSlice(); };
  $("onlyAssessed").onchange = function () { var c = current(); if (c) renderTableA(c); };
  $("miniBtn").onclick = function (e) {
    e.preventDefault(); var c = current(); if (!c) return;
    var t0 = Date.now();
    $("miniBody").textContent = "Generant amb mini-muscle… 0 s (pot trigar 1–2 min en CPU)";
    $("miniError").textContent = "";
    $("miniDialog").showModal();
    var timer = setInterval(function () {
      if (!$("miniDialog").open) { clearInterval(timer); return; }
      $("miniBody").textContent = "Generant amb mini-muscle… " + Math.round((Date.now() - t0) / 1000) + " s (pot trigar 1–2 min en CPU)";
    }, 1000);
    api("/api/cases/" + encodeURIComponent(c.key) + "/explain?source=" + encodeURIComponent(S.source)).then(function (r) {
      clearInterval(timer);
      if (!r || !r.ok) {
        $("miniBody").textContent = "";
        var msg = (r && (r.error || "Error")) + (r && r.details ? " · " + r.details.join("; ") : "");
        $("miniError").textContent = msg;
        return;
      }
      $("miniBody").textContent = r.text;
    }).catch(function (err) {
      clearInterval(timer);
      $("miniBody").textContent = "";
      $("miniError").textContent = String(err);
    });
  };
  $("miniClose").onclick = function () { $("miniDialog").close(); };
  $("openReport").onclick = function (e) {
    e.preventDefault(); var c = current(); if (!c) return;
    $("reportFrame").src = "/api/cases/" + encodeURIComponent(c.key) + "/report?source=" + encodeURIComponent(S.source);
    $("reportDialog").showModal();
  };
  $("saveCsv").onclick = function (e) {
    e.preventDefault(); var c = current(); if (!c) return;
    api("/api/cases/" + c.key + "/export", { source: S.source }).then(function (r) {
      var n = el("span", { class: "note" }, r.saved ? "Saved " + esc(r.saved) : esc(r.error)); $("notes").prepend(n);
    });
  };
  var cv = $("canvas");
  cv.onmousemove = canvasHover;
  cv.onmouseleave = function () { $("tip").hidden = true; if (S.hoverHl) { S.hoverHl = false; highlight(null); } };
  window.addEventListener("resize", drawSlice);
  document.addEventListener("keydown", function (e) {
    if (/INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName) && document.activeElement.type !== "range") return;
    if ($("picker").open || S.view !== "case") return;
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      if (!S.slices.length) return;
      S.sliceIdx = Math.max(0, Math.min(S.slices.length - 1, S.sliceIdx + (e.key === "ArrowRight" ? 1 : -1)));
      $("slice").value = S.sliceIdx; drawSlice(); e.preventDefault();
    } else if (e.key === "ArrowUp" || e.key === "ArrowDown") {
      var i = S.cases.findIndex(function (c) { return c.key === S.sel; }), j = i + (e.key === "ArrowDown" ? 1 : -1);
      if (j >= 0 && j < S.cases.length) selectCase(S.cases[j].key);
      e.preventDefault();
    }
  });
  poll();
}

init();
