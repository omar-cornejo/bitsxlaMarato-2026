/* MuscleDecode lightbox · 3D reconstruction. Plain WebGL2, no libraries (works offline).
   Shows the segmentation the 2D viewer shows (same model mask, same region, same slices) as surfaces:
   one layer per muscle and side, the body outline and the MRI slice as a plane.
   Source "MRI tissues" ignores the segmentation and rebuilds fat, muscle and low-signal tissue from the
   image intensities alone (same slices), so the anatomy can be seen whatever the masks look like. Colours follow the
   table source (Mercuri-like grade) or one colour per muscle. Meshes are built in mesh-worker.js.

   Uses the globals of app.js (S, current, rowMap, frame, highlight, CODES, NAMES, GROUPS, ...): load it after app.js. */
"use strict";

var V3 = (function () {
  var gl = null, cv = null, worker = null, progMesh = null, progPlane = null, pick = null, quadVao = null;
  var scenes = {}, order = [], scene = null, sceneKey = "", buildId = 0, pending = {};
  var cam = { yaw: 0, pitch: 0.25, dist: 600, target: [0, 0, 0] };
  var TISSUE = { "-1": ["FAT", "Fat", "bright on T1 (subcutaneous, between and inside muscles, marrow)", [0.96, 0.82, 0.45]],
    "-2": ["MUS", "Muscle", "intermediate signal (also skin, vessels and organs)", [0.80, 0.33, 0.30]],
    "-3": ["LOW", "Low signal", "dark inside the body (bone cortex, tendons, fascia, air)", [0.88, 0.88, 0.92]] };
  var RANK = { BODY: 0, FAT: 1, MUS: 2, LOW: 3 };
  var O = { mode: "seg", fatCut: null, tissue: { FAT: { on: true, a: 0.3 }, MUS: { on: true, a: 1 }, LOW: { on: false, a: 1 } },
    color: "grade", side: "both", opacity: 1, explode: 0, body: true, plane: true, cut: false, spin: false,
    hidden: {}, pinned: null, hover: null };
  var active = false, dirty = false, eye = [0, 0, 0], VP = null, lastSig = "", tex = {};

  // ---------------------------------------------------------------- small maths (column-major mat4)
  function persp(fovy, asp, n, f) {
    var t = 1 / Math.tan(fovy / 2), m = new Float32Array(16);
    m[0] = t / asp; m[5] = t; m[10] = (f + n) / (n - f); m[11] = -1; m[14] = 2 * f * n / (n - f);
    return m;
  }
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function norm(a) { var l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
  function lookAt(e, c, up) {
    var z = norm(sub(e, c)), x = norm(cross(up, z)), y = cross(z, x), m = new Float32Array(16);
    m[0] = x[0]; m[4] = x[1]; m[8] = x[2]; m[12] = -(x[0] * e[0] + x[1] * e[1] + x[2] * e[2]);
    m[1] = y[0]; m[5] = y[1]; m[9] = y[2]; m[13] = -(y[0] * e[0] + y[1] * e[1] + y[2] * e[2]);
    m[2] = z[0]; m[6] = z[1]; m[10] = z[2]; m[14] = -(z[0] * e[0] + z[1] * e[1] + z[2] * e[2]);
    m[15] = 1;
    return m;
  }
  function mul(a, b) {
    var o = new Float32Array(16);
    for (var c = 0; c < 4; c++) for (var r = 0; r < 4; r++) {
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
    return o;
  }
  function project(p) { // world -> css pixels
    var x = VP[0] * p[0] + VP[4] * p[1] + VP[8] * p[2] + VP[12], y = VP[1] * p[0] + VP[5] * p[1] + VP[9] * p[2] + VP[13],
      w = VP[3] * p[0] + VP[7] * p[1] + VP[11] * p[2] + VP[15];
    return [(x / w * 0.5 + 0.5) * cv.clientWidth, (0.5 - y / w * 0.5) * cv.clientHeight, w];
  }

  // ---------------------------------------------------------------- GL setup
  var VS = "#version 300 es\nin vec3 aPos; in vec3 aNrm; uniform mat4 uVP; uniform vec3 uOff; out vec3 vN; out vec3 vW;\n" +
    "void main(){ vec3 p = aPos + uOff; vW = p; vN = aNrm; gl_Position = uVP * vec4(p, 1.0); }";
  var FS = "#version 300 es\nprecision highp float; in vec3 vN; in vec3 vW;\n" +
    "uniform vec3 uColor; uniform float uAlpha; uniform vec3 uEye; uniform float uCut; uniform float uCutY; uniform float uId;\n" +
    "uniform int uMode; uniform float uGlow; out vec4 o;\n" +
    "void main(){\n if (uCut > 0.5 && vW.y > uCutY) discard;\n if (uMode == 1) { o = vec4(uId / 255.0, 0.0, 0.0, 1.0); return; }\n" +
    " vec3 n = normalize(vN); if (!gl_FrontFacing) n = -n; vec3 v = normalize(uEye - vW);\n" +
    " vec3 l2 = normalize(vec3(-0.4, 0.9, 0.35)); float d = max(dot(n, v), 0.0), d2 = max(dot(n, l2), 0.0);\n" +
    " float sp = pow(max(dot(n, normalize(v + l2)), 0.0), 48.0); float rim = pow(1.0 - d, 3.0);\n" +
    " vec3 c = uColor * (0.22 + 0.62 * d + 0.22 * d2) + vec3(0.18) * sp + rim * (0.18 * uColor + 0.35 * uGlow);\n" +
    " c = mix(c, vec3(1.0), 0.28 * uGlow);\n o = vec4(c, uAlpha); }";
  var PVS = "#version 300 es\nin vec2 aUV; uniform mat4 uVP; uniform vec4 uRect; uniform float uY; out vec2 vUV;\n" +
    "void main(){ vUV = aUV; gl_Position = uVP * vec4(mix(uRect.x, uRect.y, aUV.x), uY, mix(uRect.w, uRect.z, aUV.y), 1.0); }";
  var PFS = "#version 300 es\nprecision highp float; in vec2 vUV; uniform sampler2D uTex; uniform float uAlpha; out vec4 o;\n" +
    "void main(){ float g = texture(uTex, vUV).r; float a = uAlpha * smoothstep(0.02, 0.10, g);\n" +
    " float edge = step(vUV.x, 0.004) + step(0.996, vUV.x) + step(vUV.y, 0.004) + step(0.996, vUV.y);\n" +
    " if (edge > 0.0) { o = vec4(0.94, 0.94, 0.94, 0.7); return; } o = vec4(vec3(g), a); }";

  function compile(vs, fs) {
    function sh(t, src) {
      var s = gl.createShader(t); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    }
    var p = gl.createProgram();
    gl.attachShader(p, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    var u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (var i = 0; i < n; i++) { var name = gl.getActiveUniform(p, i).name; u[name] = gl.getUniformLocation(p, name); }
    return { p: p, u: u, aPos: gl.getAttribLocation(p, "aPos"), aNrm: gl.getAttribLocation(p, "aNrm"), aUV: gl.getAttribLocation(p, "aUV") };
  }

  function init() {
    if (gl || cv) return !!gl;
    cv = $("gl");
    gl = cv.getContext("webgl2", { antialias: true, premultipliedAlpha: false });
    if (!gl) return false;
    progMesh = compile(VS, FS); progPlane = compile(PVS, PFS);
    quadVao = gl.createVertexArray(); gl.bindVertexArray(quadVao);
    var b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(progPlane.aUV); gl.vertexAttribPointer(progPlane.aUV, 2, gl.FLOAT, false, 0, 0);
    gl.bindVertexArray(null);
    worker = new Worker("/static/mesh-worker.js");
    worker.onmessage = onBuilt;
    wire();
    new ResizeObserver(function () { invalidate(); }).observe($("viewer"));
    return true;
  }

  // ---------------------------------------------------------------- building a scene
  function keyNow() {
    var c = current();
    if (!(c && S.segSource && S.slices.length)) return "";
    return [c.key, S.segSource, S.region, S.slices.length, c.final].join("|") + "|" + O.mode +
      (O.mode === "mri" ? "|" + (O.fatCut == null ? "auto" : O.fatCut) : "");
  }

  function decode(s) { // as app.js frame(), but on this list of slices (S.slices may change meanwhile)
    var img = new Image(); img.src = s.img;
    var bytes = Uint8Array.from(atob(s.mask), function (ch) { return ch.charCodeAt(0); });
    var mask = new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate"))).arrayBuffer();
    return Promise.all([img.decode().then(function () { return img; }), mask]).then(function (v) {
      return { img: v[0], mask: new Uint8Array(v[1]) };
    });
  }

  function build(key) {
    var id = ++buildId, sl = S.slices.slice();
    pending = { id: id, key: key };
    $("viewerMsg").textContent = (O.mode === "mri" ? "Building 3D tissues from the MRI… (" : "Building 3D surfaces… (") + sl.length + " slices)";
    var w = sl[0].w, h = sl[0].h;
    var keep = sl.map(function (s, i) { return s.w === w && s.h === h ? i : -1; }).filter(function (i) { return i >= 0; });
    pending.keep = keep;
    Promise.all(keep.map(function (i) { return decode(sl[i]); })).then(function (fs) {
      if (pending.id !== id) return;
      var gc = document.createElement("canvas"); gc.width = w; gc.height = h;
      var g2 = gc.getContext("2d", { willReadFrequently: true });
      var masks = [], grays = [], transfer = [];
      fs.forEach(function (f) {
        var m = f.mask; masks.push(m); transfer.push(m.buffer);
        g2.clearRect(0, 0, w, h); g2.drawImage(f.img, 0, 0);
        var d = g2.getImageData(0, 0, w, h).data, g = new Uint8Array(w * h);
        for (var i = 0; i < g.length; i++) g[i] = d[4 * i];
        grays.push(g); transfer.push(g.buffer);
      });
      worker.postMessage({ id: id, mode: O.mode, fatCut: O.mode === "mri" ? O.fatCut : null, w: w, h: h, spacing: sl[0].spacing, masks: masks, grays: grays,
        zs: keep.map(function (i) { return sl[i].z; }) }, transfer);
    }).catch(function (e) { if (pending.id === id) { $("viewerMsg").textContent = "3D reconstruction failed: " + e; pending = {}; } });
  }

  function onBuilt(ev) {
    var r = ev.data;
    if (r.id !== pending.id) return;
    if (r.error) { $("viewerMsg").textContent = "3D reconstruction failed: " + r.error.split("\n")[0]; return; }
    var sc = upload(r);
    sc.keep = pending.keep;
    scenes[pending.key] = sc; order.push(pending.key);
    while (order.length > 4) { var old = order.shift(); if (old !== sceneKey) dispose(scenes[old]); delete scenes[old]; }
    if (pending.key === sceneKey) {
      use(sc);
      $("viewerMsg").textContent = sc.meshes.length ? "" : sc.kind === "mri" ? "No tissue found in these images." : "No muscle surface in this region.";
    }
    pending = {};
  }

  function upload(r) {
    function mk(m) {
      var vao = gl.createVertexArray(); gl.bindVertexArray(vao);
      var bufs = [gl.createBuffer(), gl.createBuffer(), gl.createBuffer()];
      gl.bindBuffer(gl.ARRAY_BUFFER, bufs[0]); gl.bufferData(gl.ARRAY_BUFFER, m.pos, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(progMesh.aPos); gl.vertexAttribPointer(progMesh.aPos, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, bufs[1]); gl.bufferData(gl.ARRAY_BUFFER, m.nrm, gl.STATIC_DRAW);
      gl.enableVertexAttribArray(progMesh.aNrm); gl.vertexAttribPointer(progMesh.aNrm, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, bufs[2]); gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, m.idx, gl.STATIC_DRAW);
      gl.bindVertexArray(null);
      var cs = m.label > 0 ? codeOfLabel(m.label) : m.label < 0 ? [TISSUE[m.label][0], ""] : ["BODY", ""];
      return { label: m.label, code: cs[0], side: cs[1], vao: vao, bufs: bufs, count: m.idx.length, centroid: m.centroid,
        min: m.min, max: m.max, voxels: m.voxels || 0, off: [0, 0, 0] };
    }
    var meshes = r.meshes.map(mk), body = r.body ? mk(r.body) : null;
    var lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    (body ? [body] : meshes).forEach(function (m) {
      for (var j = 0; j < 3; j++) { lo[j] = Math.min(lo[j], m.min[j]); hi[j] = Math.max(hi[j], m.max[j]); }
    });
    if (!isFinite(lo[0])) { lo = [r.extent.x0, Math.min.apply(null, r.planes), r.extent.z0]; hi = [r.extent.x1, Math.max.apply(null, r.planes), r.extent.z1]; }
    var center = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2];
    var radius = Math.max(40, Math.hypot(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]) / 2);
    var sides = {};
    meshes.forEach(function (m) {
      var s = sides[m.side] || (sides[m.side] = { c: [0, 0, 0], n: 0 });
      for (var j = 0; j < 3; j++) s.c[j] += m.centroid[j] * m.voxels;
      s.n += m.voxels;
    });
    Object.keys(sides).forEach(function (k) { sides[k].c = sides[k].c.map(function (v) { return v / (sides[k].n || 1); }); });
    return { kind: r.mode, cut: r.cut, meshes: meshes, body: body, planes: r.planes, extent: r.extent, center: center,
      radius: radius, sides: sides, grid: r.grid, tex: {} };
  }

  function dispose(sc) {
    if (!sc) return;
    sc.meshes.concat(sc.body ? [sc.body] : []).forEach(function (m) {
      gl.deleteVertexArray(m.vao); m.bufs.forEach(function (b) { gl.deleteBuffer(b); });
    });
    Object.keys(sc.tex).forEach(function (k) { gl.deleteTexture(sc.tex[k]); });
  }

  function use(sc) {
    var fresh = !scene || scene.center.join() !== sc.center.join();
    scene = sc;
    $("tools3d").classList.toggle("mri", sc.kind === "mri");
    O.pinned = null; O.hover = null; $("pin3d").hidden = true;
    renderLayers();
    if (fresh) resetCam();
    invalidate();
  }

  // ---------------------------------------------------------------- layers panel and toolbar
  var PALETTE = {};
  CODES.forEach(function (c, i) { PALETTE[c] = hsl((i * 137.508) % 360, 0.55, 0.56); });
  function hsl(h, s, l) {
    function f(n) { var k = (n + h / 30) % 12, a = s * Math.min(l, 1 - l); return l - a * Math.max(-1, Math.min(k - 3, 9 - k, 1)); }
    return [f(0), f(8), f(4)];
  }
  function colorOf(m, rows) {
    if (m.label === 0) return [0.78, 0.80, 0.84];
    if (m.label < 0) return TISSUE[m.label][3];
    if (O.color === "muscle") return PALETTE[m.code] || [0.6, 0.6, 0.6];
    var r = rows[m.code + m.side], rgb = r && r.assessable && r.grade != null ? GRADE_RGB[r.grade] : NA_RGB;
    return [rgb[0] / 255, rgb[1] / 255, rgb[2] / 255];
  }
  function css(c) { return "rgb(" + c.map(function (v) { return Math.round(v * 255); }).join(",") + ")"; }

  function renderLayers() {
    var box = $("layers3d"), rows = rowMap(current());
    if (!scene) { box.innerHTML = ""; return; }
    var present = {};
    scene.meshes.forEach(function (m) { (present[m.code] = present[m.code] || {})[m.side] = m; });
    var html = "<div class='l3-head'><b class='l3-toggle' title='Show or hide this panel'>" + (box.classList.contains("collapsed") ? "▸" : "▾") + " Layers</b><span><a href='#' data-act='all'>all</a> · <a href='#' data-act='none'>none</a></span></div>" +
      "<label class='l3-x'><input type='checkbox' data-layer='body'" + (O.body ? " checked" : "") + (scene.body ? "" : " disabled") + "> Body outline</label>" +
      "<label class='l3-x'><input type='checkbox' data-layer='plane'" + (O.plane ? " checked" : "") + "> MRI slice</label>" +
      "<label class='l3-x'><input type='checkbox' data-layer='cut'" + (O.cut ? " checked" : "") + "> Cut above slice</label>";
    if (scene.kind === "mri") return renderTissues(box, html);
    GROUPS.forEach(function (g, gi) {
      var codes = g[1].filter(function (c) { return present[c]; });
      if (!codes.length) return;
      var on = codes.filter(function (c) { return !O.hidden[c]; }).length;
      html += "<div class='l3-group'><label class='l3-gh'><input type='checkbox' data-group='" + gi + "'" + (on ? " checked" : "") + "> " + esc(g[0]) + "</label>";
      codes.forEach(function (c) {
        var sw = ["R", "L"].map(function (s) {
          var m = present[c][s];
          return m ? "<i class='sw3' title='" + (s === "R" ? "right" : "left") + "' style='background:" + css(colorOf(m, rows)) + "'>" + s + "</i>" : "<i class='sw3 off'>" + s + "</i>";
        }).join("");
        html += "<label class='l3-m" + (O.pinned === c ? " pin" : "") + "' data-code='" + c + "'><input type='checkbox' data-code='" + c + "'" + (O.hidden[c] ? "" : " checked") + ">" +
          sw + "<b>" + c + "</b><span>" + esc(NAMES[c]) + "</span></label>";
      });
      html += "</div>";
    });
    box.innerHTML = html;
    lastSig = sigOf();
    box.querySelectorAll("input").forEach(function (inp) {
      inp.onchange = function () {
        var l = inp.getAttribute("data-layer"), c = inp.getAttribute("data-code"), g = inp.getAttribute("data-group");
        if (l) O[l] = inp.checked;
        if (c) { if (inp.checked) delete O.hidden[c]; else O.hidden[c] = true; }
        if (g != null) GROUPS[+g][1].forEach(function (cc) { if (inp.checked) delete O.hidden[cc]; else O.hidden[cc] = true; });
        if (g != null) renderLayers();
        invalidate();
      };
    });
    box.querySelector(".l3-toggle").onclick = function () { box.classList.toggle("collapsed"); renderLayers(); invalidate(); };
    box.querySelectorAll("a[data-act]").forEach(function (a) {
      a.onclick = function (e) {
        e.preventDefault();
        CODES.forEach(function (c) { if (a.getAttribute("data-act") === "all") delete O.hidden[c]; else O.hidden[c] = true; });
        renderLayers(); invalidate();
      };
    });
    box.querySelectorAll(".l3-m").forEach(function (row) {
      row.onmouseenter = function () { highlight([row.getAttribute("data-code")]); };
      row.onmouseleave = function () { highlight(null); };
      row.ondblclick = function (e) { e.preventDefault(); pin(row.getAttribute("data-code")); };
    });
  }
  function renderTissues(box, html) {
    html += "<div class='l3-group'><div class='l3-gh'>Tissues · from the MRI intensities</div>";
    scene.meshes.forEach(function (m) {
      var t = O.tissue[m.code], d = TISSUE[m.label];
      html += "<div class='l3-t' title='" + esc(d[2]) + "'><label><input type='checkbox' data-tissue='" + m.code + "'" + (t.on ? " checked" : "") + ">" +
        "<i class='sw3' style='background:" + css(d[3]) + "'></i><b>" + d[1] + "</b></label>" +
        "<input type='range' min='0.1' max='1' step='0.05' value='" + t.a + "' data-alpha='" + m.code + "' title='Opacity'></div>";
    });
    var cut = scene.cut;
    if (cut) {
      html += "<div class='l3-cut'><div>Fat / muscle cut-off <b>" + cut.fat + "</b>" + (O.fatCut == null ? " <span>(auto)</span>" : " · <a href='#' data-act='auto'>auto " + cut.autoFat + "</a>") +
        "</div><input type='range' min='" + (cut.low + 2) + "' max='250' step='1' value='" + cut.fat + "' id='fatCut3d'>" +
        "<small>Brighter than the cut-off = fat. Move it and release to rebuild.</small></div>";
    }
    html += "</div>";
    box.innerHTML = html;
    lastSig = sigOf();
    box.querySelectorAll("input[data-layer]").forEach(function (inp) { inp.onchange = function () { O[inp.getAttribute("data-layer")] = inp.checked; invalidate(); }; });
    box.querySelectorAll("input[data-tissue]").forEach(function (inp) { inp.onchange = function () { O.tissue[inp.getAttribute("data-tissue")].on = inp.checked; invalidate(); }; });
    box.querySelectorAll("input[data-alpha]").forEach(function (inp) { inp.oninput = function () { O.tissue[inp.getAttribute("data-alpha")].a = +inp.value; invalidate(); }; });
    box.querySelectorAll("a[data-act]").forEach(function (a) {
      a.onclick = function (e) {
        e.preventDefault();
        var all = a.getAttribute("data-act");
        if (all === "auto") { O.fatCut = null; sync(); return; }
        Object.keys(O.tissue).forEach(function (k) { O.tissue[k].on = all === "all"; });
        renderLayers(); invalidate();
      };
    });
    var fc = $("fatCut3d");
    if (fc) {
      fc.oninput = function () { fc.previousElementSibling.querySelector("b").textContent = fc.value; };
      fc.onchange = function () { O.fatCut = +fc.value; sync(); };
    }
    box.querySelector(".l3-toggle").onclick = function () { box.classList.toggle("collapsed"); renderLayers(); invalidate(); };
  }

  function sigOf() { var c = current(); return O.color + S.source + (c ? c.key : "") + O.pinned + O.mode; }

  function pin(code) {
    O.pinned = O.pinned === code ? null : code;
    $("pin3d").innerHTML = O.pinned ? "Focus: <b>" + O.pinned + "</b> " + esc(NAMES[O.pinned]) + " <a href='#' id='unpin3d'>×</a>" : "";
    $("pin3d").hidden = !O.pinned;
    if ($("unpin3d")) $("unpin3d").onclick = function (e) { e.preventDefault(); pin(null); };
    renderLayers(); invalidate();
  }

  function seg(id, attr, val) {
    $(id).querySelectorAll("button").forEach(function (b) { b.classList.toggle("on", b.getAttribute("data-" + attr) === val); });
  }

  function wire() {
    var t = $("tools3d");
    $("mode3d").querySelectorAll("[data-mode]").forEach(function (b) {
      b.onclick = function () {
        O.mode = b.getAttribute("data-mode"); seg("mode3d", "mode", O.mode);
        if (O.pinned) pin(null);
        sync();
      };
    });
    t.querySelectorAll("[data-color]").forEach(function (b) {
      b.onclick = function () { O.color = b.getAttribute("data-color"); seg("color3d", "color", O.color); renderLayers(); invalidate(); };
    });
    t.querySelectorAll("[data-side]").forEach(function (b) {
      b.onclick = function () { O.side = b.getAttribute("data-side"); seg("side3d", "side", O.side); invalidate(); };
    });
    t.querySelectorAll("[data-cam]").forEach(function (b) { b.onclick = function () { view(b.getAttribute("data-cam")); }; });
    $("opacity3d").oninput = function () { O.opacity = +this.value; invalidate(); };
    $("explode3d").oninput = function () { O.explode = +this.value; invalidate(); };
    $("spin3d").onclick = function () { O.spin = !O.spin; this.classList.toggle("on", O.spin); invalidate(); };

    var drag = null;
    cv.addEventListener("contextmenu", function (e) { e.preventDefault(); });
    cv.addEventListener("pointerdown", function (e) {
      cv.setPointerCapture(e.pointerId);
      drag = { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY, pan: e.button === 2 || e.shiftKey, moved: false };
      cv.classList.add("grabbing");
    });
    cv.addEventListener("pointermove", function (e) {
      if (!drag) { hoverAt(e); return; }
      var dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      drag.x = e.clientX; drag.y = e.clientY;
      if (Math.abs(e.clientX - drag.x0) + Math.abs(e.clientY - drag.y0) > 4) drag.moved = true;
      if (drag.pan) {
        var k = cam.dist * 0.0016, r = [Math.cos(cam.yaw), 0, -Math.sin(cam.yaw)];
        var up = [-Math.sin(cam.pitch) * Math.sin(cam.yaw), Math.cos(cam.pitch), -Math.sin(cam.pitch) * Math.cos(cam.yaw)];
        for (var j = 0; j < 3; j++) cam.target[j] += (-dx * r[j] + dy * up[j]) * k;
      } else {
        cam.yaw -= dx * 0.008;
        cam.pitch = Math.max(-1.5, Math.min(1.5, cam.pitch + dy * 0.008));
      }
      $("tip").hidden = true;
      invalidate();
    });
    cv.addEventListener("pointerup", function (e) {
      cv.classList.remove("grabbing");
      if (drag && !drag.moved && e.button === 0) { var m = pickAt(e); pin(m && m.label > 0 ? m.code : null); }
      drag = null;
    });
    cv.addEventListener("pointerleave", function () {
      $("tip").hidden = true;
      if (O.hover) { O.hover = null; if (S.hoverHl) { S.hoverHl = false; highlight(null); } else invalidate(); }
    });
    cv.addEventListener("wheel", function (e) {
      e.preventDefault();
      cam.dist = Math.max(30, Math.min(5000, cam.dist * Math.exp(e.deltaY * 0.0012)));
      invalidate();
    }, { passive: false });
    cv.addEventListener("dblclick", function () { resetCam(); invalidate(); });
  }

  function resetCam() {
    if (!scene) return;
    cam.target = [0, 0, 0]; cam.yaw = 0.35; cam.pitch = 0.22;
    var fa = freeArea(), k = Math.min(fa.h / fa.H, (fa.W / fa.H) * (fa.w / fa.W));
    cam.dist = scene.radius / Math.tan(Math.PI / 8) / Math.max(0.2, k) * 1.08;
  }
  function view(v) {
    var a = { front: [0, 0.05], back: [Math.PI, 0.05], right: [-Math.PI / 2, 0.05], left: [Math.PI / 2, 0.05], top: [0, 1.5] }[v];
    if (v === "reset") { resetCam(); invalidate(); return; }
    var d = cam.dist; resetCam(); cam.dist = Math.max(d, cam.dist);
    cam.yaw = a[0]; cam.pitch = a[1]; invalidate();
  }

  // ---------------------------------------------------------------- drawing
  function invalidate() {
    if (!active || dirty) return;
    dirty = true;
    requestAnimationFrame(frameLoop);
  }
  function frameLoop() {
    dirty = false;
    if (!active) return;
    if (O.spin) { cam.yaw += 0.006; invalidate(); }
    draw(false);
  }

  function offsets() {
    if (!scene) return;
    var e = O.explode, ctr = scene.center;
    scene.meshes.forEach(function (m) {
      if (m.label < 0) { m.off = [-ctr[0], -ctr[1], -ctr[2]]; return; }
      var sd = (scene.sides[m.side] || { c: ctr }).c;
      m.off = [(m.centroid[0] - sd[0]) * 1.3 * e + (sd[0] - ctr[0]) * 0.6 * e - ctr[0], -ctr[1],
        (m.centroid[2] - sd[2]) * 1.3 * e - ctr[2]];
    });
    if (scene.body) scene.body.off = [-ctr[0], -ctr[1], -ctr[2]];
  }

  function visible(m) {
    if (m.label < 0) return O.tissue[m.code].on;
    if (O.hidden[m.code]) return false;
    if (O.side !== "both" && m.side !== O.side) return false;
    return true;
  }

  function sizeCanvas() {
    var dpr = window.devicePixelRatio || 1, w = Math.max(1, Math.round(cv.clientWidth * dpr)), h = Math.max(1, Math.round(cv.clientHeight * dpr));
    if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
    var tb = $("tools3d").offsetHeight || 0;
    $("layers3d").style.bottom = (tb + 16) + "px";
  }
  function freeArea() { // part of the canvas not covered by the layers panel and the toolbar (css px)
    var W = cv.clientWidth || 1, H = cv.clientHeight || 1, lp = $("layers3d");
    var left = lp.classList.contains("collapsed") || !lp.innerHTML ? 0 : lp.offsetWidth + 8, bottom = ($("tools3d").offsetHeight || 0) + 8;
    if (W - left < 200) left = 0;
    return { W: W, H: H, left: left, bottom: bottom, w: W - left, h: Math.max(60, H - bottom) };
  }

  function matrices() {
    var cp = Math.cos(cam.pitch), t = cam.target;
    eye = [t[0] + cam.dist * cp * Math.sin(cam.yaw), t[1] + cam.dist * Math.sin(cam.pitch), t[2] + cam.dist * cp * Math.cos(cam.yaw)];
    var r = scene ? scene.radius : 300, fa = freeArea();
    var P = persp(Math.PI / 4, fa.W / fa.H, Math.max(1, cam.dist - 3 * r), cam.dist + 3 * r);
    var sh = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, fa.left / fa.W, fa.bottom / fa.H, 0, 1]); // centre of the free area
    VP = mul(sh, mul(P, lookAt(eye, t, [0, 1, 0])));
  }

  function planeIndex() {
    if (!scene || !scene.keep) return -1;
    var k = scene.keep.indexOf(S.sliceIdx);
    if (k >= 0) return k;
    var best = -1, bd = Infinity;
    scene.keep.forEach(function (i, j) { var d = Math.abs(i - S.sliceIdx); if (d < bd) { bd = d; best = j; } });
    return best;
  }

  function draw(idPass) {
    sizeCanvas();
    gl.viewport(0, 0, cv.width, cv.height);
    gl.clearColor(0, 0, 0, idPass ? 1 : 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    if (!scene) return;
    if (!idPass && sigOf() !== lastSig) renderLayers();
    offsets(); matrices();
    var pi = planeIndex(), cutY = pi >= 0 ? scene.planes[pi] - scene.center[1] : 1e9;
    var rows = rowMap(current()), hl = O.pinned ? [O.pinned] : (S.hl && !O.hover ? S.hl : null);
    var P = progMesh;
    gl.useProgram(P.p);
    gl.uniformMatrix4fv(P.u.uVP, false, VP);
    gl.uniform3fv(P.u.uEye, eye);
    gl.uniform1f(P.u.uCut, O.cut ? 1 : 0); gl.uniform1f(P.u.uCutY, cutY);
    gl.uniform1i(P.u.uMode, idPass ? 1 : 0);
    gl.enable(gl.DEPTH_TEST);
    gl.disable(gl.BLEND); gl.depthMask(true); gl.disable(gl.CULL_FACE);

    var opaque = [], trans = [];
    scene.meshes.forEach(function (m, i) {
      if (!visible(m)) return;
      var dim = m.label > 0 && !!hl && hl.indexOf(m.code) < 0, a = m.label < 0 ? O.tissue[m.code].a : dim ? 0.14 : O.opacity;
      var item = { m: m, id: i + 1, a: a, c: colorOf(m, rows), glow: O.hover === m ? 1 : 0 };
      if (idPass || a >= 0.999) opaque.push(item); else trans.push(item);
    });
    function one(it) {
      gl.uniform3fv(P.u.uOff, it.m.off); gl.uniform3fv(P.u.uColor, it.c); gl.uniform1f(P.u.uAlpha, it.a);
      gl.uniform1f(P.u.uId, it.id); gl.uniform1f(P.u.uGlow, it.glow);
      gl.bindVertexArray(it.m.vao); gl.drawElements(gl.TRIANGLES, it.m.count, gl.UNSIGNED_INT, 0);
    }
    opaque.forEach(one);
    if (idPass) { gl.bindVertexArray(null); return; }

    if (O.body && scene.body) trans.push({ m: scene.body, id: 0, a: 0.13, c: colorOf(scene.body), glow: 0, body: true });
    trans.forEach(function (it) {
      var p = [it.m.centroid[0] + it.m.off[0], it.m.centroid[1] + it.m.off[1], it.m.centroid[2] + it.m.off[2]];
      it.d = it.body ? -1e9 : -Math.hypot(p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]);
    });
    trans.sort(function (a, b) { return a.d - b.d; }); // body first (it encloses everything), then far to near
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
    gl.enable(gl.CULL_FACE);
    if (scene.kind === "mri") { // nested shells: back faces outside-in, then front faces inside-out
      trans.sort(function (a, b) { return RANK[a.m.code] - RANK[b.m.code]; });
      gl.cullFace(gl.FRONT); trans.forEach(one);
      gl.cullFace(gl.BACK); trans.slice().reverse().forEach(one);
    } else trans.forEach(function (it) { gl.cullFace(gl.FRONT); one(it); gl.cullFace(gl.BACK); one(it); });
    gl.disable(gl.CULL_FACE);

    if (O.plane && pi >= 0) drawPlane(pi, cutY);
    gl.depthMask(true); gl.disable(gl.BLEND);
    gl.bindVertexArray(null);
    orientLabels();
  }

  function drawPlane(pi, y) {
    var t = scene.tex[pi];
    if (!t) {
      t = scene.tex[pi] = gl.createTexture();
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 0]));
      var idx = scene.keep[pi], sc = scene;
      frame(idx).then(function (f) {
        gl.bindTexture(gl.TEXTURE_2D, sc.tex[pi]);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, f.img);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        invalidate();
      });
    }
    var P = progPlane, e = scene.extent, c = scene.center;
    gl.useProgram(P.p);
    gl.uniformMatrix4fv(P.u.uVP, false, VP);
    gl.uniform4f(P.u.uRect, e.x0 - c[0], e.x1 - c[0], e.z0 - c[2], e.z1 - c[2]);
    gl.uniform1f(P.u.uY, y); gl.uniform1f(P.u.uAlpha, O.cut ? 0.95 : 0.8);
    gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(P.u.uTex, 0);
    gl.disable(gl.CULL_FACE);
    gl.bindVertexArray(quadVao); gl.drawArrays(gl.TRIANGLES, 0, 6);
  }

  function orientLabels() {
    var r = scene.radius * 0.95, box = $("orient3d"), out = "", o = project([0, 0, 0]);
    [["R", [-r, 0, 0]], ["L", [r, 0, 0]], ["A", [0, 0, r]], ["P", [0, 0, -r]], ["S", [0, r, 0]], ["I", [0, -r, 0]]].forEach(function (a) {
      var p = project(a[1]);
      if (p[2] <= 0 || Math.hypot(p[0] - o[0], p[1] - o[1]) < 0.25 * Math.hypot(project([0, r, 0])[0] - o[0], project([0, r, 0])[1] - o[1]) + 12) return;
      out += "<span style='left:" + Math.round(p[0]) + "px;top:" + Math.round(p[1]) + "px'>" + a[0] + "</span>";
    });
    box.innerHTML = out;
  }

  // ---------------------------------------------------------------- picking and hover
  function pickAt(ev) {
    if (!scene) return null;
    if (!pick) pick = { fb: gl.createFramebuffer(), tex: gl.createTexture(), depth: gl.createRenderbuffer(), w: 0, h: 0 };
    sizeCanvas();
    if (pick.w !== cv.width || pick.h !== cv.height) {
      pick.w = cv.width; pick.h = cv.height;
      gl.bindTexture(gl.TEXTURE_2D, pick.tex);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, pick.w, pick.h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
      gl.bindRenderbuffer(gl.RENDERBUFFER, pick.depth);
      gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, pick.w, pick.h);
      gl.bindFramebuffer(gl.FRAMEBUFFER, pick.fb);
      gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, pick.tex, 0);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, pick.depth);
    }
    gl.bindFramebuffer(gl.FRAMEBUFFER, pick.fb);
    draw(true);
    var rect = cv.getBoundingClientRect(), dpr = cv.width / rect.width;
    var x = Math.floor((ev.clientX - rect.left) * dpr), y = cv.height - 1 - Math.floor((ev.clientY - rect.top) * dpr);
    var px = new Uint8Array(4);
    gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, px);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    invalidate();
    return px[0] ? scene.meshes[px[0] - 1] || null : null;
  }

  var hoverQueued = null;
  function hoverAt(ev) {
    if (hoverQueued) { hoverQueued = ev; return; }
    hoverQueued = ev;
    requestAnimationFrame(function () {
      var e = hoverQueued; hoverQueued = null;
      var m = pickAt(e), tip = $("tip");
      if (!m) {
        tip.hidden = true;
        if (O.hover) { O.hover = null; if (S.hoverHl) { S.hoverHl = false; highlight(null); } else invalidate(); }
        return;
      }
      if (m.label < 0) { // MRI tissue layer: no muscle, nothing to highlight elsewhere
        var d = TISSUE[m.label];
        tip.innerHTML = "<b>" + d[1] + "</b><span>" + esc(d[2]) + "</span><br><span class='muted'>from the image intensities, not the segmentation</span>";
        var vb0 = $("viewer").getBoundingClientRect();
        tip.style.left = Math.min(e.clientX - vb0.left + 14, vb0.width - 190) + "px";
        tip.style.top = (e.clientY - vb0.top + 14) + "px";
        tip.hidden = false;
        if (O.hover !== m) { O.hover = m; invalidate(); }
        return;
      }
      var r = rowMap(current())[m.code + m.side];
      tip.innerHTML = "<b>" + m.code + " · " + NAMES[m.code] + " · " + (m.side === "R" ? "right" : "left") + "</b>" +
        (r && r.assessable ? "<span>grade " + r.grade + " · fat " + fmt(r.ff) + " · " + esc(r.distribution || "") + "</span><br><span>" +
          (r.source ? SOURCE_NAMES[r.source] : "") + "</span>" : "<span>not assessed" + (r && r.status ? " (" + esc(r.status) + ")" : "") + "</span>") +
        "<br><span class='muted'>click: focus · drag: rotate</span>";
      var vb = $("viewer").getBoundingClientRect();
      tip.style.left = Math.min(e.clientX - vb.left + 14, vb.width - 190) + "px";
      tip.style.top = (e.clientY - vb.top + 14) + "px";
      tip.hidden = false;
      if (O.hover !== m) {
        O.hover = m;
        if (!S.hl || S.hl[0] !== m.code) { S.hoverHl = true; highlight([m.code]); } else invalidate();
      }
    });
  }

  // ---------------------------------------------------------------- public
  function setActive(on) {
    if (on && !init()) {
      $("viewerMsg").textContent = "3D needs WebGL 2, which this browser does not offer.";
      return false;
    }
    active = on;
    $("viewer").classList.toggle("is3d", on);
    $("gl").hidden = !on; $("layers3d").hidden = !on; $("tools3d").hidden = !on; $("orient3d").hidden = !on;
    $("pin3d").hidden = !on || !O.pinned;
    if (on) sync(); else { O.spin = false; $("spin3d").classList.remove("on"); }
    return true;
  }

  function sync() {
    if (!active) return;
    var key = keyNow();
    if (!key) { scene = null; sceneKey = ""; renderLayers(); invalidate(); return; }
    if (key !== sceneKey) {
      sceneKey = key;
      if (scenes[key]) { use(scenes[key]); $("viewerMsg").textContent = ""; }
      else { scene = null; renderLayers(); invalidate(); if (pending.key !== key) build(key); }
    }
    var s = S.slices[S.sliceIdx];
    if (s) $("sliceInfo").textContent = "slice " + (S.sliceIdx + 1) + " / " + S.slices.length + (s.z != null ? " · z " + fmt(s.z, 0) + " mm" : "") +
      (O.cut ? " · cut here" : "") + (scene && scene.grid ? " · 3D grid " + fmt(scene.grid.f * s.spacing[1], 1) + " mm" : "");
    invalidate();
  }

  return { setActive: setActive, sync: sync, isActive: function () { return active; } };
})();
