/* MuscleDecode lightbox · 3D reconstruction worker. Plain JS, no libraries (works offline).
   Input: the segmented slices the viewer already has (label masks + MRI image, both decoded).
   Output: one smooth surface per label (muscle and side) plus the body outline, in millimetres.
   Nothing new is segmented here: the surfaces are the masks stacked along z.

   Method: per label, the mask fraction in f x f blocks (partial volume), blurred a little in-plane,
   linearly interpolated between slices (z is usually much coarser than x/y), blurred along z, and
   meshed with surface nets at iso 0.5. Normals come from the field gradient (always outward).

   mode "mri" ignores the masks: tissues straight from the MRI intensities inside the body outline (T1):
   fat = brighter than the Otsu cut of the body pixels (fat vs muscle; includes marrow); low signal =
   darker than half the median of the pixels below that cut (bone cortex, tendons, fascia, air);
   muscle = in between. The fat/muscle cut can be given (fatCut, 0-255 of the shown window).

   World frame (mm): X = image column (patient right -> left), Y = slice position z (up),
   Z = -image row (anterior towards +Z). Seen from +Z it is an anterior view, patient right on the left. */
"use strict";

var ISO = 0.5;
var TARGET = 200; // in-plane grid size (pixels) after block averaging
var EDGES = []; // the 12 cube edges as corner pairs (corner bits: x=1, y=2, z=4)
for (var c0 = 0; c0 < 8; c0++) for (var b = 1; b < 8; b <<= 1) if (!(c0 & b)) EDGES.push([c0, c0 | b]);

self.onmessage = function (ev) {
  var m = ev.data;
  try {
    var r = build(m), t = r._transfer;
    delete r._transfer;
    self.postMessage(r, t);
  } catch (e) {
    self.postMessage({ id: m.id, error: String(e && e.stack || e) });
  }
};

function build(m) {
  var w = m.w, h = m.h, N = m.masks.length, sr = m.spacing[0], sc = m.spacing[1];
  var f = Math.max(1, Math.ceil(Math.max(w, h) / TARGET));
  var gw = Math.ceil(w / f), gh = Math.ceil(h / f);

  // slice positions (mm); missing ones are spaced 5 mm
  var zs = m.zs.map(function (z, i) { return z == null || !isFinite(z) ? i * 5 : z; });
  var gaps = [];
  for (var i = 1; i < N; i++) gaps.push(zs[i] - zs[i - 1]);
  var gapAbs = gaps.map(Math.abs).filter(function (g) { return g > 1e-3; }).sort(function (a, b) { return a - b; });
  var dz = gapAbs.length ? gapAbs[gapAbs.length >> 1] : 5;
  var signedGap = gaps.length ? (gaps.reduce(function (a, b) { return a + b; }, 0) >= 0 ? dz : -dz) : dz;
  var px = f * Math.min(sr, sc);
  var u = Math.max(1, Math.min(5, Math.round(dz / px / 1.5)));
  function zAt(t) { // fractional slice index -> mm (extrapolates past the ends)
    if (N === 1) return zs[0] + t * signedGap;
    if (t <= 0) return zs[0] + t * (zs[1] - zs[0] || signedGap);
    if (t >= N - 1) return zs[N - 1] + (t - N + 1) * (zs[N - 1] - zs[N - 2] || signedGap);
    var a = Math.floor(t), r = t - a;
    return zs[a] * (1 - r) + zs[a + 1] * r;
  }
  var geo = { f: f, gw: gw, gh: gh, u: u, sr: sr, sc: sc, zAt: zAt, dYdk: signedGap / u, N: N };

  // bounding box and voxel count of every label (full resolution)
  var box = {};
  for (var s = 0; s < N; s++) {
    var mk = m.masks[s];
    for (var y = 0; y < h; y++) {
      var row = y * w;
      for (var x = 0; x < w; x++) {
        var l = mk[row + x];
        if (!l) continue;
        var bb = box[l];
        if (!bb) bb = box[l] = { x0: x, x1: x, y0: y, y1: y, s0: s, s1: s, n: 0 };
        if (x < bb.x0) bb.x0 = x; if (x > bb.x1) bb.x1 = x;
        if (y < bb.y0) bb.y0 = y; if (y > bb.y1) bb.y1 = y;
        if (s < bb.s0) bb.s0 = s; if (s > bb.s1) bb.s1 = s;
        bb.n++;
      }
    }
  }

  var meshes = [], transfer = [], bodyMasks = null, cut = null;
  if (m.grays && m.grays.length === N) bodyMasks = bodyOutline(m.grays, w, h, f, gw, gh);
  if (m.mode === "mri") { box = {}; if (bodyMasks) cut = tissues(m, geo, w, h, bodyMasks, meshes, transfer); }
  Object.keys(box).forEach(function (key) {
    var L = +key, bb = box[L];
    if (bb.n < 20) return; // specks
    var r = { gx0: Math.floor(bb.x0 / f), gx1: Math.floor(bb.x1 / f), gy0: Math.floor(bb.y0 / f), gy1: Math.floor(bb.y1 / f),
      s0: bb.s0, s1: bb.s1 };
    var mesh = meshRegion(geo, r, function (s, A, bw, x0, y0, x1, y1) {
      var mk = m.masks[s], inv = 1 / (f * f);
      var ya = Math.max(0, y0 * f), yb = Math.min(h, (y1 + 1) * f), xa = Math.max(0, x0 * f), xb = Math.min(w, (x1 + 1) * f);
      for (var yy = ya; yy < yb; yy++) {
        var rowm = yy * w, rowA = ((yy / f | 0) - y0) * bw - x0;
        for (var xx = xa; xx < xb; xx++) if (mk[rowm + xx] === L) A[rowA + (xx / f | 0)] += inv;
      }
    });
    if (!mesh) return;
    mesh.label = L; mesh.voxels = bb.n;
    meshes.push(mesh); transfer.push(mesh.pos.buffer, mesh.nrm.buffer, mesh.idx.buffer);
  });

  var body = null;
  if (bodyMasks) {
    body = meshRegion(geo, { gx0: 0, gx1: gw - 1, gy0: 0, gy1: gh - 1, s0: 0, s1: N - 1 }, function (s, A, bw, x0, y0, x1, y1) {
      var bm = bodyMasks[s];
      for (var yy = y0; yy <= y1; yy++) for (var xx = x0; xx <= x1; xx++) A[(yy - y0) * bw + (xx - x0)] = bm[yy * gw + xx];
    });
    if (body) { body.label = 0; transfer.push(body.pos.buffer, body.nrm.buffer, body.idx.buffer); }
  }

  var planes = [];
  for (s = 0; s < N; s++) planes.push(zAt(s));
  var ext = { x0: -0.5 * sc, x1: (w - 0.5) * sc, z0: -(h - 0.5) * sr, z1: 0.5 * sr };
  return { id: m.id, mode: m.mode || "seg", meshes: meshes, body: body, planes: planes, extent: ext, cut: cut,
    grid: { f: f, u: u, dz: dz }, _transfer: transfer };
}

/* Tissue layers from the image alone (labels -1 fat, -2 muscle, -3 low signal). */
function tissues(m, geo, w, h, bodyMasks, meshes, transfer) {
  var f = geo.f, gw = geo.gw, gh = geo.gh, N = geo.N, hist = new Float64Array(256), s, x, y;
  for (s = 0; s < N; s++) {
    var g = m.grays[s], bm = bodyMasks[s];
    for (y = 0; y < h; y++) {
      var rb = (y / f | 0) * gw;
      for (x = 0; x < w; x++) if (bm[rb + (x / f | 0)]) hist[g[y * w + x]]++;
    }
  }
  var auto = tissueCuts(hist), t1 = auto[0], t2 = m.fatCut != null ? m.fatCut : auto[1];
  if (t1 >= t2) t1 = Math.max(0, t2 - 1);
  // the skin edge is dark by partial volume: the low-signal layer stays 2 blocks inside the body
  var inner = bodyMasks.map(function (b) { return erode(b, gw, gh, 2); });
  var layers = [[-1, function (v) { return v > t2; }, bodyMasks], [-2, function (v) { return v > t1 && v <= t2; }, bodyMasks],
    [-3, function (v) { return v <= t1; }, inner]];
  layers.forEach(function (L) {
    var test = L[1], within = L[2];
    var mesh = meshRegion(geo, { gx0: 0, gx1: gw - 1, gy0: 0, gy1: gh - 1, s0: 0, s1: N - 1 }, function (s, A, bw, x0, y0, x1, y1) {
      var g = m.grays[s], bm = within[s], inv = 1 / (f * f);
      for (var yy = 0; yy < h; yy++) {
        var by = yy / f | 0;
        if (by < y0 || by > y1) continue;
        for (var xx = 0; xx < w; xx++) {
          var bx = xx / f | 0;
          if (bx < x0 || bx > x1 || !bm[by * gw + bx]) continue;
          if (test(g[yy * w + xx])) A[(by - y0) * bw + (bx - x0)] += inv;
        }
      }
    }, 2);
    if (!mesh) return;
    mesh.label = L[0];
    meshes.push(mesh); transfer.push(mesh.pos.buffer, mesh.nrm.buffer, mesh.idx.buffer);
  });
  return { low: t1, fat: t2, autoFat: auto[1], autoLow: auto[0] };
}

function erode(b, w, h, r) {
  var cur = b;
  for (var it = 0; it < r; it++) {
    var o = new Float32Array(cur.length);
    for (var y = 1; y < h - 1; y++) for (var x = 1; x < w - 1; x++) {
      var i = y * w + x;
      o[i] = cur[i] && cur[i - 1] && cur[i + 1] && cur[i - w] && cur[i + w] ? 1 : 0;
    }
    cur = o;
  }
  return cur;
}

/* [low, fat] cuts: fat = Otsu of the body histogram; low = half the median of the pixels below it. */
function tissueCuts(hist) {
  var fat = otsu(hist), n = 0, acc = 0, i;
  for (i = 0; i < fat; i++) n += hist[i];
  for (i = 0; i < fat; i++) { acc += hist[i]; if (acc >= n / 2) break; }
  return [Math.max(1, Math.round(i / 2)), fat];
}

/* Mesh of one region: fill(s, A, bw, x0, y0, x1, y1) writes the inside fraction (0..1) of slice s on
   the block grid [x0..x1] x [y0..y1] into A (row-major, width bw). */
function meshRegion(geo, r, fill, passes) {
  var P = 2, f = geo.f, u = geo.u, N = geo.N;
  var x0 = Math.max(0, r.gx0 - P), x1 = Math.min(geo.gw - 1, r.gx1 + P);
  var y0 = Math.max(0, r.gy0 - P), y1 = Math.min(geo.gh - 1, r.gy1 + P);
  // one empty border voxel all round so every surface closes
  var bw = x1 - x0 + 1, bh = y1 - y0 + 1, nx = bw + 2, ny = bh + 2;
  var s0 = r.s0, s1 = r.s1;
  var k0 = (s0 - 1) * u - 1, k1 = (s1 + 1) * u + 1, nz = k1 - k0 + 1;

  // per-slice fractions, blurred in-plane
  var A = [];
  for (var s = s0; s <= s1; s++) {
    var a = new Float32Array(bw * bh);
    fill(s, a, bw, x0, y0, x1, y1);
    for (var p = 0; p < (passes || 1); p++) a = blur2(a, bw, bh);
    A.push(a);
  }
  // 3D field: linear interpolation between slices (zero outside s0..s1), then blur along z
  var F = new Float32Array(nx * ny * nz), plane = nx * ny;
  for (var k = 0; k < nz; k++) {
    var t = (k + k0) / u, ia = Math.floor(t), rr = t - ia;
    var pa = ia >= s0 && ia <= s1 ? A[ia - s0] : null, pb = ia + 1 >= s0 && ia + 1 <= s1 && rr > 0 ? A[ia + 1 - s0] : null;
    if (!pa && !pb) continue;
    for (var y = 0; y < bh; y++) {
      var o = k * plane + (y + 1) * nx + 1, ob = y * bw;
      for (var x = 0; x < bw; x++) F[o + x] = (pa ? pa[ob + x] * (1 - rr) : 0) + (pb ? pb[ob + x] * rr : 0);
    }
  }
  if (u > 1) F = blurZ(F, plane, nz);

  return surfaceNets(F, nx, ny, nz, ISO, function (gx, gy, gk, out, o) {
    // grid -> world (mm)
    var col = gx - 1 + x0, row = gy - 1 + y0, t = (gk + k0) / u;
    out[o] = ((col + 0.5) * f - 0.5) * geo.sc;
    out[o + 1] = geo.zAt(t);
    out[o + 2] = -((row + 0.5) * f - 0.5) * geo.sr;
  }, [f * geo.sc, geo.dYdk, f * geo.sr]);
}

function blur2(a, w, h) { // [1 2 1]/4 in x then y
  var t = new Float32Array(a.length), o = new Float32Array(a.length), x, y, i;
  for (y = 0; y < h; y++) for (x = 0; x < w; x++) {
    i = y * w + x;
    t[i] = (2 * a[i] + (x > 0 ? a[i - 1] : 0) + (x < w - 1 ? a[i + 1] : 0)) * 0.25;
  }
  for (y = 0; y < h; y++) for (x = 0; x < w; x++) {
    i = y * w + x;
    o[i] = (2 * t[i] + (y > 0 ? t[i - w] : 0) + (y < h - 1 ? t[i + w] : 0)) * 0.25;
  }
  return o;
}

function blurZ(F, plane, nz) {
  var o = new Float32Array(F.length);
  for (var k = 0; k < nz; k++) {
    var b = k * plane;
    for (var i = 0; i < plane; i++) {
      o[b + i] = (2 * F[b + i] + (k > 0 ? F[b + i - plane] : 0) + (k < nz - 1 ? F[b + i + plane] : 0)) * 0.25;
    }
  }
  return o;
}

/* Naive surface nets: one vertex per cell crossing the iso level (mean of the edge crossings),
   one quad per crossing grid edge. Winding is made counter-clockwise seen from outside. */
function surfaceNets(F, nx, ny, nz, iso, toWorld, scale) {
  var cell = new Int32Array(nx * ny * nz), plane = nx * ny;
  cell.fill(-1);
  var pos = [], nrm = [], idx = [], v = new Float32Array(8), tmp = [0, 0, 0];
  var off = [0, 1, nx, nx + 1, plane, plane + 1, plane + nx, plane + nx + 1];
  var nv = 0;
  for (var z = 0; z < nz - 1; z++) for (var y = 0; y < ny - 1; y++) for (var x = 0; x < nx - 1; x++) {
    var base = x + nx * (y + ny * z), mask = 0;
    for (var c = 0; c < 8; c++) { v[c] = F[base + off[c]]; if (v[c] > iso) mask |= 1 << c; }
    if (mask === 0 || mask === 255) continue;
    var sx = 0, sy = 0, sz = 0, n = 0;
    for (var e = 0; e < 12; e++) {
      var a = EDGES[e][0], b = EDGES[e][1];
      if (((mask >> a) & 1) === ((mask >> b) & 1)) continue;
      var t = (iso - v[a]) / (v[b] - v[a]);
      sx += (a & 1) + t * ((b & 1) - (a & 1));
      sy += ((a >> 1) & 1) + t * (((b >> 1) & 1) - ((a >> 1) & 1));
      sz += ((a >> 2) & 1) + t * (((b >> 2) & 1) - ((a >> 2) & 1));
      n++;
    }
    var gx = x + sx / n, gy = y + sy / n, gz = z + sz / n;
    toWorld(gx, gy, gz, tmp, 0);
    pos.push(tmp[0], tmp[1], tmp[2]);
    // outward normal = -gradient, in world units (column, slice, -row)
    var ix = Math.min(nx - 2, Math.max(1, Math.round(gx))), iy = Math.min(ny - 2, Math.max(1, Math.round(gy))),
      iz = Math.min(nz - 2, Math.max(1, Math.round(gz))), p = ix + nx * (iy + ny * iz);
    var dX = -(F[p + 1] - F[p - 1]) / scale[0], dY = -(F[p + plane] - F[p - plane]) / scale[1], dZ = (F[p + nx] - F[p - nx]) / scale[2];
    var len = Math.hypot(dX, dY, dZ) || 1;
    nrm.push(dX / len, dY / len, dZ / len);
    cell[base] = nv++;
  }
  if (!nv) return null;

  var axes = [[1, nx, plane], [nx, plane, 1], [plane, 1, nx]]; // [edge axis, b, c] strides for x, y, z
  for (z = 0; z < nz - 1; z++) for (y = 0; y < ny - 1; y++) for (x = 0; x < nx - 1; x++) {
    base = x + nx * (y + ny * z);
    var i0 = cell[base];
    if (i0 < 0) continue;
    var inside = F[base] > iso, coords = [x, y, z];
    for (var ax = 0; ax < 3; ax++) {
      if ((F[base + axes[ax][0]] > iso) === inside) continue;
      var bAx = (ax + 1) % 3, cAx = (ax + 2) % 3;
      if (coords[bAx] === 0 || coords[cAx] === 0) continue;
      var sb = axes[ax][1], scc = axes[ax][2];
      var i1 = cell[base - sb], i2 = cell[base - sb - scc], i3 = cell[base - scc];
      if (i1 < 0 || i2 < 0 || i3 < 0) continue;
      quad(i0, i1, i2, i3);
    }
  }

  function quad(a, b, c, d) {
    // orient by the outward normal of the first vertex
    var ax = pos[3 * a], ay = pos[3 * a + 1], az = pos[3 * a + 2];
    var ux = pos[3 * b] - ax, uy = pos[3 * b + 1] - ay, uz = pos[3 * b + 2] - az;
    var wx = pos[3 * c] - ax, wy = pos[3 * c + 1] - ay, wz = pos[3 * c + 2] - az;
    var cx = uy * wz - uz * wy, cy = uz * wx - ux * wz, cz = ux * wy - uy * wx;
    var nx0 = nrm[3 * a] + nrm[3 * c], ny0 = nrm[3 * a + 1] + nrm[3 * c + 1], nz0 = nrm[3 * a + 2] + nrm[3 * c + 2];
    if (cx * nx0 + cy * ny0 + cz * nz0 >= 0) idx.push(a, b, c, a, c, d);
    else idx.push(a, c, b, a, d, c);
  }

  var P = new Float32Array(pos), cen = [0, 0, 0], lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  for (var i = 0; i < nv; i++) for (var j = 0; j < 3; j++) {
    var q = P[3 * i + j]; cen[j] += q; if (q < lo[j]) lo[j] = q; if (q > hi[j]) hi[j] = q;
  }
  return { pos: P, nrm: new Float32Array(nrm), idx: new Uint32Array(idx),
    centroid: cen.map(function (q) { return q / nv; }), min: lo, max: hi };
}

/* Body outline per slice on the block grid: image above a low threshold, holes filled
   (everything not reachable from the border through background). */
function bodyOutline(grays, w, h, f, gw, gh) {
  var N = grays.length, small = [], hist = new Float64Array(256), s, x, y;
  for (s = 0; s < N; s++) {
    var g = grays[s], a = new Float32Array(gw * gh), cnt = new Float32Array(gw * gh);
    for (y = 0; y < h; y++) {
      var ry = (y / f | 0) * gw;
      for (x = 0; x < w; x++) { var p = ry + (x / f | 0); a[p] += g[y * w + x]; cnt[p]++; }
    }
    for (var i = 0; i < a.length; i++) { a[i] /= cnt[i] || 1; hist[a[i] | 0]++; }
    small.push(a);
  }
  var thr = Math.max(12, 0.5 * otsu(hist));
  var out = [];
  for (s = 0; s < N; s++) {
    var im = small[s], bg = new Uint8Array(gw * gh), stack = [];
    for (x = 0; x < gw; x++) { stack.push(x, (gh - 1) * gw + x); }
    for (y = 0; y < gh; y++) { stack.push(y * gw, y * gw + gw - 1); }
    while (stack.length) {
      var q = stack.pop();
      if (bg[q] || im[q] > thr) continue;
      bg[q] = 1;
      var qx = q % gw, qy = (q / gw) | 0;
      if (qx > 0) stack.push(q - 1); if (qx < gw - 1) stack.push(q + 1);
      if (qy > 0) stack.push(q - gw); if (qy < gh - 1) stack.push(q + gw);
    }
    var body = new Float32Array(gw * gh);
    for (i = 0; i < body.length; i++) body[i] = bg[i] ? 0 : 1;
    out.push(body);
  }
  return out;
}

function otsu(hist) {
  var total = 0, sum = 0, i;
  for (i = 0; i < 256; i++) { total += hist[i]; sum += i * hist[i]; }
  var wB = 0, sumB = 0, best = 0, thr = 40;
  for (i = 0; i < 256; i++) {
    wB += hist[i]; if (!wB) continue;
    var wF = total - wB; if (!wF) break;
    sumB += i * hist[i];
    var mB = sumB / wB, mF = (sum - sumB) / wF, between = wB * wF * (mB - mF) * (mB - mF);
    if (between > best) { best = between; thr = i; }
  }
  return thr;
}
