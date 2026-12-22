/* lihd-explore.js: the Explore tab of "Life in Higher Dimensions".
   Every champion of the paper table, a dimension-then-seed picker, cross-section as a view of its own, and
   colour-wheel colouring. Plain script, no library. Loaded by lihd-shell.js only
   when the Explore tab opens; exposes window.LIHD_EXPLORE = { mount, unmount,
   choose, bodies }. Loads its own stylesheet lihd/assets/css/lihd-explore.css
   (path relative to the entry page).

   Bodies: LIHD_CONFIG.explore.bodies (else lihd/data/manifest_all32.json, else
   LIHD_CONFIG.creatures); facts per body from the manifest. Address:
   #explore/<id> (the public tabs' creature ids work too).

   Picker: dimension chips (2D 3D 4D 5D, paper colours), then the seeds of that
   dimension in two rows, "main" and "rolling penalised"; one line of facts.

   View (first control): "drop axes" (projection: the hidden axes are dropped)
   or "cross-section" (a true cut: 4D at one value of the hidden axis = a 3D
   section; 5D at values of both hidden axes = a 3D section; 3D at one value of
   a chosen axis = the filled 2D section, drawn in its plane). Sliders say where
   (metres from the centre of mass), "sweep" moves the cut back and forth.
   2D has no View, Turn or axis rows.

   Cross-sections are made per frame in JS and handed to the engine through
   viewer.setGeometrySource:
     - the simplices cut are, in 4D and 5D, the boundary (D-1)-faces derived
       once per pack from the elements (the pack's `cells`; a face of exactly
       one element); in 3D the elements (tetrahedra) themselves; cached;
     - every frame each node gets its signed distance to each cut hyperplane
       (cut coordinate = world position after the turn, minus the centre of
       mass); a simplex whose nodes are all on one side is skipped with two bit
       tests;
     - one cut of a tetrahedron -> triangle or quad;
       one cut of a 4-simplex -> tetrahedron or triangular prism (all faces drawn);
       two cuts of a 4-simplex -> convex polygon, corners on the simplex's
       2-faces (barycentric solve per triangle), ordered round the centroid;
     - colour is interpolated along the cut from the same per-node values the
       engine uses ('cell' keeps the owning cell's hue; 'wheel' returns rgb).
   Output buffers are allocated once per pack and reused; the hot loop allocates
   nothing.

   Test hook: LIHD_EXPLORE._debug. */
(function () {
  'use strict';

  var LETTERS = ['x', 'y', 'z', 'w', 'v'];
  var GHOST = { 3: 0.16, 4: 0.13, 5: 0.035 };   // alpha of the uncut body drawn as struts behind a section (5D has 4x the struts)
  var SWEEP_DEG_PER_S = 18;
  var CUT_SWEEP_S = 7;                          // seconds for the cut to cross the body once
  var MANIFEST = 'lihd/data/manifest_all32.json';

  // ================================================================ slicer
  var facetCache = new WeakMap();

  // the simplices a cut is made through, cached per pack:
  //   3D: the elements (tetrahedra; the pack's `cells` array) themselves, so a
  //   cut is the filled 2D section;
  //   4D, 5D: the boundary (D-1)-faces (faces of exactly one element), so a cut
  //   is the surface of the 3D section.
  function boundaryFacets(pack) {
    var hit = facetCache.get(pack);
    if (hit) return hit;
    var t0 = performance.now();
    var D = pack.D, N = pack.N, cells = pack.cells, C = cells.length / (D + 1);
    var K, verts = [], owner = [], c, j, i, k, key;
    if (D === 3) {
      K = 4;
      for (c = 0; c < C * 4; c++) verts.push(cells[c]);
      for (c = 0; c < C; c++) owner.push(c);
    } else {
      K = D;
      var numeric = Math.pow(N, K) < 9e15;
      var map = new Map(), tmp = new Array(K);
      for (c = 0; c < C; c++) {
        for (j = 0; j <= D; j++) {
          k = 0;
          for (i = 0; i <= D; i++) if (i !== j) tmp[k++] = cells[c * (D + 1) + i];
          for (i = 1; i < K; i++) {                       // insertion sort, K <= 5
            var v = tmp[i], m = i - 1;
            while (m >= 0 && tmp[m] > v) { tmp[m + 1] = tmp[m]; m--; }
            tmp[m + 1] = v;
          }
          if (numeric) { key = 0; for (i = 0; i < K; i++) key = key * N + tmp[i]; }
          else key = tmp.join(',');
          map.set(key, map.has(key) ? -1 : c);
        }
      }
      map.forEach(function (cell, key) {
        if (cell < 0) return;
        if (numeric) {
          var out = new Array(K), q = key;
          for (var a = K - 1; a >= 0; a--) { var r = q % N; out[a] = r; q = (q - r) / N; }
          for (a = 0; a < K; a++) verts.push(out[a]);
        } else key.split(',').forEach(function (s) { verts.push(+s); });
        owner.push(cell);
      });
    }
    var nF = owner.length;
    var hue = new Float32Array(nF);
    for (i = 0; i < nF; i++) hue[i] = (owner[i] * 0.6180339887) % 1;   // fallback hue
    var crgb = null;                                                     // the engine's own cell colours
    if (window.LIHD && LIHD.cellRGB) {
      crgb = new Float32Array(nF * 3);
      for (i = 0; i < nF; i++) { var cc = LIHD.cellRGB(owner[i]); crgb[i * 3] = cc[0]; crgb[i * 3 + 1] = cc[1]; crgb[i * 3 + 2] = cc[2]; }
    }
    // whole-run extent of every axis relative to the centre of mass
    var F = pack.F, pos = pack.pos, s = pack.scale, up = pack.up, ext = [];
    var core = [], fLo = new Float64Array(F), fHi = new Float64Array(F);
    var med = function (arr) { var b = Array.prototype.slice.call(arr).sort(function (p, q) { return p - q; }); return b[b.length >> 1]; };
    for (var a2 = 0; a2 < D; a2++) {
      var lo = Infinity, hi = -Infinity;
      for (var f = 0; f < F; f++) {
        var off = a2 === up ? pack.com[f * D + up] : 0, base = f * N * D + a2, l1 = Infinity, h1 = -Infinity;
        for (var n = 0; n < N; n++) {
          var x = pos[base + n * D] * s - off;
          if (x < l1) l1 = x; if (x > h1) h1 = x;
        }
        fLo[f] = l1; fHi[f] = h1;
        if (l1 < lo) lo = l1; if (h1 > hi) hi = h1;
      }
      ext.push([lo, hi]);
      // the cut slider spans where the body is in a typical frame, not its
      // whole-run extreme (a cut out there meets nothing most of the time)
      core.push([med(fLo), med(fHi)]);
    }
    hit = { K: K, nF: nF, verts: new Uint16Array(verts), hue: hue, crgb: crgb, ext: ext, core: core,
            buildMs: performance.now() - t0 };
    facetCache.set(pack, hit);
    return hit;
  }

  // the 10 triangles (2-faces) of a 4-simplex
  var TRI5 = [];
  (function () { for (var a = 0; a < 5; a++) for (var b = a + 1; b < 5; b++) for (var c = b + 1; c < 5; c++) TRI5.push(a, b, c); })();

  function createSlicer(pack) {
    var bf = boundaryFacets(pack), D = pack.D, N = pack.N, nF = bf.nF, K = bf.K, FV = bf.verts;
    var maxV = nF * 10, maxT = nF * 8;
    var pos3 = new Float32Array(maxV * 3), sc = new Float32Array(maxV), idx = new Uint32Array(maxT * 3);
    var vId = new Int32Array(maxV * 3), vW = new Float32Array(maxV * 3);   // each vertex = sum w * node
    var d1 = new Float32Array(N), d2 = new Float32Array(N), bits = new Uint8Array(N);
    var n3 = new Float32Array(N * 3), ns = new Float32Array(N);
    var lv = new Int32Array(5), rv = new Int32Array(5), q = new Int32Array(10);
    var cIdx = new Int32Array(10), cAng = new Float64Array(10), cOrd = new Int32Array(10);
    var V = 0, T = 0, polys = 0, hueNow = 0, useHue = false, useRGB = false, nrgb = null;
    var useCell = false, cellR = 0, cellG = 0, cellB = 0;
    var rgbOut = new Float32Array(maxV * 3);
    var out = { positions3: null, scalar: null, rgb: null, index: null, ghost: GHOST[D] || 0.1 };
    var times = new Float32Array(120), nTimes = 0;
    var last = { P: null, com: new Float64Array(5), cuts: [], V: 0, T: 0, polys: 0, ms: 0 };

    function vert(i, j, k, wi, wj, wk) {
      var o = V * 3;
      pos3[o] = wi * n3[i * 3] + wj * n3[j * 3] + wk * n3[k * 3];
      pos3[o + 1] = wi * n3[i * 3 + 1] + wj * n3[j * 3 + 1] + wk * n3[k * 3 + 1];
      pos3[o + 2] = wi * n3[i * 3 + 2] + wj * n3[j * 3 + 2] + wk * n3[k * 3 + 2];
      sc[V] = useHue ? hueNow : wi * ns[i] + wj * ns[j] + wk * ns[k];
      if (useCell) {
        rgbOut[o] = cellR; rgbOut[o + 1] = cellG; rgbOut[o + 2] = cellB;
      } else if (useRGB) {
        rgbOut[o] = wi * nrgb[i * 3] + wj * nrgb[j * 3] + wk * nrgb[k * 3];
        rgbOut[o + 1] = wi * nrgb[i * 3 + 1] + wj * nrgb[j * 3 + 1] + wk * nrgb[k * 3 + 1];
        rgbOut[o + 2] = wi * nrgb[i * 3 + 2] + wj * nrgb[j * 3 + 2] + wk * nrgb[k * 3 + 2];
      }
      vId[o] = i; vId[o + 1] = j; vId[o + 2] = k; vW[o] = wi; vW[o + 1] = wj; vW[o + 2] = wk;
      return V++;
    }
    function edge(i, j) {                // where the edge i-j meets cut 1
      var t = d1[i] / (d1[i] - d1[j]);
      return vert(i, j, j, 1 - t, t, 0);
    }
    function tri(a, b, c) { var o = T * 3; idx[o] = a; idx[o + 1] = b; idx[o + 2] = c; T++; }

    // ctx from the engine; cuts = [{axis, at}] (1 or 2);
    // colour = {axis or -1 (plain), hue: bool, rgb: Float32Array [N*3] per node or null}
    function run(ctx, cuts, colour) {
      var t0 = performance.now();
      var P = ctx.P, rel = ctx.rel, com = ctx.com, ax = ctx.axes, n, f, o;
      V = 0; T = 0; polys = 0;
      var a1 = cuts[0].axis, c1 = cuts[0].at, two = cuts.length > 1;
      var a2 = two ? cuts[1].axis : 0, c2 = two ? cuts[1].at : 0;
      var lo = 0, span = 1, cax = colour.axis;
      if (cax >= 0) { var r = pack.info.range[cax]; lo = r[0]; span = (r[1] - r[0]) || 1; }
      useHue = !!colour.hue;
      nrgb = colour.rgb || null; useRGB = !!nrgb && !useHue;
      useCell = useHue && !!bf.crgb;
      for (n = 0; n < N; n++) {
        o = n * D;
        var x1 = P[o + a1] - com[a1] - c1; d1[n] = x1;
        var b = x1 >= 0 ? 1 : 0;
        if (two) { var x2 = P[o + a2] - com[a2] - c2; d2[n] = x2; if (x2 >= 0) b |= 2; }
        bits[n] = b;
        n3[n * 3] = P[o + ax[0]]; n3[n * 3 + 1] = P[o + ax[1]]; n3[n * 3 + 2] = P[o + ax[2]];
        ns[n] = cax >= 0 ? (rel[o + cax] - lo) / span : 0;
      }
      var need = two ? 3 : 1, nl, nr, i, fo;
      for (f = 0; f < nF; f++) {
        fo = f * K;
        var orB = 0, andB = 3;
        for (i = 0; i < K; i++) { var bb = bits[FV[fo + i]]; orB |= bb; andB &= bb; }
        // the facet must have nodes on both sides of every cut
        if ((orB & need) !== need || (andB & need) !== 0) continue;
        hueNow = bf.hue[f];
        if (useCell) { cellR = bf.crgb[f * 3]; cellG = bf.crgb[f * 3 + 1]; cellB = bf.crgb[f * 3 + 2]; }
        if (!two) {
          nl = 0; nr = 0;
          for (i = 0; i < K; i++) { var id = FV[fo + i]; if (bits[id] & 1) rv[nr++] = id; else lv[nl++] = id; }
          var lone, many, nm;
          if (nl === 1 || nr === 1) {
            if (nl === 1) { lone = lv[0]; many = rv; nm = nr; } else { lone = rv[0]; many = lv; nm = nl; }
            for (i = 0; i < nm; i++) q[i] = edge(lone, many[i]);
            if (nm === 3) tri(q[0], q[1], q[2]);
            else { tri(q[0], q[1], q[2]); tri(q[0], q[1], q[3]); tri(q[0], q[2], q[3]); tri(q[1], q[2], q[3]); }
          } else if (K === 4) {             // 2 | 2: quad
            q[0] = edge(lv[0], rv[0]); q[1] = edge(lv[0], rv[1]); q[2] = edge(lv[1], rv[1]); q[3] = edge(lv[1], rv[0]);
            tri(q[0], q[1], q[2]); tri(q[0], q[2], q[3]);
          } else {                          // K = 5, 2 | 3: triangular prism
            var pa, pb, tr;
            if (nl === 2) { pa = lv[0]; pb = lv[1]; tr = rv; } else { pa = rv[0]; pb = rv[1]; tr = lv; }
            q[0] = edge(pa, tr[0]); q[1] = edge(pa, tr[1]); q[2] = edge(pa, tr[2]);
            q[3] = edge(pb, tr[0]); q[4] = edge(pb, tr[1]); q[5] = edge(pb, tr[2]);
            tri(q[0], q[1], q[2]); tri(q[3], q[4], q[5]);
            tri(q[0], q[1], q[4]); tri(q[0], q[4], q[3]);
            tri(q[1], q[2], q[5]); tri(q[1], q[5], q[4]);
            tri(q[2], q[0], q[3]); tri(q[2], q[3], q[5]);
          }
          polys++;
        } else {                            // two cuts of a 4-simplex: polygon
          var nc = 0, v0 = V;
          for (var t = 0; t < 30; t += 3) {
            var ia = FV[fo + TRI5[t]], ib = FV[fo + TRI5[t + 1]], ic = FV[fo + TRI5[t + 2]];
            var ob = bits[ia] | bits[ib] | bits[ic], ab = bits[ia] & bits[ib] & bits[ic];
            if (ob !== 3 || ab !== 0) continue;
            // lambda is orthogonal to (d1 at the corners) and (d2 at the corners)
            var u0 = d1[ia], u1 = d1[ib], u2 = d1[ic], w0 = d2[ia], w1 = d2[ib], w2 = d2[ic];
            var l0 = u1 * w2 - u2 * w1, l1 = u2 * w0 - u0 * w2, l2 = u0 * w1 - u1 * w0;
            var sm = l0 + l1 + l2;
            if (Math.abs(sm) < 1e-18) continue;
            l0 /= sm; l1 /= sm; l2 /= sm;
            if (l0 < -1e-7 || l1 < -1e-7 || l2 < -1e-7 || l0 > 1 + 1e-7 || l1 > 1 + 1e-7 || l2 > 1 + 1e-7) continue;
            var vi = vert(ia, ib, ic, l0, l1, l2), dup = false;
            for (var m = 0; m < nc; m++) {
              var po = cIdx[m] * 3, pv = vi * 3;
              if (Math.abs(pos3[po] - pos3[pv]) + Math.abs(pos3[po + 1] - pos3[pv + 1]) + Math.abs(pos3[po + 2] - pos3[pv + 2]) < 1e-7) { dup = true; break; }
            }
            if (dup) { V--; continue; }
            cIdx[nc++] = vi;
          }
          if (nc < 3) { V = v0; continue; }
          // order the corners round their centroid
          var cx = 0, cy = 0, cz = 0;
          for (m = 0; m < nc; m++) { o = cIdx[m] * 3; cx += pos3[o]; cy += pos3[o + 1]; cz += pos3[o + 2]; }
          cx /= nc; cy /= nc; cz /= nc;
          o = cIdx[0] * 3;
          var ex = pos3[o] - cx, ey = pos3[o + 1] - cy, ez = pos3[o + 2] - cz;
          var nx = 0, ny = 0, nz = 0, best = -1;
          for (m = 1; m < nc; m++) {
            o = cIdx[m] * 3;
            var fx = pos3[o] - cx, fy = pos3[o + 1] - cy, fz = pos3[o + 2] - cz;
            var kx = ey * fz - ez * fy, ky = ez * fx - ex * fz, kz = ex * fy - ey * fx, kk = kx * kx + ky * ky + kz * kz;
            if (kk > best) { best = kk; nx = kx; ny = ky; nz = kz; }
          }
          if (!(best > 0)) { V = v0; continue; }
          var gx = ny * ez - nz * ey, gy = nz * ex - nx * ez, gz = nx * ey - ny * ex;   // in-plane, normal to e
          for (m = 0; m < nc; m++) {
            o = cIdx[m] * 3;
            var hx = pos3[o] - cx, hy = pos3[o + 1] - cy, hz = pos3[o + 2] - cz;
            cAng[m] = Math.atan2(hx * gx + hy * gy + hz * gz, hx * ex + hy * ey + hz * ez);
            cOrd[m] = m;
          }
          for (m = 1; m < nc; m++) {
            var cm = cOrd[m], ca = cAng[cm], z = m - 1;
            while (z >= 0 && cAng[cOrd[z]] > ca) { cOrd[z + 1] = cOrd[z]; z--; }
            cOrd[z + 1] = cm;
          }
          for (m = 1; m + 1 < nc; m++) tri(cIdx[cOrd[0]], cIdx[cOrd[m]], cIdx[cOrd[m + 1]]);
          polys++;
        }
      }
      out.positions3 = pos3.subarray(0, V * 3);
      out.scalar = sc.subarray(0, V);
      out.rgb = useRGB || useCell ? rgbOut.subarray(0, V * 3) : null;
      out.index = idx.subarray(0, T * 3);
      last.P = P; last.D = D; last.cuts = cuts.map(function (c) { return { axis: c.axis, at: c.at }; });
      for (n = 0; n < D; n++) last.com[n] = com[n];
      last.V = V; last.T = T; last.polys = polys; last.ms = performance.now() - t0;
      times[nTimes++ % 120] = last.ms;
      return out;
    }

    return {
      run: run, facets: bf, last: last,
      resetTimes: function () { nTimes = 0; },
      // for the test: every emitted vertex as node ids and weights
      dump: function () {
        return { V: last.V, T: last.T, polys: last.polys, ids: Array.from(vId.subarray(0, last.V * 3)),
                 w: Array.from(vW.subarray(0, last.V * 3)), cuts: last.cuts, com: Array.from(last.com.subarray(0, D)) };
      },
      // distance of every emitted vertex from its cut plane(s), from the engine's N-D positions
      check: function () {
        var P = last.P, devs = last.cuts.map(function () { return 0; });
        for (var v = 0; v < last.V; v++) {
          last.cuts.forEach(function (c, k) {
            var x = 0;
            for (var j = 0; j < 3; j++) x += vW[v * 3 + j] * P[vId[v * 3 + j] * D + c.axis];
            devs[k] = Math.max(devs[k], Math.abs(x - last.com[c.axis] - c.at));
          });
        }
        return { V: last.V, T: last.T, polys: last.polys, maxDev: devs, ms: last.ms,
                 recentMs: Array.from(times.subarray(0, Math.min(nTimes, 120))) };
      }
    };
  }

  // ================================================================ bodies
  // Every Explore body: LIHD_CONFIG.explore.bodies (generated from the manifest), else lihd/data/manifest_all32.json, else the creatures.
  // Facts (distance, speed, turns, cells) come from the manifest by id.
  var BODIES = [], BY_ID = {}, ALIAS = {}, manifestP = null;

  function packId(p) { var m = /([^\/]+)\.json$/.exec(p || ''); return m ? m[1] : ''; }
  function loadManifest() {
    if (!manifestP) {
      manifestP = (window.fetch ? fetch(MANIFEST).then(function (r) { return r.ok ? r.json() : null; }) : Promise.resolve(null))
        .catch(function () { return null; })
        .then(function (m) { return Array.isArray(m) ? m : (m && Array.isArray(m.bodies) ? m.bodies : null); });
    }
    return manifestP;
  }
  function setBodies(manifest) {
    var mf = {};
    (manifest || []).forEach(function (m) { mf[m.id] = m; });
    var src = (C.explore && Array.isArray(C.explore.bodies) && C.explore.bodies.length) ? C.explore.bodies : null;
    if (!src && manifest) src = manifest;
    if (!src) {
      src = Object.keys(C.creatures || {}).map(function (k) {
        var c = C.creatures[k], pid = packId(c.pack), sm = /_s(\d+)$/.exec(pid);
        return { id: pid || k, dim: c.dim, seed: sm ? +sm[1] : null, campaign: /pen/.test(pid) ? 'pen' : 'main',
                 gait: /ralker/.test(pid) ? 'ralker' : 'walker', pack: c.pack, view: c.view, caption: c.caption };
      });
    }
    BODIES = []; BY_ID = {}; ALIAS = {};
    src.forEach(function (o) {
      if (!o || !o.id || BY_ID[o.id]) return;
      var m = mf[o.id] || {};
      var pack = o.pack || m.pack || ('lihd/data/' + o.id + '.json');
      if (!/\//.test(pack)) pack = 'lihd/data/' + pack;
      var b = {
        id: o.id, dim: +(o.dim || m.dim), seed: o.seed != null ? o.seed : m.seed,
        campaign: (o.campaign || m.campaign) === 'pen' ? 'pen' : 'main',
        gait: (o.gait || m.gait) === 'ralker' ? 'ralker' : 'walker',
        pack: pack, view: o.view || null, caption: o.caption || '',
        facts: { distance: num(o.distance_m, m.distance_m), speed: num(o.speed_ms, m.speed_ms),
                 rel: num(o.rel_speed, m.rel_speed), turns: num(o.turns, m.turns), cells: num(o.cells, m.cells) }
      };
      if (!(b.dim >= 2 && b.dim <= 5)) return;
      BODIES.push(b); BY_ID[b.id] = b;
    });
    // the public tabs' ids (#explore/4d_ralker) keep working: alias by pack file
    Object.keys(C.creatures || {}).forEach(function (k) {
      var pid = packId(C.creatures[k].pack);
      if (BY_ID[pid] && !BY_ID[k]) ALIAS[k] = pid;
    });
  }
  function num(a, b) { var v = a != null ? a : b; return v == null || v === '' || isNaN(+v) ? null : +v; }
  function resolve(id) { return id && (BY_ID[id] ? id : (ALIAS[id] && BY_ID[ALIAS[id]] ? ALIAS[id] : null)); }
  function dims() { var s = {}; BODIES.forEach(function (b) { s[b.dim] = 1; }); return [2, 3, 4, 5].filter(function (d) { return s[d]; }); }
  function ofDim(D, camp) { return BODIES.filter(function (b) { return b.dim === D && (!camp || b.campaign === camp); }); }
  function defaultBody() {
    var want = (C.explore && C.explore.initial) || '4d_ralker_s7';
    if (resolve(want)) return resolve(want);
    var four = ofDim(4, 'main');
    return four.length ? four[0].id : (BODIES[0] && BODIES[0].id);
  }

  // ================================================================ UI
  var C = null, root = null, viewer = null, slicer = null, st = null;
  var lastChosen = null, lastByDim = {}, raf = 0, rafTs = 0, ui = {}, offs = [], globalOffs = [];
  var geomFn = null;

  function el(tag, cls, parent, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    if (parent) parent.appendChild(e);
    return e;
  }
  // text with every "ralker" in italics
  function richText(parent, s) {
    String(s).split(/(ralkers?)/).forEach(function (part, i) {
      if (!part) return;
      if (i % 2) el('em', '', parent, part); else parent.appendChild(document.createTextNode(part));
    });
    return parent;
  }
  function clone(o) { return JSON.parse(JSON.stringify(o)); }
  function fmtAt(x) { return (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(2); }
  function fmtR(x) { return (x < 0 ? '−' : '') + Math.abs(x).toFixed(2); }
  function fmt(x, d) { return x == null ? '' : (+x).toFixed(d); }

  function ensureCSS() {
    if (document.getElementById('lihd-explore-css')) return;
    var l = document.createElement('link');
    l.id = 'lihd-explore-css'; l.rel = 'stylesheet'; l.href = 'lihd/assets/css/lihd-explore.css';
    document.head.appendChild(l);
  }

  // a segmented control: items [{key, label, sub}] -> {el, btns}
  function seg(parent, items, onPick, extraCls, name) {
    var box = el('div', 'lx-seg' + (extraCls ? ' ' + extraCls : ''), parent);
    if (name) box.dataset.ctl = name;
    box.setAttribute('role', 'group');
    var btns = items.map(function (it, i) {
      var b = el('button', 'lx-b', box);
      b.type = 'button';
      var t = el('span', 'lx-bt', b, it.label);
      if (it.sub != null) { b.classList.add('lx-two'); b._s = el('span', 'lx-sub', b, it.sub); }
      b.addEventListener('click', function () { if (!b.disabled) onPick(b.dataset.key, i); });
      b.dataset.key = it.key; b._t = t;
      return b;
    });
    return { el: box, btns: btns };
  }
  function setSeg(s, activeKey, enabled) {
    s.btns.forEach(function (b, i) {
      var on = enabled ? enabled(b.dataset.key, i) : true;
      b.disabled = !on;
      var act = on && String(b.dataset.key) === String(activeKey);
      b.classList.toggle('lx-on', act);
      b.setAttribute('aria-pressed', act ? 'true' : 'false');
    });
  }
  function row(parent, label, name) {
    var r = el('div', 'lx-row', parent);
    if (name) r.dataset.row = name;
    var lab = el('div', 'lx-lab', r, label);
    var ctl = el('div', 'lx-ctl', r);
    ctl._row = r; ctl._lab = lab;
    return ctl;
  }
  function showRow(ctl, on) { ctl._row.hidden = !on; }
  function slider(parent, min, max, step, onInput, cls) {
    var w = el('label', 'lx-range' + (cls ? ' ' + cls : ''), parent);
    var lab = el('span', 'lx-rl', w, '');
    var r = el('input', '', w);
    r.type = 'range'; r.min = min; r.max = max; r.step = step;
    var val = el('span', 'lx-rv', w, '');
    r.addEventListener('input', function () { onInput(+r.value); });
    // touch screens: a native range jumps to the finger on touchstart, so a page
    // scroll that starts on a slider would move it. There the slider takes only
    // sideways drags and taps; vertical swipes scroll the page (touch-action pan-y).
    if (window.matchMedia && window.matchMedia('(pointer: coarse)').matches) {
      r.style.pointerEvents = 'none';
      w.classList.add('lx-touch');
      var sx = null, sy = 0, moved = false;
      var setX = function (x) {
        var b = r.getBoundingClientRect(), lo = +r.min, hi = +r.max, stp = +r.step || 0.01;
        var f = Math.max(0, Math.min(1, (x - b.left) / (b.width || 1)));
        r.value = Math.round((lo + f * (hi - lo)) / stp) * stp;
        onInput(+r.value);
      };
      w.addEventListener('pointerdown', function (e) { if (r.disabled) return; sx = e.clientX; sy = e.clientY; moved = false; });
      w.addEventListener('pointermove', function (e) {
        if (sx === null) return;
        var dx = Math.abs(e.clientX - sx), dy = Math.abs(e.clientY - sy);
        if (!moved && dx > 6 && dx > dy) moved = true;
        if (moved) setX(e.clientX);
      });
      w.addEventListener('pointerup', function (e) {
        if (sx !== null && !moved && Math.hypot(e.clientX - sx, e.clientY - sy) < 8) setX(e.clientX);
        sx = null;
      });
      w.addEventListener('pointercancel', function () { sx = null; });
      w.addEventListener('click', function (e) { e.preventDefault(); });   // a label click would focus the range
    }
    return { wrap: w, input: r, lab: lab, val: val };
  }
  // one or two letter groups (x y z w v) picking axes; picking the other group's letter swaps them
  function letterPair(parent, name, onPick, joinWord) {
    var g = [0, 1].map(function (k) {
      var s = seg(parent, LETTERS.map(function (L, i) { return { key: i, label: L, sub: '' }; }),
                  function (key) { onPick(k, +key); }, 'lx-letters', name + k);
      if (k === 0) s.join = el('span', 'lx-and', parent, joinWord || 'and');
      return s;
    });
    return g;
  }

  // ---------------------------------------------------------------- build
  function build() {
    root = el('div', 'lx-root', null);

    // ---- picker: dimension, then the seeds of that dimension in two short rows
    ui.pick = el('div', 'lx-pick', root);
    ui.dims = el('div', 'lx-dims', ui.pick);
    ui.dims.setAttribute('role', 'group'); ui.dims.setAttribute('aria-label', 'Dimension');
    ui.seeds = el('div', 'lx-seeds', ui.pick);
    ui.facts = el('p', 'lx-facts', ui.pick);
    ui.facts.setAttribute('aria-live', 'polite');

    ui.main = el('div', 'lx-main', root);
    ui.stage = el('div', 'lihd-stage lx-stage', ui.main);
    ui.status = el('div', 'lihd-status', ui.stage, 'Loading');
    ui.what = el('div', 'lx-what', ui.stage);
    ui.miss = el('div', 'lx-miss', ui.stage, 'The cut misses the body here; move the slider towards 0');
    ui.miss.hidden = true;
    ui.legend = el('div', 'lx-legend', ui.stage);
    ui.legWheel = el('canvas', 'lx-legwheel', ui.legend);
    ui.legBar = el('span', 'lx-legbar', ui.legend);
    ui.legText = el('span', 'lx-legtext', ui.legend);
    ui.hint = el('p', 'lx-hint', ui.main, 'Drag to turn the camera, wheel or pinch to zoom');

    var bar = el('div', 'lx-bar', ui.main);
    var colA = el('div', 'lx-col', bar), colB = el('div', 'lx-col', bar);

    // View: drop axes (projection) or a true cross-section
    ui.mode = row(colA, 'View', 'mode');
    ui.modeSeg = seg(ui.mode, [{ key: 'drop', label: 'drop axes' }, { key: 'cut', label: 'cross-section' }],
                     function (k) { pickMode(k); }, 'lx-mode', 'mode');
    ui.modeNote = el('span', 'lx-note', ui.mode, '');

    // which axes are dropped / cut across
    ui.axes = row(colA, 'Drop', 'axes');
    ui.axSeg = letterPair(ui.axes, 'drop', function (g, k) { pickAxis(g, k); });
    ui.axNote = el('span', 'lx-note', ui.axes, '');

    // where to cut (cross-section only)
    ui.cutRow = row(colA, 'Cut at', 'cut');
    ui.cutS = [0, 1].map(function (slot) {
      var s = slider(ui.cutRow, -1, 1, 0.01, function (v) { st.cutAt[slot] = v; st.cutSlot = slot; stopCutSweep(); cutChanged(); }, 'lx-cutr');
      s.input.dataset.ctl = 'cutpos' + slot; return s;
    });
    ui.cutSweep = seg(ui.cutRow, [{ key: 'sweep', label: 'sweep' }], function () { toggleCutSweep(); }, '', 'cutsweep');

    // Colour
    ui.colRow = row(colA, 'Colour', 'colour');
    ui.colour = seg(ui.colRow, [{ key: 'plain', label: 'plain' }, { key: 'axis', label: 'hidden axis' },
                                { key: 'height', label: 'height' }, { key: 'cell', label: 'cell' }, { key: 'wheel', label: 'wheel' }],
                    function (k) { pickColour(k); }, '', 'colour');
    ui.colourAxis = seg(ui.colRow, [{ key: 0, label: '–' }, { key: 1, label: '–' }],
                        function (k) { pickColourAxis(+k); }, 'lx-letters', 'colouraxis');
    ui.wheelBox = el('div', 'lx-wheelbox', ui.colRow);
    el('span', 'lx-and', ui.wheelBox, 'wheel plane');
    ui.wheelSeg = seg(ui.wheelBox, LETTERS.map(function (L, i) { return { key: i, label: L }; }),
                      function (k) { pickWheel(+k); }, 'lx-letters', 'wheel');

    // Turn through a hidden axis (4D and 5D)
    ui.more = el('button', 'lx-more', bar, 'more options');
    ui.more.type = 'button'; ui.more.setAttribute('aria-expanded', 'false');
    ui.more.addEventListener('click', function () {
      var open = !root.classList.contains('lx-more-open');
      root.classList.toggle('lx-more-open', open);
      ui.more.setAttribute('aria-expanded', open ? 'true' : 'false');
      ui.more.textContent = open ? 'fewer options' : 'more options';
    });
    ui.turnRow = row(colB, 'Turn', 'turn');
    ui.turnRow._row.classList.add('lx-extra');
    ui.plane = seg(ui.turnRow, [0, 1, 2, 3, 4, 5].map(function (i) { return { key: i, label: '–' }; }),
                   function (k) { pickPlane(+k); }, 'lx-letters lx-planes', 'plane');
    ui.turn = slider(ui.turnRow, -180, 180, 1, function (v) { st.sweepTurn = false; setView({ turn: { angle: v } }); redraw(); refreshTurn(); }, 'lx-turnr');
    ui.turn.input.dataset.ctl = 'turn';
    ui.sweep = seg(ui.turnRow, [{ key: 'sweep', label: 'sweep' }], function () { st.sweepTurn = !st.sweepTurn; loop(); refreshTurn(); }, '', 'sweep');

    // Surface
    ui.surfRow = row(colB, 'Surface', 'surface');
    ui.surfRow._row.classList.add('lx-extra');
    ui.surface = seg(ui.surfRow, [{ key: 'solid', label: 'solid' }, { key: 'see-through', label: 'see-through' },
                                  { key: 'struts', label: 'struts' }], function (k) { setView({ surface: k }); refresh(); }, '', 'surface');

    // Playback
    var c6 = row(colB, 'Play', 'play');
    ui.play = seg(c6, [{ key: 'play', label: 'pause' }], function () {
      if (!viewer) return; if (viewer.playing) viewer.pause(); else viewer.play();
    }, 'lx-playseg', 'play');
    ui.scrub = slider(c6, 0, 10, 0.01, function (v) { if (viewer) viewer.seek(v); }, 'lx-scrub');
    ui.scrub.input.dataset.ctl = 'scrub';
    ui.speed = seg(c6, [{ key: '0.25', label: '¼' }, { key: '0.5', label: '½' }, { key: '1', label: '1' }],
                   function (k) { setView({ speed: +k }); refresh(); }, '', 'speed');

    // Camera and defaults
    var c7 = row(colB, 'Reset', 'views');
    c7._row.classList.add('lx-extra');
    ui.views = seg(c7, [{ key: 'cam', label: 'camera' }, { key: 'def', label: 'everything' }],
                   function (k) { if (k === 'cam') { if (viewer) viewer.resetCamera(); } else openDefault(); }, '', 'views');
    if (C.flags && C.flags.edit && C.flags.edit !== '0') {
      ui.copy = seg(c7, [{ key: 'copy', label: 'copy this view' }], function () { copyView(); }, '', 'copy');
      ui.copyBox = el('textarea', 'lx-copybox', colB);
      ui.copyBox.readOnly = true; ui.copyBox.rows = 9; ui.copyBox.hidden = true;
      ui.copyBox.setAttribute('aria-label', 'View block for site.config.js');
    }
    return root;
  }

  function buildPicker() {
    ui.dims.textContent = ''; ui.dimBtn = {};
    dims().forEach(function (D) {
      var b = el('button', 'lx-dim', ui.dims, D + 'D');
      b.type = 'button'; b.dataset.dim = D;
      b.style.setProperty('--dim-colour', (window.LIHD && LIHD.DIM_COLOURS && LIHD.DIM_COLOURS[D]) || '#191A1B');
      b.addEventListener('click', function () { pickDim(D); });
      ui.dimBtn[D] = b;
    });
  }
  // the seed rows of one dimension (rebuilt when the dimension changes)
  function buildSeeds(D) {
    ui.seeds.textContent = ''; ui.seedBtn = {};
    [['main', 'main'], ['pen', 'rolling penalised']].forEach(function (cp) {
      var list = ofDim(D, cp[0]);
      if (!list.length) return;
      var r = el('div', 'lx-srow', ui.seeds);
      el('span', 'lx-slab', r, cp[1]);
      var box = el('div', 'lx-sbtns', r);
      box.setAttribute('role', 'group'); box.setAttribute('aria-label', cp[1] + ' seeds');
      list.forEach(function (b) {
        var btn = el('button', 'lx-seed', box);
        btn.type = 'button'; btn.dataset.id = b.id;
        el('span', 'lx-bt', btn, b.seed != null ? String(b.seed) : b.id);
        if (b.gait === 'ralker') el('em', '', el('span', 'lx-sub', btn), 'ralker');
        btn.title = 'seed ' + b.seed + (b.gait === 'ralker' ? ', ralker' : '');
        btn.addEventListener('click', function () { choose(b.id); });
        ui.seedBtn[b.id] = btn;
      });
    });
    ui.seedDim = D;
  }
  function refreshPicker() {
    var b = st && st.b;
    Object.keys(ui.dimBtn || {}).forEach(function (D) {
      var on = !!b && +D === b.dim;
      ui.dimBtn[D].classList.toggle('lx-on', on);
      ui.dimBtn[D].setAttribute('aria-pressed', on ? 'true' : 'false');
    });
    if (!b) return;
    if (ui.seedDim !== b.dim) buildSeeds(b.dim);
    Object.keys(ui.seedBtn).forEach(function (id) {
      var on = id === b.id;
      ui.seedBtn[id].classList.toggle('lx-on', on);
      ui.seedBtn[id].setAttribute('aria-pressed', on ? 'true' : 'false');
    });
    // one line of facts about the body on screen
    var f = b.facts, p = ui.facts;
    p.textContent = '';
    p.style.setProperty('--dim-colour', (LIHD.DIM_COLOURS && LIHD.DIM_COLOURS[b.dim]) || '#191A1B');
    var head = el('span', 'lx-fhead', p);
    head.appendChild(document.createTextNode(b.dim + 'D ' + (b.campaign === 'pen' ? 'rolling penalised' : 'main') + ', seed ' + b.seed + ', '));
    if (b.gait === 'ralker') el('em', '', head, 'ralker'); else head.appendChild(document.createTextNode('walker'));
    var bits = [];
    if (f.distance != null) bits.push(fmt(f.distance, 1) + ' m in 10 s');
    if (f.rel != null) bits.push(fmt(f.rel, 2) + ' body lengths per second');
    if (f.turns != null && b.dim > 2) bits.push(fmt(f.turns, f.turns < 1 ? 2 : 1) + ' turns');
    if (f.cells != null) bits.push(f.cells + ' cells');
    if (bits.length) p.appendChild(document.createTextNode(' · ' + bits.join(' · ')));
    else if (b.caption) richText(p, ' · ' + b.caption);
  }

  // ---------------------------------------------------------------- state
  // st = { id, b, D, view, mode 'drop' | 'cut', hidden [axes not drawn], cut3 (3D cut axis),
  //        cutAt [m from the centre of mass, per cut], cutSlot (the cut that sweeps),
  //        sweepTurn, sweepCut, cutDir }
  function hiddenAxes(view, D) {
    var a = view.axes || defAxes(D), h = [];
    for (var k = 0; k < D; k++) if (a.indexOf(k) < 0) h.push(k);
    return h;
  }
  function defAxes(D) { return D === 2 ? [0, -1, 1] : (D === 3 ? [0, 1, 2] : [0, D - 2, D - 1]); }
  function cutAxes() {
    if (!st || st.mode !== 'cut') return [];
    return st.D === 3 ? [st.cut3] : (st.D >= 4 ? st.hidden.slice() : []);
  }
  // with no live viewer (while a body is being opened) the change goes into st.view only
  function setView(p) {
    if (viewer) { viewer.setView(p); if (st) st.view = viewer.getView(); return; }
    if (!st) return;
    Object.keys(p).forEach(function (k) {
      var v = p[k];
      if (v && typeof v === 'object' && !Array.isArray(v) && k !== 'colour' && st.view[k] && typeof st.view[k] === 'object') {
        Object.keys(v).forEach(function (j) { st.view[k][j] = v[j]; });
      } else st.view[k] = clone(v);
    });
  }
  function planes() {          // (drawn, hidden) pairs, sorted pairs
    var out = [], h = st.hidden, a = st.view.axes.filter(function (k) { return k >= 0; });
    h.forEach(function (hh) { a.slice().sort(function (x, y) { return x - y; }).forEach(function (d) {
      out.push(d < hh ? [d, hh] : [hh, d]); }); });
    return out;
  }
  // the default wheel plane: in drop mode the hidden axes first; then the side
  // axes, travel, up; never an axis that is cut (it is constant on the section)
  function defaultWheel() {
    var D = st.D;
    if (D === 2) return [0, 1];
    var avoid = cutAxes(), out = [];
    var order = (st.mode === 'drop' ? st.hidden.slice() : []);
    for (var k = 1; k < D - 1; k++) order.push(k);
    order.push(0, D - 1);
    order.forEach(function (k) { if (out.length < 2 && avoid.indexOf(k) < 0 && out.indexOf(k) < 0) out.push(k); });
    return out.sort(function (a, b) { return a - b; });
  }
  function wheelAxes() {
    var col = st.view.colour || {}, w = col.axes;
    return Array.isArray(w) && w.length === 2 && w[0] !== w[1] && w[0] < st.D && w[1] < st.D ? w.slice() : defaultWheel();
  }

  // the body's config view over per-dimension defaults over the engine defaults
  function fullView(b) {
    var D = b.dim;
    var base = clone(LIHD.DEFAULT_VIEW || {});
    var dv = D === 2 ? { axes: [0, -1, 1], colour: { by: 'plain' }, camera: { az: 0, el: 4, dist: 3.2 }, turn: { plane: [0, 1], angle: 0 } }
           : D === 3 ? { axes: [0, 1, 2], colour: { by: 'plain' }, camera: { az: 28, el: 16, dist: 3.2 }, turn: { plane: [0, 1], angle: 0 } }
           : D === 4 ? { axes: [0, 2, 3], colour: { by: 'axis', axis: 1 }, camera: { az: 28, el: 16, dist: 3.2 }, turn: { plane: [1, 2], angle: 0 } }
           : { axes: [0, 3, 4], colour: { by: 'axis', axis: 2 }, camera: { az: 28, el: 16, dist: 3.6 }, turn: { plane: [1, 3], angle: 0 } };
    [dv, clone(b.view || {})].forEach(function (src) { Object.keys(src).forEach(function (k) { base[k] = src[k]; }); });
    if (!base.colour || !base.colour.by) base.colour = { by: 'plain' };
    if (!base.axes) base.axes = defAxes(D);
    return base;
  }

  function choose(id) {
    if (!C || !root) return;
    id = resolve(id);
    if (!id) return;
    // the chosen body goes in the address (#explore/<id>) so a reload or a shared
    // link reopens it; replaceState, as the shell does for tabs
    if ((!window.LIHD_SHELL || LIHD_SHELL.current() === 'explore') && location.hash !== '#explore/' + id) {
      try { history.replaceState(null, '', location.pathname + location.search + '#explore/' + id); } catch (e) {}
    }
    if (st && st.id === id && viewer) return;
    lastChosen = id;
    lastByDim[BY_ID[id].dim] = id;
    open(id, fullView(BY_ID[id]));
  }
  function pickDim(D) {
    if (st && st.D === D) return;
    var list = ofDim(D, 'main').concat(ofDim(D, 'pen'));
    choose(lastByDim[D] && BY_ID[lastByDim[D]] ? lastByDim[D] : (list[0] && list[0].id));
  }
  function openDefault() { if (st) open(st.id, fullView(st.b), true); }

  function open(id, view, sameBody) {
    stopAllSweeps();
    var b = BY_ID[id], D = b.dim, prev = st;
    if (!sameBody && prev && prev.view && prev.view.colour) {
      var pby = prev.view.colour.by;
      if (pby === 'plain' || pby === 'height' || pby === 'cell' || (pby === 'wheel' && D === prev.D)) view.colour = clone(prev.view.colour);
      else if (pby === 'wheel') view.colour = { by: 'wheel' };
    }
    if (!view.axes) view.axes = defAxes(D);
    var hidden = hiddenAxes(view, D);
    var mode = 'drop', cut3 = 1, cutAt = [0, 0];
    // a view with a slice opens as a cross-section
    var sl = Array.isArray(view.slice) ? view.slice : [];
    if (sl.length && D >= 3) {
      mode = 'cut';
      if (D === 3) { cut3 = Math.max(0, Math.min(2, sl[0].axis | 0)); cutAt[0] = +sl[0].at || 0; }
      else sl.forEach(function (s) { var k = hidden.indexOf(s.axis); if (k >= 0) cutAt[k] = +s.at || 0; });
    }
    if (!sameBody && !sl.length && prev && prev.mode === 'cut' && D >= 3) { mode = 'cut'; if (prev.D === 3) cut3 = prev.cut3; }
    st = { id: id, b: b, D: D, view: view, hidden: hidden, mode: mode, cut3: cut3, cutAt: cutAt,
           cutSlot: 0, sweepTurn: false, sweepCut: false, cutDir: 1 };
    var live = viewer;
    viewer = null;                       // fix the view before the new viewer is made
    fixColour();
    if (mode === 'cut' && D === 3) faceCut();
    viewer = live;
    view = st.view;
    if (sameBody && viewer) {
      viewer.setView(view);
      if (view.start != null) viewer.seek(view.start);
      viewer.resetCamera();
      st.view = viewer.getView();
      applyCut(); refresh();
      return;
    }
    if (viewer) { viewer.destroy(); viewer = null; }
    offs.forEach(function (f) { f(); }); offs = [];
    slicer = null; geomFn = null;
    root.classList.add('lx-picked');
    root.dataset.dim = D;
    ui.status.textContent = 'Loading';
    var v = LIHD.createViewer(ui.stage, { pack: b.pack, view: view, controls: 'min' });
    viewer = v;
    offs.push(v.on('play', function () { refreshPlay(); }));
    offs.push(v.on('pause', function () { refreshPlay(); }));
    offs.push(v.on('frame', function (t) {
      if (document.activeElement !== ui.scrub.input) ui.scrub.input.value = t.toFixed(2);
      ui.scrub.val.textContent = t.toFixed(1) + ' s';
      refreshMiss();
    }));
    offs.push(v.on('view', function (vw) { if (st && viewer === v) st.view = vw; }));
    refresh();
    v.ready.then(function () {
      if (viewer !== v) return;
      ui.status.textContent = '';
      ui.scrub.input.max = v.duration.toFixed(2);
      applyCut(); refresh();
    }, function (err) {
      if (viewer !== v) return;
      ui.status.textContent = /WebGL/.test(String(err)) ? 'This view needs WebGL 2' : 'Could not load this body';
      console.warn(err);
    });
  }
  function getSlicer() {
    if (!slicer && viewer && viewer.pack && st.D >= 3) slicer = createSlicer(viewer.pack);
    return slicer;
  }

  // ---------------------------------------------------------------- actions
  function pickMode(k) {
    if (!st || st.D < 3 || k === st.mode) return;
    st.mode = k;
    if (k === 'drop') stopCutSweep();
    if (st.D === 3) { if (k === 'cut') faceCut(); else setView({ camera: clone(fullView(st.b).camera) }); }
    fixColour();
    applyCut(); refresh();
  }
  // g = which group (0, 1), k = axis letter
  function pickAxis(g, k) {
    var D = st.D;
    if (k >= D) return;
    if (D === 3) { if (st.mode === 'cut' && k !== st.cut3) { st.cut3 = k; st.cutAt[0] = 0; faceCut(); } fixColour(); applyCut(); refresh(); return; }
    var h = st.hidden.slice();
    if (g >= h.length) return;
    var other = h[1 - g];
    if (k === other) h[1 - g] = h[g];          // picking the other group's letter swaps them
    h[g] = k;
    var axes = [];
    for (var a = 0; a < D; a++) if (h.indexOf(a) < 0) axes.push(a);
    // keep the up axis last (vertical on screen) when it is drawn
    var oldHidden = st.hidden;
    st.hidden = h;
    [0, 1].forEach(function (s) { if (h[s] !== oldHidden[s]) st.cutAt[s] = 0; });
    var p = { axes: axes };
    st.view.axes = axes;
    var tp = (st.view.turn && st.view.turn.plane) || [0, 1];
    var ok = planes().some(function (pl) { return pl[0] === tp[0] && pl[1] === tp[1]; });
    if (!ok && planes().length) p.turn = { plane: planes()[0], angle: 0 };
    setView(p);
    fixColour();
    applyCut(); refresh();
  }
  // 3D cross-section: look square at the plane of the cut (a flat 2D section
  // seen edge-on says little); back to the body's own camera for the whole body
  function faceCut() {
    var cam = st.cut3 === 0 ? { az: 90, el: 12 } : (st.cut3 === 1 ? { az: 0, el: 12 } : { az: 0, el: 70 });
    setView({ camera: cam });
  }
  // keep the colour meaningful after a change of mode or axes:
  // 'hidden axis' must be a hidden, uncut axis; the wheel must avoid cut axes
  function fixColour() {
    var col = st.view.colour || { by: 'plain' }, cut = cutAxes();
    if (col.by === 'axis') {
      var free = st.hidden.filter(function (a) { return cut.indexOf(a) < 0; });
      if (!free.length) setView({ colour: { by: 'wheel', axes: defaultWheel() } });
      else if (free.indexOf(col.axis) < 0) setView({ colour: { by: 'axis', axis: free[0] } });
    } else if (col.by === 'wheel') {
      var w = wheelAxes();
      if (cut.indexOf(w[0]) >= 0 || cut.indexOf(w[1]) >= 0) w = defaultWheel();
      setView({ colour: { by: 'wheel', axes: w } });
    }
  }
  function pickColour(k) {
    var p = { by: k };
    if (k === 'axis') {
      var cut = cutAxes(), free = st.hidden.filter(function (a) { return cut.indexOf(a) < 0; });
      var a = st.view.colour && st.view.colour.axis;
      p.axis = free.indexOf(a) >= 0 ? a : free[0];
    }
    if (k === 'wheel') p.axes = wheelAxes();
    setView({ colour: p }); applyCut(); refresh();
  }
  function pickColourAxis(slot) {
    if (slot >= st.hidden.length) return;
    setView({ colour: { by: 'axis', axis: st.hidden[slot] } }); applyCut(); refresh();
  }
  // two letters are lit; tapping a third replaces the one picked longer ago
  function pickWheel(k) {
    if (k >= st.D) return;
    var w = wheelAxes();
    if (w.indexOf(k) >= 0) return;
    var keep = st.wheelLast != null && w.indexOf(st.wheelLast) >= 0 ? st.wheelLast : w[1];
    w = [keep, k].sort(function (a, b) { return a - b; });
    st.wheelLast = k;
    setView({ colour: { by: 'wheel', axes: w } }); applyCut(); refresh();
  }
  function cutChanged() { redraw(); refreshCut(); refreshWhat(); }
  function pickPlane(i) {
    var pl = planes()[i];
    if (!pl) return;
    setView({ turn: { plane: pl } }); redraw(); refreshTurn();
  }

  // one animation loop for the two sweeps (turn angle, cut position)
  function loop() {
    if (raf || !st || !(st.sweepTurn || st.sweepCut)) return;
    rafTs = 0;
    var step = function (ts) {
      raf = 0;
      if (!viewer || !st || !(st.sweepTurn || st.sweepCut)) return;
      var dt = rafTs ? Math.min(0.1, (ts - rafTs) / 1000) : 0;
      rafTs = ts;
      if (st.sweepTurn && st.D >= 4) {
        var a = ((st.view.turn && st.view.turn.angle) || 0) + dt * SWEEP_DEG_PER_S;
        if (a > 180) a -= 360;
        viewer.setView({ turn: { angle: a } });
        st.view = viewer.getView();
        ui.turn.input.value = Math.round(a); ui.turn.val.textContent = Math.round(a) + '°';
      }
      if (st.sweepCut && st.mode === 'cut') {
        var s = st.cutSlot, inp = ui.cutS[s].input, lo = +inp.min, hi = +inp.max;
        var x = st.cutAt[s] + st.cutDir * dt * (hi - lo) / CUT_SWEEP_S;
        if (x > hi) { x = hi; st.cutDir = -1; }
        if (x < lo) { x = lo; st.cutDir = 1; }
        st.cutAt[s] = x;
        redraw(); refreshCut(); refreshWhat();
      } else if (st.sweepTurn) redraw();
      raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
  }
  function toggleCutSweep() { st.sweepCut = !st.sweepCut; loop(); refreshCut(); }
  function stopCutSweep() { if (st) st.sweepCut = false; }
  function stopAllSweeps() {
    if (raf) cancelAnimationFrame(raf);
    raf = 0;
    if (st) { st.sweepTurn = false; st.sweepCut = false; }
  }

  // per-node wheel colours for the section (the engine's own colours when it
  // passes them in ctx.nodeRGB; otherwise LIHD.wheelRGB on the same coordinates)
  var wheelBuf = null;
  function nodeWheel(ctx, w) {
    if (ctx.nodeRGB && ctx.nodeRGB.length === ctx.N * 3) return ctx.nodeRGB;
    if (!(window.LIHD && LIHD.wheelRGB)) return null;
    var N = ctx.N, D = ctx.D, rel = ctx.rel, pk = ctx.pack, up = pk.up;
    if (!wheelBuf || wheelBuf.length !== N * 3) wheelBuf = new Float32Array(N * 3);
    // every axis but up is relative to the centre of mass in ctx.rel; up is absolute
    var sc = [w[0], w[1]].map(function (a) {
      var r = pk.info.range[a];
      if (a === up) return { a: a, c: ctx.com[up], s: (r[1] - r[0]) / 2 || 1 };
      return { a: a, c: 0, s: Math.max(Math.abs(r[0]), Math.abs(r[1])) || 1 };
    });
    for (var n = 0; n < N; n++) {
      var u = (rel[n * D + sc[0].a] - sc[0].c) / sc[0].s, v = (rel[n * D + sc[1].a] - sc[1].c) / sc[1].s;
      var rgb = LIHD.wheelRGB(u, v);
      wheelBuf[n * 3] = rgb[0]; wheelBuf[n * 3 + 1] = rgb[1]; wheelBuf[n * 3 + 2] = rgb[2];
    }
    return wheelBuf;
  }
  function activeCuts() {
    return cutAxes().map(function (a, s) { return { axis: a, at: st.cutAt[s] }; });
  }
  function applyCut() {
    if (!viewer) return;
    if (!activeCuts().length || !viewer.pack) { geomFn = null; viewer.setGeometrySource(null); return; }
    var sl = getSlicer();
    if (!sl) { geomFn = null; viewer.setGeometrySource(null); return; }
    geomFn = function (ctx) {
      if (!st) return null;
      var cuts = activeCuts();
      if (!cuts.length) return null;
      var col = st.view.colour || {}, by = col.by || 'plain';
      var cax = by === 'axis' ? Math.max(0, Math.min(st.D - 1, col.axis | 0)) : (by === 'height' ? ctx.up : -1);
      // the engine's per-node colours (ctx.nodeRGB) whenever it gives them, so
      // the section matches the projection exactly; 'cell' colours per simplex
      var rgb = by === 'cell' ? null
              : (ctx.nodeRGB && ctx.nodeRGB.length === ctx.N * 3 ? ctx.nodeRGB : (by === 'wheel' ? nodeWheel(ctx, wheelAxes()) : null));
      return sl.run(ctx, cuts, { axis: cax, hue: by === 'cell', rgb: rgb });
    };
    viewer.setGeometrySource(geomFn);
  }
  // ask the engine for a new frame (when paused) without changing anything else
  function redraw() { if (viewer) viewer.setGeometrySource(geomFn); }

  // ---------------------------------------------------------------- refresh
  function refresh() {
    if (!st) return;
    refreshPicker();
    var D = st.D, h = st.hidden, v = st.view, up = D - 1, cutMode = st.mode === 'cut';
    root.classList.toggle('lx-cutmode', cutMode);
    // View: drop axes | cross-section (not in 2D: nothing is hidden)
    showRow(ui.mode, D >= 3);
    ui.modeSeg.btns[0]._t.textContent = D === 3 ? 'whole body' : 'drop axes';
    setSeg(ui.modeSeg, st.mode);
    ui.modeNote.textContent = '';
    // axes row
    var showAxes = D >= 4 || (D === 3 && cutMode);
    showRow(ui.axes, showAxes);
    ui.axes._lab.textContent = cutMode ? 'Cut across' : 'Drop';
    var picked = D === 3 ? [st.cut3] : h;
    ui.axSeg.forEach(function (s, g) {
      s.btns.forEach(function (b, k) {
        b._t.textContent = LETTERS[k];
        b._s.textContent = k === 0 ? 'travel' : (k === up ? 'up' : '');
        b.title = (cutMode ? 'cut across ' : 'drop ') + LETTERS[k] + (k === 0 ? ' (travel)' : (k === up ? ' (up)' : ''));
      });
      setSeg(s, g < picked.length ? picked[g] : -1, function (k) { return g < picked.length && +k < D; });
      s.btns.forEach(function (b, k) { b.hidden = k >= D; });
      s.el.hidden = g >= picked.length;
      if (s.join) s.join.hidden = picked.length < 2;
    });
    var drawn = (v.axes || []).filter(function (k) { return k >= 0; }).map(function (k) { return LETTERS[k]; });
    ui.axNote.textContent = D >= 4 && h.indexOf(up) >= 0 ? 'no up axis in view' : '';
    // colour
    var col = v.colour || { by: 'plain' }, cut = cutAxes();
    var free = h.filter(function (a) { return cut.indexOf(a) < 0; });
    setSeg(ui.colour, col.by || 'plain', function (k) { return k !== 'axis' || free.length > 0; });
    ui.colour.btns[1].hidden = D < 4 || !free.length;
    ui.colourAxis.btns.forEach(function (b, i) { b._t.textContent = i < h.length ? LETTERS[h[i]] : '–'; });
    setSeg(ui.colourAxis, col.by === 'axis' ? h.indexOf(col.axis) : -1,
           function (k) { return col.by === 'axis' && +k < h.length && free.indexOf(h[+k]) >= 0; });
    ui.colourAxis.el.hidden = !(col.by === 'axis' && free.length > 1);
    ui.wheelBox.hidden = col.by !== 'wheel' || D === 2;
    if (col.by === 'wheel') {
      var w = wheelAxes();
      setSeg(ui.wheelSeg, -1, function (k) { return +k < D && cut.indexOf(+k) < 0; });
      ui.wheelSeg.btns.forEach(function (b, k) {
        b.hidden = k >= D;
        var act = w.indexOf(k) >= 0;
        b.classList.toggle('lx-on', act); b.setAttribute('aria-pressed', act ? 'true' : 'false');
        b.title = cut.indexOf(k) >= 0 ? LETTERS[k] + ' is cut (the same everywhere on the section)' : 'colour wheel in the plane of two axes';
      });
    }
    refreshLegend();
    refreshCut();
    setSeg(ui.surface, v.surface || 'solid');
    setSeg(ui.speed, String(v.speed == null ? 1 : v.speed));
    refreshTurn(); refreshPlay(); refreshWhat(); refreshMiss();
    setSeg(ui.views, '');
    if (ui.copy) setSeg(ui.copy, '');
  }
  function refreshCut() {
    var cutMode = st.mode === 'cut', ca = cutAxes();
    showRow(ui.cutRow, cutMode);
    if (!cutMode) return;
    var sl = getSlicer(), ext = sl ? sl.facets.core : null;
    ui.cutS.forEach(function (s, i) {
      var live = i < ca.length;
      s.wrap.hidden = !live;
      if (!live) return;
      s.lab.textContent = LETTERS[ca[i]] + ' =';
      if (ext) {
        var e = ext[ca[i]];
        s.input.min = e[0].toFixed(2); s.input.max = e[1].toFixed(2);
        st.cutAt[i] = Math.max(+s.input.min, Math.min(+s.input.max, st.cutAt[i]));
      }
      if (document.activeElement !== s.input) s.input.value = st.cutAt[i];
      s.val.textContent = fmtAt(st.cutAt[i]) + ' m';
    });
    ui.cutSweep.btns[0]._t.textContent = st.sweepCut ? 'stop' : 'sweep';
    setSeg(ui.cutSweep, st.sweepCut ? 'sweep' : '');
  }
  function refreshTurn() {
    showRow(ui.turnRow, st.D >= 4);
    if (st.D < 4) return;
    var pl = planes(), tp = (st.view.turn && st.view.turn.plane) || [], ang = (st.view.turn && st.view.turn.angle) || 0;
    var cur = -1;
    ui.plane.btns.forEach(function (b, i) {
      var p = pl[i];
      b._t.textContent = p ? LETTERS[p[0]] + '·' + LETTERS[p[1]] : '–';
      b.hidden = !p;
      if (p && p[0] === tp[0] && p[1] === tp[1]) cur = i;
    });
    setSeg(ui.plane, cur, function (k) { return +k < pl.length; });
    ui.turn.input.value = Math.round(ang);
    ui.turn.val.textContent = Math.round(ang) + '°';
    ui.sweep.btns[0]._t.textContent = st.sweepTurn ? 'stop' : 'sweep';
    setSeg(ui.sweep, st.sweepTurn ? 'sweep' : '');
  }
  function refreshPlay() {
    var on = viewer && viewer.playing;
    ui.play.btns[0]._t.textContent = on ? 'pause' : 'play';
    setSeg(ui.play, '', function () { return !!viewer; });
  }
  // the section is empty or a sliver: say so (else only the faint struts show)
  function refreshMiss() {
    var on = false;
    if (st && st.mode === 'cut' && slicer && slicer.last.P) {
      var n = slicer.last.polys;
      on = n === 0 || n < Math.max(3, 0.01 * slicer.facets.nF);
    }
    if (ui.miss.hidden === on) ui.miss.hidden = !on;
  }
  // one line over the stage: what is on screen
  function refreshWhat() {
    var D = st.D, w = ui.what, ca = cutAxes(), h = st.hidden;
    if (D === 2) { w.textContent = ''; return; }
    if (st.mode === 'cut') {
      w.textContent = (D === 3 ? '2D' : '3D') + ' cross-section at ' +
        ca.map(function (a, i) { return LETTERS[a] + ' = ' + fmtAt(st.cutAt[i]); }).join(', ') + ' m';
    } else if (D >= 4) {
      w.textContent = h.map(function (a) { return LETTERS[a]; }).join(' and ') + ' dropped, ' +
        st.view.axes.filter(function (k) { return k >= 0; }).map(function (k) { return LETTERS[k]; }).join(' ') + ' drawn';
    } else w.textContent = '';
  }
  function refreshLegend() {
    var col = st.view.colour || {}, by = col.by;
    var pack = viewer && viewer.pack;
    ui.legWheel.hidden = true; ui.legBar.hidden = true;
    if (!pack) { ui.legend.hidden = true; return; }
    if (by === 'wheel') {
      var w = wheelAxes();
      if (!(window.LIHD && LIHD.drawWheelLegend)) { ui.legend.hidden = true; return; }
      ui.legend.hidden = false; ui.legWheel.hidden = false;
      try { LIHD.drawWheelLegend(ui.legWheel, { labels: [LETTERS[w[0]], LETTERS[w[1]]], size: 64 }); } catch (e) { console.warn(e); }
      ui.legText.textContent = 'colour = direction in the ' + LETTERS[w[0]] + '·' + LETTERS[w[1]] + ' plane\nbright = far from the centre';
      return;
    }
    if (by !== 'axis' && by !== 'height') { ui.legend.hidden = true; return; }
    var a = by === 'height' ? pack.up : col.axis, r = pack.info.range[a];
    var lo = r[0], hi = r[1], name = LETTERS[a];
    if (by === 'height') { lo -= pack.info.floor; hi -= pack.info.floor; name = 'height'; }
    ui.legend.hidden = false; ui.legBar.hidden = false;
    ui.legBar.style.background = 'linear-gradient(90deg,' + LIHD.RAMP.join(',') + ')';
    ui.legText.textContent = name + '  ' + fmtR(lo) + ' to ' + fmtR(hi) + ' m';
  }

  // ---------------------------------------------------------------- edit tool
  function viewBlock() {
    var v = viewer ? viewer.getView() : st.view, D = st.D, L = LETTERS;
    var axes = v.axes || defAxes(D), h = hiddenAxes(v, D);
    var r1 = function (x) { return Math.round(x * 10) / 10; };
    var col = v.colour || { by: 'plain' };
    var colS = col.by === 'axis' ? '{ by: "axis", axis: ' + col.axis + ' }'
             : col.by === 'wheel' ? '{ by: "wheel", axes: [' + wheelAxes().join(', ') + '] }'
             : '{ by: "' + (col.by || 'plain') + '" }';
    var cuts = activeCuts();
    var slice = cuts.length ? '[' + cuts.map(function (c) { return '{ axis: ' + c.axis + ', at: ' + (Math.round(c.at * 100) / 100) + ' }'; }).join(', ') + ']' : 'null';
    var tp = v.turn || {}, plane = tp.plane || [0, 1];
    var start = viewer && !viewer.playing ? r1(viewer.time) : (st.b.view || {}).start || 0;
    var axNote = '// ' + axes.filter(function (k) { return k >= 0; }).map(function (k) { return L[k] + (k === D - 1 ? ' (up)' : ''); }).join(', ') +
                 (h.length ? '; ' + h.map(function (k) { return L[k]; }).join(' and ') + (h.length > 1 ? ' are' : ' is') + ' hidden' : '');
    return [
      '      // ' + st.id,
      '      view: {',
      '        axes: [' + axes.join(', ') + '],' + '   ' + axNote,
      '        colour: ' + colS + ',',
      '        camera: { az: ' + r1(v.camera.az) + ', el: ' + r1(v.camera.el) + ', dist: ' + Math.round(v.camera.dist * 100) / 100 + ' },',
      '        surface: "' + (v.surface || 'solid') + '",',
      '        turn: { plane: [' + plane.join(', ') + '], angle: ' + Math.round(tp.angle || 0) + ' },',
      '        speed: ' + (v.speed == null ? 1 : v.speed) + ', start: ' + start + ', follow: ' + (v.follow !== false) + ', slice: ' + slice,
      '      }'
    ].join('\n');
  }
  function copyView() {
    var t = viewBlock();
    ui.copyBox.hidden = false; ui.copyBox.value = t;
    ui.copyBox.focus(); ui.copyBox.select();
    var done = function (ok) { ui.copy.btns[0]._t.textContent = ok ? 'copied' : 'copy this view'; setTimeout(function () { if (ui.copy) ui.copy.btns[0]._t.textContent = 'copy this view'; }, 1600); };
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(t).then(function () { done(true); }, function () { done(false); });
      else done(document.execCommand && document.execCommand('copy'));
    } catch (e) { done(false); }
  }

  // ---------------------------------------------------------------- mount
  function hashBody() {
    var m = /^#explore\/([^\/?#]+)/.exec(location.hash || '');
    return m ? decodeURIComponent(m[1]) : null;
  }
  function mount(container, config) {
    unmount();
    C = config || window.LIHD_CONFIG || {};
    ensureCSS();
    ui = {};
    container.appendChild(build());
    var want = C.exploreInitial || hashBody();
    C.exploreInitial = null;
    var myRoot = root;
    // the shell passes only its own creature ids on; Explore reads its own
    // body ids from the address too
    var onHash = function () {
      var id = hashBody();
      if (id && resolve(id) && (!st || st.id !== resolve(id))) choose(id);
    };
    window.addEventListener('hashchange', onHash);
    globalOffs.push(function () { window.removeEventListener('hashchange', onHash); });
    loadManifest().then(function (m) {
      if (root !== myRoot) return;
      setBodies(m);
      buildPicker();
      if (!BODIES.length) { ui.status.textContent = 'No bodies'; return; }
      var first = resolve(want) || resolve(lastChosen) || defaultBody();
      choose(first);
    });
  }
  function unmount() {
    stopAllSweeps();
    offs.forEach(function (f) { f(); }); offs = [];
    globalOffs.forEach(function (f) { f(); }); globalOffs = [];
    if (viewer) { viewer.destroy(); viewer = null; }
    slicer = null; st = null; geomFn = null;
    if (root && root.parentNode) root.parentNode.removeChild(root);
    root = null;
  }

  window.LIHD_EXPLORE = {
    mount: mount, unmount: unmount, choose: function (id) { choose(id); },
    bodies: function () { return BODIES.map(function (b) { return { id: b.id, dim: b.dim, seed: b.seed, campaign: b.campaign, gait: b.gait, pack: b.pack }; }); },
    _debug: {
      viewer: function () { return viewer; },
      state: function () {
        return st ? { id: st.id, D: st.D, mode: st.mode, hidden: st.hidden.slice(), cutAxes: cutAxes(),
                      cutOn: [0, 1].map(function (s) { return s < cutAxes().length; }),
                      cutAt: st.cutAt.slice(), view: clone(st.view), wheel: wheelAxes(),
                      sweeping: !!(st.sweepTurn || st.sweepCut) } : null;
      },
      // set a cut directly (no clamping to the slider range), for the numerical test
      setCut: function (slot, at) { if (st.mode !== 'cut') { st.mode = 'cut'; fixColour(); } applyCut(); refresh(); st.cutAt[slot] = at; redraw(); },
      setMode: function (m) { pickMode(m); },
      resetTimes: function () { if (slicer) slicer.resetTimes(); },
      facets: function () { var s = getSlicer(); return s ? { nF: s.facets.nF, K: s.facets.K, ext: s.facets.ext, core: s.facets.core, buildMs: s.facets.buildMs } : null; },
      miss: function () { return ui.miss ? !ui.miss.hidden : null; },
      check: function () { return slicer ? slicer.check() : null; },
      dump: function () { return slicer ? slicer.dump() : null; },
      viewBlock: function () { return st ? viewBlock() : ''; }
    }
  };
})();
