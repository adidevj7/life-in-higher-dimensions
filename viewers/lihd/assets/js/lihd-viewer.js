/* lihd-viewer.js: the N-D body viewer for "Life in Higher Dimensions".
   Several panels in one canvas, 2D bodies, colour wheel, darker floor,
   distance markers, stats, snapshot.
   Plain WebGL2, no library, no build step, no network requests except the
   pack files it is asked to load. Classic script: exposes window.LIHD.

   ------------------------------------------------------------------------
   API
   ------------------------------------------------------------------------
   LIHD.loadPack(url) -> Promise<pack>
       Fetches <id>.json and the .bin it names (relative to the json). Cached
       per absolute URL, so a second call returns the same promise.
       pack = { info, D, N, F, fps, up, pos: Int16Array [F*N*D], scale,
                com: Float64Array [F*D], tris: Uint16Array [M*3],
                triCell: Uint16Array [M], cells: Uint16Array [C*(D+1)],
                edges: Uint16Array [S*2], boundary: Uint8Array [N],
                comUpMean }
       2D packs: D 2, up 1, tris = the cells, triCell = 0..M-1.

   LIHD.createViewer(el, options) -> viewer
       el       : a block element: the main panel; give it a size in CSS.
       options  : { pack: url, view: {...}, controls: 'min' | 'none',
                    autoplay: true, colour: '#hex' (default: the pack's
                    dimension colour), adaptive: true (lower the drawing
                    resolution, down to half, while frames are slow),
                    label: html (optional label drawn in the main panel's corner,
                           with a small legend of its colour),
                    panels: [ { el, view: {axes, colour, camera, ...partial},
                                label: html } ... ]   
                    host: element the one canvas fills (default: el when there
                          are no panels, else el.parentNode; it must contain el
                          and every panel element),
                    preserve: true keeps the drawing buffer (multi-panel
                          viewers always do),
                    measure: true calls gl.finish() inside the timed draw, so
                          stats.frameMs includes the GPU work }
       Multi-panel: one canvas, ONE WebGL context; each panel is drawn into its
       element's rectangle (viewport + scissor). Time is shared; the camera
       orbit (az, el, dist) is shared unless a panel's view sets camera. Panels
       off-screen are skipped; when frames are slow the small panels are drawn
       on alternate frames (at most one frame behind the main view).
       controls 'min'  : drag (on any panel) to orbit, wheel / pinch to zoom,
                         double-click resets the camera; a play button
                         appears over a still frame when the visitor prefers
                         reduced motion. A click (no drag) on a panel emits
                         'panelclick' with its index.
       controls 'none' : no interaction, no overlay.

   viewer.ready            Promise, resolves (with the viewer) after the pack
                           loads and the first frame is drawn.
   viewer.setView(partial) merge fields into the main view (nested objects merge).
   viewer.getView()        a copy of the main view.
   viewer.panels           [{ index, el, getView(), setView(partial), setLabel(html) }]
                           index 0 is the main panel (its setView = viewer.setView).
                           A panel's view = the main view with its own partial merged.
   viewer.swapPanels(i, j) swap the axes, label and colour of two panels.
   viewer.play() / pause() / playing / seek(seconds) / time / duration
   viewer.resetCamera()
   viewer.on(name, fn)     'frame' fn(time); 'view' fn(view); 'load' fn(pack);
                           'play'; 'pause'; 'panelclick' fn(index). Returns an
                           unsubscribe function.
   viewer.setGeometrySource(fn | null)
                           fn(ctx) per panel per frame, ctx = { P, rel, D, N, axes,
                           up, pack, view, time, com, panel, colour (resolved),
                           nodeRGB: Float32Array [N*3] the default surface's
                           per-node colour, null for 'cell' }; returns null (draw
                           the default surface) or { positions3: Float32Array [V*3]
                           in drawn space, scalar: Float32Array [V] 0..1 (ramp; 'cell'
                           reads it as a hue) OR rgb: Float32Array [V*3] 0..1 (used
                           whatever colour.by is), index: Uint32Array|Uint16Array
                           [K*3], ghost: alpha of faint uncut struts }.
   viewer.stats            { frameMs: rolling mean of the draw cost (JS + GL calls;
                           with options.measure also the GPU), intervalMs: rolling
                           mean time between drawn frames while playing,
                           panelsDrawn: in the last frame, resScale }
   viewer.snapshot(opts)   Promise<Blob> PNG of the current frame (main panel
                           only unless opts.all).
   viewer.destroy()

   View fields (all optional; defaults in DEFAULT_VIEW):
     axes    [a, b, c]  pack columns drawn as (screen right, depth, vertical);
             -1 = constant 0 (a 2D body is drawn with [0, -1, 1]).
     colour  { by: 'plain' | 'axis' {axis} | 'height' | 'cell' |
                   'wheel' {axes: [i, j]} | 'drop' }
             'axis'/'height': one fixed ramp over the whole-run range.
             'cell': every cell a fixed colour from its index, the same in every
             panel (LIHD.cellRGB).
             'wheel': hue = angle of (coord_i, coord_j) about the centre of mass,
             each scaled by its whole-run extent so the wheel is round; outside
             bright, centre dark (LIHD.wheelRGB).
             'drop': colour by what this panel drops: one dropped axis -> 'axis',
             two or more -> 'wheel' of the first two.
             Colour is read before the turn, so it stays attached to the body.
     surface 'solid' | 'see-through' | 'struts'
     turn    { plane: [i, j], angle: degrees }
     camera  { az, el (degrees), dist (body radii), pan: [a, b, c] (body radii,
             in drawn space, added to the camera target) }
     speed, start, follow
     markers null | { style: 'posts', every: 5, minor: 1 }  (start line, floor
             marks every 5 m with labels, 1 m ticks) | { style: 'trail' } (start
             line, the path of the centre of mass on the floor, a distance
             read-out) | { style: 'ghosts', every: 1 } (start line, faint copies
             of the body left every 1 s). Main panel only; needs x and up drawn.
     slice   reserved for the Explore module; ignored here.
   Floor: a darker world-fixed grid whenever the up axis is drawn (a ground line
   with metre ticks for a 2D body); none in a plan view.

   LIHD.wheelRGB(u, v) -> [r, g, b] 0..1, u, v in -1..1 (same formula as the shader)
   LIHD.cellRGB(i)     -> [r, g, b] 0..1
   LIHD.drawWheelLegend(canvas, { labels: ['y', 'z'], size }) draws the wheel
   LIHD.rampCSS()      -> a CSS linear-gradient of the ramp
   LIHD.AXIS_LETTERS   ['x', 'y', 'z', 'w', 'v']
   LIHD.ralkerHTML(text) -> html with "ralker(s)" in <em> (text is escaped)
   ------------------------------------------------------------------------ */
(function () {
  'use strict';

  var DIM_COLOURS = { 2: '#440154', 3: '#31688e', 4: '#1f9e89', 5: '#5cb83f' };
  var AXN = ['x', 'y', 'z', 'w', 'v'];
  // one diverging ramp in the site's own ink colours: link blue -> stone -> accent red.
  var RAMP = ['#1B4A73', '#2E6690', '#5487A6', '#8AAAB8', '#C2BBA6',
              '#CF9C80', '#BA6F5C', '#A44543', '#8E1C30'];
  var ACCENT = [0.557, 0.110, 0.188];       // #8E1C30
  var INK = [0.098, 0.102, 0.106];          // #191A1B
  var PAPER = [0.973, 0.969, 0.949];        // #F8F7F2
  var DEFAULT_VIEW = {
    axes: null,                    // null: [0, 1, 2] in 3D, [0, D-2, D-1] above, [0, -1, 1] in 2D
    colour: { by: 'plain', axis: 1 },
    surface: 'solid',
    turn: { plane: [0, 1], angle: 0 },
    camera: { az: 28, el: 16, dist: 3.8 },
    speed: 1, start: 0, follow: true, slice: null, markers: null
  };
  var MIN_DIST = 1.3, MAX_DIST = 14;
  // floor: a darker grid, a faint floor tone under it and a clearly darker shadow
  var GRID_ALPHA = 0.34, SHADOW_ALPHA = 0.62, FLOOR_TONE = 0.07;

  // ---------------------------------------------------------------- packs
  var packCache = new Map();
  function loadPack(url) {
    var abs = new URL(url, document.baseURI).href;
    if (packCache.has(abs)) return packCache.get(abs);
    var p = fetch(abs).then(function (r) {
      if (!r.ok) throw new Error('pack ' + url + ': HTTP ' + r.status);
      return r.json();
    }).then(function (info) {
      return fetch(new URL(info.bin, abs).href).then(function (r) {
        if (!r.ok) throw new Error('pack ' + info.bin + ': HTTP ' + r.status);
        return r.arrayBuffer();
      }).then(function (buf) { return decodePack(info, buf); });
    });
    p.catch(function () { packCache.delete(abs); });
    packCache.set(abs, p);
    return p;
  }
  function decodePack(info, buf) {
    var T = { int16: Int16Array, uint16: Uint16Array, uint8: Uint8Array, float32: Float32Array };
    function arr(name) {
      var a = info.arrays[name];
      var n = a.shape.reduce(function (x, y) { return x * y; }, 1);
      return new T[a.dtype](buf, a.offset, n);
    }
    var D = info.dim, F = info.frames;
    var com = new Float64Array(F * D), upSum = 0;
    for (var f = 0; f < F; f++) {
      for (var d = 0; d < D; d++) com[f * D + d] = info.com[f][d];
      upSum += info.com[f][D - 1];
    }
    return {
      info: info, D: D, N: info.nodes, F: F, fps: info.fps, up: info.up_axis,
      pos: arr('pos'), scale: info.pos_scale, com: com,
      tris: arr('tris'), triCell: arr('tri_cell'), cells: arr('cells'),
      edges: arr('edges'), boundary: arr('boundary'), comUpMean: upSum / F
    };
  }

  // ---------------------------------------------------------------- maths
  function hexRGB(h) {
    h = h.replace('#', '');
    return [parseInt(h.substr(0, 2), 16) / 255, parseInt(h.substr(2, 2), 16) / 255,
            parseInt(h.substr(4, 2), 16) / 255];
  }
  function perspective(fovy, aspect, near, far) {
    var f = 1 / Math.tan(fovy / 2), nf = 1 / (near - far);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1,
                             0, 0, 2 * far * near * nf, 0]);
  }
  function lookAt(e, t, u) {
    var zx = e[0] - t[0], zy = e[1] - t[1], zz = e[2] - t[2];
    var l = Math.hypot(zx, zy, zz); zx /= l; zy /= l; zz /= l;
    var xx = u[1] * zz - u[2] * zy, xy = u[2] * zx - u[0] * zz, xz = u[0] * zy - u[1] * zx;
    l = Math.hypot(xx, xy, xz); xx /= l; xy /= l; xz /= l;
    var yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
    return new Float32Array([xx, yx, zx, 0, xy, yy, zy, 0, xz, yz, zz, 0,
      -(xx * e[0] + xy * e[1] + xz * e[2]), -(yx * e[0] + yy * e[1] + yz * e[2]),
      -(zx * e[0] + zy * e[1] + zz * e[2]), 1]);
  }
  function project(P, V, p) {       // -> [ndcX, ndcY, w]
    var x = V[0] * p[0] + V[4] * p[1] + V[8] * p[2] + V[12];
    var y = V[1] * p[0] + V[5] * p[1] + V[9] * p[2] + V[13];
    var z = V[2] * p[0] + V[6] * p[1] + V[10] * p[2] + V[14];
    var cx = P[0] * x + P[4] * y + P[8] * z + P[12];
    var cy = P[1] * x + P[5] * y + P[9] * z + P[13];
    var cw = P[3] * x + P[7] * y + P[11] * z + P[15];
    return [cx / cw, cy / cw, cw];
  }
  function merge(dst, src) {
    for (var k in src) {
      if (!Object.prototype.hasOwnProperty.call(src, k)) continue;
      var v = src[k];
      if (v && typeof v === 'object' && !Array.isArray(v) && dst[k] && typeof dst[k] === 'object' && !Array.isArray(dst[k])) {
        merge(dst[k], v);
      } else {
        dst[k] = Array.isArray(v) ? v.slice() : (v && typeof v === 'object' ? JSON.parse(JSON.stringify(v)) : v);
      }
    }
    return dst;
  }
  function clone(o) { return JSON.parse(JSON.stringify(o)); }
  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"]/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c];
    });
  }
  function ralkerHTML(text) { return esc(text).replace(/\b([Rr]alkers?)\b/g, '<em>$1</em>'); }

  // --------------------------------------------------- colour (JS twins of the shader)
  function fract(x) { return x - Math.floor(x); }
  function hueRGB(h) {
    var o = [0, 4, 2].map(function (k) {
      var m = ((h * 6 + k) % 6 + 6) % 6;
      return Math.max(0, Math.min(1, Math.abs(m - 3) - 1));
    });
    return o;
  }
  function hsl(h, s, l) {
    var k = hueRGB(h), a = s * Math.min(l, 1 - l);
    return [l + a * (2 * k[0] - 1), l + a * (2 * k[1] - 1), l + a * (2 * k[2] - 1)];
  }
  // colour wheel, outside bright (radius outside-bright)
  function wheelRGB(u, v) {
    var r = Math.min(1, Math.hypot(u, v));
    var h = fract(Math.atan2(v, u) / (2 * Math.PI));
    return hsl(h, 0.30 + 0.62 * r, 0.26 + 0.36 * r);
  }
  // one well separated colour per cell, from its index (R2 low-discrepancy sequence)
  var R2G = 1.2207440846057594, R2A1 = 1 / R2G, R2A2 = 1 / (R2G * R2G), R2A3 = 1 / (R2G * R2G * R2G);
  var CELL_MIX = 0.6;
  function cellRGB(i) {
    var s = i + 1;
    var c = hsl(fract(0.5 + R2A1 * s), 0.62 + 0.36 * fract(0.5 + R2A3 * s), 0.40 + 0.34 * fract(0.5 + R2A2 * s));
    // muted toward grey so the cells sit with the paper/ink palette (same as the shader)
    return [0.6 + (c[0] - 0.6) * CELL_MIX, 0.6 + (c[1] - 0.6) * CELL_MIX, 0.6 + (c[2] - 0.6) * CELL_MIX];
  }
  var RAMP_RGB = RAMP.map(hexRGB);
  function rampRGB(t) {
    t = Math.max(0, Math.min(1, t)) * 8;
    var i = Math.min(7, Math.floor(t)), f = t - i, a = RAMP_RGB[i], b = RAMP_RGB[i + 1];
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  }
  function rampCSS() { return 'linear-gradient(90deg,' + RAMP.join(',') + ')'; }
  function drawWheelLegend(cv, o) {
    o = o || {};
    var labels = o.labels || ['', ''];
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var size = o.size || cv.clientWidth || 40;
    cv.width = Math.round(size * dpr); cv.height = Math.round(size * dpr);
    cv.style.width = size + 'px'; cv.style.height = size + 'px';
    var g = cv.getContext('2d'), W = cv.width, R = W * 0.34, cx = W * 0.42, cy = W * 0.58;
    var img = g.createImageData(W, W), d = img.data;
    for (var y = 0; y < W; y++) for (var x = 0; x < W; x++) {
      var u = (x + 0.5 - cx) / R, v = (cy - y - 0.5) / R, r = Math.hypot(u, v);
      if (r > 1) continue;
      var c = wheelRGB(u, v), k = (y * W + x) * 4, a = Math.min(1, (1 - r) * R * 1.5);
      d[k] = c[0] * 255; d[k + 1] = c[1] * 255; d[k + 2] = c[2] * 255; d[k + 3] = 255 * a;
    }
    g.putImageData(img, 0, 0);
    g.fillStyle = '#191A1B';
    g.font = Math.round(9 * dpr) + 'px ui-monospace, Menlo, Consolas, monospace';
    g.textBaseline = 'middle'; g.textAlign = 'left';
    if (labels[0]) g.fillText(labels[0], cx + R + 2 * dpr, cy);
    g.textAlign = 'center'; g.textBaseline = 'bottom';
    if (labels[1]) g.fillText(labels[1], cx, cy - R - 1 * dpr);
    return cv;
  }

  // -------------------------------------------------------------- shaders
  // Node program: positions are read from a float texture (one upload per frame,
  // shared by every panel); the panel picks its three axes by uniform. With
  // u_expand = 1 it draws non-indexed (3 vertices per triangle) so a triangle can
  // carry its cell's colour.
  var NODE_VS = '#version 300 es\n' +
    'precision highp float; precision highp int; precision highp sampler2D; precision highp usampler2D;\n' +
    'uniform sampler2D u_pos; uniform usampler2D u_tri; uniform usampler2D u_cell;\n' +
    'uniform int u_expand, u_slotTex, u_slot, u_mode, u_cax; uniform ivec3 u_axes; uniform ivec2 u_wax;\n' +
    'uniform vec2 u_clin; uniform vec4 u_wlin; uniform vec3 u_base; uniform vec3 u_ramp[9];\n' +
    'uniform mat4 u_view, u_proj;\n' +
    'out vec3 v_vp; out vec3 v_col;\n' +
    'float fetchc(int node, int base, int a){ if (a < 0) return 0.0; int k = u_slot * u_slotTex + node * 4 + base + (a >> 2);\n' +
    '  vec4 t = texelFetch(u_pos, ivec2(k & 1023, k >> 10), 0); return t[a & 3]; }\n' +
    'vec3 ramp(float s){ s = clamp(s, 0.0, 1.0) * 8.0; int i = int(min(floor(s), 7.0)); return mix(u_ramp[i], u_ramp[i + 1], s - float(i)); }\n' +
    'vec3 hsl(float h, float s, float l){ vec3 k = clamp(abs(mod(h * 6.0 + vec3(0.0, 4.0, 2.0), 6.0) - 3.0) - 1.0, 0.0, 1.0);\n' +
    '  return l + s * min(l, 1.0 - l) * (2.0 * k - 1.0); }\n' +
    'vec3 wheel(float u, float v){ float r = min(1.0, length(vec2(u, v))); float h = fract(atan(v, u) / 6.28318530718);\n' +
    '  return hsl(h, 0.30 + 0.62 * r, 0.26 + 0.36 * r); }\n' +
    'vec3 cellc(float s){ s += 1.0; vec3 c = hsl(fract(0.5 + 0.8191725133961645 * s), 0.62 + 0.36 * fract(0.5 + 0.5497004779019703 * s),\n' +
    '  0.40 + 0.34 * fract(0.5 + 0.6710436067037893 * s)); return mix(vec3(0.6), c, 0.6); }\n' +
    'void main(){\n' +
    '  int node = gl_VertexID; int tri = 0;\n' +
    '  if (u_expand == 1) { int v = gl_VertexID; node = int(texelFetch(u_tri, ivec2(v & 4095, v >> 12), 0).r); tri = v / 3; }\n' +
    '  vec3 p = vec3(fetchc(node, 0, u_axes.x), fetchc(node, 0, u_axes.y), fetchc(node, 0, u_axes.z));\n' +
    '  vec3 c = u_base;\n' +
    '  if (u_mode == 1) c = ramp(fetchc(node, 2, u_cax) * u_clin.x + u_clin.y);\n' +
    '  else if (u_mode == 2) c = cellc(float(texelFetch(u_cell, ivec2(tri & 4095, tri >> 12), 0).r));\n' +
    '  else if (u_mode == 3) c = wheel(fetchc(node, 2, u_wax.x) * u_wlin.x + u_wlin.y, fetchc(node, 2, u_wax.y) * u_wlin.z + u_wlin.w);\n' +
    '  v_col = c; vec4 vp = u_view * vec4(p, 1.0); v_vp = vp.xyz; gl_Position = u_proj * vp;\n' +
    '}';
  var LIT_FS = '#version 300 es\nprecision highp float;\n' +
    'in vec3 v_vp; in vec3 v_col; uniform float u_alpha; uniform int u_lit; uniform vec4 u_tint; out vec4 o;\n' +
    'void main(){ vec3 c = v_col;\n' +
    '  if (u_lit == 1) { vec3 n = normalize(cross(dFdx(v_vp), dFdy(v_vp))); vec3 V = normalize(-v_vp);\n' +
    '    if (dot(n, V) < 0.0) n = -n; vec3 L = normalize(vec3(-0.35, 0.65, 0.68));\n' +
    '    float lam = max(dot(n, L), 0.0); float sp = pow(max(dot(reflect(-L, n), V), 0.0), 28.0);\n' +
    '    c = c * (0.42 + 0.66 * lam) + vec3(0.07) * sp; }\n' +
    '  c = mix(c, u_tint.rgb, u_tint.a); o = vec4(c * u_alpha, u_alpha); }';
  // hook program (geometry source): positions and colours as attributes
  var HOOK_VS = '#version 300 es\n' +
    'in vec3 a_pos; in float a_s; in vec3 a_rgb; uniform int u_mode; uniform vec3 u_base; uniform vec3 u_ramp[9];\n' +
    'uniform mat4 u_view, u_proj; out vec3 v_vp; out vec3 v_col;\n' +
    'vec3 ramp(float s){ s = clamp(s, 0.0, 1.0) * 8.0; int i = int(min(floor(s), 7.0)); return mix(u_ramp[i], u_ramp[i + 1], s - float(i)); }\n' +
    'vec3 hue(float h){ vec3 k = clamp(abs(mod(h * 6.0 + vec3(0.0, 4.0, 2.0), 6.0) - 3.0) - 1.0, 0.0, 1.0); return mix(vec3(0.62), k, 0.42) * 0.9; }\n' +
    'void main(){ v_col = u_mode == 0 ? u_base : (u_mode == 1 ? ramp(a_s) : (u_mode == 2 ? hue(a_s) : a_rgb));\n' +
    '  vec4 vp = u_view * vec4(a_pos, 1.0); v_vp = vp.xyz; gl_Position = u_proj * vp; }';
  var LINE_VS = '#version 300 es\n' +
    'in vec3 a_pos; uniform mat4 u_view, u_proj; out vec3 v_wp;\n' +
    'void main(){ v_wp = a_pos; gl_Position = u_proj * u_view * vec4(a_pos, 1.0); }';
  var LINE_FS = '#version 300 es\nprecision highp float;\n' +
    'in vec3 v_wp; uniform vec4 u_col; uniform vec3 u_centre; uniform float u_fade;\n' +
    'out vec4 o;\n' +
    'void main(){ float a = u_col.a; if (u_fade > 0.0) a *= 1.0 - smoothstep(0.45 * u_fade, u_fade, distance(v_wp, u_centre));\n' +
    '  o = vec4(u_col.rgb * a, a); }';
  var SHADOW_VS = '#version 300 es\n' +
    'in vec3 a_pos; in vec2 a_uv; uniform mat4 u_view, u_proj; out vec2 v_uv;\n' +
    'void main(){ v_uv = a_uv; gl_Position = u_proj * u_view * vec4(a_pos, 1.0); }';
  var SHADOW_FS = '#version 300 es\nprecision highp float;\n' +
    'in vec2 v_uv; uniform float u_a; out vec4 o;\n' +
    'void main(){ float a = u_a * exp(-3.2 * dot(v_uv, v_uv)); o = vec4(vec3(0.06, 0.062, 0.066) * a, a); }';

  function compile(gl, vs, fs) {
    function sh(type, src) {
      var s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    }
    var p = gl.createProgram();
    gl.attachShader(p, sh(gl.VERTEX_SHADER, vs)); gl.attachShader(p, sh(gl.FRAGMENT_SHADER, fs));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    var u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (var i = 0; i < n; i++) {
      var nm = gl.getActiveUniform(p, i).name.replace('[0]', '');
      u[nm] = gl.getUniformLocation(p, nm);
    }
    return { p: p, u: u, a: function (name) { return gl.getAttribLocation(p, name); } };
  }

  var RAMP_FLAT = new Float32Array(27);
  RAMP.forEach(function (h, i) { RAMP_FLAT.set(hexRGB(h), i * 3); });

  // --------------------------------------------------------------- viewer
  function createViewer(el, opts) {
    opts = opts || {};
    var controls = opts.controls || 'min';
    var reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    var listeners = {};
    var view = clone(DEFAULT_VIEW);
    if (opts.view) merge(view, opts.view);
    var userCamera = !!(opts.view && opts.view.camera);
    var homeCamera = clone(view.camera);
    var pack = null, gl = null, destroyed = false, raf = 0;
    var playing = false, time = view.start || 0, lastTs = 0;
    var onScreen = true, dirty = true, fullDirty = true, geomSource = null;
    var cleanups = [];
    var multi = !!(opts.panels && opts.panels.length);
    var host = opts.host || (multi ? el.parentNode : el);
    var preserve = multi || opts.preserve === true;

    var canvas = document.createElement('canvas');
    canvas.className = 'lihd-canvas';
    canvas.style.cssText = 'position:absolute;inset:0;width:100%;height:100%;display:block;' +
      (multi ? 'pointer-events:none;z-index:0;' : '');
    canvas.setAttribute('aria-label', 'Animated body; drag to turn the view');
    if (getComputedStyle(host).position === 'static') host.style.position = 'relative';
    host.insertBefore(canvas, host.firstChild);
    host.style.touchAction = controls === 'none' ? 'auto' : 'pan-y';

    // panels: index 0 = the main element
    var panels = [{ el: el, partial: {}, label: opts.label || null }];
    (opts.panels || []).forEach(function (p) {
      panels.push({ el: p.el, partial: clone(p.view || {}), label: p.label || null });
    });
    panels.forEach(function (p) {
      if (getComputedStyle(p.el).position === 'static') p.el.style.position = 'relative';
      p.grid = null; p.gridKey = ''; p.gridCount = 0; p.pv = null; p.labelEl = null; p.legendKey = '';
    });

    var overlay = null;
    function showOverlay(on) {
      if (controls === 'none') return;
      if (on && !overlay) {
        overlay = document.createElement('button');
        overlay.type = 'button'; overlay.className = 'lihd-playover'; overlay.textContent = '▶ Play';
        overlay.addEventListener('click', function () { play(); });
        el.appendChild(overlay);
      }
      if (overlay) overlay.hidden = !on;
    }
    function emit(name, arg) {
      (listeners[name] || []).slice().forEach(function (fn) {
        try { fn(arg); } catch (e) { console.warn(e); }
      });
    }
    function on(name, fn) {
      (listeners[name] = listeners[name] || []).push(fn);
      return function () { listeners[name] = (listeners[name] || []).filter(function (f) { return f !== fn; }); };
    }

    // GL state
    var progNode, progHook, progLine, progShadow, vao = {}, buf = {}, tex = {};
    var rel, world, texData = null, slotTex = 0, rowsPerSlot = 0, nSlots = 0;
    var baseRGB = hexRGB(opts.colour || '#31688e');

    function initGL() {
      gl = canvas.getContext('webgl2', { antialias: true, alpha: true, premultipliedAlpha: true,
                                         preserveDrawingBuffer: preserve });
      if (!gl) throw new Error('WebGL 2 is not available in this browser.');
      progNode = compile(gl, NODE_VS, LIT_FS);
      progHook = compile(gl, HOOK_VS, LIT_FS);
      progLine = compile(gl, LINE_VS, LINE_FS);
      progShadow = compile(gl, SHADOW_VS, SHADOW_FS);
      ['tris', 'edges', 'hookPos', 'hookS', 'hookRGB', 'hookIdx', 'shadow', 'mark'].forEach(function (k) { buf[k] = gl.createBuffer(); });
      vao.nodeTris = gl.createVertexArray(); vao.nodeEdges = gl.createVertexArray(); vao.empty = gl.createVertexArray();
      vao.hook = gl.createVertexArray(); gl.bindVertexArray(vao.hook);
      [['hookPos', 'a_pos', 3], ['hookS', 'a_s', 1], ['hookRGB', 'a_rgb', 3]].forEach(function (b) {
        var loc = progHook.a(b[1]); if (loc < 0) return;
        gl.bindBuffer(gl.ARRAY_BUFFER, buf[b[0]]);
        gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, b[2], gl.FLOAT, false, 0, 0);
      });
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buf.hookIdx);
      gl.bindVertexArray(null);
      vao.mark = gl.createVertexArray(); gl.bindVertexArray(vao.mark);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf.mark);
      gl.enableVertexAttribArray(progLine.a('a_pos'));
      gl.vertexAttribPointer(progLine.a('a_pos'), 3, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);
      vao.shadow = gl.createVertexArray(); gl.bindVertexArray(vao.shadow);
      gl.bindBuffer(gl.ARRAY_BUFFER, buf.shadow);
      gl.enableVertexAttribArray(progShadow.a('a_pos'));
      gl.vertexAttribPointer(progShadow.a('a_pos'), 3, gl.FLOAT, false, 20, 0);
      gl.enableVertexAttribArray(progShadow.a('a_uv'));
      gl.vertexAttribPointer(progShadow.a('a_uv'), 2, gl.FLOAT, false, 20, 12);
      gl.bindVertexArray(null);
      tex.pos = gl.createTexture(); tex.tri = gl.createTexture(); tex.cell = gl.createTexture();
    }
    function gridVAO(p) {
      if (p.grid) return p.grid;
      var b = gl.createBuffer(), v = gl.createVertexArray();
      gl.bindVertexArray(v); gl.bindBuffer(gl.ARRAY_BUFFER, b);
      gl.enableVertexAttribArray(progLine.a('a_pos'));
      gl.vertexAttribPointer(progLine.a('a_pos'), 3, gl.FLOAT, false, 0, 0);
      gl.bindVertexArray(null);
      p.grid = { buf: b, vao: v };
      return p.grid;
    }
    function uintTex(t, data) {
      var W = 4096, rows = Math.max(1, Math.ceil(data.length / W)), d = new Uint32Array(W * rows);
      d.set(data);
      gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32UI, W, rows, 0, gl.RED_INTEGER, gl.UNSIGNED_INT, d);
    }

    function uploadStatic() {
      var N = pack.N, D = pack.D;
      rel = new Float32Array(N * D); world = new Float32Array(N * D);
      gl.bindVertexArray(vao.nodeTris);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buf.tris);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, pack.tris, gl.STATIC_DRAW);
      gl.bindVertexArray(vao.nodeEdges);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, buf.edges);
      gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, pack.edges, gl.STATIC_DRAW);
      gl.bindVertexArray(null);
      uintTex(tex.tri, pack.tris);
      uintTex(tex.cell, pack.triCell);
      rowsPerSlot = Math.ceil(N * 4 / 1024); slotTex = rowsPerSlot * 1024;
      allocSlots(1);
    }
    // the position texture: slot 0 = now, slots 1.. = ghost copies (3D option C)
    function allocSlots(n) {
      var old = texData;
      nSlots = n; texData = new Float32Array(slotTex * 4 * n);
      if (old) texData.set(old.subarray(0, Math.min(old.length, texData.length)));
      gl.bindTexture(gl.TEXTURE_2D, tex.pos);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32F, 1024, rowsPerSlot * n, 0, gl.RGBA, gl.FLOAT, texData);
    }
    function writeSlot(slot, W, Rl) {
      var N = pack.N, D = pack.D, o = slot * slotTex * 4;
      for (var n = 0; n < N; n++) {
        var b = o + n * 16, s = n * D;
        for (var a = 0; a < D; a++) { texData[b + a] = W[s + a]; texData[b + 8 + a] = Rl[s + a]; }
      }
    }
    function uploadSlot(slot) {
      gl.bindTexture(gl.TEXTURE_2D, tex.pos);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, slot * rowsPerSlot, 1024, rowsPerSlot, gl.RGBA, gl.FLOAT,
                       texData.subarray(slot * slotTex * 4, (slot + 1) * slotTex * 4));
    }

    function axesOf(v) {
      var D = pack ? pack.D : 3;
      var a = v.axes || (D === 2 ? [0, -1, 1] : (D === 3 ? [0, 1, 2] : [0, D - 2, D - 1]));
      return a.map(function (k) { k = k | 0; return k < 0 ? -1 : Math.min(D - 1, k); });
    }

    // positions at time t into (Rl before turn, W after turn); returns com
    var comNow = new Float64Array(8);
    function computeAt(t, Rl, W, comOut, v) {
      var N = pack.N, D = pack.D, F = pack.F, up = pack.up, s = pack.scale, pos = pack.pos;
      var tf = Math.max(0, Math.min(F - 1, t * pack.fps));
      var i0 = Math.floor(tf), a = tf - i0, i1 = Math.min(i0 + 1, F - 1), b = 1 - a;
      var o0 = i0 * N * D, o1 = i1 * N * D, k;
      for (k = 0; k < N * D; k++) Rl[k] = (pos[o0 + k] * b + pos[o1 + k] * a) * s;
      for (k = 0; k < D; k++) comOut[k] = pack.com[i0 * D + k] * b + pack.com[i1 * D + k] * a;
      var tp = v.turn || {}, ang = (tp.angle || 0) * Math.PI / 180;
      var pi = tp.plane ? tp.plane[0] : 0, pj = tp.plane ? tp.plane[1] : 1;
      var doTurn = ang !== 0 && pi !== pj && pi < D && pj < D;
      var c = Math.cos(ang), sn = Math.sin(ang);
      for (var n = 0; n < N; n++) {
        var o = n * D;
        for (k = 0; k < D; k++) W[o + k] = Rl[o + k] - (k === up ? comOut[up] : 0);
        if (doTurn) {
          var u = W[o + pi], w = W[o + pj];
          W[o + pi] = c * u - sn * w; W[o + pj] = sn * u + c * w;
        }
        for (k = 0; k < D; k++) W[o + k] += comOut[k];
      }
    }

    // ---- per-panel view
    function dropped(ax) {
      var out = [];
      for (var k = 0; k < pack.D; k++) if (ax.indexOf(k) < 0) out.push(k);
      return out;
    }
    function panelView(i) {
      var p = panels[i];
      if (p.pv) return p.pv;
      var v = clone(view);
      if (i > 0) {
        var part = clone(p.partial);
        if (!part.camera) delete part.camera;
        merge(v, part);
        if (p.partial.camera) v.camera = merge(clone(view.camera), p.partial.camera);
        v.markers = p.partial.markers || null;
      }
      v._axes = axesOf(v);
      var col = v.colour || { by: 'plain' };
      if (col.by === 'drop') {
        var dr = dropped(v._axes);
        col = dr.length === 0 ? { by: 'plain' } : (dr.length === 1 ? { by: 'axis', axis: dr[0] } : { by: 'wheel', axes: [dr[0], dr[1]] });
      }
      v._colour = col;
      p.pv = v;
      return v;
    }
    function invalidate() {
      panels.forEach(function (p) { p.pv = null; p.gridKey = ''; });
      fullDirty = true; dirty = true;
    }

    // colour uniforms for the node program
    function colourUniforms(col) {
      var u = progNode.u, D = pack.D, up = pack.up, rg = pack.info.range;
      var by = col.by || 'plain', mode = 0;
      if (by === 'axis' || by === 'height') {
        var ax = by === 'height' ? up : Math.max(0, Math.min(D - 1, col.axis | 0));
        var lo = rg[ax][0], span = (rg[ax][1] - rg[ax][0]) || 1;
        mode = 1; gl.uniform1i(u.u_cax, ax); gl.uniform2f(u.u_clin, 1 / span, -lo / span);
      } else if (by === 'cell') {
        mode = 2;
      } else if (by === 'wheel') {
        var wa = (col.axes || [1, 2]).map(function (k) { return Math.max(0, Math.min(D - 1, k | 0)); });
        var lin = [];
        wa.forEach(function (k) {
          var c = 0, h;
          if (k === up) { c = comNow[up]; h = (rg[k][1] - rg[k][0]) / 2; }
          else h = Math.max(Math.abs(rg[k][0]), Math.abs(rg[k][1]));
          h = h || 1; lin.push(1 / h, -c / h);
        });
        mode = 3; gl.uniform2i(u.u_wax, wa[0], wa[1]); gl.uniform4f(u.u_wlin, lin[0], lin[1], lin[2], lin[3]);
      }
      gl.uniform1i(u.u_mode, mode);
      return mode;
    }

    function updateGrid(p, ax, target, R) {
      var upSlot = ax.indexOf(pack.up);
      if (upSlot < 0) { p.gridCount = 0; return; }
      var g = gridVAO(p), h = pack.info.floor - 0.002, v = [], i, key;
      function pt(a, b2, c) { var w = [0, 0, 0]; w[pp] = a; w[qq] = b2; w[upSlot] = h + (c || 0); v.push(w[0], w[1], w[2]); }
      var pp = (upSlot + 1) % 3, qq = (upSlot + 2) % 3;
      if (pack.D === 2) {
        // 2D: one ground line along x with metre ticks hanging below it
        pp = ax.indexOf(0); qq = 3 - pp - upSlot;
        var span = 8 * R, c0 = Math.round(target[pp]);
        key = ['2d', c0, R].join(',');
        if (key === p.gridKey) return;
        p.gridKey = key;
        for (i = -Math.ceil(span); i < Math.ceil(span); i++) {
          pt(c0 + i, 0); pt(c0 + i + 1, 0);
          pt(c0 + i, 0); pt(c0 + i, 0, i % 5 === 0 ? -0.12 * R : -0.06 * R);
        }
      } else {
        var sp = R > 3 ? 1 : 0.5, n = Math.ceil(5.5 * R / sp);
        var cp = Math.round(target[pp] / sp), cq = Math.round(target[qq] / sp);
        key = [upSlot, cp, cq, sp, n, pack.info.floor].join(',');
        if (key === p.gridKey) return;
        p.gridKey = key;
        // one segment per grid cell (a long line passing under the camera can be dropped whole under software GL)
        for (i = -n; i <= n; i++) {
          for (var j = -n; j < n; j++) {
            pt((cp + i) * sp, (cq + j) * sp); pt((cp + i) * sp, (cq + j + 1) * sp);
            pt((cp + j) * sp, (cq + i) * sp); pt((cp + j + 1) * sp, (cq + i) * sp);
          }
        }
      }
      gl.bindBuffer(gl.ARRAY_BUFFER, g.buf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(v), gl.STATIC_DRAW);
      p.gridCount = v.length / 3;
    }

    // ---- adaptive resolution and stats
    var resScale = 1, slowN = 0, fastN = 0, lastDrawTs = 0, frameNo = 0;
    var stats = { frameMs: 0, intervalMs: 0, panelsDrawn: 0, resScale: 1 };
    function adapt(ts) {
      if (lastDrawTs && playing) {
        var dt = ts - lastDrawTs;
        stats.intervalMs = stats.intervalMs ? stats.intervalMs * 0.9 + dt * 0.1 : dt;
        if (dt > 45) { slowN++; fastN = 0; } else if (dt < 22) { fastN++; slowN = 0; }
        // step down quickly (after 4 slow frames, or 2 very slow ones): drawing cost is mostly pixels
        if ((slowN > 4 || (slowN > 1 && dt > 150)) && resScale > 0.5) { resScale = Math.max(0.5, resScale * 0.75); slowN = 0; fullDirty = true; }
        if (fastN > 120 && resScale < 1) { resScale = Math.min(1, resScale * 1.15); fastN = 0; fullDirty = true; }
      }
      lastDrawTs = ts;
    }
    function resize() {
      var cssW = host.clientWidth, cssH = host.clientHeight;
      var dpr = Math.min(window.devicePixelRatio || 1, 2);
      // keep the canvas under ~4.2 million pixels (tall multi-panel stages on retina screens)
      var cap = Math.sqrt(4.2e6 / Math.max(1, cssW * cssH));
      dpr = Math.min(dpr, Math.max(0.5, cap)) * resScale;
      var w = Math.max(1, Math.round(cssW * dpr)), h = Math.max(1, Math.round(cssH * dpr));
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; fullDirty = true; }
    }

    // ---- labels and legends (DOM, inside each panel element)
    function updateLabel(i) {
      var p = panels[i];
      if (!p.label) { if (p.labelEl) p.labelEl.hidden = true; return; }
      var pv = panelView(i), col = pv._colour, key = p.label + '|' + JSON.stringify(col);
      if (key === p.legendKey) return;
      p.legendKey = key;
      if (!p.labelEl) {
        p.labelEl = document.createElement('div');
        p.labelEl.className = 'lihd-plabel';
        p.el.appendChild(p.labelEl);
      }
      p.labelEl.hidden = false;
      var txt = '<span class="lihd-plabel-t">' + p.label + '</span>', leg = '', title = '';
      if (col.by === 'axis' || col.by === 'height') {
        var a = col.by === 'height' ? pack.up : col.axis;
        leg = '<span class="lihd-legend-ramp"><b>' + AXN[a] + '</b><i style="background:' + rampCSS() + '"></i></span>';
        title = 'colour: ' + AXN[a] + ' (low blue, high red)';
      } else if (col.by === 'wheel') {
        leg = '<canvas class="lihd-legend-wheel" width="40" height="40"></canvas>';
        title = 'colour: wheel of ' + AXN[col.axes[0]] + ' and ' + AXN[col.axes[1]];
      } else if (col.by === 'cell') {
        leg = '<span class="lihd-legend-cell"><i></i><i></i><i></i>cells</span>';
        title = 'colour: each cell its own colour, the same in every view';
      }
      p.labelEl.innerHTML = txt + leg;
      p.labelEl.title = title;
      var cv = p.labelEl.querySelector('canvas');
      if (cv) drawWheelLegend(cv, { labels: [AXN[col.axes[0]], AXN[col.axes[1]]], size: 34 });
      var cells = p.labelEl.querySelectorAll('.lihd-legend-cell i');
      for (var k = 0; k < cells.length; k++) {
        var c = cellRGB(k * 7 + 3);
        cells[k].style.background = 'rgb(' + c.map(function (x) { return Math.round(x * 255); }).join(',') + ')';
      }
    }

    // ---- markers (main panel): DOM pieces
    var markLabels = [], readout = null, markUsed = 0;
    function markLabel(k) {
      while (markLabels.length <= k) {
        var s = document.createElement('span'); s.className = 'lihd-mlabel'; s.hidden = true;
        host.appendChild(s); markLabels.push(s);
      }
      return markLabels[k];
    }
    function hideMarkDOM(from) {
      for (var k = from; k < markLabels.length; k++) markLabels[k].hidden = true;
    }
    var ghostKey = '', ghostTimes = [];
    function ensureGhosts(mk) {
      var every = mk.every || 1, key = every + '|' + pack.F;
      if (key === ghostKey) return;
      ghostKey = key; ghostTimes = [];
      for (var t = 0; t <= duration() + 1e-6; t += every) ghostTimes.push(t);
      allocSlots(1 + ghostTimes.length);
      var Rl = new Float32Array(pack.N * pack.D), W = new Float32Array(pack.N * pack.D), cm = new Float64Array(8);
      var v0 = { turn: { angle: 0 } };
      ghostTimes.forEach(function (t, k) { computeAt(t, Rl, W, cm, v0); writeSlot(k + 1, W, Rl); });
      gl.bindTexture(gl.TEXTURE_2D, tex.pos);
      gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 1024, rowsPerSlot * nSlots, gl.RGBA, gl.FLOAT, texData);
    }

    // panel rectangles in canvas pixels; null if off-screen or empty
    function panelRect(p, hr, sx, sy) {
      var r = p.el.getBoundingClientRect();
      if (r.width < 2 || r.height < 2) return null;
      if (r.bottom < 0 || r.top > (window.innerHeight || 1e9) || r.right < 0 || r.left > (window.innerWidth || 1e9)) return null;
      var x = Math.round((r.left - hr.left) * sx), y = Math.round((r.top - hr.top) * sy);
      var w = Math.round(r.width * sx), h = Math.round(r.height * sy);
      return { x: x, y: canvas.height - y - h, w: w, h: h,
               cssL: r.left - hr.left, cssT: r.top - hr.top, cssW: r.width, cssH: r.height };
    }

    function quad(arr, ax, upSlot, h, x1, y1, x2, y2, wd) {
      // a thin quad on the floor from (x1,y1) to (x2,y2) in (travel, lateral) coordinates
      var dx = x2 - x1, dy = y2 - y1, l = Math.hypot(dx, dy) || 1, nx = -dy / l * wd / 2, ny = dx / l * wd / 2;
      var sx = ax.indexOf(0), sl = 3 - sx - upSlot;
      function P(a, b) { var w = [0, 0, 0]; w[sx] = a; w[sl] = b; w[upSlot] = h; arr.push(w[0], w[1], w[2]); }
      P(x1 + nx, y1 + ny); P(x1 - nx, y1 - ny); P(x2 + nx, y2 + ny);
      P(x2 + nx, y2 + ny); P(x1 - nx, y1 - ny); P(x2 - nx, y2 - ny);
    }

    function drawMarkers(pv, ax, V, P, rc, centre, fade, R, cam) {
      var mk = pv.markers, upSlot = ax.indexOf(pack.up), sx = ax.indexOf(0);
      var used = markUsed;
      if (!mk || upSlot < 0 || sx < 0 || pack.D < 3) { hideMarkDOM(0); if (readout) readout.hidden = true; return; }
      var D = pack.D, sl = 3 - sx - upSlot, latAxis = ax[sl];
      var x0 = pack.com[0], y0 = latAxis >= 0 ? pack.com[latAxis] : 0;
      var cx = comNow[0], h = pack.info.floor + 0.004;
      var red = [], ink = [], faint = [];
      var lane = 1.1 * R;
      quad(red, ax, upSlot, h + 0.001, x0, y0 - lane, x0, y0 + lane, 0.06 * R);       // start line
      var az = (cam.az || 0) * Math.PI / 180;
      var near = Math.cos(az) >= 0 ? -1 : 1;           // the lateral side nearer the camera
      function post(arr, x, y, wd, ht) {               // a thin upright quad (a distance post)
        var a = [0, 0, 0], b = [0, 0, 0];
        a[sx] = x - wd / 2; a[sl] = y; b[sx] = x + wd / 2; b[sl] = y;
        a[upSlot] = b[upSlot] = h;
        var a2 = a.slice(), b2 = b.slice(); a2[upSlot] = b2[upSlot] = h + ht;
        arr.push.apply(arr, a.concat(b, a2, a2, b, b2));
      }
      if (mk.style === 'posts') {
        var every = mk.every || 5, minor = mk.minor || 1, yr = y0 - near * 1.0 * R;   // the far side: a ruler behind the body
        var lo = Math.max(x0, cx - 7 * R), hi = cx + 7 * R;
        if (hi > lo) quad(ink, ax, upSlot, h, lo, yr, hi, yr, 0.03 * R);
        for (var m = Math.ceil((lo - x0) / minor); x0 + m * minor <= hi; m++) {
          var xm = x0 + m * minor, d = m * minor;
          if (m === 0) continue;
          var major = Math.abs(d / every - Math.round(d / every)) < 1e-6;
          if (major) {
            quad(faint, ax, upSlot, h, xm, y0 - lane, xm, y0 + lane, 0.035 * R);
            post(ink, xm, yr, 0.045 * R, 0.42 * R);
            var w3 = [0, 0, 0]; w3[sx] = xm; w3[sl] = yr; w3[upSlot] = h + 0.55 * R;
            var q = project(P, V, w3);
            if (q[2] > 0 && Math.abs(q[0]) < 0.97 && Math.abs(q[1]) < 0.95) {
              var s = markLabel(used++);
              s.textContent = Math.round(d) + ' m'; s.className = 'lihd-mlabel';
              s.style.left = (rc.cssL + (q[0] * 0.5 + 0.5) * rc.cssW) + 'px';
              s.style.top = (rc.cssT + (0.5 - q[1] * 0.5) * rc.cssH) + 'px';
              s.hidden = false;
            }
          } else {
            quad(ink, ax, upSlot, h, xm, yr - 0.13 * R, xm, yr + 0.13 * R, 0.035 * R);
          }
        }
      } else if (mk.style === 'trail') {
        var fNow = Math.min(pack.F - 1, Math.floor(time * pack.fps));
        var px = x0, py = y0;
        for (var f = 1; f <= fNow + 1; f++) {
          var nx = f <= fNow ? pack.com[f * D] : comNow[0];
          var ny = latAxis >= 0 ? (f <= fNow ? pack.com[f * D + latAxis] : comNow[latAxis]) : 0;
          if (nx < cx - 9 * R) { px = nx; py = ny; continue; }
          quad(red, ax, upSlot, h, px, py, nx, ny, 0.035 * R);
          px = nx; py = ny;
        }
      }
      if (mk.style === 'trail' || mk.readout) {
        if (!readout) { readout = document.createElement('div'); readout.className = 'lihd-readout'; el.appendChild(readout); }
        var dd = 0;
        for (var k = 0; k < D; k++) if (k !== pack.up) dd += Math.pow(comNow[k] - pack.com[k], 2);
        readout.innerHTML = '<span>from the start line</span> ' + Math.sqrt(dd).toFixed(1) + ' m';
        readout.hidden = false;
      } else if (readout) readout.hidden = true;
      markUsed = used;
      hideMarkDOM(used);
      gl.useProgram(progLine.p);
      gl.uniformMatrix4fv(progLine.u.u_view, false, V);
      gl.uniformMatrix4fv(progLine.u.u_proj, false, P);
      gl.uniform3fv(progLine.u.u_centre, centre);
      gl.uniform1f(progLine.u.u_fade, fade);
      gl.enable(gl.DEPTH_TEST); gl.depthMask(false);
      gl.bindVertexArray(vao.mark);
      [[faint, INK, 0.22], [ink, INK, 0.62], [red, ACCENT, 0.85]].forEach(function (g) {
        if (!g[0].length) return;
        gl.bindBuffer(gl.ARRAY_BUFFER, buf.mark);
        gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(g[0]), gl.DYNAMIC_DRAW);
        gl.uniform4f(progLine.u.u_col, g[1][0], g[1][1], g[1][2], g[2]);
        gl.drawArrays(gl.TRIANGLES, 0, g[0].length / 3);
      });
    }

    function drawNodeSurface(pv, ax, V, P, slot, tint, alpha, surface) {
      var u = progNode.u, M3 = pack.tris.length;
      gl.useProgram(progNode.p);
      gl.uniformMatrix4fv(u.u_view, false, V);
      gl.uniformMatrix4fv(u.u_proj, false, P);
      gl.uniform1i(u.u_pos, 0); gl.uniform1i(u.u_tri, 1); gl.uniform1i(u.u_cell, 2);
      gl.uniform1i(u.u_slotTex, slotTex); gl.uniform1i(u.u_slot, slot);
      gl.uniform3i(u.u_axes, ax[0], ax[1], ax[2]);
      gl.uniform3fv(u.u_ramp, RAMP_FLAT);
      gl.uniform3fv(u.u_base, baseRGB);
      gl.uniform1i(u.u_lit, 1);
      gl.uniform4f(u.u_tint, tint ? tint[0] : 0, tint ? tint[1] : 0, tint ? tint[2] : 0, tint ? tint[3] : 0);
      gl.uniform1f(u.u_alpha, alpha);
      var mode = tint ? (gl.uniform1i(u.u_mode, 0), 0) : colourUniforms(pv._colour);
      if (mode === 2) {
        gl.uniform1i(u.u_expand, 1);
        gl.bindVertexArray(vao.empty);
        gl.drawArrays(gl.TRIANGLES, 0, M3);
      } else {
        gl.uniform1i(u.u_expand, 0);
        gl.bindVertexArray(vao.nodeTris);
        gl.drawElements(gl.TRIANGLES, M3, gl.UNSIGNED_SHORT, 0);
      }
      if (surface === 'struts') {
        gl.depthMask(false);
        gl.uniform1i(u.u_lit, 0); gl.uniform1i(u.u_mode, 0); gl.uniform1i(u.u_expand, 0);
        gl.uniform3fv(u.u_base, INK); gl.uniform1f(u.u_alpha, 0.55);
        gl.uniform4f(u.u_tint, 0, 0, 0, 0);
        gl.bindVertexArray(vao.nodeEdges);
        gl.drawElements(gl.LINES, pack.edges.length, gl.UNSIGNED_SHORT, 0);
      }
    }
    function drawStrutsGhost(V, P, ax, a) {
      var u = progNode.u;
      gl.depthMask(false);
      gl.useProgram(progNode.p);
      gl.uniformMatrix4fv(u.u_view, false, V); gl.uniformMatrix4fv(u.u_proj, false, P);
      gl.uniform1i(u.u_pos, 0); gl.uniform1i(u.u_slotTex, slotTex); gl.uniform1i(u.u_slot, 0);
      gl.uniform3i(u.u_axes, ax[0], ax[1], ax[2]);
      gl.uniform1i(u.u_lit, 0); gl.uniform1i(u.u_mode, 0); gl.uniform1i(u.u_expand, 0);
      gl.uniform3fv(u.u_base, INK); gl.uniform1f(u.u_alpha, a); gl.uniform4f(u.u_tint, 0, 0, 0, 0);
      gl.bindVertexArray(vao.nodeEdges);
      gl.drawElements(gl.LINES, pack.edges.length, gl.UNSIGNED_SHORT, 0);
    }

    // per-node colours of the default surface (for geometry sources; null for 'cell',
    // whose colour belongs to triangles, not nodes)
    function nodeRGB(col) {
      var N = pack.N, D = pack.D, up = pack.up, rg = pack.info.range, out = new Float32Array(N * 3), n, c;
      var by = col.by || 'plain';
      if (by === 'cell') return null;
      if (by === 'axis' || by === 'height') {
        var ax = by === 'height' ? up : Math.max(0, Math.min(D - 1, col.axis | 0)), lo = rg[ax][0], span = (rg[ax][1] - lo) || 1;
        for (n = 0; n < N; n++) { c = rampRGB((rel[n * D + ax] - lo) / span); out.set(c, n * 3); }
      } else if (by === 'wheel') {
        var wa = (col.axes || [1, 2]).map(function (k) { return Math.max(0, Math.min(D - 1, k | 0)); });
        var cc = [], hh = [];
        wa.forEach(function (k) {
          var h0 = k === up ? (rg[k][1] - rg[k][0]) / 2 : Math.max(Math.abs(rg[k][0]), Math.abs(rg[k][1]));
          cc.push(k === up ? comNow[up] : 0); hh.push(h0 || 1);
        });
        for (n = 0; n < N; n++) {
          c = wheelRGB((rel[n * D + wa[0]] - cc[0]) / hh[0], (rel[n * D + wa[1]] - cc[1]) / hh[1]);
          out.set(c, n * 3);
        }
      } else {
        for (n = 0; n < N; n++) out.set(baseRGB, n * 3);
      }
      return out;
    }

    function drawPanel(i, rc) {
      var p = panels[i], pv = panelView(i), ax = pv._axes, R = pack.info.radius, D = pack.D;
      if (i === 0) markUsed = 0;
      gl.viewport(rc.x, rc.y, rc.w, rc.h);
      gl.scissor(rc.x, rc.y, rc.w, rc.h);
      gl.clearColor(0, 0, 0, 0);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      updateLabel(i);

      // camera
      var upSlot = ax.indexOf(pack.up);
      var cpos = comNow;
      if (pv.follow === false) {
        var f0 = Math.max(0, Math.min(pack.F - 1, Math.round((pv.start || 0) * pack.fps)));
        cpos = pack.com.subarray(f0 * D, f0 * D + D);
      }
      var target = ax.map(function (k) { return k < 0 ? 0 : cpos[k]; });
      if (upSlot >= 0) target[upSlot] = pack.comUpMean;
      var cam = pv.camera || {};
      if (cam.pan) for (var k = 0; k < 3; k++) target[k] += (cam.pan[k] || 0) * R;
      var az = (cam.az || 0) * Math.PI / 180;
      var el2 = Math.max(-80, Math.min(85, cam.el == null ? 14 : cam.el)) * Math.PI / 180;
      var aspect = rc.w / rc.h;
      var dist = Math.max(MIN_DIST, Math.min(MAX_DIST, cam.dist || 2.6)) * R * Math.max(1, 1.3 / aspect);
      if (upSlot < 0 && p.label) dist *= 1.12;
      var fwd = [-Math.sin(az) * Math.cos(el2), Math.cos(az) * Math.cos(el2), -Math.sin(el2)];
      var eye = [target[0] - fwd[0] * dist, target[1] - fwd[1] * dist, target[2] - fwd[2] * dist];
      var V = lookAt(eye, target, [0, 0, 1]);
      var P = perspective(28 * Math.PI / 180, aspect, Math.max(0.02, (dist - 1.6 * R) * 0.5), dist + 14 * R);
      if (upSlot < 0 && p.label) {
        // no floor: shift the picture down by 9% of the panel height so the body clears the label strip
        // (dist was raised by 12% below), clip-space y += off * w
        for (var c4 = 0; c4 < 4; c4++) P[1 + 4 * c4] += -0.18 * P[3 + 4 * c4];
      }

      gl.enable(gl.BLEND);
      gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.disable(gl.CULL_FACE);
      var fade = Math.max(5.2 * R, 1.1 * dist);
      var centre = target.slice();

      // floor (grid, or a ground line in 2D) and soft shadow, only when up is drawn
      if (upSlot >= 0) {
        updateGrid(p, ax, target, R);
        centre[upSlot] = pack.info.floor;
        gl.enable(gl.DEPTH_TEST); gl.depthMask(false);
        gl.useProgram(progLine.p);
        gl.uniformMatrix4fv(progLine.u.u_view, false, V);
        gl.uniformMatrix4fv(progLine.u.u_proj, false, P);
        gl.uniform4f(progLine.u.u_col, INK[0], INK[1], INK[2], D === 2 ? 0.7 : GRID_ALPHA);
        gl.uniform3fv(progLine.u.u_centre, centre);
        gl.uniform1f(progLine.u.u_fade, fade);
        if (D > 2) {
          // faint ink tone under the grid, fading out with it
          var pp2 = (upSlot + 1) % 3, qq2 = (upSlot + 2) % 3, ext = fade * 1.05, tone = [];
          [[-1, -1], [1, -1], [-1, 1], [-1, 1], [1, -1], [1, 1]].forEach(function (c2) {
            var w3 = [0, 0, 0]; w3[pp2] = centre[pp2] + c2[0] * ext; w3[qq2] = centre[qq2] + c2[1] * ext;
            w3[upSlot] = pack.info.floor - 0.004; tone.push(w3[0], w3[1], w3[2]);
          });
          gl.bindVertexArray(vao.mark);
          gl.bindBuffer(gl.ARRAY_BUFFER, buf.mark);
          gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(tone), gl.DYNAMIC_DRAW);
          gl.uniform4f(progLine.u.u_col, INK[0], INK[1], INK[2], FLOOR_TONE);
          gl.drawArrays(gl.TRIANGLES, 0, 6);
          gl.uniform4f(progLine.u.u_col, INK[0], INK[1], INK[2], GRID_ALPHA);
        }
        gl.bindVertexArray(p.grid.vao);
        gl.drawArrays(gl.LINES, 0, p.gridCount);
        if (upSlot === 2 && D > 2) {
          var hs = 0.95 * R, fl = pack.info.floor - 0.001, cx = comNow[ax[0]] || 0, cy = ax[1] < 0 ? 0 : comNow[ax[1]];
          var hgt = Math.max(0, comNow[pack.up] - fl);
          var sq = new Float32Array([cx - hs, cy - hs, fl, -1, -1, cx + hs, cy - hs, fl, 1, -1,
                                     cx - hs, cy + hs, fl, -1, 1, cx + hs, cy + hs, fl, 1, 1]);
          gl.bindBuffer(gl.ARRAY_BUFFER, buf.shadow);
          gl.bufferData(gl.ARRAY_BUFFER, sq, gl.DYNAMIC_DRAW);
          gl.useProgram(progShadow.p);
          gl.uniformMatrix4fv(progShadow.u.u_view, false, V);
          gl.uniformMatrix4fv(progShadow.u.u_proj, false, P);
          gl.uniform1f(progShadow.u.u_a, SHADOW_ALPHA * Math.max(0.3, 1 - hgt / (2.5 * R)));
          gl.bindVertexArray(vao.shadow);
          gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
        }
      }

      var surface = pv.surface || 'solid';
      var alpha = surface === 'solid' ? 1 : (surface === 'see-through' ? 0.3 : 0.1);

      // ghosts (3D option C): faint full bodies left behind
      if (i === 0 && pv.markers && pv.markers.style === 'ghosts' && nSlots > 1) {
        gl.enable(gl.DEPTH_TEST); gl.depthMask(true);
        var lastGX = null, lastGY = null;
        for (var g = 0; g < ghostTimes.length; g++) {
          if (ghostTimes[g] > time - 0.35) break;
          var tint = g === 0 ? [ACCENT[0], ACCENT[1], ACCENT[2], 0.55] : [PAPER[0], PAPER[1], PAPER[2], 0.6];
          drawNodeSurface(pv, ax, V, P, g + 1, tint, 1, 'solid');
          // a light time label above each copy ("start", "0.5 s", ...)
          var gf = Math.min(pack.F - 1, Math.round(ghostTimes[g] * pack.fps));
          var gp = ax.map(function (k) { return k < 0 ? 0 : pack.com[gf * D + k]; });
          if (upSlot >= 0) gp[upSlot] = pack.info.floor + 1.0 * R;
          var gq = project(P, V, gp);
          var gx = rc.cssL + (gq[0] * 0.5 + 0.5) * rc.cssW, gy = rc.cssT + (0.5 - gq[1] * 0.5) * rc.cssH;
          var clash = lastGX != null && Math.hypot(gx - lastGX, gy - lastGY) < 44;
          if (!clash && gq[2] > 0 && Math.abs(gq[0]) < 0.97 && Math.abs(gq[1]) < 0.95) {
            lastGX = gx; lastGY = gy;
            var gl1 = markLabel(markUsed++);
            gl1.textContent = g === 0 ? 'start' : ghostTimes[g].toFixed(1) + ' s';
            gl1.className = 'lihd-mlabel lihd-mlabel-light';
            gl1.style.left = (rc.cssL + (gq[0] * 0.5 + 0.5) * rc.cssW) + 'px';
            gl1.style.top = (rc.cssT + (0.5 - gq[1] * 0.5) * rc.cssH) + 'px';
            gl1.hidden = false;
          }
        }
      }

      gl.enable(gl.DEPTH_TEST);
      gl.depthMask(surface === 'solid');
      var hook = null;
      if (geomSource) {
        try {
          hook = geomSource({ P: world, rel: rel, D: D, N: pack.N, axes: ax, up: pack.up, pack: pack,
                              view: pv, time: time, com: comNow.subarray(0, D), panel: i,
                              colour: clone(pv._colour), nodeRGB: nodeRGB(pv._colour) });
        } catch (e) { console.warn('geometry source failed', e); hook = null; }
      }
      if (hook) {
        var V3 = hook.positions3.length / 3, by = pv._colour.by;
        var hm = hook.rgb ? 3 : (by === 'plain' ? 0 : (by === 'cell' ? 2 : 1));
        gl.useProgram(progHook.p);
        gl.uniformMatrix4fv(progHook.u.u_view, false, V);
        gl.uniformMatrix4fv(progHook.u.u_proj, false, P);
        gl.uniform1i(progHook.u.u_mode, hm);
        gl.uniform3fv(progHook.u.u_base, baseRGB);
        gl.uniform3fv(progHook.u.u_ramp, RAMP_FLAT);
        gl.uniform1f(progHook.u.u_alpha, alpha);
        gl.uniform1i(progHook.u.u_lit, 1);
        gl.uniform4f(progHook.u.u_tint, 0, 0, 0, 0);
        gl.bindVertexArray(vao.hook);
        gl.bindBuffer(gl.ARRAY_BUFFER, buf.hookPos);
        gl.bufferData(gl.ARRAY_BUFFER, hook.positions3, gl.DYNAMIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, buf.hookS);
        gl.bufferData(gl.ARRAY_BUFFER, hook.scalar || new Float32Array(V3), gl.DYNAMIC_DRAW);
        gl.bindBuffer(gl.ARRAY_BUFFER, buf.hookRGB);
        gl.bufferData(gl.ARRAY_BUFFER, hook.rgb || new Float32Array(V3 * 3), gl.DYNAMIC_DRAW);
        gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, hook.index, gl.DYNAMIC_DRAW);
        gl.drawElements(gl.TRIANGLES, hook.index.length,
                        hook.index instanceof Uint32Array ? gl.UNSIGNED_INT : gl.UNSIGNED_SHORT, 0);
        if (hook.ghost > 0 && surface !== 'struts') drawStrutsGhost(V, P, ax, hook.ghost);
        if (surface === 'struts') drawStrutsGhost(V, P, ax, 0.55);
      } else {
        drawNodeSurface(pv, ax, V, P, 0, null, alpha, surface);
      }
      // distance markers after the body, so the body hides what is behind it
      if (i === 0) drawMarkers(pv, ax, V, P, rc, centre, fade, R, cam);
      gl.bindVertexArray(null);
      gl.depthMask(true);
    }

    var statsN = 0;
    function draw() {
      if (!pack || !gl || gl.isContextLost()) return;
      var t0 = performance.now();
      resize();
      computeFrame();
      var hr = host.getBoundingClientRect();
      var sx = canvas.width / Math.max(1, hr.width), sy = canvas.height / Math.max(1, hr.height);
      var all = fullDirty || !playing;
      if (fullDirty) {
        gl.disable(gl.SCISSOR_TEST);
        gl.viewport(0, 0, canvas.width, canvas.height);
        gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      }
      gl.enable(gl.SCISSOR_TEST);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, tex.pos);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, tex.tri);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, tex.cell);
      gl.activeTexture(gl.TEXTURE0);
      // small panels on alternate frames when frames are slow (> 30 ms between frames)
      var heavy = multi && stats.intervalMs > 30;
      frameNo++;
      var drawn = 0;
      for (var i = 0; i < panels.length; i++) {
        var rc = panelRect(panels[i], hr, sx, sy);
        if (!rc) continue;
        if (i > 0 && !all && heavy && ((frameNo + i) & 1)) continue;
        drawPanel(i, rc);
        drawn++;
      }
      gl.disable(gl.SCISSOR_TEST);
      if (opts.measure) gl.finish();
      var ms = performance.now() - t0;
      statsN++;
      stats.frameMs = statsN < 4 ? ms : stats.frameMs * 0.9 + ms * 0.1;
      stats.panelsDrawn = drawn; stats.resScale = resScale;
      dirty = false; fullDirty = false;
      emit('frame', time);
    }
    function computeFrame() {
      computeAt(time, rel, world, comNow, view);
      writeSlot(0, world, rel);
      uploadSlot(0);
      var mk = view.markers;
      if (mk && mk.style === 'ghosts') ensureGhosts(mk);
    }

    // ----------------------------------------------------------- the loop
    function wantLoop() { return !destroyed && pack && onScreen && !document.hidden && (playing || dirty); }
    function kick() { if (!raf && wantLoop()) { lastTs = 0; lastDrawTs = 0; raf = requestAnimationFrame(tick); } }
    function tick(ts) {
      raf = 0;
      if (!wantLoop()) return;
      if (playing) {
        if (lastTs) {
          var dt = Math.min(0.1, (ts - lastTs) / 1000);
          time += dt * (view.speed == null ? 1 : view.speed);
          var dur = duration();
          if (time >= dur) time = (view.start || 0) < dur ? (view.start || 0) : 0;
        }
        lastTs = ts;
      }
      if (opts.adaptive !== false) adapt(ts);
      draw();
      if (wantLoop()) raf = requestAnimationFrame(tick);
    }
    function duration() { return pack ? (pack.F - 1) / pack.fps : 0; }
    function play() {
      if (destroyed) return;
      showOverlay(false);
      if (!playing) { playing = true; emit('play'); }
      kick();
    }
    function pause() { if (playing) { playing = false; fullDirty = true; emit('pause'); } }
    function seek(t) {
      time = Math.max(0, Math.min(duration() || 0, +t || 0));
      dirty = true; fullDirty = true; kick();
    }

    // ------------------------------------------------------- interaction
    var pointers = new Map(), pinch0 = null, down = null;
    function setCam(c) {
      merge(view.camera, c);
      view.camera.el = Math.max(2, Math.min(85, view.camera.el));
      view.camera.dist = Math.max(MIN_DIST, Math.min(MAX_DIST, view.camera.dist));
      invalidate(); kick(); emit('view', clone(view));
    }
    function panelOf(t) {
      for (var i = 0; i < panels.length; i++) if (panels[i].el === t || panels[i].el.contains(t)) return i;
      return -1;
    }
    function addL(t, type, fn, o) { t.addEventListener(type, fn, o); cleanups.push(function () { t.removeEventListener(type, fn, o); }); }
    if (controls !== 'none') {
      addL(host, 'pointerdown', function (e) {
        if (e.target.closest && e.target.closest('button, a, input, select, label')) return;
        if (e.target !== canvas && panelOf(e.target) < 0) return;
        pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
        down = { x: e.clientX, y: e.clientY, t: performance.now(), panel: panelOf(e.target), moved: 0 };
        try { host.setPointerCapture(e.pointerId); } catch (_) {}
        if (pointers.size === 2) {
          var p = Array.from(pointers.values());
          pinch0 = { d: Math.hypot(p[0].x - p[1].x, p[0].y - p[1].y), dist: view.camera.dist,
                     y: (p[0].y + p[1].y) / 2, el: view.camera.el };
        }
        host.classList.add('lihd-dragging');
      });
      addL(host, 'pointermove', function (e) {
        var prev = pointers.get(e.pointerId);
        if (!prev) return;
        var now = { x: e.clientX, y: e.clientY };
        pointers.set(e.pointerId, now);
        if (down) down.moved += Math.abs(now.x - prev.x) + Math.abs(now.y - prev.y);
        if (pointers.size === 1) {
          var dx = now.x - prev.x, dy = now.y - prev.y;
          setCam({ az: view.camera.az - dx * 0.35,
                   el: view.camera.el + (e.pointerType === 'touch' ? 0 : dy * 0.3) });
        } else if (pointers.size === 2 && pinch0) {
          var p = Array.from(pointers.values());
          var d = Math.hypot(p[0].x - p[1].x, p[0].y - p[1].y);
          setCam({ dist: pinch0.dist * pinch0.d / Math.max(10, d),
                   el: pinch0.el + ((p[0].y + p[1].y) / 2 - pinch0.y) * 0.3 });
        }
      });
      var up = function (e) {
        var had = pointers.has(e.pointerId);
        pointers.delete(e.pointerId);
        if (pointers.size < 2) pinch0 = null;
        if (!pointers.size) host.classList.remove('lihd-dragging');
        if (had && down && e.type === 'pointerup' && down.moved < 6 && performance.now() - down.t < 500 && down.panel >= 0) {
          emit('panelclick', down.panel);
        }
        if (!pointers.size) down = null;
      };
      addL(host, 'pointerup', up); addL(host, 'pointercancel', up);
      addL(host, 'wheel', function (e) {
        if (panelOf(e.target) < 0 && e.target !== canvas) return;
        e.preventDefault();
        setCam({ dist: view.camera.dist * Math.exp(e.deltaY * (e.deltaMode ? 0.05 : 0.0012)) });
      }, { passive: false });
      addL(host, 'dblclick', function (e) { if (panelOf(e.target) >= 0) resetCamera(); });
    }
    function resetCamera() { view.camera = clone(homeCamera); invalidate(); kick(); emit('view', clone(view)); }

    // visibility: pause drawing when off-screen or the tab is hidden; redraw on scroll
    var io = null, ro = null;
    if ('IntersectionObserver' in window) {
      io = new IntersectionObserver(function (ents) {
        onScreen = ents[ents.length - 1].isIntersecting; if (onScreen) { fullDirty = true; dirty = true; kick(); }
      });
      io.observe(host);
    }
    if ('ResizeObserver' in window) { ro = new ResizeObserver(function () { fullDirty = true; dirty = true; kick(); }); ro.observe(host); }
    addL(document, 'visibilitychange', function () { if (!document.hidden) { fullDirty = true; dirty = true; kick(); } });
    if (multi) addL(window, 'scroll', function () { if (!playing) { fullDirty = true; dirty = true; kick(); } }, { passive: true });

    // a lost GL context (GPU reset, too many pages) is rebuilt when the browser restores it
    addL(canvas, 'webglcontextlost', function (e) { e.preventDefault(); });
    addL(canvas, 'webglcontextrestored', function () {
      if (destroyed) return;
      try {
        texData = null; ghostKey = '';
        panels.forEach(function (p) { p.grid = null; p.gridKey = ''; });
        initGL();
        if (pack) { uploadStatic(); invalidate(); kick(); }
      } catch (e) { console.warn(e); }
    });

    // ------------------------------------------------------------- start
    function setPanelView(i, partial) {
      if (i === 0) { viewer.setView(partial); return; }
      merge(panels[i].partial, partial || {});
      invalidate(); kick();
    }
    var viewer = {
      ready: null,
      setView: function (partial) {
        merge(view, partial || {});
        if (partial && partial.camera) { homeCamera = clone(view.camera); userCamera = true; }
        if (partial && 'start' in partial && !playing) time = view.start || 0;
        if (partial && 'markers' in partial) ghostKey = '';
        invalidate(); kick(); emit('view', clone(view));
      },
      getView: function () { return clone(view); },
      panels: panels.map(function (p, i) {
        return {
          index: i, el: p.el,
          getView: function () { if (!pack) return clone(view); var v = clone(panelView(i)); delete v._axes; delete v._colour; return v; },
          setView: function (partial) { setPanelView(i, partial); },
          setLabel: function (html) { panels[i].label = html; panels[i].legendKey = ''; dirty = true; kick(); }
        };
      }),
      swapPanels: function (i, j) {
        if (i === j || !panels[i] || !panels[j]) return;
        function get(k) {
          if (k === 0) return { axes: view.axes ? view.axes.slice() : (pack ? axesOf(view) : null), colour: clone(view.colour), label: panels[0].label };
          var pa = panels[k].partial;
          return { axes: pa.axes ? pa.axes.slice() : null, colour: pa.colour ? clone(pa.colour) : null, label: panels[k].label };
        }
        function put(k, s) {
          if (k === 0) { view.axes = s.axes; if (s.colour) view.colour = s.colour; }
          else { panels[k].partial.axes = s.axes; if (s.colour) panels[k].partial.colour = s.colour; }
          panels[k].label = s.label; panels[k].legendKey = '';
        }
        var a = get(i), b = get(j);
        put(i, b); put(j, a);
        invalidate(); kick(); emit('view', clone(view));
      },
      play: play, pause: pause, seek: seek, resetCamera: resetCamera, on: on,
      setGeometrySource: function (fn) { geomSource = typeof fn === 'function' ? fn : null; invalidate(); kick(); },
      snapshot: function (o) {
        o = o || {};
        return new Promise(function (res, rej) {
          if (!pack) { rej(new Error('not ready')); return; }
          fullDirty = true; draw();
          var src = canvas;
          if (multi && !o.all) {
            var hr = host.getBoundingClientRect(), r = el.getBoundingClientRect();
            var sx = canvas.width / hr.width, sy = canvas.height / hr.height;
            var c2 = document.createElement('canvas');
            c2.width = Math.round(r.width * sx); c2.height = Math.round(r.height * sy);
            c2.getContext('2d').drawImage(canvas, Math.round((r.left - hr.left) * sx), Math.round((r.top - hr.top) * sy),
                                          c2.width, c2.height, 0, 0, c2.width, c2.height);
            src = c2;
          }
          src.toBlob(function (b) { if (b) res(b); else rej(new Error('snapshot failed')); }, 'image/png');
        });
      },
      destroy: function () {
        if (destroyed) return;
        destroyed = true; playing = false;
        if (raf) cancelAnimationFrame(raf);
        cleanups.forEach(function (f) { f(); });
        if (io) io.disconnect(); if (ro) ro.disconnect();
        if (gl && !gl.isContextLost()) { var ext = gl.getExtension('WEBGL_lose_context'); if (ext) ext.loseContext(); }
        if (canvas.parentNode) canvas.parentNode.removeChild(canvas);
        if (overlay && overlay.parentNode) overlay.parentNode.removeChild(overlay);
        if (readout && readout.parentNode) readout.parentNode.removeChild(readout);
        markLabels.forEach(function (s) { if (s.parentNode) s.parentNode.removeChild(s); });
        panels.forEach(function (p) { if (p.labelEl && p.labelEl.parentNode) p.labelEl.parentNode.removeChild(p.labelEl); });
        host.classList.remove('lihd-dragging');
        listeners = {}; gl = null; pack = null;
      }
    };
    Object.defineProperty(viewer, 'time', { get: function () { return time; }, set: seek });
    Object.defineProperty(viewer, 'playing', { get: function () { return playing; } });
    Object.defineProperty(viewer, 'duration', { get: duration });
    Object.defineProperty(viewer, 'resolutionScale', { get: function () { return resScale; } });
    Object.defineProperty(viewer, 'pack', { get: function () { return pack; } });
    Object.defineProperty(viewer, 'stats', { get: function () { return clone(stats); } });
    Object.defineProperty(viewer, 'canvas', { get: function () { return canvas; } });

    viewer.ready = Promise.resolve().then(function () {
      initGL();
      return loadPack(opts.pack);
    }).then(function (p) {
      if (destroyed) return viewer;
      pack = p;
      if (!opts.colour) baseRGB = hexRGB(p.info.colour || DIM_COLOURS[p.D] || '#31688e');
      if (p.D === 2 && !userCamera) { view.camera = { az: 0, el: 4, dist: 3.0 }; homeCamera = clone(view.camera); }
      uploadStatic();
      invalidate();
      emit('load', p);
      time = Math.min(view.start || 0, duration());
      draw();
      var auto = opts.autoplay !== false;
      if (auto && !reduced) play(); else if (reduced && auto) showOverlay(true);
      return viewer;
    });
    viewer.ready.catch(function () {});
    return viewer;
  }

  window.LIHD = {
    version: '1.0',
    loadPack: loadPack,
    createViewer: createViewer,
    DIM_COLOURS: DIM_COLOURS,
    RAMP: RAMP.slice(),
    AXIS_LETTERS: AXN.slice(),
    DEFAULT_VIEW: clone(DEFAULT_VIEW),
    wheelRGB: wheelRGB,
    rampRGB: rampRGB,
    cellRGB: cellRGB,
    drawWheelLegend: drawWheelLegend,
    rampCSS: rampCSS,
    ralkerHTML: ralkerHTML
  };
})();
