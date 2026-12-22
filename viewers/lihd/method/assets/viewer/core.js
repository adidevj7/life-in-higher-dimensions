/* =======================================================================
 * core.js: the shared core of the live figures of the Method tab.
 *
 * Each figure is a <div class="live-fig" data-mode="..."> in the page. The core
 * mounts it, builds its control bar, and, when the figure comes near the
 * viewport, loads three.js, the figure's mode (modes/<mode>.js) and its data.
 * It hands the mode a "slot": a scene, a camera, panels and small helpers. A
 * mode never touches the renderer: it fills slot.scene, aims slot.camera and
 * writes its geometry in frame(); stage.js draws every slot with one WebGL
 * context.
 *
 * Shared look, available to every mode:
 *   - the C(D+1,3) triangles of a D-simplex (ten for a 4-simplex: TRI5),
 *   - face shade |n.L| with L = normalise(0.38, 0.86, 0.34),
 *   - face colour lerp(lo, hi, 0.18 + 0.82*shade),
 *   - one hue per cell, frac(i*phi), at saturation 0.54 and lightness 0.33/0.76,
 *   - a cold-to-warm ramp for height and a turbo ramp for a dropped axis, both
 *     through the same two lightnesses so every colour mode is lit alike.
 *
 * Public surface: window.lihdMethod.
 * ==================================================================== */

/* three.js, OrbitControls and the stage are loaded only when the first figure
   comes within 1.5 viewports (see nearViewport), so a first load of the page
   fetches only this file, the control bar and the stylesheet. The control bar
   is imported at once because it is built at mount time to reserve its own
   height. */
import { buildBar, LATCH_WORDS } from './controls.js';

let THREE = null, OrbitControls = null, Stage = null;
let ENGINE = null;
/** fetch three + OrbitControls + the stage, once, and only when a slot is near. */
function loadEngine() {
  if (ENGINE) return ENGINE;
  ENGINE = Promise.all([
    import('./vendor/three.module.js'),
    import('./vendor/OrbitControls.js'),
    import('./stage.js')
  ]).then(([three, oc, st]) => {
    THREE = three; OrbitControls = oc.OrbitControls; Stage = st.Stage;
    return three;
  });
  return ENGINE;
}

/* ---- constants shared by every mode --------------------------------- */
export const AX = ['X', 'Y', 'Z', 'W', 'V', 'U', 'T'];
export const PHI = 0.6180339887498949;
export const LIGHT = (() => { const v = [0.38, 0.86, 0.34]; const n = Math.hypot(...v); return v.map(x => x / n); })();

/* the C(k,3) triangles of k points: 10 for the five points of a 4-simplex.
   Every one lies inside the hull, so with a depth buffer the silhouette and the
   outer surface come out right. */
export function triIndices(k) {
  const t = [];
  for (let a = 0; a < k; a++) for (let b = a + 1; b < k; b++) for (let c = b + 1; c < k; c++) t.push(a, b, c);
  return new Uint8Array(t);
}
export const TRI5 = triIndices(5);

/* ---- colour ----------------------------------------------------------- */
export function hsl2rgb(h, s, l) {
  if (s === 0) return [l, l, l];
  const q = l < 0.5 ? l * (1 + s) : l + s - l * s, p = 2 * l - q;
  const f = t => {
    t = (t % 1 + 1) % 1;
    if (t < 1 / 6) return p + (q - p) * 6 * t;
    if (t < 1 / 2) return q;
    if (t < 2 / 3) return p + (q - p) * (2 / 3 - t) * 6;
    return p;
  };
  return [f(h + 1 / 3), f(h), f(h - 1 / 3)];
}
export function rgb2hs(r, g, b) {
  const mx = Math.max(r, g, b), mn = Math.min(r, g, b), l = (mx + mn) / 2;
  if (mx === mn) return [0, 0];
  const dd = mx - mn;
  const s = l > 0.5 ? dd / (2 - mx - mn) : dd / (mx + mn);
  let h;
  if (mx === r) h = (g - b) / dd + (g < b ? 6 : 0);
  else if (mx === g) h = (b - r) / dd + 2;
  else h = (r - g) / dd + 4;
  return [h / 6, s];
}
/* cold->warm ramp for height */
export const COLDWARM = [[0x0b, 0x1e, 0x6b], [0x1e, 0x6f, 0xd9], [0x35, 0xc6, 0xe8],
                        [0xf2, 0xe7, 0x50], [0xf9, 0x8b, 0x1e], [0xd7, 0x19, 0x1c]];
/* blue->green->yellow->red (turbo) */
export const TURBO = [[0x3b, 0x4c, 0xc0], [0x22, 0xc5, 0x5e], [0xea, 0xb3, 0x08], [0xef, 0x44, 0x44]];
export function rampAt(stops, t) {
  t = Math.min(1, Math.max(0, t)) * (stops.length - 1);
  const i = Math.min(stops.length - 2, Math.floor(t)), f = t - i;
  return [0, 1, 2].map(k => (stops[i][k] + (stops[i + 1][k] - stops[i][k]) * f) / 255);
}
export function rampTable(stops) {
  const out = new Float32Array(256 * 6);
  for (let i = 0; i < 256; i++) {
    const [h, s] = rgb2hs(...rampAt(stops, i / 255));
    const lo = hsl2rgb(h, Math.max(s, 0.35), 0.33), hi = hsl2rgb(h, Math.max(s, 0.35), 0.76);
    out.set([lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]], i * 6);
  }
  return out;
}
export function cellPairs(C) {                 /* golden-ratio wheel, one hue per cell */
  const out = new Float32Array(C * 6);
  for (let c = 0; c < C; c++) {
    const h = (c * PHI) % 1;
    const lo = hsl2rgb(h, 0.54, 0.33), hi = hsl2rgb(h, 0.54, 0.76);
    out.set([lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]], c * 6);
  }
  return out;
}

/* ---- packs ----------------------------------------------------------
   A pack is a JSON header and the binary file it names (int16 positions
   [F][N][D], then uint16 cells [C][D+1]). Each URL is fetched once and shared
   by every slot that names it. */
const PACKS = new Map();
export function loadPack(url) {
  const key = new URL(url, location.href).href;
  if (PACKS.has(key)) return PACKS.get(key);
  const p = (async () => {
    const meta = await (await fetch(key, { cache: 'force-cache' })).json();
    const bin = new URL(meta.bin.file, key).href;
    const buf = await (await fetch(bin, { cache: 'force-cache' })).arrayBuffer();
    const D = meta.dim, T = meta.frames, N = meta.nodes, C = meta.cells, K = D + 1;
    const pos = new Int16Array(buf, meta.bin.pos.offset, T * N * D);
    const cells = new Uint16Array(buf, meta.bin.cells.offset, C * K);
    if (pos.length !== T * N * D || cells.length !== C * K) throw new Error('pack payload size mismatch: ' + key);
    const q = meta.bin.pos.scale;
    /* global per-axis range of the stored coordinates, so a scalar colour means
       the same thing in every frame instead of flickering with a per-frame range */
    const amin = new Float64Array(D).fill(1e9), amax = new Float64Array(D).fill(-1e9);
    for (let i = 0; i < pos.length; i++) {
      const k = i % D, v = pos[i] * q;
      if (v < amin[k]) amin[k] = v;
      if (v > amax[k]) amax[k] = v;
    }
    const pack = { url: key, meta, D, T, N, C, K, pos, cells, q, com: meta.com, amin, amax, tri: triIndices(K) };

    /* Per frame and per cell, the minimum and maximum of one coordinate, so a
       section can reject a cell without looking at its vertices. Built when
       first asked for, kept per axis and shared by every slot using the pack. */
    const RANGES = new Map();
    pack.cellRange = d => {
      d = d | 0;
      if (RANGES.has(d)) return RANGES.get(d);
      const out = new Float32Array(T * C * 2);
      for (let t = 0; t < T; t++) {
        const base = t * N * D, ob = t * C * 2;
        for (let c = 0; c < C; c++) {
          let lo = Infinity, hi = -Infinity;
          for (let v = 0; v < K; v++) {
            const z = pos[base + cells[c * K + v] * D + d] * q;
            if (z < lo) lo = z;
            if (z > hi) hi = z;
          }
          out[ob + c * 2] = lo;
          out[ob + c * 2 + 1] = hi;
        }
      }
      RANGES.set(d, out);
      return out;
    };
    pack.cellRangeAxes = () => [...RANGES.keys()];
    return pack;
  })();
  PACKS.set(key, p);
  return p;
}

/* ---- modes ---------------------------------------------------------- */
const MODES = new Map();
const PENDING = new Map();
export function registerMode(name, def) {
  if (!def || typeof def.init !== 'function') throw new Error('mode ' + name + ' needs an init(slot, opts)');
  MODES.set(name, def);
  const waiters = PENDING.get(name);
  if (waiters) { PENDING.delete(name); waiters.forEach(fn => fn(def)); }
  return def;
}
async function getMode(name) {
  if (MODES.has(name)) return MODES.get(name);
  const wait = new Promise(res => {
    const a = PENDING.get(name) || [];
    a.push(res); PENDING.set(name, a);
  });
  /* a mode registers itself at module scope; a default export is accepted too */
  const mod = await import(new URL('./modes/' + name + '.js', import.meta.url).href);
  if (!MODES.has(name) && mod && mod.default) registerMode(name, mod.default);
  return MODES.has(name) ? MODES.get(name) : wait;
}

/* ---- slots ---------------------------------------------------------- */
const SLOTS = [];
let stage = null;
export const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

function ensureStage() { if (!stage) stage = new Stage(); return stage; }

function readOpts(el) {
  const o = {};
  for (const k in el.dataset) o[k] = el.dataset[k];
  return o;
}
const num = (v, d) => (v == null || v === '' || isNaN(+v) ? d : +v);

function mountEl(el) {
  if (el.__figSlot) return el.__figSlot;
  const opts = readOpts(el);
  const view = document.createElement('div');
  view.className = 'live-fig-view';
  view.tabIndex = 0;
  view.setAttribute('role', 'img');
  view.setAttribute('aria-label', opts.label || (opts.mode + ' view'));
  if (opts.aspect) view.style.aspectRatio = opts.aspect.replace(':', '/');
  if (opts.height) { view.style.aspectRatio = 'auto'; view.style.height = num(opts.height, 300) + 'px'; }

  const panels = document.createElement('div');
  panels.className = 'live-fig-panels';
  panels.style.gridTemplateColumns = '1fr';
  const overlay = document.createElement('div');
  overlay.className = 'live-fig-overlay';
  const axes = document.createElement('div'); axes.className = 'live-fig-axes';
  const hint = document.createElement('div'); hint.className = 'live-fig-hint';
  overlay.append(axes, hint);
  const fb = document.createElement('div'); fb.className = 'live-fig-fallback'; fb.hidden = true;
  view.append(panels, overlay, fb);

  /* The axes line (left) and the hint (right) sit on the view's top edge.
     Their height is measured and published as --hs-top on the slot: the
     stylesheet starts the panels below it, and a canvas mode reads
     slot.topChrome() and letterboxes its picture below it. */
  let chromeH = -1;
  function measureChrome() {
    /* The axes line and the hint are screen-reader-only (see the last rule of
       viewer.css), so they reserve no band. */
    const h = 0;
    /* 1 px of overlay padding above the text, 3 px of air below it */
    const v = h ? Math.ceil(h + 4) : 0;
    if (v === chromeH) return chromeH;
    chromeH = v;
    el.style.setProperty('--hs-top', v + 'px');
    if (slot) {
      slot.invalidate();
      if (slot.ready && slot.def && slot.def.resize) {
        try { slot.def.resize(slot); } catch (err) { console.error(err); }
      }
    }
    return v;
  }
  if ('ResizeObserver' in window) {
    const ro = new ResizeObserver(() => measureChrome());
    ro.observe(axes); ro.observe(hint);
  }

  /* the bar is built before the slot literal exists, so it is handed a thin
     forwarder rather than the slot; ui.slider() needs setLatched through it,
     which is how touching any slider takes the parameter over from the scroll. */
  const ui = buildBar({
    get state() { return slot.state; },
    setPlaying: v => slot.setPlaying(v),
    show: (f, s) => slot.show(f, s),
    setLatched: (v, o) => slot.setLatched(v, o)
  }, opts.ui || 'full');
  el.classList.add('live-fig');
  el.dataset.ready = '0';
  el.prepend(view, ui.root);

  /* scene and camera need three.js, which is loaded later: start() builds
     them when the slot comes within 1.5 viewports, before def.init. The view
     box, the bar and the caption are already laid out by then, so nothing
     moves when they arrive. */
  let scene = null, camera = null;

  const slot = {
    el, view, panelsEl: panels, ui,
    get THREE() { return THREE; },
    id: el.id || opts.mode + '-' + SLOTS.length,
    mode: opts.mode, opts, controls: null, pack: null, def: null,
    get scene() { return scene; }, set scene(v) { scene = v; },
    get camera() { return camera; }, set camera(v) { camera = v; },
    /** called by start() once three is in: the slot's own scene and camera.
        The default single panel is the view itself, so it gets them too. */
    _buildScene() {
      if (scene) return;
      scene = new THREE.Scene();             /* no scene.background, on purpose */
      camera = new THREE.PerspectiveCamera(38, 16 / 9, 0.05, 400);
      if (slot.panels.length === 1 && slot.panels[0].el === view) {
        slot.panels[0].scene = scene; slot.panels[0].camera = camera;
      }
    },
    ready: false, visible: true, dirty: true,
    frames: 0, dt: 1 / 25, loopMs: 0,
    panels: [{ el: view, index: 0, camera: null, scene: null,
               setLabel() { return null; } }],   /* replaced by setPanels() */
    stats: { ms: 0, last: 0 },
    state: { frame: 0, time: 0, playing: false, param: num(opts.p, 0), paramValue: 0, armed: false, latched: false },
    latchWords: LATCH_WORDS,
    latchNoun: (opts.latchNoun || ('THE ' + (opts.param || 'PARAMETER'))).toUpperCase(),
    onScreen: false,

    invalidate() { slot.dirty = true; if (stage) stage.invalidate(); },

    setClock(frames, dt) {
      slot.frames = frames | 0; slot.dt = dt || slot.dt;
      ui.setScrubRange(Math.max(0, slot.frames - 1));
      slot.stamp();
    },
    stamp() {
      if (!slot.frames) return;
      const secs = (slot.frames - 1) * slot.dt;
      ui.setClock((slot.state.frame * slot.dt).toFixed(2) + ' / ' + secs.toFixed(2) + ' S');
    },
    show(f, fromScrub) {
      if (!slot.frames) return;
      slot.state.frame = Math.max(0, Math.min(slot.frames - 1, f | 0));
      slot.state.time = slot.state.frame * slot.dt;
      if (!fromScrub) ui.setScrub(slot.state.frame);
      slot.stamp();
      slot.invalidate();
    },
    setPlaying(v) {
      if (!slot.frames) return;
      slot.state.playing = !!v;
      slot.loopMs = performance.now();
      ui.setPlaying(slot.state.playing);
      slot.invalidate();
    },
    advance(now) {                              /* called by the stage each rAF */
      const adv = Math.floor((now - slot.loopMs) / (slot.dt * 1000));
      if (adv > 0) { slot.loopMs += adv * slot.dt * 1000; slot.show((slot.state.frame + adv) % slot.frames); }
    },

    /* p in [0,1]: the scroll-bound parameter. scroll-binding.js calls this;
       nothing here reads the scroll position itself. */
    setScrollParam(p) {
      p = p < 0 ? 0 : p > 1 ? 1 : p;
      slot.state.param = p;
      const from = num(opts.from, 0), to = num(opts.to, 1);
      slot.state.paramValue = from + p * (to - from);
      /* A slot whose init() has not finished has no geometry to move, so p is
         only recorded here; start() applies it when init() returns. */
      if (slot.ready && slot.def && slot.def.param) slot.def.param(slot, p);
      else if (slot.ready && slot.frames) slot.show(Math.round(p * (slot.frames - 1)));
      /* A mode that defines param() writes its own readout; this plain
         "NAME: value" readout is for modes without one. */
      if (opts.param && !(slot.def && slot.def.param)) {
        ui.setReadout(opts.param.toUpperCase() + ': ' + slot.state.paramValue.toFixed(3));
      }
      slot.invalidate();
      return slot.state.paramValue;
    },

    /* a mode asks for n sub-rectangles; by default they share the slot's
       camera. Give a panel its own camera or scene to break the link. */
    setPanels(n, o = {}) {
      panels.innerHTML = '';
      const cols = o.cols || Math.ceil(Math.sqrt(n));
      panels.style.gridTemplateColumns = 'repeat(' + cols + ', 1fr)';
      panels.style.gridTemplateRows = o.rows ? 'repeat(' + o.rows + ', 1fr)' : '';
      if (o.gap != null) panels.style.gap = o.gap + 'px';
      /* `interactive` gives the panel divs their pointer events back (the
         stylesheet turns the whole layer off) so a mode can hover or click one.
         Events still bubble to the view, so OrbitControls keeps every drag. */
      panels.style.pointerEvents = o.interactive ? 'none' : '';
      const pick = (v, i) => (typeof v === 'function' ? v(i) : Array.isArray(v) ? v[i] : v);
      slot.panels = [];
      for (let i = 0; i < n; i++) {
        const d = document.createElement('div');
        d.className = 'live-fig-panel';
        if (o.interactive) {
          d.style.pointerEvents = 'auto';
          d.style.userSelect = 'none';      /* a drag is an orbit, not a selection */
        }
        panels.appendChild(d);
        const p = {
          el: d, index: i,
          camera: (o.cameras === true ? new THREE.PerspectiveCamera(38, 16 / 9, 0.05, 400)
                                      : pick(o.cameras, i)) || slot.camera,
          scene: pick(o.scenes, i) || slot.scene,
          /* a label sits at the top or at the bottom of its panel; `where`
             picks which */
          setLabel(text, where) {
            let t = d.querySelector('.t');
            if (!t) { t = document.createElement('span'); t.className = 't'; d.appendChild(t); }
            if (t.textContent !== text) t.textContent = text == null ? '' : text;
            if (where === 'bottom') { t.style.top = 'auto'; t.style.bottom = '1px'; }
            else if (where === 'top') { t.style.top = ''; t.style.bottom = ''; }
            return t;
          }
        };
        if (o.labels && o.labels[i] != null) p.setLabel(o.labels[i], o.labelAt);
        slot.panels.push(p);
      }
      slot.invalidate();
      return slot.panels;
    },

    /* the panel under a client point, or null */
    panelAt(x, y) {
      for (const p of slot.panels) {
        const r = p.el.getBoundingClientRect();
        if (x >= r.left && x <= r.right && y >= r.top && y <= r.bottom) return p;
      }
      return null;
    },

    /* aim the camera at a body of radius `radius` centred at height `cy` */
    frameOn(radius, cy, o = {}) {
      const c = slot.controls, cam = o.camera || slot.camera;
      const dist = o.dist != null ? o.dist : radius * (o.k || 2.5);
      const az = o.az != null ? o.az : 0.58, el2 = o.el != null ? o.el : 0.30;
      if (c) c.target.set(0, cy || 0, 0);
      const tx = c ? c.target.x : 0, ty = c ? c.target.y : (cy || 0), tz = c ? c.target.z : 0;
      cam.position.set(tx + dist * Math.cos(el2) * Math.sin(az),
                       ty + dist * Math.sin(el2),
                       tz + dist * Math.cos(el2) * Math.cos(az));
      if (c) {
        if (o.min != null) c.minDistance = o.min;
        if (o.max != null) c.maxDistance = o.max;
        c.update();
      }
      slot.invalidate();
      return cam;
    },

    /* swap the camera drawn by every panel that shares the slot camera.
       OrbitControls cannot drive an orthographic camera here (the wheel zoom
       works on a distance), so slot.orbit({ortho: true}) keeps the
       perspective camera for the controls and makes an orthographic camera
       follow it; this is the manual swap for anything else. */
    setCamera(cam) {
      const old = slot.camera;
      slot.camera = cam;
      for (const p of slot.panels) if (p.camera === old) p.camera = cam;
      if (slot.controls) { slot.controls.object = cam; slot.controls.update(); }
      slot.invalidate();
      return cam;
    },

    /* called by the stage immediately before def.frame(), so a mode reading
       slot.ocam (its quaternion, say) sees this frame's value. No-op unless
       slot.orbit({ortho:true}) asked for it. */
    syncCamera() {
      const oc = slot.ocam;
      if (!oc) return null;
      const box = (slot.panels[0] || { el: view }).el.getBoundingClientRect();
      const A = Math.max(0.2, (box.width || 16) / (box.height || 9));
      const h = slot.orthoHalfHeight ? slot.orthoHalfHeight(A) : slot.orthoH;
      const c = slot.controls;
      const d = slot.camera.position.distanceTo(c.target);
      const zoom = (slot.orthoBase || 1) / Math.max(1e-6, d);
      oc.position.copy(c.target);
      oc.quaternion.copy(slot.camera.quaternion);
      const hh = h / zoom, hw = hh * A;
      if (oc.left !== -hw || oc.top !== hh) { oc.left = -hw; oc.right = hw; oc.top = hh; oc.bottom = -hh; }
      oc.updateProjectionMatrix();
      oc.updateMatrixWorld();
      return oc;
    },

    /* the take-over latch. Touching a control latches the slot and the scroll
       stops driving it:
       - slot.latched / slot.setLatched(v) is the whole state,
       - the badge shows it, in the standard wording,
       - re-linking replays the last scroll parameter, so the figure returns
         to where the page says it should be,
       - scrolling the figure fully out of view releases it (see the observer
         in start(); a mode's own def.visible hook is called too). */
    setLatched(v, opts2 = {}) {
      v = !!v;
      if (slot.state.latched === v) return v;
      slot.state.latched = v;
      if (slot.latch) slot.latch.set(v, slot.latchWords, slot.latchNoun);
      if (slot.def && slot.def.latch) slot.def.latch(slot, v);
      if (!v && opts2.replay !== false) {
        if (slot.def && slot.def.param) slot.def.param(slot, slot.state.param);
        else slot.setScrollParam(slot.state.param);
      }
      slot.invalidate();
      return v;
    },

    /* a mode's read-only measurement surface for tests; it also marks the
       slot with data-debug. */
    setDebug(obj) {
      slot.debug = obj;
      slot.el.dataset.debug = obj ? '1' : '0';
      return obj;
    },

    orbit(o = {}) {                             /* OrbitControls on the DIV, not the canvas */
      const c = new OrbitControls(slot.camera, view);
      c.enableDamping = true; c.dampingFactor = 0.12;
      c.enablePan = false;
      c.enableZoom = false;                     /* the wheel is handled below, on our terms */
      c.rotateSpeed = 0.85;
      c.autoRotate = !!o.autoRotate && !reducedMotion;
      c.touches = { ONE: THREE.TOUCH.ROTATE, TWO: THREE.TOUCH.DOLLY_ROTATE };
      c.addEventListener('change', () => slot.invalidate());
      /* On a touch screen one finger scrolls the page, so the scroll-driven
         parameter still works on a phone; one finger across orbits; two
         fingers pinch. OrbitControls sets touch-action:none, which would block
         page scrolling, so it is set to pan-y: vertical panning stays with the
         browser and horizontal movement goes to the control. */
      view.style.touchAction = 'pan-y';
      slot.controls = c;

      /* An orthographic camera, for a mode whose sections must be compared by
         eye. The perspective camera stays as the orbit rig and is never drawn;
         one OrthographicCamera follows its orientation and reads its zoom off
         the rig's distance, so the wheel zoom keeps working and every panel can
         share one camera object. */
      if (o.ortho) {
        const oc = slot.ocam = new THREE.OrthographicCamera(-1, 1, 1, -1,
          o.near != null ? o.near : -60, o.far != null ? o.far : 60);
        oc.up.set(0, 1, 0);
        slot.orthoBase = o.base || 10;
        slot.orthoH = o.halfHeight || 1;
        if (o.halfHeightFn) slot.orthoHalfHeight = o.halfHeightFn;
        c.minDistance = slot.orthoBase / 3;
        c.maxDistance = slot.orthoBase * 3;
        slot.syncCamera();
      }
      return c;
    },

    setAxes(t) { axes.textContent = t; measureChrome(); },
    setHint(t) { hint.textContent = t; measureChrome(); },
    /** the height in CSS px of the axes/hint band that a mode keeps its own
        headline and panel labels clear of */
    topChrome() { return measureChrome(); },
    setCaption(t) { ui.setCaption(t); },
    fail(msg) { fb.textContent = msg; fb.hidden = false; slot.el.dataset.ready = 'fail'; },
    opt(name, d) { return opts[name] == null ? d : opts[name]; },
    optNum(name, d) { return num(opts[name], d); },

    dispose() {
      if (slot.def && slot.def.dispose) slot.def.dispose(slot);
      if (slot._visIO) slot._visIO.disconnect();
      if (slot._lazyIO) slot._lazyIO.disconnect();
      if (slot.controls) slot.controls.dispose();
      if (stage) stage.remove(slot);
      const i = SLOTS.indexOf(slot); if (i >= 0) SLOTS.splice(i, 1);
      delete el.__figSlot;
    }
  };
  Object.defineProperty(slot, 'latched', { get: () => slot.state.latched, enumerable: true });
  el.__figSlot = slot;
  view.__figSlot = slot;
  chromeH = -1; measureChrome();
  SLOTS.push(slot);
  armWheel(slot);
  return slot;
}

/* ---- the wheel ---------------------------------------------------------
   The wheel scrolls the page until this view has been clicked (or ctrl/cmd is
   held, the usual "zoom this" gesture). Esc, leaving the window or a click
   outside give it back to the page. Nothing is prevented while the view is not
   armed. */
function armWheel(slot) {
  const setArmed = v => {
    if (slot.state.armed === v) return;
    slot.state.armed = v;
    slot.view.querySelector('.live-fig-hint').classList.toggle('armed', v);
    slot.setHint(v ? 'DRAG TO ORBIT · WHEEL TO ZOOM · ESC RELEASES'
                   : 'DRAG TO ORBIT · CLICK TO ENABLE WHEEL ZOOM');
  };
  slot.setArmed = setArmed;
  setArmed(false);
  slot.view.addEventListener('pointerdown', () => setArmed(true));
  addEventListener('keydown', e => { if (e.key === 'Escape') setArmed(false); });
  addEventListener('blur', () => setArmed(false));
  addEventListener('pointerdown', e => { if (!slot.view.contains(e.target)) setArmed(false); }, true);
  slot.view.addEventListener('wheel', e => {
    if (!slot.state.armed && !e.ctrlKey && !e.metaKey) return;   /* let it scroll the host page */
    e.preventDefault();
    const c = slot.controls;
    if (!c) return;
    const k = Math.pow(0.9985, -e.deltaY * (e.deltaMode === 1 ? 16 : 1));
    const off = slot.camera.position.clone().sub(c.target);
    const d = Math.min(c.maxDistance, Math.max(c.minDistance, off.length() * k));
    slot.camera.position.copy(c.target).add(off.setLength(d));
    c.update();
    slot.invalidate();
  }, { passive: false });
}

/* ---- near-viewport gate ----------------------------------------------
   A figure is not loaded until the reader is within 1.5 viewports of it, so
   the page never waits for a figure ten screens down. The slot is marked
   data-ready="wait" meanwhile, and ready() counts that as settled.
   data-eager="1" loads a figure at once. */
const LAZY_MARGIN = '150% 0px 150% 0px';
function nearViewport(slot, margin, key) {
  if (slot.opts.eager === '1' || !('IntersectionObserver' in window)) return Promise.resolve();
  return new Promise(res => {
    const io = new IntersectionObserver(es => {
      for (const e of es) {
        if (!e.isIntersecting) continue;
        io.disconnect();
        res();
        return;
      }
    }, { rootMargin: margin || LAZY_MARGIN, threshold: 0 });
    io.observe(slot.el);
    slot[key || '_lazyIO'] = io;
  });
}


/* ---- autoplay ---------------------------------------------------------
   A slot that has a clock starts playing and loops (advance() takes the frame
   index modulo slot.frames). It does not start by itself when
     1. the reader prefers reduced motion (the Play button still works),
     2. the slot is marked data-autoplay="0", or
     3. the scroll drives the clock: a data-scroll="1" slot whose parameter is
        the frame index (def.paramIsClock, or no param() at all). A
        scroll-bound slot whose parameter is something else keeps looping
        while the scroll moves that parameter.
   A slot with no clock needs no special case: setPlaying() returns at once
   when slot.frames is 0. */
function wantsAutoplay(slot, def) {
  if (reducedMotion) return false;
  if (slot.opts.autoplay === '0') return false;
  if (slot.opts.scroll === '1' && (!def || !def.param || def.paramIsClock)) return false;
  return true;
}

/* ---- mounting ------------------------------------------------------- */
async function start(slot) {
  try {
    /* Nothing but this file is fetched until the reader is within 1.5
       viewports of this slot; then the engine, the mode and its pack load, in
       that order. */
    slot.el.dataset.ready = 'wait';
    await nearViewport(slot);
    slot.el.dataset.ready = '0';
    await loadEngine();
    slot._buildScene();
    const def = await getMode(slot.mode);
    slot.def = def;
    if (slot.opts.pack) {
      slot.pack = await loadPack(new URL(slot.opts.pack, location.href).href);
    }
    ensureStage();
    await def.init(slot, slot.opts);

    /* the take-over badge, built after init so it sits last in the controls
       row */
    if (slot.opts.scroll === '1' && slot.ui && slot.ui.badge) {
      slot.latch = slot.ui.badge(slot.opts.latchLabel || 'SCROLL',
                                 () => slot.setLatched(false));
      slot.latch.set(slot.state.latched, slot.latchWords, slot.latchNoun);
    }

    /* Release the latch when the figure leaves the screen. This observer is
       separate from the stage's, which uses a 50 % margin to decide what to
       draw: this one fires only when the figure is fully out of view. */
    slot._visIO = new IntersectionObserver(es => {
      for (const e of es) {
        const on = e.isIntersecting;
        if (slot.onScreen === on) continue;
        slot.onScreen = on;
        if (!on && slot.state.latched) slot.setLatched(false, { replay: false });
        if (slot.def && slot.def.visible) slot.def.visible(slot, on);
      }
    }, { threshold: 0 });
    slot._visIO.observe(slot.view);

    slot.ready = true;
    slot.el.dataset.ready = '1';
    stage.add(slot);
    slot.invalidate();
    /* a slot that mounted late has already been handed scroll positions by
       scroll-binding.js, which recorded them in state.param; apply the last
       one now so the figure opens where the page says it should be, not at
       p = 0. */
    if (slot.opts.scroll === '1') slot.setScrollParam(slot.state.param);
    if (wantsAutoplay(slot, def)) slot.setPlaying(true);
  } catch (err) {
    console.error(err);
    slot.fail('This view could not be loaded.');
  }
}

export function mount(root = document) {
  const out = [];
  for (const el of root.querySelectorAll('.live-fig[data-mode]')) {
    if (el.__figSlot) continue;
    const slot = mountEl(el);
    out.push(slot);
    start(slot);
  }
  return out;
}
export async function ready() {
  const settled = s => s.ready || s.el.dataset.ready === 'fail' || s.el.dataset.ready === 'wait';
  await Promise.all(SLOTS.map(s => new Promise(res => {
    const t = setInterval(() => { if (settled(s)) { clearInterval(t); res(); } }, 16);
  })));
  document.documentElement.setAttribute('data-method-figures', 'ready');
  return SLOTS;
}

/* ---- public surface -------------------------------------------------- */
const api = {
  get THREE() { return THREE; },
  /** load three.js and the stage without waiting for a slot (for tests) */
  loadEngine,
  AX, PHI, LIGHT, TRI5, triIndices,
  hsl2rgb, rgb2hs, COLDWARM, TURBO, rampAt, rampTable, cellPairs,
  loadPack, registerMode, mount, ready, reducedMotion,
  views: SLOTS,
  view(t) {
    if (typeof t === 'number') return SLOTS[t];
    if (typeof t === 'string') return SLOTS.find(s => s.id === t || s.el.id === t);
    return t && t.__figSlot;
  },
  setScrollParam(t, p) {
    if (typeof t === 'number' && p === undefined) { SLOTS.forEach(s => s.setScrollParam(t)); return; }
    const s = api.view(t);
    if (s) return s.setScrollParam(p);
  },
  get stage() { return stage; },
  get stats() {
    return {
      contexts: stage ? 1 : 0,
      slots: SLOTS.length,
      ready: SLOTS.filter(s => s.ready).length,
      visible: SLOTS.filter(s => s.visible).length,
      waiting: SLOTS.filter(s => s.el.dataset.ready === 'wait').length,
      latched: SLOTS.filter(s => s.state.latched).length,
      drawn: stage ? (stage.drawn || 0) : 0,
      frames: stage ? stage.frames : 0,
      ms: stage ? (stage.ms || 0) : 0,
      fps: stage ? (stage.fps || 0) : 0,
      msPerView: stage ? (stage.msPerView || 0) : 0,       /* worst CPU cost of one view, this frame */
      drawPerView: stage ? (stage.drawPerView || 0) : 0,   /* worst GL-issue cost of one view */
      perView: SLOTS.map(s => ({ id: s.id, mode: s.mode, ms: s.stats.ms || 0, draw: s.stats.draw || 0, visible: s.visible })),
      reducedMotion
    };
  }
};
window.lihdMethod = api;

if (document.readyState === 'loading') addEventListener('DOMContentLoaded', () => { mount(); ready(); });
else { mount(); ready(); }

export default api;
