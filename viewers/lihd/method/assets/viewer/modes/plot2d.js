/* =======================================================================
 * modes/plot2d.js: the two 2D data figures of the Method tab, drawn on a 2D
 * canvas without WebGL (Methods, inner loop: learning; outer loop: evolution).
 *
 *   data-plot="train"  "IT LEARNS": one newborn's learning, with a learning-step dial
 *   data-plot="evo"    "HOW WE CHOOSE": thirty generations of age-fitness
 *                      Pareto selection, with a generation dial
 *
 * Every number, colour and word comes from the figure's data pack
 * (data/train_2d.json and data/evo_2d.json with their .bin.gz files), which was
 * extracted from an earlier 2D illustration run, not one of the paper's 32
 * runs. Nothing here is simulated, fitted or recoloured.
 *
 * Everything these figures draw is flat (a curve, a cloud, a step front and a
 * 2D body), so the mode draws on its own 2D canvas inside the view, with a
 * transparent background; the slot's WebGL scene is left empty.
 *
 * From the core it uses the control bar, the take-over latch, the scroll
 * binding, the readout row and the caption. It has its own near-viewport gate
 * (nearViewport below), because the core's gate is keyed to data-pack and
 * these packs are a different format. The core's wheel handling is disarmed
 * on every pointerdown (see disarm()): there is no camera to zoom.
 *
 * Two clocks. The transport row plays the gait (the body walking on the spot);
 * the dial (the slider, or the page scroll) moves the learning step or the
 * generation. Playing never moves the dial and the dial never moves the gait.
 *   - Both bodies walk on their own: the core autoplays them, except under
 *     prefers-reduced-motion.
 *   - Both dials also play themselves: the learning step runs 1 -> 400 at 20
 *     steps a second and the generation 0 -> 30 at one a second, each holding
 *     on its last value and looping. Scrolling the page speeds them up (see
 *     TRAIN_autoplay and EVO_autoplay). Touching a slider takes the dial over;
 *     RE-LINK gives it back to the clock.
 *
 * Neither figure draws a headline: the section's <h2> carries it. text()
 * records every string it draws (slot.debug.drawnText) so tests can check
 * what the figure prints.
 * ==================================================================== */

import { registerMode, reducedMotion } from '../core.js';

/* ---- pack loading --------------------------------------------------- */

const PACKS = new Map();

/** fetch, and gunzip if the bytes are actually gzip. A static server may or may
    not serve a `.gz` with Content-Encoding (in which case the browser has
    already inflated it), so the magic number decides rather than the name. */
async function fetchBinary(url) {
  const buf = await (await fetch(url, { cache: 'force-cache' })).arrayBuffer();
  const u8 = new Uint8Array(buf);
  if (u8.length < 2 || u8[0] !== 0x1f || u8[1] !== 0x8b) return buf;
  if (typeof DecompressionStream !== 'function')
    throw new Error('this browser cannot inflate ' + url + ' (no DecompressionStream)');
  const s = new Blob([buf]).stream().pipeThrough(new DecompressionStream('gzip'));
  return await new Response(s).arrayBuffer();
}

const VIEWS = {
  int8: Int8Array, uint8: Uint8Array, int16: Int16Array,
  uint16: Uint16Array, int32: Int32Array, float32: Float32Array
};

export function loadPlotPack(url) {
  const key = new URL(url, location.href).href;
  if (PACKS.has(key)) return PACKS.get(key);
  const p = (async () => {
    const meta = await (await fetch(key, { cache: 'force-cache' })).json();
    const buf = await fetchBinary(new URL(meta.bin.file, key).href);
    const S = {};
    for (const name in meta.bin.sections) {
      const s = meta.bin.sections[name];
      const V = VIEWS[s.dtype];
      if (!V) throw new Error('unknown dtype ' + s.dtype + ' in ' + key);
      const n = s.shape.reduce((a, b) => a * b, 1);
      S[name] = new V(buf, s.offset, n);
    }
    return { url: key, meta, S, q: meta.bin.posQuant };
  })();
  PACKS.set(key, p);
  return p;
}

/** one int16 key frame + int8 deltas -> Float32Array[nf * n * 2] of world units */
function integrate(key, keyOff, delta, deltaOff, nf, n, q) {
  const out = new Float32Array(nf * n * 2), w = n * 2;
  const acc = new Int32Array(w);
  for (let i = 0; i < w; i++) { acc[i] = key[keyOff + i]; out[i] = acc[i] / q; }
  for (let f = 1; f < nf; f++) {
    const db = deltaOff + (f - 1) * w, ob = f * w;
    for (let i = 0; i < w; i++) { acc[i] += delta[db + i]; out[ob + i] = acc[i] / q; }
  }
  return out;
}

/* ---- small shared helpers ------------------------------------------------ */

const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const mix = (a, b, t) => a + (b - a) * t;
const PHI = 0.61803398875;

function rgba(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return 'rgba(' + (n >> 16 & 255) + ',' + (n >> 8 & 255) + ',' + (n & 255) + ',' + a + ')';
}
function pad(n, w) { let s = String(n); while (s.length < w) s = '0' + s; return s; }
const sgn = v => (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(2);

/** draw one string: archivo, optional tracking, alpha, alignment.

    Every string drawn while a frame is open is recorded, so a test can read
    what the figure prints (slot.debug.drawnText). def.frame opens the
    recorder. The one string not recorded is the rotated label of
    EVO.arrows, which uses ctx.fillText directly. */
let DRAWN = null;
function text(ctx, str, x, y, o) {
  o = o || {};
  if (o.alpha !== undefined && o.alpha <= 0.002) return;
  if (DRAWN) DRAWN.push([str, x, y]);
  ctx.font = (o.weight || 400) + ' ' + (o.size || 20) + 'px archivo, sans-serif';
  ctx.textAlign = o.align || 'left';
  ctx.textBaseline = 'alphabetic';
  ctx.letterSpacing = (o.track || 0) + 'px';
  ctx.fillStyle = rgba(o.color || '#12171c', o.alpha === undefined ? 1 : o.alpha);
  ctx.fillText(str, x, y);
  ctx.letterSpacing = '0px';
}
function hline(ctx, x1, y, x2, a, color, w) {
  ctx.strokeStyle = rgba(color, a === undefined ? 1 : a);
  ctx.lineWidth = w || 1.25; ctx.lineCap = 'butt';
  ctx.beginPath(); ctx.moveTo(x1, y); ctx.lineTo(x2, y); ctx.stroke();
}
function vline(ctx, x, y1, y2, a, color, w) {
  ctx.strokeStyle = rgba(color, a === undefined ? 1 : a);
  ctx.lineWidth = w || 1.25; ctx.lineCap = 'butt';
  ctx.beginPath(); ctx.moveTo(x, y1); ctx.lineTo(x, y2); ctx.stroke();
}
function dot(ctx, x, y, r, hex, a, sw) {
  ctx.fillStyle = rgba(hex, a * 0.85);
  ctx.beginPath(); ctx.arc(x, y, r, 0, 6.2832); ctx.fill();
  if (sw !== 0) {
    ctx.strokeStyle = rgba(hex, a); ctx.lineWidth = sw || 1.4;
    ctx.beginPath(); ctx.arc(x, y, r, 0, 6.2832); ctx.stroke();
  }
}
function ring(ctx, x, y, r, hex, a, w) {
  if (a <= 0.002) return;
  ctx.strokeStyle = rgba(hex, a); ctx.lineWidth = w || 2.2;
  ctx.beginPath(); ctx.arc(x, y, r, 0, 6.2832); ctx.stroke();
}
function glowDot(ctx, x, y, r, color, a) {
  ctx.fillStyle = rgba(color, a * 0.15);
  ctx.beginPath(); ctx.arc(x, y, r * 2.4, 0, 6.2832); ctx.fill();
  ctx.fillStyle = rgba(color, a);
  ctx.beginPath(); ctx.arc(x, y, r, 0, 6.2832); ctx.fill();
}

/* the one style rule set this mode needs, scoped to its own slots */
function injectStyle() {
  if (document.getElementById('live-fig-plot2d-css')) return;
  const s = document.createElement('style');
  s.id = 'live-fig-plot2d-css';
  s.textContent =
    '.live-fig-plot2d{position:absolute;inset:0;width:100%;height:100%;display:block;' +
    'background:transparent;pointer-events:none;}' +
    /* a dial's readout is a sentence, not a number, so it may wrap */
    '.live-fig[data-plot] .live-fig-readrow{flex-wrap:wrap;}' +
    '.live-fig[data-plot] .live-fig-read{flex:1 1 auto;min-width:0;overflow-wrap:anywhere;}';
  document.head.appendChild(s);
}

/** a near-viewport gate for this mode's own packs. data-eager="1" loads at
    once; while it waits the slot reads data-ready="wait", which the core's
    ready() counts as settled. */
function nearViewport(slot) {
  if (slot.opt('eager', '0') === '1' || !('IntersectionObserver' in window)) return Promise.resolve();
  return new Promise(res => {
    const io = new IntersectionObserver(es => {
      for (const e of es) if (e.isIntersecting) { io.disconnect(); res(); return; }
    }, { rootMargin: '150% 0px 150% 0px', threshold: 0 });
    io.observe(slot.el);
    slot._plotIO = io;
  });
}

/** a flat figure has no camera, so the core's armed wheel must never arm: an
    armed wheel with no OrbitControls preventDefaults the page's scroll and then
    does nothing with it. */
function disarm(slot, hint) {
  const off = () => { if (slot.setArmed) slot.setArmed(false); slot.setHint(hint); };
  slot.view.addEventListener('pointerdown', off);
  slot.view.addEventListener('focus', off);
  off();
}

/* =======================================================================
 * TRAIN: "IT LEARNS"
 *
 * One newborn's learning. Left, the distance of every learning step (grey) and
 * the best brain kept so far (blue); the dial marks the current step. Right,
 * the body at the nearest recorded rollout, walking, with the distance it
 * travelled from the start line.
 * ==================================================================== */

/* The two middle recorded rollouts that the figure does not show. Named by
   their learning step, not their index, so the set keeps its meaning if the
   pack holds other checkpoints. */
const TRAIN_DROP = new Set([100, 150]);

const TRAIN = {
  /* The design box starts below where a headline would be: the section's <h2>
     carries the title. */
  box: { x0: 118, y0: 190, x1: 1890, y1: 872 },     /* the design box, cropped to its ink */
  plot: { x: 150, y: 220, w: 660, h: 570 },
  stage: { x0: 880, x1: 1876, ground: 616, top: 280, pad: 1.5 },

  build(pack) {
    const m = pack.meta, S = pack.S, NN = m.nodes, NF = m.tierFrames;
    const curve = m.curve.map(v => v / m.curveQuant);
    const kept = [];
    let run = -Infinity;
    for (const v of curve) { if (v > run) run = v; kept.push(run); }
    /* Which recorded rollouts the figure shows. The pack holds six (steps 1,
       50, 100, 150, 225, 300); TRAIN_DROP names the two middle ones that are
       not drawn. `keepIdx` maps the shown picks back to their index in the
       pack, which is how the key/delta sections are laid out, so each pose
       comes from the right rollout. Everything below reads D.picks, never
       m.picks. The 400-point curve is complete. */
    const keepIdx = m.picks.map((p, i) => i).filter(i => !TRAIN_DROP.has(m.picks[i].iter));
    const picks = keepIdx.map(i => m.picks[i]);
    const tiers = keepIdx.map(k => integrate(
      S.key, k * NN * 2, S.delta, k * (NF - 1) * NN * 2, NF, NN, pack.q));
    const FIT_LO = Math.floor(Math.min(0, m.lo) / 4) * 4;
    const FIT_HI = Math.ceil(m.hi / 4) * 4;
    const s = TRAIN.stage, w = m.world;
    const spanX = (w.x1 - w.x0) + 2 * s.pad;
    const sc = Math.min((s.x1 - s.x0) / spanX, (s.ground - s.top) / (w.y1 + 0.6));
    return {
      m, NN, NF, curve, kept, tiers, picks, keepIdx,
      cells: S.cells, springs: S.springs,
      FIT_LO, FIT_HI, hasBackward: FIT_LO < 0,
      VX: x => s.x0 + (x - w.x0 + s.pad) * sc,
      VY: y => s.ground - y * sc,
      FX: v => TRAIN.plot.x + (v / m.iters) * TRAIN.plot.w,
      FY: v => TRAIN.plot.y + TRAIN.plot.h - ((v - FIT_LO) / (FIT_HI - FIT_LO)) * TRAIN.plot.h
    };
  },

  /** the recorded rollout nearest this training step — the body on the right */
  nearest(D, iter) {
    let best = 0, bd = Infinity;
    D.picks.forEach((p, i) => { const d = Math.abs(p.iter - iter); if (d < bd) { bd = d; best = i; } });
    return best;
  },

  draw(ctx, D, st) {
    const C = D.m.colors, P = TRAIN.plot, S = TRAIN.stage;
    const INK = C.ink, INK3 = C.ink3, RULE = C.rule;
    const iter = st.iter, ck = st.ck, pick = D.picks[ck];
    const y0 = D.FY(0);

    /* ---- no headline here: the section's <h2> carries it. D.m.words.head
           stays in the pack unprinted. ---- */

    /* ---- the ground under the body ---- */
    ctx.strokeStyle = rgba(INK3, 0.8); ctx.lineWidth = 1.8; ctx.lineCap = 'butt';
    ctx.beginPath(); ctx.moveTo(S.x0, S.ground); ctx.lineTo(S.x1, S.ground); ctx.stroke();
    ctx.strokeStyle = rgba(INK3, 0.4); ctx.lineWidth = 1.2;
    ctx.beginPath();
    for (let i = 0; i <= 44; i++) {
      const x = S.x0 + (S.x1 - S.x0) * i / 44;
      ctx.moveTo(x, S.ground); ctx.lineTo(x - 9, S.ground + 11);
    }
    ctx.stroke();

    /* ---- the plot ---- */
    if (D.hasBackward) {
      ctx.fillStyle = rgba(C.back, 0.055);
      ctx.fillRect(P.x, y0, P.w, P.y + P.h - y0);
    }
    ctx.strokeStyle = rgba(RULE, 1); ctx.lineWidth = 1.25;
    ctx.beginPath(); ctx.moveTo(P.x, P.y + P.h); ctx.lineTo(P.x + P.w, P.y + P.h); ctx.stroke();
    ctx.strokeStyle = rgba(INK3, 0.85); ctx.lineWidth = 1.4;
    ctx.beginPath(); ctx.moveTo(P.x, y0); ctx.lineTo(P.x + P.w, y0); ctx.stroke();

    for (const k of [0, 100, 200, 300, 400]) {
      const x = D.FX(k);
      vline(ctx, x, P.y + P.h, P.y + P.h + 7, 1, RULE, 1.1);
      text(ctx, String(k), x, P.y + P.h + 30, { size: 15, color: INK3, align: 'center' });
    }
    text(ctx, D.m.words.axis, P.x + P.w, P.y + P.h + 58,
         { size: 20, color: INK3, align: 'right', track: 1.8 });
    text(ctx, '0', P.x - 14, y0 + 5, { size: 15, color: INK3, align: 'right' });
    if (D.hasBackward) {
      text(ctx, D.m.words.forward, P.x + 12, y0 - 16, { size: 21, color: INK3, track: 3.0 });
      text(ctx, D.m.words.backward, P.x + 12, y0 + 32, { size: 21, color: C.back, track: 3.0 });
    } else {
      text(ctx, D.m.words.yaxis, P.x, P.y + 18, { size: 16, color: INK3, track: 3.4 });
    }

    /* Ticks on the step axis where a rollout was recorded and is shown (four
       of the six; see TRAIN_DROP): the steps the body can stand at. */
    for (let i = 0; i < D.picks.length; i++) {
      const x = D.FX(D.picks[i].iter), on = i === ck;
      vline(ctx, x, P.y + P.h + 1, P.y + P.h + (on ? 13 : 9), on ? 0.9 : 0.45, on ? INK : INK3, on ? 2.0 : 1.2);
    }

    /* every score the loop tried, up to the dial */
    const upto = clamp(iter, 1, D.curve.length);
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.strokeStyle = rgba(INK3, 0.5); ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(D.FX(1), D.FY(D.curve[0]));
    for (let i = 1; i < upto; i++) ctx.lineTo(D.FX(i + 1), D.FY(D.curve[i]));
    ctx.stroke();

    /* and the one it keeps: the running maximum, the best brain so far */
    ctx.strokeStyle = rgba(C.signal, 0.95); ctx.lineWidth = 2.6;
    ctx.lineJoin = 'miter'; ctx.lineCap = 'butt';
    ctx.beginPath();
    ctx.moveTo(D.FX(1), D.FY(D.kept[0]));
    for (let i = 1; i < upto; i++) {
      if (D.kept[i] !== D.kept[i - 1]) ctx.lineTo(D.FX(i + 1), D.FY(D.kept[i - 1]));
      ctx.lineTo(D.FX(i + 1), D.FY(D.kept[i]));
    }
    ctx.stroke();

    /* the recorded checkpoint the body comes from: a hollow ring on the kept line */
    const cx = D.FX(pick.iter), cy = D.FY(D.kept[pick.iter - 1]);
    ring(ctx, cx, cy, 11, INK, 0.5, 1.6);

    /* the dial: the current learning step, on the line of what learning had
       kept by then */
    const mx = D.FX(iter), my = D.FY(D.kept[upto - 1]);
    ctx.strokeStyle = rgba(INK, 0.35); ctx.lineWidth = 1.2; ctx.setLineDash([3, 5]);
    ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(mx, P.y + P.h); ctx.stroke();
    ctx.setLineDash([]);
    glowDot(ctx, mx, my, 6.5, INK, 1);

    /* ---- where this rollout started, and how far it got ---- */
    const gy = S.ground, x0 = D.VX(pick.startX);
    ctx.strokeStyle = rgba(INK3, 0.75); ctx.lineWidth = 1.5;
    ctx.setLineDash([5, 6]); ctx.lineCap = 'butt';
    ctx.beginPath(); ctx.moveTo(x0, gy - 300); ctx.lineTo(x0, gy + 36); ctx.stroke();
    ctx.setLineDash([]);
    text(ctx, D.m.words.start, x0, gy + 68,
         { size: 15, color: INK3, align: 'center', track: 2.6 });
    for (let i = 0; i < ck; i++) {
      const q = D.picks[i], ex = D.VX(q.startX + q.travel);
      ctx.strokeStyle = rgba(q.travel < 0 ? C.back : C.signal, 0.4);
      ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(ex, gy + 14); ctx.lineTo(ex, gy + 30); ctx.stroke();
    }
    if (ck > 0)
      text(ctx, D.m.words.ticks, 1824, gy + 68,
           { size: 16, color: INK3, align: 'right', track: 1.6 });
    const ex = D.VX(pick.startX + pick.travel), back = pick.travel < 0;
    const col = back ? C.back : C.signal, yy = gy + 22;
    ctx.strokeStyle = rgba(col, 0.95); ctx.lineWidth = 2.6;
    ctx.beginPath(); ctx.moveTo(x0, yy); ctx.lineTo(ex, yy); ctx.stroke();
    const dir = back ? -1 : 1;
    ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(ex - dir * 13, yy - 8); ctx.lineTo(ex, yy); ctx.lineTo(ex - dir * 13, yy + 8);
    ctx.stroke();

    /* ---- the body: cells filled, muscles drawn over them ---- */
    const buf = D.tiers[ck], j = clamp(st.gait, 0, D.NF - 1), off = j * D.NN * 2;
    const X = i => D.VX(buf[off + 2 * i]), Y = i => D.VY(buf[off + 2 * i + 1]);
    ctx.fillStyle = rgba(C.fill, 0.85);
    ctx.beginPath();
    for (let t = 0; t < D.cells.length; t += 3) {
      ctx.moveTo(X(D.cells[t]), Y(D.cells[t]));
      ctx.lineTo(X(D.cells[t + 1]), Y(D.cells[t + 1]));
      ctx.lineTo(X(D.cells[t + 2]), Y(D.cells[t + 2]));
      ctx.closePath();
    }
    ctx.fill();
    ctx.strokeStyle = rgba(C.signal, 0.45); ctx.lineWidth = 1.0;
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.beginPath();
    for (let e = 0; e < D.springs.length; e += 2) {
      ctx.moveTo(X(D.springs[e]), Y(D.springs[e]));
      ctx.lineTo(X(D.springs[e + 1]), Y(D.springs[e + 1]));
    }
    ctx.stroke();

    /* ---- which controller is standing there ---- */
    const lx = S.x0 + 30;
    text(ctx, D.m.words.step + ' ' + pad(pick.iter, 3), lx, 772,
         { size: 56, color: INK });
    text(ctx, D.m.words.kept, lx, 804, { size: 21, color: INK3, track: 1.2 });
  }
};

/* =======================================================================
 * EVO: "HOW WE CHOOSE"
 *
 * Thirty generations of age-fitness Pareto selection, one generation at a
 * time. Three regions:
 *   A  age against fitness for this generation: the pool, the organisms kept
 *      (ringed), the faint fronts of earlier generations and this one's
 *      Pareto front as a staircase.
 *   B  generation against fitness: every organism built up to this generation
 *      as a cloud, the best so far as a staircase, and the current point.
 *   C  the best organism so far, large and walking, the earlier ones it
 *      replaced in a grid, coloured by lineage.
 *      REPLAY = THE WALK swaps this band for the 96-frame walk of the best one.
 * ==================================================================== */

const EVO = {
  /* The lowest ink is the grid sentence at grid.yTop + rowH + 50 = 1038 and the
     second line under the champion at st.y + 62 = 1012, both inside box.y1.
     The left margin holds the YOUNGER arrow (A.x0 - 150) and its rotated label
     26 px further left, which is why A.x0 is not nearer the edge. */
  box: { x0: 56, y0: 60, x1: 1860, y1: 1050 },
  A: { x0: 260, x1: 980, yTop: 250, yBot: 700 },      /* fitness x, age y (1 at top) */
  B: { x0: 1150, x1: 1800, yTop: 250, yBot: 700 },    /* generation x, fitness y */
  st: { x: 400, y: 950, w: 300 },                     /* the champion on the stage */
  grid: { cols: 5, w: 132, gapX: 26, x: 1290, yTop: 890, rowH: 98 },
  /* The closing walk shares the frame with the two panels, so the body is
     drawn 240 px wide, small enough to stay clear of panel A. */
  out: { ground: 990, w: 240, x: 980, x0: 150, x1: 1830, tick: 46 },
  TRAIL: 6, TRAIL_A0: 0.09, TRAIL_A1: 0.30,

  build(pack) {
    const m = pack.meta, S = pack.S, q = pack.q;
    const GEN_HI = m.genHi, FIT_HI = m.fitHi, AGE_HI = m.ageHi;
    const A = EVO.A, B = EVO.B;
    const RFX = v => A.x0 + (v / FIT_HI) * (A.x1 - A.x0);
    const RAY = a => A.yTop + ((a - 1) / (AGE_HI - 1)) * (A.yBot - A.yTop);
    const GX = g => B.x0 + (g / GEN_HI) * (B.x1 - B.x0);
    const FY = v => B.yBot - (v / FIT_HI) * (B.yBot - B.yTop);
    const hexFor = s => (m.lineageHex[s] !== undefined ? m.lineageHex[s] : m.tailHex);
    const roleFor = s => (m.lineageRole[s] !== undefined ? m.lineageRole[s] : 0);

    /* every individual the run built, at the generation it was born */
    const cloud = [];
    for (let i = 0; i < m.cloudN; i++) {
      const g = S.cloud[i * 3], f = S.cloud[i * 3 + 1] / 100, lin = S.cloud[i * 3 + 2];
      cloud.push({ g, x: GX(g) + (((i * PHI) % 1) - 0.5) * 13, y: FY(f), lin, role: roleFor(lin) });
    }
    const buckets = (() => {
      const map = new Map();
      for (const p of cloud) {
        const k = hexFor(p.lin) + '|' + p.role;
        if (!map.has(k)) map.set(k, { hex: hexFor(p.lin), role: p.role, pts: [] });
        map.get(k).pts.push(p);
      }
      return [...map.values()].sort((a, b) => a.role - b.role);   /* grey first */
    })();

    /* every generation's pool, laid out once, with a small vertical jitter */
    const RJT = 12;
    const pools = [];
    let o = 0;
    for (let g = 0; g <= GEN_HI; g++) {
      const n = S.genCounts[g], pts = [];
      for (let i = 0; i < n; i++) {
        const b = (o + i) * 5;
        const age = S.genPts[b], fit = S.genPts[b + 1] / 100;
        const lin = S.genPts[b + 3];
        pts.push({ age, fit, kept: !!S.genPts[b + 2], lin, fresh: !!S.genPts[b + 4],
                   x: RFX(fit), y: RAY(age) + (((i * PHI) % 1) - 0.5) * RJT,
                   role: roleFor(lin), hex: hexFor(lin) });
      }
      o += n;
      pools.push(pts);
    }
    /* the pool bucketed by hue, for the six faint generations behind the live one */
    const trail = pools.map(P => {
      const map = new Map();
      for (const p of P) {
        if (!map.has(p.lin)) map.set(p.lin, { hex: p.hex, pts: [] });
        map.get(p.lin).pts.push(p);
      }
      return [...map.values()];
    });

    /* The Pareto front, computed from the pool: maximise fitness, minimise age,
       strictly better in one; then youngest first and one point per age, so
       the staircase is a function of age. */
    const fronts = pools.map(P => {
      const out = [];
      for (let i = 0; i < P.length; i++) {
        let dom = false;
        for (let j = 0; j < P.length && !dom; j++) {
          if (j === i) continue;
          if (P[j].age <= P[i].age && P[j].fit >= P[i].fit
              && (P[j].age < P[i].age || P[j].fit > P[i].fit)) dom = true;
        }
        if (!dom) out.push([P[i].fit, P[i].age]);
      }
      out.sort((p, r) => p[1] - r[1] || r[0] - p[0]);
      const seen = {}, uniq = [];
      for (const p of out) if (!seen[p[1]]) { seen[p[1]] = 1; uniq.push(p); }
      return uniq;
    });
    const frontKey = fronts.map(F => F.map(p => p[0] + '@' + p[1]).join(','));

    const step = m.best.map((f, g) => ({ g, x: GX(g), y: FY(f) }));
    const riser = m.best.map((_, g) => g > 0 && m.champByGen[g] !== m.champByGen[g - 1]);

    /* the champion bodies, and the closing walk */
    const bodies = [];
    let ko = 0, do_ = 0, to = 0, eo = 0;
    for (const c of m.champs) {
      const nf = c.nFrames, n = c.nodes;
      bodies.push({
        c, n, nf,
        pos: integrate(S.champKey, ko, S.champDelta, do_, nf, n, q),
        tris: S.champTris.subarray(to, to + c.nTris * 3),
        edges: S.champEdges.subarray(eo, eo + c.nEdges * 2),
        x0: c.ext[0][0], x1: c.ext[0][1], y0: c.ext[1][0], y1: c.ext[1][1],
        w: c.ext[0][1] - c.ext[0][0], hex: hexFor(c.lin)
      });
      ko += n * 2; do_ += (nf - 1) * n * 2; to += c.nTris * 3; eo += c.nEdges * 2;
    }
    const W = m.walk;
    const walk = {
      n: W.nodes, nf: W.nFrames,
      pos: integrate(S.walkKey, 0, S.walkDelta, 0, W.nFrames, W.nodes, q),
      tris: S.walkTris, edges: S.walkEdges,
      cam: Array.from(S.walkCam, v => v / W.camQuant),
      x0: W.ext[0][0], x1: W.ext[0][1], y0: W.ext[1][0], y1: W.ext[1][1],
      w: W.ext[0][1] - W.ext[0][0]
    };
    const MAXW = Math.max(...bodies.map(b => b.w));
    return {
      m, GEN_HI, FIT_HI, AGE_HI, RFX, RAY, GX, FY, hexFor, roleFor,
      cloud, buckets, pools, trail, fronts, frontKey, step, riser, bodies, walk,
      uppFor: wpx => wpx / MAXW,
      uppOut: EVO.out.w / walk.w,
      markA: r => (r === 2 ? 0.88 : r === 1 ? 0.62 : 0.30),
      markR: r => (r === 2 ? 3.6 : r === 1 ? 2.6 : 2.1),
      colourAt: g => hexFor(m.champs[m.champByGen[g]].lin)
    };
  },

  /** one body: filled cells, then the muscles */
  creature(ctx, B, p) {
    const a = p.alpha === undefined ? 1 : p.alpha;
    if (a <= 0.004) return;
    const k = p.upp, f = ((p.frame | 0) % B.nf + B.nf) % B.nf, off = f * B.n * 2;
    const mxw = (B.x0 + B.x1) / 2;
    const X = i => p.x + (B.pos[off + i * 2] - mxw) * k;
    const Y = i => p.y - (B.pos[off + i * 2 + 1] - B.y0) * k;
    ctx.fillStyle = rgba(p.fill, a * (p.fillA === undefined ? 0.92 : p.fillA));
    ctx.beginPath();
    for (let t = 0; t < B.tris.length; t += 3) {
      ctx.moveTo(X(B.tris[t]), Y(B.tris[t]));
      ctx.lineTo(X(B.tris[t + 1]), Y(B.tris[t + 1]));
      ctx.lineTo(X(B.tris[t + 2]), Y(B.tris[t + 2]));
      ctx.closePath();
    }
    ctx.fill();
    ctx.strokeStyle = rgba(p.edge, a * (p.edgeA === undefined ? 0.5 : p.edgeA));
    ctx.lineWidth = p.lw || 0.8; ctx.lineJoin = 'round';
    ctx.beginPath();
    for (let e = 0; e < B.edges.length; e += 2) {
      ctx.moveTo(X(B.edges[e]), Y(B.edges[e]));
      ctx.lineTo(X(B.edges[e + 1]), Y(B.edges[e + 1]));
    }
    ctx.stroke();
  },

  /** a Pareto front as a staircase: drop to the next age, then run right */
  stepFront(ctx, D, F, hex, a, w) {
    if (!F.length || a <= 0.004) return;
    ctx.strokeStyle = rgba(hex, a); ctx.lineWidth = w || 2.6;
    ctx.lineCap = 'round'; ctx.lineJoin = 'round';
    ctx.beginPath();
    ctx.moveTo(D.RFX(F[0][0]), D.RAY(F[0][1]));
    for (let i = 1; i < F.length; i++) {
      ctx.lineTo(D.RFX(F[i - 1][0]), D.RAY(F[i][1]));
      ctx.lineTo(D.RFX(F[i][0]), D.RAY(F[i][1]));
    }
    ctx.stroke();
  },

  draw(ctx, D, st) {
    const m = D.m, P = m.palette, W = m.words, A = EVO.A, B = EVO.B;
    const g = st.gen, gen = m.gens[g], F = D.fronts[g];

    /* ---- no headline here: the section's <h2> carries it. W.rule and
           W.ruleSub stay in the pack unprinted. The GENERATION readout and the
           KEPT key below are the picture's own legend. ---- */

    /* ================= A — the age / fitness panel ================= */
    for (let a = 1; a <= D.AGE_HI; a++)
      hline(ctx, A.x0 - 10, D.RAY(a), A.x1, 0.45, P.rule, 1.0);
    hline(ctx, A.x0 - 30, A.yBot, A.x1 + 30, 1, P.rule, 1.4);
    vline(ctx, A.x0 - 30, A.yTop - 16, A.yBot, 1, P.rule, 1.4);
    for (let v = 0; v <= D.FIT_HI; v += 20) {
      vline(ctx, D.RFX(v), A.yBot, A.yBot + 8, 1, P.rule, 1.4);
      text(ctx, String(v), D.RFX(v), A.yBot + 34, { size: 20, color: P.ink3, align: 'center' });
    }
    for (let a = 1; a <= D.AGE_HI; a++) {
      hline(ctx, A.x0 - 38, D.RAY(a), A.x0 - 30, 1, P.rule, 1.4);
      text(ctx, String(a), A.x0 - 48, D.RAY(a) + 9,
           { size: 26, weight: 700, color: P.ink2, align: 'right' });
    }
    text(ctx, W.fitness, A.x1 + 30, A.yBot + 92,
         { size: 34, weight: 700, color: P.ink, align: 'right', track: 3.0 });
    text(ctx, W.age, A.x0 - 96, A.yTop - 14,
         { size: 34, weight: 700, color: P.ink, align: 'right', track: 3.0 });
    EVO.arrows(ctx, D);

    /* the six generations behind the live one, faintest first and UNDER it */
    for (let k = Math.max(0, g - EVO.TRAIL); k < g; k++) {
      const rec = 1 - (g - k - 1) / Math.max(1, EVO.TRAIL - 1);
      const al = mix(EVO.TRAIL_A0, EVO.TRAIL_A1, rec);
      for (const b of D.trail[k]) {
        ctx.fillStyle = rgba(b.hex, al);
        ctx.beginPath();
        for (const p of b.pts) { ctx.moveTo(p.x + 3, p.y); ctx.arc(p.x, p.y, 3, 0, 6.2832); }
        ctx.fill();
      }
    }
    /* the fan of every DISTINCT earlier front, then this generation's, bold */
    const drawn = {};
    for (let k = 0; k < g; k++) {
      if (drawn[D.frontKey[k]] || D.frontKey[k] === D.frontKey[g]) continue;
      drawn[D.frontKey[k]] = 1;
      EVO.stepFront(ctx, D, D.fronts[k], P.signal, 0.15, 1.8);
    }
    EVO.stepFront(ctx, D, F, P.signal, 0.92, 4.4);
    if (F.length) {                                     /* the drop from the best point */
      let best = F[0];
      for (const p of F) if (p[0] > best[0]) best = p;
      const x = D.RFX(best[0]), y = D.RAY(best[1]);
      ctx.strokeStyle = rgba(P.signal, 0.92); ctx.lineWidth = 4.4; ctx.lineCap = 'butt';
      ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x, A.yBot); ctx.stroke();
      text(ctx, W.front, D.RFX(F[0][0]) + 16, D.RAY(F[0][1]) - 18,
           { size: 21, weight: 700, color: P.signal, alpha: 0.92, track: 2.0 });
    }
    /* the pool: kept marks larger, ringed; culled marks in their own hue */
    for (const p of D.pools[g]) {
      dot(ctx, p.x, p.y, p.kept ? 6.8 : 5.0, p.hex, 1, p.kept ? 1.6 : 0);
      if (p.kept) ring(ctx, p.x, p.y, 12.4, P.ink, 0.62, 1.5);
    }
    for (const p of F) {                                 /* the achieved points */
      dot(ctx, D.RFX(p[0]), D.RAY(p[1]), 4.0, P.signal, 0.95, 0);
      ring(ctx, D.RFX(p[0]), D.RAY(p[1]), 4.0, P.ink, 0.5, 1.0);
    }
    /* the generation readout and the KEPT key sit at the right of the frame,
       clear of panel A */
    text(ctx, W.generation + ' ' + g, B.x1 + 30, 116,
         { size: 30, weight: 700, color: P.ink2, align: 'right', track: 2.0 });
    dot(ctx, B.x1 - 66, 154, 5.6, P.ink2, 1, 0);
    ring(ctx, B.x1 - 66, 154, 12, P.ink, 0.75, 1.6);
    text(ctx, W.kept, B.x1 + 30, 160, { size: 17, color: P.ink2, track: 2.4, align: 'right' });

    /* ================= B — generation / fitness ================= */
    hline(ctx, B.x0 - 30, B.yBot, B.x1 + 30, 1, P.rule, 1.4);
    vline(ctx, B.x0 - 30, B.yTop - 16, B.yBot, 1, P.rule, 1.4);
    for (let v = 0; v <= D.FIT_HI; v += 20) {
      hline(ctx, B.x0 - 38, D.FY(v), B.x0 - 30, 1, P.rule, 1.4);
      text(ctx, String(v), B.x0 - 48, D.FY(v) + 8.8, { size: 22, color: P.ink3, align: 'right' });
    }
    for (let k = 0; k <= D.GEN_HI; k += 10) {
      vline(ctx, D.GX(k), B.yBot, B.yBot + 8, 1, P.rule, 1.4);
      text(ctx, String(k), D.GX(k), B.yBot + 32, { size: 22, color: P.ink3, align: 'center' });
    }
    text(ctx, W.generation, B.x1 + 26, B.yBot + 64,
         { size: 24, weight: 700, color: P.ink, align: 'right', track: 3.0 });
    text(ctx, W.fitness, B.x0 - 48, B.yTop - 30,
         { size: 24, weight: 700, color: P.ink, align: 'right', track: 3.0 });
    text(ctx, W.walk, B.x0 - 48, B.yTop - 76, { size: 24, weight: 700, color: P.ink, track: 1.2 });
    text(ctx, W.walkSub, B.x0 - 48, B.yTop - 48, { size: 17, color: P.ink2, track: 1.6 });

    for (const b of D.buckets) {                          /* the cloud, up to g */
      ctx.fillStyle = rgba(b.hex, D.markA(b.role));
      ctx.beginPath();
      const r = D.markR(b.role);
      for (const p of b.pts) {
        if (p.g > g) continue;
        ctx.moveTo(p.x + r, p.y); ctx.arc(p.x, p.y, r, 0, 6.2832);
      }
      ctx.fill();
    }
    /* The best-so-far line is drawn complete from the first frame; only the
       point moves. Each run of generations takes the colour of the lineage of
       the organism that was best through it. */
    ctx.lineCap = 'round'; ctx.lineJoin = 'round'; ctx.lineWidth = 2.8;
    for (let k = 0; k < D.GEN_HI; k++) {
      ctx.strokeStyle = rgba(D.colourAt(k), 1);
      ctx.beginPath();
      ctx.moveTo(D.step[k].x, D.step[k].y); ctx.lineTo(D.step[k + 1].x, D.step[k].y);
      ctx.stroke();
      if (D.step[k + 1].y !== D.step[k].y) {
        ctx.strokeStyle = rgba(D.colourAt(k + 1), 1);
        ctx.beginPath();
        ctx.moveTo(D.step[k + 1].x, D.step[k].y); ctx.lineTo(D.step[k + 1].x, D.step[k + 1].y);
        ctx.stroke();
      }
    }
    for (let k = 0; k <= D.GEN_HI; k++)
      dot(ctx, D.step[k].x, D.step[k].y, D.riser[k] ? 4.2 : 2.8,
          D.colourAt(k), D.riser[k] ? 1 : 0.55, 0);
    const pos = D.step[g];
    ctx.setLineDash([4, 7]);
    hline(ctx, B.x0 - 30, pos.y, pos.x - 20, 0.30, P.ink3, 1.2);
    ctx.setLineDash([]);
    ctx.fillStyle = rgba(D.colourAt(g), 1);
    ctx.beginPath(); ctx.arc(pos.x, pos.y, 8.5, 0, 6.2832); ctx.fill();
    ring(ctx, pos.x, pos.y, 8.5, P.ink, 0.85, 2.0);
    ring(ctx, pos.x, pos.y, 15, D.colourAt(g), 0.55, 2.0);

    /* ================= C — the champions ================= */
    const ci = m.champByGen[g];
    if (st.walk) { EVO.drawWalk(ctx, D, st); return; }

    const uppSt = D.uppFor(EVO.st.w), uppGrid = D.uppFor(EVO.grid.w);
    const G = EVO.grid, rowW = G.cols * G.w + (G.cols - 1) * G.gapX;
    for (let i = 0; i < ci; i++) {
      const row = Math.floor(i / G.cols), colx = i % G.cols;
      const x = G.x - rowW / 2 + G.w / 2 + colx * (G.w + G.gapX);
      const y = G.yTop + row * G.rowH;
      const b = D.bodies[i];
      EVO.creature(ctx, b, { x, y, upp: uppGrid, frame: st.gait + i * 7,
                             fill: b.hex, fillA: 0.18, edge: b.hex, edgeA: 0.55, lw: 0.6 });
    }
    const rows = Math.ceil(Math.max(1, ci) / G.cols);
    text(ctx, W.grid, G.x, G.yTop + (rows - 1) * G.rowH + 50,
         { size: 16, color: P.ink2, alpha: 0.95, align: 'center', track: 1.6 });

    const bb = D.bodies[ci];
    EVO.creature(ctx, bb, { x: EVO.st.x, y: EVO.st.y, upp: uppSt, frame: st.gait,
                            fill: bb.hex, fillA: 0.22, edge: bb.hex, edgeA: 0.85, lw: 1.1 });
    hline(ctx, EVO.st.x - 330, EVO.st.y, EVO.st.x + 330, 0.6, P.rule, 1.6);
    text(ctx, 'BEST SO FAR AT GENERATION ' + g, EVO.st.x, EVO.st.y + 36,
         { size: 20, weight: 700, color: P.ink, align: 'center', track: 2.0 });
    text(ctx, 'ID ' + bb.c.uid + '  ·  FITNESS ' + bb.c.fit.toFixed(4)
              + '  ·  AGE ' + bb.c.age + '  ·  ' + bb.c.nodes + ' NODES, '
              + bb.c.cells + ' CELLS',
         EVO.st.x, EVO.st.y + 62, { size: 16, color: P.ink3, align: 'center', track: 1.4 });
  },

  /** the two direction arrows: which way each axis of panel A is better */
  arrows(ctx, D) {
    const A = EVO.A, P = D.m.palette, col = P.ink2, lw = 2.2, head = 11;
    const ax = A.x0 - 150, ay1 = A.yBot - 40, ay0 = A.yTop + 40;
    ctx.save();
    ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = lw; ctx.lineCap = 'butt';
    ctx.beginPath(); ctx.moveTo(ax, ay1); ctx.lineTo(ax, ay0); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(ax, ay0 - head); ctx.lineTo(ax - head * 0.62, ay0 + head * 0.5);
    ctx.lineTo(ax + head * 0.62, ay0 + head * 0.5); ctx.closePath(); ctx.fill();
    ctx.translate(ax - 26, (ay0 + ay1) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.font = '400 21px archivo, sans-serif';
    ctx.textAlign = 'center'; ctx.letterSpacing = '2px';
    ctx.fillStyle = rgba(col, 1);
    ctx.fillText(D.m.words.young, 0, 0);
    ctx.letterSpacing = '0px';
    ctx.restore();

    const by = A.yBot + 62, bx0 = D.RFX(0), bx1 = A.x1 - 40;
    ctx.save();
    ctx.strokeStyle = col; ctx.fillStyle = col; ctx.lineWidth = lw; ctx.lineCap = 'butt';
    ctx.beginPath(); ctx.moveTo(bx0, by); ctx.lineTo(bx1, by); ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(bx1 + head, by); ctx.lineTo(bx1 - head * 0.5, by - head * 0.62);
    ctx.lineTo(bx1 - head * 0.5, by + head * 0.62); ctx.closePath(); ctx.fill();
    ctx.restore();
    text(ctx, D.m.words.fast, (bx0 + bx1) / 2, by + 30,
         { size: 21, weight: 700, color: col, align: 'center', track: 2.0 });
  },

  /** REPLAY = THE WALK: the best organism walking its 58.3 units with the
      ground scrolling under it. */
  drawWalk(ctx, D, st) {
    const P = D.m.palette, O = EVO.out, Wk = D.walk;
    const fi = clamp(st.walkFrame, 0, Wk.nf - 1);
    const cam = Wk.cam[fi], upp = D.uppOut;
    const phase = (cam - D.m.walk.camFrom) * upp;
    hline(ctx, O.x0, O.ground, O.x1, 1, P.rule, 1.6);
    let s = -((phase % O.tick) + O.tick) % O.tick;
    ctx.strokeStyle = rgba(P.rule, 1); ctx.lineWidth = 1.2;
    ctx.beginPath();
    for (let x = O.x0 + s; x <= O.x1; x += O.tick) {
      if (x < O.x0) continue;
      ctx.moveTo(x, O.ground); ctx.lineTo(x, O.ground + 14);
    }
    ctx.stroke();
    const sx = O.x - phase;                       /* where it started, receding */
    if (sx > O.x0) vline(ctx, sx, O.ground - 78, O.ground + 14, 0.5, P.ink3, 2.0);
    const b = D.bodies[D.bodies.length - 1];
    EVO.creature(ctx, Wk, { x: O.x, y: O.ground, upp, frame: fi,
                            fill: b.hex, fillA: 0.22, edge: b.hex, edgeA: 0.9, lw: 1.1 });
    text(ctx, D.m.words.best, O.x0, O.ground + 50, { size: 28, weight: 700, color: P.ink, track: 1.2 });
    text(ctx, 'REPLAY · ' + D.m.walk.replayDistance.toFixed(3)
              + ' UNITS · FRAME ' + (fi + 1) + ' / ' + Wk.nf,
         O.x1, O.ground + 50, { size: 16, color: P.ink3, align: 'right', track: 1.4 });
  }
};

/* =======================================================================
 * the mode
 * ==================================================================== */

function sizeCanvas(slot) {
  const cv = slot._cv, r = slot.view.getBoundingClientRect();
  const dpr = Math.min(window.devicePixelRatio || 1, 3);
  const w = Math.max(1, Math.round(r.width * dpr)), h = Math.max(1, Math.round(r.height * dpr));
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  return { w, h, dpr };
}

/** clear, then map the figure's design box onto the canvas, letterboxed
    below the axes/hint band (slot.topChrome(), measured by the core), so
    nothing this mode draws can reach that band. */
function begin(slot, box) {
  const { w, h, dpr } = sizeCanvas(slot);
  const ctx = slot._ctx;
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, w, h);                       /* alpha 0: the paper shows through */
  const band = Math.min(Math.round((slot.topChrome ? slot.topChrome() : 0) * dpr), h * 0.34);
  const bw = box.x1 - box.x0, bh = box.y1 - box.y0;
  const ah = Math.max(1, h - band);
  const s = Math.min(w / bw, ah / bh);
  ctx.setTransform(s, 0, 0, s, (w - bw * s) / 2 - box.x0 * s,
                   band + (ah - bh * s) / 2 - box.y0 * s);
  ctx.lineCap = 'butt'; ctx.lineJoin = 'miter'; ctx.setLineDash([]);
  ctx.textAlign = 'left'; ctx.textBaseline = 'alphabetic';
  try { ctx.letterSpacing = '0px'; } catch (e) { /* older engine */ }
  return ctx;
}

const def = {
  async init(slot, opts) {
    injectStyle();
    const kind = slot.opt('plot', 'train');
    const src = slot.opt('src', null);
    if (!src) { slot.fail('This figure has no data source (data-src).'); return; }

    slot.el.dataset.ready = 'wait';
    await nearViewport(slot);
    slot.el.dataset.ready = '0';
    const pack = await loadPlotPack(new URL(src, location.href).href);

    const cv = document.createElement('canvas');
    cv.className = 'live-fig-plot2d';
    cv.setAttribute('aria-hidden', 'true');
    slot.view.insertBefore(cv, slot.view.firstChild);
    slot._cv = cv;
    slot._ctx = cv.getContext('2d', { alpha: true });
    slot._kind = kind;

    if (kind === 'evo') EVO_init(slot, pack);
    else TRAIN_init(slot, pack);

    disarm(slot, '');
  },

  frame(slot) {
    if (!slot._ctx) return;
    const s = slot._st;
    DRAWN = slot._drawn = [];                      /* what this frame prints */
    try {
      if (slot._kind === 'evo') {
        const ctx = begin(slot, EVO.box);
        EVO.draw(ctx, slot._D, { gen: s.gen, gait: slot.state.frame,
                                 walk: s.walk, walkFrame: slot.state.frame });
      } else {
        const ctx = begin(slot, TRAIN.box);
        TRAIN.draw(ctx, slot._D, { iter: s.iter, ck: s.ck, gait: slot.state.frame });
      }
    } finally { DRAWN = null; }
  },

  /** p in [0,1] from the scroll. A mode that defines this owns its readout
      and its state.paramValue: the dial value is written back here and in
      TRAIN_set / EVO_set, so state.paramValue is always the step or the
      generation on screen, also while the slot is latched. The scroll
      parameter here is the dial, never the clock (the body keeps its own
      looping gait), so paramIsClock is absent and the core autoplays it. */
  param(slot, p) {
    if (!slot._st) return;
    if (slot.latched) { stampParam(slot); return; }
    if (slot._kind === 'evo') {
      /* The generation plays itself and the scroll only speeds it up (see
         EVO_autoplay). Under prefers-reduced-motion nothing plays, so the
         scroll sets the generation directly. */
      if (reducedMotion) EVO_set(slot, Math.round(clamp(p, 0, 1) * slot._D.GEN_HI));
      else stampParam(slot);
      return;
    }
    /* Likewise the learning step (see TRAIN_autoplay): under
       prefers-reduced-motion the scroll sets it directly. */
    if (reducedMotion)
      TRAIN_set(slot, 1 + Math.round(clamp(p, 0, 1) * (slot._D.m.iters - 1)));
    else stampParam(slot);
  },

  resize(slot) { slot.invalidate(); },

  dispose(slot) {
    if (slot._raf) cancelAnimationFrame(slot._raf);
    if (slot._onScroll) removeEventListener('scroll', slot._onScroll);
    slot._raf = slot._onScroll = null;
    if (slot._plotIO) slot._plotIO.disconnect();
    if (slot._cv && slot._cv.parentNode) slot._cv.parentNode.removeChild(slot._cv);
    slot._cv = slot._ctx = slot._D = slot._st = null;
  }
};

/** the dial's own value, published as the slot's parameter. */
function stampParam(slot) {
  if (!slot._st) return;
  slot.state.paramValue = slot._kind === 'evo' ? slot._st.gen : slot._st.iter;
}

/* ---- train wiring ---------------------------------------------------- */

/* The learning step plays itself, and the scroll is its throttle.
 *
 * The step runs 1 -> 400 by itself, holds a beat on the last one and starts
 * again; scrolling anywhere while the figure is on screen raises the rate in
 * proportion to how far the page moved, and the rate eases back when the
 * scrolling stops. The STEP slider and the CHECKPOINT buttons take the figure
 * over through the core's latch and stop the playback; RE-LINK gives it back
 * to the clock. This is the same machine as EVO_autoplay below.
 *
 * The base rate is 20 steps a second (400 steps in about 20 s). The body is
 * redrawn only at the nearest shown checkpoint (four of them, TRAIN_DROP), so
 * what changes continuously is the curve and the mark on it.
 *
 * The gait keeps its own clock: the transport plays the body walking, this
 * plays the dial, and neither moves the other. */
const TRAIN_BASE = 20;     /* steps per second at rest: 400 steps in ~20 s */
const TRAIN_HOLD = 1.3;    /* seconds held on the last step before looping */
const TRAIN_MAXB = 8;      /* ceiling on the boost, i.e. 160 steps a second */
const TRAIN_GAIN = 8;      /* boost added per SCREEN of page scrolled */
const TRAIN_TAU = 0.5;     /* seconds for the boost to fall back towards 1x */
const TRAIN_MAXDT = 0.5;   /* the longest frame the clock will take; see EVO_MAXDT */

function TRAIN_autoplay(slot) {
  const D = slot._D, st = slot._st;
  st.s = 1;                /* the fractional step the clock stands on */
  st.hold = 0;
  st.boost = 1;
  let last = 0;

  /* the transport's PLAY/PAUSE is the one switch for BOTH clocks here, exactly
     as it is for EVO: pausing to read a body should not leave the step running
     out from under it. */
  const running = () => slot.state.playing && !slot.latched && slot.onScreen
                        && !reducedMotion && !!slot._st;

  const tick = now => {
    slot._raf = requestAnimationFrame(tick);
    const dt = last ? Math.min(TRAIN_MAXDT, (now - last) / 1000) : 0;
    last = now;
    if (!dt || !slot._st) return;
    /* integrated over the frame, not sampled at one end of it, so a scroll
       is worth the same at any frame rate (see EVO_autoplay) */
    const b0 = st.boost, decay = Math.exp(-dt / TRAIN_TAU);
    st.boost = 1 + (b0 - 1) * decay;
    if (!running()) return;
    if (st.hold > 0) {                       /* the beat on the last step */
      st.hold -= dt;
      if (st.hold <= 0) { st.s = 1; TRAIN_set(slot, 1, true); }
      return;
    }
    st.s += TRAIN_BASE * (dt + (b0 - 1) * TRAIN_TAU * (1 - decay));
    if (st.s >= D.m.iters) { st.s = D.m.iters; st.hold = TRAIN_HOLD; }
    const it = Math.round(st.s);
    if (it !== st.iter) TRAIN_set(slot, it, true);
  };
  slot._raf = requestAnimationFrame(tick);

  /* THE THROTTLE. Page scroll, not the figure's own track parameter — the
     track saturates at its two ends while the reader is still scrolling past
     the figure, and this has to answer to the whole gesture. Passive, reads
     one number, never preventDefaults. */
  let y = window.pageYOffset;
  slot._onScroll = () => {
    const ny = window.pageYOffset, d = Math.abs(ny - y);
    y = ny;
    if (!running()) return;
    st.boost = Math.min(TRAIN_MAXB, st.boost + TRAIN_GAIN * d / Math.max(1, innerHeight));
    slot.invalidate();
  };
  addEventListener('scroll', slot._onScroll, { passive: true });
}

function TRAIN_init(slot, pack) {
  const D = TRAIN.build(pack);
  slot._D = D;
  slot._st = { iter: 1, ck: 0 };
  slot.setClock(D.NF, pack.meta.dt);               /* the transport plays the GAIT */
  /* No axes line: the canvas prints the axis names itself. With the axes and
     the hint empty the core's top band is 0 px. */
  slot.setAxes('');
  /* The caption (screen-reader-only) names the data and says how many of
     the recorded rollouts are shown. */
  slot.setCaption('RECORDED LEARNING: ' + pack.meta.source.recording.split('/').pop()
    + ' · ' + D.picks.length + ' OF ' + D.m.picks.length + ' RECORDED ROLLOUTS');

  /* This figure's own latch wording: the scroll is a throttle here, not a
     dial, so the core's default "SCROLL: THE LEARNING STEP" would be wrong. */
  slot.latchWords = { off: () => 'SCROLL = FASTER', on: () => '↺ RE-LINK' };
  /* The badge is built by the core after init, under the group label from
     data-latch-label (default SCROLL); a label left at SCROLL is changed to
     PLAYING once the badge exists, so it does not read
     "SCROLL · SCROLL = FASTER". */
  setTimeout(() => {
    const t = slot.el.querySelector('.live-fig-latch .t');
    if (t && t.textContent === 'SCROLL') t.textContent = 'PLAYING';
  }, 0);

  slot._slider = slot.ui.slider('STEP', {
    min: 1, max: D.m.iters, step: 1, value: 1, width: 190,
    ariaLabel: 'Learning step, 1 to ' + D.m.iters
  }, v => TRAIN_set(slot, v));

  slot._segSync = slot.ui.segment('CHECKPOINT',
    D.picks.map(p => ({ key: p.iter, label: String(p.iter) })),
    () => D.picks[slot._st.ck].iter,
    k => { slot.setLatched(true); TRAIN_set(slot, k); });

  slot.setDebug({
    get iter() { return slot._st.iter; },
    get checkpoint() { return D.picks[slot._st.ck].iter; },
    get checkpointIndex() { return slot._st.ck; },
    get best() { return D.kept[clamp(slot._st.iter, 1, D.kept.length) - 1]; },
    get travel() { return D.picks[slot._st.ck].travel; },
    get bodyDigest() {
      const buf = D.tiers[slot._st.ck], off = clamp(slot.state.frame, 0, D.NF - 1) * D.NN * 2;
      let s = 0;
      for (let i = 0; i < D.NN * 2; i++) s += buf[off + i] * (1 + (i % 7));
      return +s.toFixed(4);
    },
    /* the drawn positions themselves, so a test can compare the
       reconstruction with the stored poses rather than with a hash */
    pose: (k, f) => Array.from(D.tiers[clamp(k, 0, D.tiers.length - 1)]
      .subarray(clamp(f, 0, D.NF - 1) * D.NN * 2, (clamp(f, 0, D.NF - 1) + 1) * D.NN * 2)),
    curve: D.curve,
    kept: D.kept,
    /* what the figure shows, and what the pack holds, so a test can check
       both halves of the TRAIN_DROP choice */
    checkpoints: D.picks.map(p => p.iter),
    checkpointsInPack: D.m.picks.map(p => p.iter),
    droppedCheckpoints: Array.from(TRAIN_DROP),
    packIndexOf: D.keepIdx.slice(),
    curveLength: D.curve.length,
    nodes: D.NN, cells: D.cells.length / 3, springs: D.springs.length / 2,
    tierFrames: D.NF, iters: D.m.iters,
    bestEver: D.m.bestEver, bestIter: D.m.bestIter,
    source: D.m.source,
    /* the autoplay, measured off the same numbers the clock runs on */
    get stepExact() { return slot._st.s; },
    get boost() { return slot._st.boost; },
    get rate() { return TRAIN_BASE * slot._st.boost; },   /* steps per second */
    get holding() { return slot._st.hold > 0; },
    get autoplaying() { return slot.state.playing && !slot.latched && slot.onScreen
                               && !reducedMotion; },
    base: TRAIN_BASE, maxBoost: TRAIN_MAXB, hold: TRAIN_HOLD,
    /* every string this figure printed on its last drawn frame, from the same
       text() that printed them — so "no repeated text" is checkable */
    get drawnText() { return (slot._drawn || []).map(r => r[0]); },
    get latched() { return slot.latched; },
    get playing() { return slot.state.playing; }
  });
  TRAIN_set(slot, 1);
  TRAIN_autoplay(slot);
}

/** `fromAuto` is the autoplay clock calling: it owns `st.s` (the fractional
    step) and must not have it snapped to the integer it just rounded to. Every
    OTHER caller — the slider, a CHECKPOINT segment, RE-LINK, reduced-motion
    scroll — is the reader putting the figure somewhere, so the clock resumes
    from there. */
function TRAIN_set(slot, iter, fromAuto) {
  const D = slot._D, st = slot._st;
  st.iter = clamp(Math.round(iter), 1, D.m.iters);
  if (!fromAuto && st.s !== undefined) { st.s = st.iter; st.hold = 0; }
  st.ck = TRAIN.nearest(D, st.iter);
  slot.state.paramValue = st.iter;
  const pick = D.picks[st.ck];
  if (slot._slider) slot._slider.sync(st.iter);
  if (slot._segSync) slot._segSync();
  slot.ui.setReadout(
    'LEARNING STEP ' + st.iter + ' / ' + D.m.iters
    + '  ·  BEST SO FAR ' + sgn(D.kept[st.iter - 1])
    + '  ·  ROLLOUT AT STEP ' + pick.iter
    + '  ·  TRAVEL ' + sgn(pick.travel));
  slot.invalidate();
}

/* ---- evo wiring ------------------------------------------------------ */

/* The generation plays itself, and the scroll is its throttle.
 *
 * It runs 0 -> 30 at one generation a second, holds briefly on the last one
 * and loops; scrolling anywhere while the figure is on screen raises the rate
 * in proportion to how far the page moved, and the boost eases back to 1x
 * with a half-second time constant when the scrolling stops. The GEN slider
 * takes the figure over through the core's latch and stops the playback;
 * RE-LINK gives it back.
 *
 * Every constant here is a pace: */
const EVO_BASE = 1.0;      /* generations per second at rest */
const EVO_HOLD = 1.3;      /* seconds held on generation 30 before looping */
const EVO_MAXB = 12;       /* ceiling on the boost, i.e. 12 generations a second */
const EVO_GAIN = 12;       /* boost added per SCREEN of page scrolled — with TAU
                              below, one screen of scroll is worth about six
                              generations of scrub on top of the clock */
const EVO_TAU = 0.5;       /* seconds for the boost to fall back towards 1x */
/* The longest frame the clock will take. A longer gap between animation
   frames is a hidden tab or a stall and is not run through the clock
   (otherwise returning to the tab would jump the whole run). At 0.5 s a
   machine drawing only 2 frames a second still keeps real-time pace, in
   coarser steps. */
const EVO_MAXDT = 0.5;

function EVO_autoplay(slot) {
  const D = slot._D, st = slot._st;
  st.g = 0;                /* the fractional generation the clock stands on */
  st.hold = 0;
  st.boost = 1;
  let last = 0;

  /* the transport's PLAY/PAUSE is the one switch for BOTH clocks here: pausing
     to study a body should not leave the generation running out from under it.
     No second play button — the figure already has one. */
  const running = () => slot.state.playing && !slot.latched && slot.onScreen
                        && !reducedMotion && !!slot._st;

  const tick = now => {
    slot._raf = requestAnimationFrame(tick);
    const dt = last ? Math.min(EVO_MAXDT, (now - last) / 1000) : 0;
    last = now;
    if (!dt || !slot._st) return;
    /* The frame is integrated, not sampled. The rate over this frame is
       BASE * (1 + (b0-1)·e^(-t/TAU)), so the generations it is worth are its
       exact integral, dt + (b0-1)·TAU·(1 - e^(-dt/TAU)). Multiplying the
       frame's length by the boost at one end of it would make the throttle
       depend on the frame rate; integrated, a scroll is worth the same at
       3 frames a second as at 60. */
    const b0 = st.boost, decay = Math.exp(-dt / EVO_TAU);
    st.boost = 1 + (b0 - 1) * decay;
    if (!running()) return;
    if (st.hold > 0) {                       /* the beat on the last generation */
      st.hold -= dt;
      if (st.hold <= 0) { st.g = 0; EVO_set(slot, 0, true); }
      return;
    }
    st.g += EVO_BASE * (dt + (b0 - 1) * EVO_TAU * (1 - decay));
    if (st.g >= D.GEN_HI) { st.g = D.GEN_HI; st.hold = EVO_HOLD; }
    const g = Math.round(st.g);
    if (g !== st.gen) EVO_set(slot, g, true);
  };
  slot._raf = requestAnimationFrame(tick);

  /* THE THROTTLE. Page scroll, not the figure's own track parameter: the track
     saturates at its two ends while the reader is still scrolling past the
     figure, and this has to answer to the whole gesture. Passive, reads one
     number, never preventDefaults — a flat figure never takes the page's
     scroll (the wheel checks still hold). */
  let y = window.pageYOffset;
  slot._onScroll = () => {
    const ny = window.pageYOffset, d = Math.abs(ny - y);
    y = ny;
    if (!running()) return;
    st.boost = Math.min(EVO_MAXB, st.boost + EVO_GAIN * d / Math.max(1, innerHeight));
    slot.invalidate();
  };
  addEventListener('scroll', slot._onScroll, { passive: true });
}

function EVO_init(slot, pack) {
  const D = EVO.build(pack);
  slot._D = D;
  slot._st = { gen: 0, walk: false };
  slot.setClock(D.m.champs[0].nFrames, pack.meta.dt);
  /* No axes line: both panels print their axis names themselves. With the
     axes and the hint empty the core's top band is 0 px. */
  slot.setAxes('');
  slot.setCaption('RUN ' + D.m.source.run + ' · ' + D.m.cloudN
    + ' ORGANISMS BUILT · ' + D.m.nChamps + ' BEST IN TURN');

  /* This figure's own latch wording: the scroll is a throttle here, not a
     dial, so the core's default "SCROLL: THE GENERATION" would be wrong. */
  slot.latchWords = { off: () => 'SCROLL = FASTER', on: () => '↺ RE-LINK' };
  /* The badge is built by the core after init, under the group label from
     data-latch-label (default SCROLL); a label left at SCROLL is changed to
     PLAYING once the badge exists, so it does not read
     "SCROLL · SCROLL = FASTER". */
  setTimeout(() => {
    const t = slot.el.querySelector('.live-fig-latch .t');
    if (t && t.textContent === 'SCROLL') t.textContent = 'PLAYING';
  }, 0);

  slot._slider = slot.ui.slider('GEN', {
    min: 0, max: D.GEN_HI, step: 1, value: 0, width: 190,
    ariaLabel: 'Generation, 0 to ' + D.GEN_HI
  }, v => EVO_set(slot, v));

  slot._segSync = slot.ui.segment('REPLAY',
    [{ key: 0, label: 'CHAMPIONS' }, { key: 1, label: 'THE WALK' }],
    () => (slot._st.walk ? 1 : 0),
    k => EVO_walk(slot, !!k));

  slot.setDebug({
    get gen() { return slot._st.gen; },
    get best() { return D.m.best[slot._st.gen]; },
    get champion() { return D.m.champByGen[slot._st.gen]; },
    get championUid() { return D.m.champs[D.m.champByGen[slot._st.gen]].uid; },
    get front() { return D.fronts[slot._st.gen]; },
    get pool() { return D.pools[slot._st.gen].length; },
    get kept() { return D.m.gens[slot._st.gen].kept; },
    get shown() { return D.m.champByGen[slot._st.gen] + 1; },
    get cloudShown() { return D.cloud.filter(p => p.g <= slot._st.gen).length; },
    get walk() { return slot._st.walk; },
    get bodyDigest() {
      const ci = D.m.champByGen[slot._st.gen], b = slot._st.walk ? D.walk : D.bodies[ci];
      const f = ((slot.state.frame | 0) % b.nf + b.nf) % b.nf, off = f * b.n * 2;
      let s = 0;
      for (let i = 0; i < b.n * 2; i++) s += b.pos[off + i] * (1 + (i % 7));
      return +s.toFixed(4);
    },
    pose: (i, f) => {
      const b = D.bodies[clamp(i, 0, D.bodies.length - 1)];
      const ff = ((f | 0) % b.nf + b.nf) % b.nf;
      return Array.from(b.pos.subarray(ff * b.n * 2, (ff + 1) * b.n * 2));
    },
    walkPose: f => {
      const b = D.walk, ff = clamp(f, 0, b.nf - 1);
      return Array.from(b.pos.subarray(ff * b.n * 2, (ff + 1) * b.n * 2));
    },
    cloud: D.cloud.map(p => [p.g, p.lin]),
    pools: D.pools.map(P => P.length),
    generations: D.GEN_HI + 1,
    cloudPoints: D.m.cloudN,
    champions: D.m.nChamps,
    champUids: D.m.champs.map(c => c.uid),
    champFits: D.m.champs.map(c => c.fit),
    champByGen: D.m.champByGen,
    bests: D.m.best,
    fronts: D.fronts,
    lineageHex: D.m.lineageHex,
    walkFrames: D.walk.nf,
    axes: { A: 'fitness x, age y (1 at the top)', B: 'generation x, fitness y' },
    /* the axes as numbers, so a test can check the directions rather than
       read the words: age 1 at the top, fitness rightwards and upwards,
       generation rightwards */
    axisMap: { ray1: D.RAY(1), rayHi: D.RAY(D.AGE_HI), rfx0: D.RFX(0), rfxHi: D.RFX(D.FIT_HI),
               gx0: D.GX(0), gxHi: D.GX(D.GEN_HI), fy0: D.FY(0), fyHi: D.FY(D.FIT_HI),
               fitHi: D.FIT_HI, ageHi: D.AGE_HI, genHi: D.GEN_HI },
    source: D.m.source,
    /* the autoplay, measured off the same numbers the clock runs on */
    get genExact() { return slot._st.g; },
    get boost() { return slot._st.boost; },
    get rate() { return EVO_BASE * slot._st.boost; },   /* generations per second */
    get holding() { return slot._st.hold > 0; },
    get autoplaying() { return slot.state.playing && !slot.latched && slot.onScreen
                               && !reducedMotion; },
    base: EVO_BASE, maxBoost: EVO_MAXB, hold: EVO_HOLD,
    /* every string this figure printed on its last drawn frame, from the same
       text() that printed them — so "no repeated text" is checkable */
    get drawnText() { return (slot._drawn || []).map(r => r[0]); },
    get latched() { return slot.latched; },
    get playing() { return slot.state.playing; }
  });
  EVO_set(slot, 0);
  EVO_autoplay(slot);
}

function EVO_walk(slot, on) {
  const D = slot._D;
  slot._st.walk = !!on;
  /* switching arms re-clocks the transport, so the gait has to be stopped and
     restarted — but NOT silently turned off: if the body was walking before the
     click it keeps walking after it. */
  const wasPlaying = slot.state.playing;
  slot.setPlaying(false);
  /* the closing walk is played at half a recorded pose per frame, so 96 poses
     take 192 frames at 1/30 s */
  slot.setClock(on ? D.walk.nf : D.m.champs[0].nFrames,
                on ? D.m.dt / D.m.walk.posesPerFrame : D.m.dt);
  slot.show(0);
  EVO_set(slot, slot._st.gen);
  if (wasPlaying) slot.setPlaying(true);
}

/** `fromAuto` is the autoplay clock calling: it owns `st.g` (the fractional
    generation) and must not have it snapped to the integer it just rounded to.
    Every OTHER caller — the slider, RE-LINK, reduced-motion scroll — is the
    reader putting the figure somewhere, so the clock resumes from there. */
function EVO_set(slot, gen, fromAuto) {
  const D = slot._D, st = slot._st;
  st.gen = clamp(Math.round(gen), 0, D.GEN_HI);
  if (!fromAuto && st.g !== undefined) { st.g = st.gen; st.hold = 0; }
  slot.state.paramValue = st.gen;
  const c = D.m.champs[D.m.champByGen[st.gen]];
  if (slot._slider) slot._slider.sync(st.gen);
  slot.ui.setReadout(
    'GENERATION ' + st.gen + ' / ' + D.GEN_HI
    + '  ·  BEST ' + sgn(D.m.best[st.gen])
    + '  ·  BEST ID ' + c.uid + ' (AGE ' + c.age + ')'
    + '  ·  FRONT ' + D.fronts[st.gen].length + ' OF ' + D.pools[st.gen].length
    + '  ·  KEPT ' + D.m.gens[st.gen].kept);
  slot.invalidate();
}

registerMode('plot2d', def);
export default def;
