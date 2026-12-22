/* =======================================================================
 * modes/hinge.js: "The cell", one cell built a point at a time from 2D to 5D
 * (Methods, the cell; the elements a cell is split into are simplices).
 *
 * A regular simplex is built one point at a time, and each new point cannot
 * stay at unit distance from all the points before it without leaving the
 * space they span. The figure plays that move three times, without a cut:
 *
 *      2D  triangle ── point 4 rises along z ──▸ 3D  tetrahedron
 *      3D  tetrahedron ── point 5 rises along w ──▸ 4D  5-cell (projected)
 *      4D  5-cell ── point 6 rises along v ──▸ 5D  simplex (projected)
 *
 * Each stage keeps everything built so far as a lighter ghost (the older a
 * muscle, the closer its colour to the page background) and draws only the new
 * point and the muscles that arrive with it at full weight. One hue per
 * dimension (the paper's dimension palette, DIM_HUE below), with age drawn as
 * weight within that hue, and hairlines only: LineSegments, so every stroke is
 * one device pixel wide.
 *
 * The clock and the scroll. It plays by itself and loops through the four
 * cells (2D, 3D, 4D, 5D), holding a beat on each finished one, and the page
 * scroll scrubs it: while the reader scrolls this figure's track the scroll
 * sets the construction coordinate; RESUME_MS after the scrolling stops the
 * loop carries on from exactly there. The mode therefore does not use the
 * core's clock: slot.frames stays 0, so there is no transport row and the
 * core's autoplay never runs.
 *
 * The geometry:
 *   circumR(k) = sqrt(k / (2(k+1)))      apexH(k) = sqrt(1 - R(k)^2)
 *   nestedSimplex(dim)                   the whole construction
 *   len = sqrt(R^2 + (H*u)^2)            the arriving muscle's exact length
 *   settle = smooth((len - R)/(1 - R))   dashed while short, solid at rest
 *   a plane rotation, then dropping     the projection; a rise along a new
 *   the extra coordinates               axis projects to nothing until its
 *                                        plane is opened (see TH1/TH2 below)
 * Every number on screen is computed from these: no data, no fetch, no
 * simulation.
 *
 * No controls: there is one construction with one reading order, which the
 * scroll and the loop cover, so the only control is the core's take-over
 * badge. The camera is the reader's (a slow turntable that can be grabbed).
 *
 * The only visible text is the row `2D 3D 4D 5D` in the view's top-left
 * corner, this mode's own element: the current stage in that dimension's hue,
 * the rest in grey (DIM_NAME, stageIndex below). The core's own text lines are
 * screen-reader-only.
 * ==================================================================== */

import { registerMode, reducedMotion } from '../core.js';
import * as THREE from '../vendor/three.module.js';

/* ---- palette: one hue per dimension -----------------------------------
   What arrives at each stage takes that dimension's hue from the paper's
   dimension palette, because the point of the figure is that the fourth and
   fifth directions are new.

     stage 0   the opening triangle, 2D   #440154
     stage 1   the 4th point, into 3D     #31688e
     stage 2   the 5th point, into 4D     #1f9e89
     stage 3   the 6th point, into 5D     #5cb83f

   Age is weight within a hue: an older muscle is mixed towards the page
   background along its own colour, so a ghost 3D muscle is a pale tint of the
   3D hue and never drifts towards another stage's hue. That is fade(), which
   mixes towards PAPER and therefore cannot change a hue's angle. */
const PAPER = '#F8F7F2';        /* the page's paper colour; the canvas clears to alpha 0 */
const DIM_HUE = ['#440154', '#31688e', '#1f9e89', '#5cb83f'];   /* 2D, 3D, 4D, 5D */

/* ---- the one visible line of text: 2D 3D 4D 5D ------------------------
   The core's own text lines are screen-reader-only, so this row, an element
   of this mode's own, names the stage the construction is in. All four names
   are always on screen, in reading order, so the reader sees the whole ladder
   and where on it the cell is: the current stage takes that dimension's hue
   (the same DIM_HUE the muscles are drawn in) and the other three sit in the
   page's light grey. */
const DIM_NAME = ['2D', '3D', '4D', '5D'];
const NAME_GREY = '#B9B9B0';    /* the site's light grey, for a stage not current */
/* 17 px on a desktop down to 13 px on a 390 px phone: never below the 11 px
   floor of the figures' own text, in bold capitals. */
const NAME_CSS =
  'position:absolute; left:6px; top:calc(var(--hs-top, 0px) + 3px); z-index:3;' +
  'display:flex; gap:0.62em; pointer-events:none;' +
  'font-family:var(--hs-mono); font-weight:600;' +
  'font-size:clamp(13px, 2.4vw, 17px); line-height:1.05; letter-spacing:0.14em;';
/* how pale a muscle is while it is still short of rest length, as a tint of
   its own hue */
const NEW_TINT = 0.55;
const DOT_INK = '#12171C';      /* the site's ink, for shading a point's hue down */
const DOT_DEEP = 0.28;          /* the points: their own hue, this far towards ink */
const GUIDE_TINT = 0.42;        /* the opening axis, in the hue of the dimension it opens */

/* how far a muscle of a given AGE sits towards the paper. Age is measured in
   stages and is CONTINUOUS — `ageOf` below — so a muscle does not pop from
   ink to ghost the instant the next stage begins: age 0 is the cell being
   built now, 3 is the opening triangle once the 5D cell is standing. */
const AGE_FADE = [0.06, 0.46, 0.64, 0.74];
const fadeAge = a => {
  a = clamp(a, 0, AGE_FADE.length - 1);
  const i = Math.min(AGE_FADE.length - 2, Math.floor(a));
  return mix(AGE_FADE[i], AGE_FADE[i + 1], a - i);
};

/* THE PROJECTION, AND WHY IT IS NOT AXIS-ALIGNED.
   Each new axis is turned into a direction that is already on the screen, and
   then dropped: at angle 0 a rise along it projects to nothing at all, which
   is the honest picture of "there is no room left in this space", and opening
   the plane is what makes the room.
   Turning both new axes into the same screen direction would fail: every
   apex sits at the centroid of the points before it, so if w and v both came
   down the same line the 4th, 5th and 6th points would land almost on top of
   each other (0.041 of an edge apart), and the drawn cell would lose two of its
   muscles. So each axis opens into its own direction, 40 degrees off vertical
   and 80 degrees apart in azimuth. The values come from a search over
   (th1, th2, tilt1, az1, tilt2, az2) that maximises the apex's drawn rise
   subject to no drawn muscle collapsing. With the values below the apex
   rises 0.612 -> 0.407 -> 0.290 of an edge; the shortest drawn muscle is 0.552
   at the 4D cell and 0.519 at the 5D one, with a floor of 0.332 mid-way
   through the last lift (c = 2.44). debug.minDrawnEdge reports it live, from
   the same function that draws the picture. The shrinking rise is the truth
   of pushing more directions through three. */
const TH1 = 1.0, TH2 = 1.0;
const OPEN_TILT = 0.70;         /* radians off screen-up */
const OPEN_AZ1 = 0.70, OPEN_AZ2 = 2.10;

/* the construction coordinate runs 0 -> 3: one unit per lift. */
const SPAN = 3;
const RATE = 0.36;              /* units per second: ~2.8 s a stage */
const END_HOLD = 1.15;          /* the beat on the finished 5D cell, seconds */
const START_HOLD = 0.65;        /* and on the flat triangle, before it all starts */
const RESUME_MS = 900;          /* silence after a scroll before the loop takes over */
/* ...and that many frames of quiet as well. On a slow machine (a few
   frames a second) RESUME_MS alone can expire between two scroll events of
   one slow drag, and the loop would then advance the construction just before
   the next scroll event moves it back. A few frames of quiet is the
   machine-independent half of "the reader has stopped": at 60 frames a second
   it is 130 ms and the wall clock governs; at 2 it is four seconds. */
const RESUME_FRAMES = 8;

const clamp = (v, a, b) => (v < a ? a : v > b ? b : v);
const smooth = t => t * t * (3 - 2 * t);
const smoother = t => t * t * t * (t * (t * 6 - 15) + 10);
const mix = (a, b, t) => a + (b - a) * t;
const span = (t, a, b) => clamp((t - a) / (b - a), 0, 1);

/* ---- the simplex geometry ---------------------------------------------- */
function circumR(k) { return Math.sqrt(k / (2 * (k + 1))); }
function apexH(k) { return Math.sqrt(1 - circumR(k) * circumR(k)); }

function nestedSimplex(dim) {
  const V = [new Array(dim).fill(0), new Array(dim).fill(0)];
  V[0][0] = -0.5; V[1][0] = 0.5;
  for (let k = 1; k < dim; k++) {
    const c = new Array(dim).fill(0);
    for (const v of V) for (let i = 0; i < dim; i++) c[i] += v[i] / V.length;
    const nv = c.slice(); nv[k] += apexH(k);
    V.push(nv);
  }
  return V;
}
/** The cell lives in R^5 for the whole figure. Points 0-2 span the plane,
    point 3 uses z, point 4 uses w, point 5 uses v — so the three lifts are
    ONE construction seen three times, and the triangle is exactly the
    z = w = v = 0 slice of the 5D cell rather than a second drawing of it. */
const D = 5;
const S5 = nestedSimplex(D);

/** a unit direction in the visible 3-space, `tilt` off screen-up at azimuth
    `az`. Coordinates are R^5 with 0,1,2 = x, y, z and z drawn upwards. */
function openDir(tilt, az) {
  const d = new Array(D).fill(0);
  d[0] = Math.sin(tilt) * Math.cos(az);
  d[1] = Math.sin(tilt) * Math.sin(az);
  d[2] = Math.cos(tilt);
  return d;
}
const DIR1 = openDir(OPEN_TILT, OPEN_AZ1);     /* where w opens into */
const DIR2 = openDir(OPEN_TILT, OPEN_AZ2);     /* and where v does */
const dotp = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };

/** rotate p by th in the plane spanned by the orthonormal pair (a, d), so that
    a -> cos(th)*a + sin(th)*d. With a and d both coordinate axes this is the
    usual axis-pair rotation. */
function planeRot(p, a, d, th) {
  if (!th) return p.slice();
  const c = Math.cos(th), s = Math.sin(th), pa = dotp(p, a), pd = dotp(p, d), q = p.slice();
  for (let i = 0; i < p.length; i++) {
    q[i] = p[i] + (c - 1) * (pa * a[i] + pd * d[i]) + s * (pa * d[i] - pd * a[i]);
  }
  return q;
}
const E_W = [0, 0, 0, 1, 0], E_V = [0, 0, 0, 0, 1];

/** R^5 -> R^3: v is turned towards DIR2, w towards DIR1, and then w and v are
    dropped. Screen axes: x right, z up (so "it has to leave" reads as
    vertical), y into the page. */
function project(p, th1, th2) {
  const q = planeRot(planeRot(p, E_V, DIR2, th2), E_W, DIR1, th1);
  return [q[0], q[2], q[1]];
}
function dist(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) * (a[i] - b[i]);
  return Math.sqrt(s);
}
const hex = h => {
  const n = parseInt(h.slice(1), 16);
  return [(n >> 16 & 255) / 255, (n >> 8 & 255) / 255, (n & 255) / 255];
};
const PAPER_RGB = hex(PAPER);
const DIM_RGB = DIM_HUE.map(hex);
/** fade a colour towards the paper: a lighter line, not a transparent one.
    Mixing towards the paper is what keeps a ghost INSIDE its own hue — it is
    a tint, never a slide towards some other colour. */
const fade = (c, t) => [mix(c[0], PAPER_RGB[0], t), mix(c[1], PAPER_RGB[1], t),
                        mix(c[2], PAPER_RGB[2], t)];
const INK_RGB = hex(DOT_INK);
/** the other direction: a SHADE of the same hue, for the points, so a joint
    still sits darker than the muscles that meet at it. */
const deep = (c, t) => [mix(c[0], INK_RGB[0], t), mix(c[1], INK_RGB[1], t),
                        mix(c[2], INK_RGB[2], t)];

/* ======================================================================
 * the whole picture as a pure function of the construction coordinate c
 *
 * stage i (0, 1, 2) lifts point i+3 along axis i+2:
 *   i = 0   4th point, along z,  R = circumR(2) = 0.5773502692
 *   i = 1   5th point, along w,  R = circumR(3) = 0.6123724357
 *   i = 2   6th point, along v,  R = circumR(4) = 0.6324555320
 * Within a stage the new point appears at the centroid (0.00-0.14), rises
 * (0.14-0.78) and the cell then holds for the rest of the stage.
 * ==================================================================== */
function build(c) {
  c = clamp(c, 0, SPAN);
  let i = Math.floor(c), t = c - i;
  if (i >= SPAN) { i = SPAN - 1; t = 1; }

  const k = i + 2;                      /* the base is a k-simplex, k+1 points */
  const axis = i + 2;                   /* z, then w, then v */
  const R = circumR(k), H = apexH(k);
  const arrive = smooth(span(t, 0, 0.14));
  const u = smoother(span(t, 0.14, 0.78));
  const len = Math.sqrt(R * R + (H * u) * (H * u));
  const settle = smooth(clamp((len - R) / (1 - R), 0, 1));

  /* the cell as it stands, in R^5, exactly */
  const base = [];
  for (let j = 0; j <= k; j++) base.push(S5[j].slice());
  const ctr = new Array(D).fill(0);
  for (const p of base) for (let j = 0; j < D; j++) ctr[j] += p[j] / base.length;
  const apex = ctr.slice();
  apex[axis] += H * u;
  const cell = base.concat([apex]);

  /* centre on the centroid of everything that exists. Adding a point moves
     that centroid only along the new axis, so the built part never deforms:
     the whole figure slides down the new direction as the apex rises. */
  const cc = new Array(D).fill(0);
  for (const p of cell) for (let j = 0; j < D; j++) cc[j] += p[j] / cell.length;
  const centred = cell.map(p => p.map((x, j) => x - cc[j]));

  /* the two projection planes open WITH the rise that needs them, and stay
     open afterwards. Stage 0 needs neither: z is already on the screen. */
  const th1 = TH1 * (i >= 1 ? smooth(span(c - 1, 0.14, 0.66)) : 0);
  const th2 = TH2 * (i >= 2 ? smooth(span(c - 2, 0.14, 0.66)) : 0);
  const world = centred.map(p => project(p, th1, th2));

  /* the new axis, as a guide ray from the origin, while it is opening */
  const e = new Array(D).fill(0); e[axis] = 0.62;
  const guide = project(e, th1, th2);

  return { i, t, k, axis, R, H, u, len, settle, arrive, th1, th2,
           cell: centred, world, guide,
           dim: k + 1,                                   /* 3, 4, 5 while lifting */
           verts: k + 2, muscles: (k + 1) * (k + 2) / 2 };
}

/** the stage a muscle (a,b) or a point b belongs to: points 0-2 are the
    opening triangle (stage 0), and point b > 2 arrived with the cell of
    dimension b - 2. */
const bornAt = b => (b <= 2 ? 0 : b - 2);
/** its age, in stages, at construction coordinate c: 0 for as long as its own
    cell is the one being built, then growing with every further lift. */
const ageOf = (b, c) => clamp(c - bornAt(b), 0, AGE_FADE.length - 1);
/** THE HUE a point — and every muscle that arrived WITH it — is drawn in: the
    dimension its arrival opened. bornAt already numbers the stages 0..3, which
    is exactly the 2D/3D/4D/5D order of DIM_HUE, so there is no second table to
    keep in step. A muscle (a, b) with a < b arrived with b, so it takes b's. */
const hueOf = b => DIM_RGB[clamp(bornAt(b), 0, DIM_RGB.length - 1)];
/** and the colour that muscle is drawn in at construction coordinate c: its
    own hue, tinted towards the page background by its age. One function,
    used by the drawing and by debug.muscleRGB. */
const muscleRGB = (b, c) => fade(hueOf(b), fadeAge(ageOf(b, c)));

/** WHICH OF 2D/3D/4D/5D IS CURRENT, as a pure function of the construction
    coordinate, read off the SAME `build(c)` the picture is drawn from — so the
    word cannot drift from the geometry it names.
    `st.u` is the arriving point's rise, and it is > 0 exactly from the instant
    that point starts to move (t > 0.14, the end of its appearance at the
    centroid). So the name turns over AS THE NEW POINT STARTS RISING and then
    HOLDS across the finished cell and across the next point merely appearing —
    which is the reading order the picture itself has. */
const stageIndex = st => clamp(st.i + (st.u > 0 ? 1 : 0), 0, DIM_NAME.length - 1);

/* ======================================================================
 * drawing — ONE LineSegments buffer, hairlines, vertex-coloured
 * ==================================================================== */
const DASH = 9;                 /* a short muscle is cut into this many pieces */
/* the worst case is the last stage: C(5,2) = 10 muscles already standing plus
   5 arriving ones cut into DASH pieces each. */
const MAXSEG = 10 + DASH * 5;

function seg(P, A, B, col, at) {
  P.pos[at] = A[0]; P.pos[at + 1] = A[1]; P.pos[at + 2] = A[2];
  P.pos[at + 3] = B[0]; P.pos[at + 4] = B[1]; P.pos[at + 5] = B[2];
  for (const o of [at, at + 3]) {
    P.col[o] = col[0]; P.col[o + 1] = col[1]; P.col[o + 2] = col[2];
  }
  return at + 6;
}
/** a muscle that has not reached rest length is drawn BROKEN — the same line,
    cut, so "too short" is a property of the drawing and not a dash pattern */
function dashed(P, A, B, col, duty, at) {
  for (let i = 0; i < DASH; i++) {
    const t0 = i / DASH, t1 = t0 + duty / DASH;
    at = seg(P, [mix(A[0], B[0], t0), mix(A[1], B[1], t0), mix(A[2], B[2], t0)],
             [mix(A[0], B[0], t1), mix(A[1], B[1], t1), mix(A[2], B[2], t1)], col, at);
  }
  return at;
}

const def = {
  init(slot) {
    const START = clamp(slot.optNum('start', 0.55), 0, SPAN);
    const S = slot._hinge = {
      c: START, start: START,
      /* the figure holds its authored opening for one resume beat (RESUME_MS
         and RESUME_FRAMES, below) before the loop takes it, so it is never
         already somewhere else the instant it mounts */
      lastScroll: performance.now(), lastTick: 0, quiet: 0, hold: 0, dots: [],
      read: null, axes: null, stage: -1,
      /* the slot's own declared range, so the number this figure publishes as
         `state.paramValue` means the same thing whether the SCROLL wrote it
         (the core maps p onto from..to before calling param()) or the loop
         did. Nothing here second-guesses the markup. */
      from: slot.optNum('from', 2), to: slot.optNum('to', 5)
    };

    /* one allocation for the figure's life: the draw range is what moves */
    S.geo = new THREE.BufferGeometry();
    S.pos = new Float32Array(MAXSEG * 2 * 3);
    S.col = new Float32Array(MAXSEG * 2 * 3);
    S.geo.setAttribute('position', new THREE.BufferAttribute(S.pos, 3).setUsage(THREE.DynamicDrawUsage));
    S.geo.setAttribute('color', new THREE.BufferAttribute(S.col, 3).setUsage(THREE.DynamicDrawUsage));
    S.lines = new THREE.LineSegments(S.geo, new THREE.LineBasicMaterial({ vertexColors: true }));
    S.lines.frustumCulled = false;
    slot.scene.add(S.lines);

    /* the new axis, opening: one dotted guide ray as the point rises, and
       nothing else of the space's furniture */
    S.gGeo = new THREE.BufferGeometry();
    S.gPos = new Float32Array(DASH * 2 * 3);
    S.gGeo.setAttribute('position', new THREE.BufferAttribute(S.gPos, 3).setUsage(THREE.DynamicDrawUsage));
    S.guide = new THREE.LineSegments(S.gGeo, new THREE.LineBasicMaterial({
      /* recoloured every frame to the hue of the dimension being opened — see
         redraw(); this is only the initial value. */
      color: new THREE.Color(DIM_HUE[1]), transparent: true, opacity: 0.0
    }));
    S.guide.frustumCulled = false;
    slot.scene.add(S.guide);

    /* the six points, as dots */
    S.dotGeo = new THREE.SphereGeometry(1, 12, 9);
    for (let i = 0; i < D + 1; i++) {
      const m = new THREE.Mesh(S.dotGeo, new THREE.MeshBasicMaterial({ color: 0x000000 }));
      m.visible = false;
      slot.scene.add(m);
      S.dots.push(m);
    }

    /* a slow turntable, because a fourth and a fifth direction read better
       as motion than as an outline. The core switches it off under
       prefers-reduced-motion. */
    slot.orbit({ autoRotate: true });
    slot.controls.autoRotateSpeed = 0.55;
    /* ONE framing for the whole sequence, sized on the tallest state (the
       first lift, where the guide ray stands a full 0.62 above the centroid):
       a figure that re-frames itself between stages reads as four pictures. */
    slot.frameOn(0.80, 0.02, { dist: 2.05, az: 0.85, el: 0.42, min: 0.9, max: 6.0 });
    /* One framing has to serve a flat triangle and a 5D cell, so the opening
       triangle is seen at an angle. It is exactly equilateral, and the reader
       can turn it face-on to see that. */

    /* No controls: the construction is one coordinate with one reading order;
       the scroll advances it and the loop plays it. data-ui="min" drops the
       transport row, and this leaves the groups row empty but for the core's
       take-over badge. */
    if (slot.ui.rowTransport) slot.ui.rowTransport.style.display = 'none';
    slot.setCaption('');

    /* the stage row, in the view's top-left corner. It is built here, ONCE,
       and only its four colours change afterwards — see redraw() — so the
       loop never writes text into the document sixty times a second.
       `aria-hidden`: the engine's readout already says "4D CELL - 5 POINTS -
       10 MUSCLES" to a screen reader, and this row is the same fact drawn for
       the eye; announcing it twice would only talk over the first. */
    S.tag = document.createElement('div');
    S.tag.className = 'hs-hinge-dims';
    S.tag.setAttribute('aria-hidden', 'true');
    S.tag.style.cssText = NAME_CSS;
    S.tagEls = DIM_NAME.map(name => {
      const e = document.createElement('span');
      e.textContent = name;
      e.style.color = NAME_GREY;
      S.tag.appendChild(e);
      return e;
    });
    slot.view.appendChild(S.tag);

    slot.setDebug({
      get c() { return S.c; },
      /* the AUTHORED opening, as the mode read it off data-start. The live `c`
         cannot be checked against it a second later — by then the loop owns
         it, which is the point of the figure — so the markup's promise is
         published separately from the state. */
      start: START,
      get stage() { return build(S.c).i; },
      get dim() { return 2 + Math.min(SPAN, S.c); },
      get lift() { return build(S.c).u; },
      /* computed by the SAME function that draws the picture */
      get state() { return build(S.c); },
      get restLength() { return build(S.c).len; },
      get dashed() { return build(S.c).settle <= 0.985; },
      get segments() { return S.segs; },
      /* the shortest muscle in the PICTURE, as a fraction of an edge: the one
         number that says the projection has not folded two points together */
      get minDrawnEdge() {
        const P = build(S.c).world;
        let m = Infinity;
        for (let i = 0; i < P.length; i++)
          for (let j = i + 1; j < P.length; j++) m = Math.min(m, dist(P[i], P[j]));
        return m;
      },
      get autoplaying() { return S.running; },
      /* THE DIMENSION COLOURS, and what is actually on the screen in them.
         `hues` is the declared table; `muscleRGB` and `dotRGB` come from the
         SAME functions redraw() paints with, and `drawnRGB` is read straight
         out of the vertex-colour buffer the last redraw filled, so a check can
         hold the picture to the table rather than hold a copy to a copy. */
      hues: DIM_HUE.slice(),
      muscleRGB: (b, c) => muscleRGB(b, c === undefined ? S.c : c),
      dotRGB: i => deep(hueOf(i), DOT_DEEP),
      get drawnRGB() { return Array.from(S.col.subarray(0, (S.segs || 0) * 6)); },
      get dotColours() {
        return S.dots.filter(d => d.visible).map(d => d.material.color.toArray());
      },
      get guideRGB() { return S.guide.material.color.toArray(); },
      /* THE VISIBLE STAGE ROW, read out of the DOM rather than out of a copy
         of it: the four words in order, which one redraw() last marked
         current, and the colour a browser actually computes for each. A check
         can then hold the word to DIM_HUE instead of holding one table to
         another. `names` is the declared order; `stageAt(c)` is the same pure
         function the row is driven by, so a sweep can be checked without
         waiting for a frame. */
      names: DIM_NAME.slice(),
      stageAt: c => stageIndex(build(c === undefined ? S.c : c)),
      /* NOT `stage` — that one is already the LIFT index (0-2, which lift is
         running) and a check reads it. This is the NAME index (0-3, which of
         2D/3D/4D/5D is lit), and the two differ by exactly the turnover. */
      get stageShown() { return S.stage; },
      get stageRow() {
        return S.tagEls.map((e, k) => ({
          text: e.textContent,
          colour: getComputedStyle(e).color,
          active: k === S.stage
        }));
      },
      get stageBox() {
        const r = S.tag.getBoundingClientRect(), v = slot.view.getBoundingClientRect();
        return { x: r.x, y: r.y, w: r.width, h: r.height,
                 vx: v.x, vy: v.y, vw: v.width, vh: v.height,
                 fontSize: parseFloat(getComputedStyle(S.tag).fontSize),
                 weight: getComputedStyle(S.tag).fontWeight };
      },
      /* THE MATHS, CHECKED WHERE IT IS DRAWN. For each finished cell — the
         tetrahedron at c = 1, the 5-cell at c = 2, the 5D cell at c = 3 —
         the largest error in any pairwise edge length of the R^5 points the
         projection is applied to. Every one of them is 1. */
      get unitEdges() {
        /* c - 0.1 is inside each stage's closing HOLD, where the cell of that
           dimension is finished and standing — at c exactly the next point has
           already appeared at the centroid, which is not an edge yet. */
        return [1, 2, 3].map(c => {
          const p = build(c - 0.1).cell;
          let e = 0;
          for (let i = 0; i < p.length; i++)
            for (let j = i + 1; j < p.length; j++) e = Math.max(e, Math.abs(dist(p[i], p[j]) - 1));
          return e;
        });
      },
      exact: { R3: circumR(2), R4: circumR(3), R5: circumR(4),
               H3: apexH(2), H4: apexH(3), H5: apexH(4) },
      ladder: [[2, 3, 3], [3, 4, 6], [4, 5, 10], [5, 6, 15], [6, 7, 21], [7, 8, 28]],
      sceneObjects: () => slot.scene.children.length,
      camera: () => ({ dist: slot.camera.position.distanceTo(slot.controls.target) })
    });

    /* where the authored data-start sits on the track, so the core's
       mount-time setScrollParam lands back on it instead of resetting the
       figure to a bare triangle. The first scroll tick overwrites it. */
    slot.state.param = S.c / SPAN;
    stamp(slot);

    tick(slot);                          /* the loop; it idles until it is wanted */
    redraw(slot);
  },

  /* p in [0,1] from the scroll: the construction coordinate, 0 -> 3, the
     dimension the cell is being lifted into. Not a clock: there is no clock
     here. While the reader is scrolling, this is the only driver; the loop
     carries on a beat after the scrolling stops (RESUME_MS and
     RESUME_FRAMES), from wherever it was left, so the two never write the
     same number at once. state.paramValue is left alone: the core has already
     mapped p onto the slot's declared from..to, which is exactly what this
     figure would write. */
  param(slot, p) {
    const S = slot._hinge;
    if (!S || slot.latched) return;
    S.lastScroll = performance.now();
    S.quiet = 0;
    S.hold = 0;
    S.c = clamp(p, 0, 1) * SPAN;          /* the core has already published it */
    redraw(slot);
  },

  visible(slot, on) {
    const S = slot._hinge;
    if (S && on) S.lastTick = 0;          /* do not bank the time it was away */
  },

  resize(slot) { if (slot._hinge) slot.invalidate(); },

  dispose(slot) {
    const S = slot._hinge; if (!S) return;
    if (S.raf) cancelAnimationFrame(S.raf);
    S.geo.dispose(); S.lines.material.dispose(); slot.scene.remove(S.lines);
    S.gGeo.dispose(); S.guide.material.dispose(); slot.scene.remove(S.guide);
    S.dots.forEach(d => { d.material.dispose(); slot.scene.remove(d); });
    S.dotGeo.dispose();
    if (S.tag && S.tag.parentNode) S.tag.parentNode.removeChild(S.tag);
    slot._hinge = null;
  }
};

/* ======================================================================
 * the loop: autoplay, and its handover with the scroll
 * ==================================================================== */
/** publish the construction coordinate as the slot's parameter, on the slot's
    own declared scale — what the loop moved, the page still reports. */
function stamp(slot) {
  const S = slot._hinge;
  slot.state.paramValue = S.from + (S.c / SPAN) * (S.to - S.from);
}

function tick(slot) {
  const S = slot._hinge;
  const step = now => {
    if (!slot._hinge) return;
    S.raf = requestAnimationFrame(step);
    S.quiet++;
    S.running = !reducedMotion && slot.onScreen && !slot.latched
      && (now - S.lastScroll) > RESUME_MS && S.quiet > RESUME_FRAMES;
    if (!S.running) { S.lastTick = now; return; }
    const dt = S.lastTick ? Math.min(0.5, (now - S.lastTick) / 1000) : 0;
    S.lastTick = now;
    if (!dt) return;
    if (S.hold > 0) {                      /* the beat at each end of the loop */
      S.hold -= dt;
      if (S.hold <= 0 && S.c >= SPAN) {
        S.c = 0; S.hold = START_HOLD; stamp(slot); redraw(slot);
      }
      return;
    }
    S.c += RATE * dt;
    if (S.c >= SPAN) { S.c = SPAN; S.hold = END_HOLD; }
    stamp(slot);
    redraw(slot);
  };
  S.raf = requestAnimationFrame(step);
}

/* ======================================================================
 * redraw
 * ==================================================================== */
function redraw(slot) {
  const S = slot._hinge;
  const st = build(S.c);
  const P = st.world;
  const live = P.length - 1;               /* the arriving point */

  /* THE ARRIVING DIMENSION'S HUE. `live` is the point on its way in, so its
     stage is the dimension being opened — the muscles that come with it are
     drawn in that hue, pale while they are short of rest length and at full
     strength the instant they reach it. The pale end is a TINT OF THE SAME
     HUE (fade -> paper), so nothing on the picture is ever a colour that does
     not belong to some dimension. */
  const liveRGB = hueOf(live);
  const arriving = fade(liveRGB, mix(NEW_TINT, 0, st.settle));

  const buf = { pos: S.pos, col: S.col };
  let at = 0;
  /* everything already built: its own dimension's hue, lighter the older it is */
  for (let a = 0; a < live; a++) {
    for (let b = a + 1; b < live; b++) {
      at = seg(buf, P[a], P[b], muscleRGB(b, S.c), at);
    }
  }
  /* and the muscles that arrive with the new point: broken while they are
     short of rest length, whole the instant they are not */
  if (st.arrive > 0.002) {
    const col = fade(arriving, mix(NEW_TINT, fadeAge(ageOf(live, S.c)), st.arrive));
    for (let a = 0; a < live; a++) {
      if (st.settle > 0.985) at = seg(buf, P[a], P[live], col, at);
      else at = dashed(buf, P[a], P[live], col, mix(0.40, 1, st.settle), at);
    }
  }
  S.segs = at / 6;
  S.geo.attributes.position.needsUpdate = true;
  S.geo.attributes.color.needsUpdate = true;
  S.geo.setDrawRange(0, at / 3);

  /* the guide ray along the axis being opened into: brightest while the point
     is on its way, gone once the cell is standing */
  const gA = 0.55 * st.arrive * (1 - smooth(span(st.settle, 0.75, 1)));
  S.guide.material.opacity = gA;
  S.guide.visible = gA > 0.004;
  /* the opening axis is drawn in the hue of the dimension it opens into: it
     is the one stroke on screen that is the new direction */
  {
    const g = fade(liveRGB, GUIDE_TINT);
    S.guide.material.color.setRGB(g[0], g[1], g[2]);
  }
  if (S.guide.visible) {
    const G = st.guide, O = [0, 0, 0];
    for (let i = 0; i < DASH; i++) {
      const o = i * 6, t0 = i / DASH, t1 = t0 + 0.5 / DASH;
      for (let k = 0; k < 3; k++) {
        S.gPos[o + k] = mix(O[k], G[k], t0);
        S.gPos[o + 3 + k] = mix(O[k], G[k], t1);
      }
    }
    S.gGeo.attributes.position.needsUpdate = true;
  }

  S.dots.forEach((d, i) => {
    d.visible = i < P.length && (i < live || st.arrive > 0.002);
    if (!d.visible) return;
    d.position.set(P[i][0], P[i][1], P[i][2]);
    const isNew = i === live;
    /* a point is drawn in the hue of the dimension it opened, a shade deeper
       than its muscles (DOT_DEEP) so it still reads as the joint they meet at */
    const dotRGB = deep(hueOf(i), DOT_DEEP);
    const c = isNew ? fade(dotRGB, mix(0.62, 0.10, st.settle))
                    : fade(dotRGB, fadeAge(ageOf(i, S.c)) * 0.9);
    d.material.color.setRGB(c[0], c[1], c[2]);
    const r = isNew ? mix(0.010, 0.0145, st.settle) * mix(0.3, 1, st.arrive) : 0.0145;
    d.scale.set(r, r, r);
  });

  /* THE ONLY TYPE ON THE PICTURE: which space the cell is in, and what it is
     made of. Both are written ONLY WHEN THEY CHANGE — `setAxes` reads
     offsetHeight (a forced layout) and the readout is an aria-live region, so
     writing either on every frame of a 60 Hz loop would reflow the page and
     talk over a screen reader sixty times a second. */
  /* THE ONE VISIBLE LINE: which of 2D/3D/4D/5D the construction is in. Only
     the four colours move, and only when the stage turns over — four style
     writes three times in a whole loop, against a text write per frame. */
  const stage = stageIndex(st);
  if (stage !== S.stage) {
    S.stage = stage;
    for (let k = 0; k < S.tagEls.length; k++) {
      S.tagEls[k].style.color = k === stage ? DIM_HUE[k] : NAME_GREY;
    }
  }

  const done = st.settle > 0.985;
  const from = st.i + 2, to = st.i + 3;
  const axes = done ? to + 'D' : from + 'D → ' + to + 'D';
  const read = (done ? to : from) + 'D CELL · '
    + (done ? st.verts : st.verts - 1) + ' POINTS · '
    + (done ? st.muscles : st.muscles - (st.verts - 1)) + ' MUSCLES';
  if (axes !== S.axes) { S.axes = axes; slot.setAxes(axes); }
  if (read !== S.read) { S.read = read; slot.ui.setReadout(read); }
  slot.invalidate();
}

registerMode('hinge', def);
export default def;
