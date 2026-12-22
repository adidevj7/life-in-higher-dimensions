/* =======================================================================
 * stage.js: one WebGLRenderer shared by every live figure of the page.
 *
 * One `position:fixed; inset:0; z-index:0; pointer-events:none` canvas sits
 * behind the page content. Every mounted view is an ordinary <div> in the
 * page whose client rectangle becomes a viewport and scissor rectangle on that
 * canvas (the three.js "multiple elements" pattern). One WebGL context, three.js
 * parsed once, and a transparent clear so the page background shows through.
 *
 * The page's `body { overflow-x: hidden }` does not clip this canvas: the root
 * element's overflow is `visible`, so the body's overflow applies to the
 * viewport and the body is not a clipping box. The canvas would be clipped or
 * mispositioned if an ancestor gained a transform, filter, perspective,
 * will-change or contain, so it is kept a direct child of <body>.
 *
 * Every rectangle is measured against the canvas's own client rectangle, not
 * innerWidth/innerHeight, so a scrollbar that takes space cannot shift the
 * views by its width.
 * ==================================================================== */

import * as THREE from './vendor/three.module.js';

const now = () => performance.now();

export class Stage {
  constructor() {
    this.slots = [];
    this.dirty = true;
    this.lost = false;
    this.frames = 0;
    this.ms = 0;                              /* whole-frame cost, ms */
    this.msPerView = 0;                       /* worst view's CPU cost this frame, ms */
    this.drawPerView = 0;                     /* worst view's GL-issue cost this frame, ms */
    this.drawn = 0;
    this.fps = 0;

    const canvas = document.createElement('canvas');
    canvas.className = 'live-fig-stage';
    canvas.setAttribute('aria-hidden', 'true');
    document.body.appendChild(canvas);
    this.canvas = canvas;

    /* Colour management off and a linear output space, so vertex colours reach
       the screen as the exact sRGB values the modes compute. With three.js r160's
       default (managed colour) they would be treated as linear and the
       linear-to-sRGB output pass would wash every cell out. */
    THREE.ColorManagement.enabled = false;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.renderer.setClearColor(0x000000, 0);   /* transparent: the page shows through */
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setScissorTest(true);

    canvas.addEventListener('webglcontextlost', e => {
      e.preventDefault();
      this.lost = true;
      for (const s of this.slots) s.fail('WebGL stopped on this page, so this view cannot be drawn.');
    });

    /* Only slots within half a viewport of the screen are drawn. */
    this.io = new IntersectionObserver(es => {
      for (const e of es) {
        const s = e.target.__figSlot;
        if (!s) continue;
        s.visible = e.isIntersecting;
        this.dirty = true;
      }
    }, { rootMargin: '50% 0px 50% 0px', threshold: 0 });

    addEventListener('scroll', () => { this.dirty = true; }, { passive: true });
    addEventListener('resize', () => { this.dirty = true; }, { passive: true });
    this.ro = new ResizeObserver(() => { this.dirty = true; });
    this.ro.observe(document.documentElement);

    /* A slot that changed size is dirty. The canvas-wide `dirty` flag above is
       not enough, because _tick only calls def.frame() for slots whose own
       dirty flag is set; the stage marks the slot and calls the optional
       def.resize(slot) hook, so a mode whose geometry depends on its box needs
       no observer of its own. */
    this.slotRO = new ResizeObserver(es => {
      for (const e of es) {
        const s = e.target.__figSlot;
        if (!s) continue;
        s.dirty = true;
        if (s.ready && s.def && s.def.resize) { try { s.def.resize(s); } catch (err) { console.error(err); } }
      }
      this.dirty = true;
    });

    this._tick = this._tick.bind(this);
    requestAnimationFrame(this._tick);
  }

  add(slot) {
    if (this.slots.includes(slot)) return;
    this.slots.push(slot);
    slot.view.__figSlot = slot;
    this.io.observe(slot.view);
    this.slotRO.observe(slot.view);
    this.dirty = true;
  }

  remove(slot) {
    const i = this.slots.indexOf(slot);
    if (i >= 0) this.slots.splice(i, 1);
    this.io.unobserve(slot.view);
    this.slotRO.unobserve(slot.view);
    this.dirty = true;
  }

  invalidate() { this.dirty = true; }

  /* ---- the loop ----
     One canvas means one shared framebuffer, so a redraw of any slot has to
     clear the whole canvas and redraw every visible slot. If nothing is dirty
     we do not clear at all and last frame's pixels simply stay. */
  _tick(t) {
    requestAnimationFrame(this._tick);
    if (this.lost) return;
    const r = this.renderer, cv = this.canvas;
    const box = cv.getBoundingClientRect();
    const W = Math.max(1, Math.round(box.width)), H = Math.max(1, Math.round(box.height));
    if (W !== this._W || H !== this._H) { r.setSize(W, H, false); this._W = W; this._H = H; this.dirty = true; }

    let need = this.dirty;
    for (const s of this.slots) {
      if (!s.ready || !s.visible) continue;
      if (s.controls && s.controls.enableDamping) s.controls.update();  /* fires 'change' -> dirty */
      if (s.state.playing) { s.advance(t); }
      if (s.dirty) need = true;
    }
    if (!need) return;
    this.dirty = false;

    const t0 = now();
    r.setScissorTest(false);
    r.clear();
    r.setScissorTest(true);

    let worst = 0, worstDraw = 0, drawn = 0;
    for (const s of this.slots) {
      if (!s.ready || !s.visible) continue;
      /* CPU and draw time are measured apart. The CPU time is the mode's own
         geometry work. The draw time is only the time spent issuing the GL
         calls: with a software rasteriser the real rasterisation lands later,
         on a subsequent call. */
      const s0 = now();
      try {
        /* an ortho slot's camera is slaved to its orbit rig; sync it BEFORE the
           mode's frame() so a mode reading slot.ocam sees this frame's value */
        if (s.ocam) s.syncCamera();
        if (s.dirty && s.def.frame) s.def.frame(s, s.state);
      } catch (err) { console.error(err); }
      const s1 = now();
      s.dirty = false;
      for (const p of s.panels) {
        const q = p.el.getBoundingClientRect();
        const w = Math.round(q.width), h = Math.round(q.height);
        if (w < 2 || h < 2) continue;
        const x = Math.round(q.left - box.left), y = Math.round(box.bottom - q.bottom);
        if (y + h < 0 || y > H || x + w < 0 || x > W) continue;   /* fully off-canvas */
        const cam = p.camera || s.camera, scene = p.scene || s.scene;
        if (cam.isPerspectiveCamera && Math.abs(cam.aspect - w / h) > 1e-4) {
          cam.aspect = w / h; cam.updateProjectionMatrix();
        }
        r.setViewport(x, y, w, h);
        r.setScissor(x, y, w, h);
        r.render(scene, cam);
      }
      const s2 = now(), cpu = s1 - s0, draw = s2 - s1;
      s.stats.ms = s.stats.ms ? s.stats.ms * 0.8 + cpu * 0.2 : cpu;
      s.stats.draw = s.stats.draw ? s.stats.draw * 0.8 + draw * 0.2 : draw;
      s.stats.last = cpu;
      if (cpu > worst) worst = cpu;
      if (draw > worstDraw) worstDraw = draw;
      drawn++;
    }
    this.ms = now() - t0;
    this.msPerView = worst;
    this.drawPerView = worstDraw;
    this.drawn = drawn;
    this.frames++;
    this.fps = this.lastFrameAt ? 0.9 * (this.fps || 0) + 0.1 * (1000 / Math.max(1, t - this.lastFrameAt)) : 0;
    this.lastFrameAt = t;
  }
}
