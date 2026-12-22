/* =======================================================================
 * scroll-binding.js: binds a live figure's parameter to the page scroll.
 *
 * It uses the same track arithmetic as the rest of the page, ScrollTrack in
 * assets/js/scroll-track.js (progress(fig) -> p in [0,1]).
 *
 * A scroll-bound figure is declared like this:
 *
 *   <section class="hsview" id="..." data-screens="1.8">
 *     <div class="hsfig-track"><div class="hsfig-stick">
 *       <div class="live-fig" data-mode="..." data-scroll="1" ...></div>
 *     </div></div>
 *   </section>
 *
 *  1. The sticky offset is measured: ScrollTrack.top() reads the height of
 *     whatever sticky header the page has and adds an 8 px gap, and the
 *     result is written on load and on every resize.
 *  2. No figure is taller than the viewport: ScrollTrack.fit caps the view box
 *     so the sticky block (picture, control bar and caption) fits under the
 *     header. A sticky block taller than the screen could never be seen whole.
 *  3. No dead scroll: the track is `stick height + screens x travel`, so the
 *     scrub travel is exactly the distance over which the block is pinned, and
 *     p runs 0 -> 1 across all of it. Track length is set in screens of
 *     scrolling, not in seconds: a live parameter is not a clock.
 *  4. p is handed to slot.setScrollParam(p), which calls the mode's own
 *     param(slot, p). Only a mode without one falls back to the frame index.
 *  5. Take-over is the core's: touching a slider latches the slot
 *     (slot.setLatched), p is still recorded but no longer applied, and the
 *     core releases the latch when the figure leaves the screen. This file
 *     only pushes p.
 *  6. It never fights the page: no wheel handler, no preventDefault, no
 *     smooth scrolling. One passive listener and one animation frame.
 *
 * ---- arrival --------------------------------------------------------
 * The same listener also eases every live figure into place as it reaches the
 * middle of the screen, scroll-bound or not.
 *
 *   Let c be the centre of a figure's picture box and V the centre of the
 *   viewport, both in client coordinates, and vh the viewport height.
 *
 *       arrival a = 1                        while |c - V| <= 0.14 * vh
 *                 = 0                        while |c - V| >= 0.46 * vh
 *                 = smoothstep in between
 *
 * The control bar and caption fade and rise into place with a, and the picture
 * rises by its last 12 px. a is read from the live scroll position, not from a
 * timer, so nothing lags behind the scroll.
 *
 *   - Arrival latches at 1 the first time a figure settles (and at once for a
 *     figure holding keyboard focus), so a figure the reader is using never
 *     dims again.
 *   - It never blocks interaction: the controls work from the moment they
 *     mount.
 *   - Under prefers-reduced-motion a is pinned to 1 and nothing moves.
 *
 * The picture only moves and never fades because it is drawn by the one
 * shared WebGL canvas behind the page (stage.js): CSS opacity on a slot would
 * fade its bar and caption but not the picture, while a translation moves the
 * rectangle the stage reads on the same frame.
 * ==================================================================== */
(function () {
  if (!window.ScrollTrack) { console.warn('scroll-binding: ScrollTrack (assets/js/scroll-track.js) must load first'); return; }

  var items = [];
  var reduce = matchMedia('(prefers-reduced-motion: reduce)');

  function collect() {
    items = [];
    var els = document.querySelectorAll('.live-fig[data-scroll="1"]');
    for (var i = 0; i < els.length; i++) {
      var el = els[i];
      var track = el.closest('.hsfig-track');
      if (!track) continue;                       /* not on a track: free-explore */
      var fig = track.parentNode;
      var screens = parseFloat(el.dataset.screens || fig.dataset.screens || '') || 1.6;
      items.push({ el: el, fig: fig, track: track, screens: screens, last: -1 });
    }
    return items;
  }

  function size() {
    for (var i = 0; i < items.length; i++) {
      ScrollTrack.fit(items[i].fig);
      ScrollTrack.sizeScreens(items[i].fig, items[i].screens);
      var st = items[i].fig.querySelector('.hsfig-stick');
      items[i].sizedH = st ? st.offsetHeight : 0;
    }
  }

  /* The pin is measured from the sticky block, so it is measured again when
     the block changes height: the readout row is hidden until a mode first
     writes into it, the mobile MORE fit reflows the groups row, and fonts
     arrive late. One observer, run at most once a frame. */
  var reSize = false;
  /* A re-measure is never taken while the reader is inside a figure's track
     (p strictly between 0 and 1): a bar that changes height mid-scrub would
     otherwise move p backwards. It is also skipped for changes smaller than
     RESIZE_EPS. A figure whose bar grew while it was pinned is re-measured as
     soon as the reader leaves it. */
  var RESIZE_EPS = 12;
  /** is the reader inside ANY live figure's track right now? */
  function scrubbingNow() {
    for (var i = 0; i < items.length; i++) {
      var p = ScrollTrack.progress(items[i].fig);
      if (p > 0.001 && p < 0.999) return true;
    }
    return false;
  }
  function maybeResize() {
    var need = false;
    for (var i = 0; i < items.length; i++) {
      var it = items[i], st = it.fig.querySelector('.hsfig-stick');
      if (!st) continue;
      var h = st.offsetHeight;
      if (it.sizedH == null) { it.sizedH = h; continue; }
      if (Math.abs(h - it.sizedH) < RESIZE_EPS) continue;
      var p = ScrollTrack.progress(it.fig);
      if (p > 0.001 && p < 0.999) continue;          /* pinned: leave it alone */
      need = true;
    }
    if (need) { size(); update(); arrive(); }
  }
  function watchSticks() {
    if (!('ResizeObserver' in window) || !items.length) return;
    var ro = new ResizeObserver(function () {
      if (reSize) return;
      reSize = true;
      requestAnimationFrame(function () { reSize = false; maybeResize(); });
    });
    for (var i = 0; i < items.length; i++) {
      var st = items[i].fig.querySelector('.hsfig-stick');
      if (st) ro.observe(st);
    }
    return ro;
  }

  function update() {
    for (var i = 0; i < items.length; i++) {
      var it = items[i], slot = it.el.__figSlot;
      if (!slot) continue;
      var r = it.track.getBoundingClientRect();
      /* only figures anywhere near the viewport are pushed; one multiplication
         each for the rest, and no mode work at all */
      if (r.bottom < -innerHeight || r.top > 2 * innerHeight) continue;
      var p = ScrollTrack.progress(it.fig);
      if (Math.abs(p - it.last) < 1e-4) continue;
      it.last = p;
      slot.setScrollParam(p);
    }
  }

  /* ---- the arrival pass (see THE ARRIVAL RULE above) ------------------- */
  var IN_BAND = 0.14, OUT_BAND = 0.46;   /* of the viewport height */
  var LIFT = 12;                         /* px the picture rises on the way in */
  var arrivals = [];

  /* Collecting again must not replay the entrance. Slots mount lazily and
     this runs every 400 ms while the page settles and on every resize, so a
     figure's arrival state is kept on the element and only new elements get
     a fresh one. */
  function collectArrivals() {
    arrivals = [];
    var els = document.querySelectorAll('.live-fig');
    for (var i = 0; i < els.length; i++) {
      var el = els[i];
      var it = el.__figArrive;
      if (!it) { it = el.__figArrive = { el: el, a: -1, settled: false }; }
      it.view = el.querySelector('.live-fig-view');
      it.bar = el.querySelector('.live-fig-bar');
      it.cap = el.querySelector('figcaption');
      arrivals.push(it);
    }
    return arrivals;
  }

  function applyArrival(it, a) {
    it.el.style.setProperty('--hs-arrive', a.toFixed(3));
    var done = a > 0.999;
    if (it.view) it.view.style.transform = done ? '' : 'translate3d(0,' + ((1 - a) * LIFT).toFixed(1) + 'px,0)';
    /* The bar and caption fade in from 0.45, not from 0: a control that is
       invisible while it is already clickable is a trap, and a faint bar under
       a picture at full strength reads as disabled. */
    var o = done ? '' : (0.45 + 0.55 * a).toFixed(3);
    if (it.bar) {
      it.bar.style.opacity = o;
      it.bar.style.transform = done ? '' : 'translate3d(0,' + ((1 - a) * 6).toFixed(1) + 'px,0)';
    }
    if (it.cap) it.cap.style.opacity = o;
    var slot = it.el.__figSlot;
    if (slot && slot.invalidate) slot.invalidate();   /* the picture box moved */
  }

  function arrive() {
    var vh = innerHeight, V = vh / 2;
    var inB = IN_BAND * vh, outB = OUT_BAND * vh;
    var still = reduce.matches;
    for (var i = 0; i < arrivals.length; i++) {
      var it = arrivals[i];
      if (!it.view) it.view = it.el.querySelector('.live-fig-view');
      if (!it.bar) it.bar = it.el.querySelector('.live-fig-bar');
      var box = (it.view || it.el).getBoundingClientRect();
      /* nowhere near: one rect read and nothing else */
      if (box.bottom < -0.5 * vh || box.top > 1.6 * vh) continue;
      var a;
      if (still || it.settled || it.el.contains(document.activeElement)) a = 1;
      else {
        var d = Math.abs((box.top + box.bottom) / 2 - V);
        a = d <= inB ? 1 : d >= outB ? 0 : 1 - (d - inB) / (outB - inB);
        a = a * a * (3 - 2 * a);                    /* smoothstep */
      }
      if (a > 0.999) it.settled = true;             /* arrival latches at 1 */
      if (Math.abs(a - it.a) < 0.004) continue;
      it.a = a;
      applyArrival(it, a);
    }
  }

  var ticking = false;
  function onScroll() {
    if (ticking) return;
    ticking = true;
    requestAnimationFrame(function () { ticking = false; update(); arrive(); });
  }

  function start() {
    collect();
    collectArrivals();
    /* The arrival pass runs even when no figure on the page is scroll-bound,
       because figures without a track still arrive. */
    if (!items.length) {
      arrive();
      addEventListener('scroll', onScroll, { passive: true });
      addEventListener('resize', function () { collectArrivals(); arrive(); }, { passive: true });
      setTimeout(function () { collectArrivals(); arrive(); }, 600);
      window.lihdMethodArrive = { get items() { return arrivals; }, update: arrive,
                            collect: collectArrivals,
                            rule: { inBand: IN_BAND, outBand: OUT_BAND, lift: LIFT } };
      return;
    }
    size();
    update();
    arrive();
    watchSticks();
    addEventListener('scroll', onScroll, { passive: true });
    addEventListener('resize', function () {
      size();
      for (var i = 0; i < items.length; i++) items[i].last = -1;
      update();
      collectArrivals();
      arrive();
    }, { passive: true });
    if (reduce.addEventListener) reduce.addEventListener('change', function () { update(); arrive(); });
    /* the control bar's height settles a frame or two after mount (fonts, the
       mobile MORE fit), and a slot mounted lazily adds its bar later still, so
       the track is re-measured a few times rather than once */
    var n = 0;
    var settle = setInterval(function () {
      /* the same rule as the ResizeObserver above: never re-size a track the
         reader is inside */
      if (!scrubbingNow()) size();
      update();
      /* slots mount lazily, so the arrival list is re-read while the page
         settles: a viewer six screens down has no .live-fig-bar yet at load */
      collectArrivals(); arrive();
      /* the live tracks are sized after the other tracks of the page, so the
         spacer that lets the last track reach p = 1 is re-measured here too */
      if (window.fitTrackTail) window.fitTrackTail();
      if (++n > 12) clearInterval(settle);
    }, 400);
    window.lihdMethodScroll = { items: items, update: update, size: size, collect: collect };
    window.lihdMethodArrive = { get items() { return arrivals; }, update: arrive,
                          collect: collectArrivals,
                          rule: { inBand: IN_BAND, outBand: OUT_BAND, lift: LIFT } };
  }

  /* core.js is a module, so it runs after this classic script. Wait for the
     slots to exist rather than relying on load order. */
  (function wait(n) {
    var anySlot = document.querySelector('.live-fig .live-fig-view');
    if (window.lihdMethod && (document.querySelector('.live-fig[data-scroll="1"] .live-fig-view') || anySlot)) { start(); return; }
    if (n > 400) { start(); return; }
    setTimeout(function () { wait(n + 1); }, 25);
  })(0);
})();
