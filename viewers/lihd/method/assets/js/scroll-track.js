/* scroll-track.js: ScrollTrack, the scroll-track arithmetic shared by every
   scroll-bound figure on the page.
   A figure is <section> > .hsfig-track (tall) > .hsfig-stick (position:sticky).
   Scrub travel = track height - sticky block height. Progress p in [0,1] runs
   while the sticky block is pinned below the page header.
   API: ScrollTrack.top()             measured sticky offset (px): bottom of the page's sticky header + gap
        ScrollTrack.top(fig)          that figure's own pin offset (see the settle rule below)
        ScrollTrack.size(fig, secs)   set the track height for a figure of `secs` seconds; returns travel px
        ScrollTrack.travel(fig)       current scrub travel in px
        ScrollTrack.progress(fig)     p in [0,1] from the live scroll position
        ScrollTrack.scrollTo(fig, p)  scroll the page so the figure sits at progress p
        ScrollTrack.applyTop(fig)     set the sticky block's `top` to ScrollTrack.top(fig)

   ---- the settle rule -----------------------------------------
   A block as tall as the screen is pinned flush under the header. A shorter
   block is pinned part-way down, where the eye already is, instead of against
   the top edge with empty space beneath it:

       base   = the header's own sticky offset (8 px on a desktop, 73 px on a phone)
       avail  = innerHeight - base                      (the room under it)
       h      = the sticky block's measured height      (picture + bar + caption)
       pin    = h >= avail - 24  ?  base                            (tall: flush)
                                 :  base + 0.42 * (avail - h)       (short: settled)

   0.42 rather than 0.5 because the caption and control bar hang below the
   picture and the eye centres on the picture. The same offset is used by
   applyTop (where the block stops), progress (where p = 0 and p = 1 fall) and
   scrollTo, so a figure's parameter starts the instant it settles and ends the
   instant it leaves: no dead scroll.

   It is measured per figure, on load and on every resize, and cached on the
   element; `top()` with no argument returns the bare header offset, which is
   what the tail-spacer sum in track-tail.js needs (the smallest possible
   offset; every per-figure pin is >= base, so that sum stays conservative). */
(function () {
  var GAP = 8;
  function header() {
    /* the first element that is position:sticky at top:0 and is not part of a figure or the side rail */
    var c = document.querySelectorAll('header, [style*="sticky"], nav');
    for (var i = 0; i < c.length; i++) {
      var e = c[i]; if (e.closest('.hsfig') || e.classList.contains('rail')) continue;
      var cs = getComputedStyle(e);
      if (cs.position === 'sticky' && parseFloat(cs.top) === 0) return e;
    }
    return null;
  }
  function top() {
    var h = header();
    return Math.round((h ? h.getBoundingClientRect().height : 0) + GAP);
  }
  function stick(fig) { return fig.querySelector('.hsfig-stick'); }
  var stick_ = stick;
  function track(fig) { return fig.querySelector('.hsfig-track'); }
  function travel(fig) { return Math.max(1, track(fig).offsetHeight - stick(fig).offsetHeight); }

  /* ---- the settle rule (see the header) ------------------------------- */
  var SETTLE = 0.42;              /* of the room left over, above the block */
  var PINS = (typeof WeakMap === 'function') ? new WeakMap() : null;
  function pinFor(fig) {
    var base = top();
    if (!fig) return base;
    var st = stick(fig);
    if (!st) return base;
    var avail = innerHeight - base, h = st.offsetHeight;
    if (!h || h >= avail - 24) return base;
    return Math.round(base + SETTLE * (avail - h));
  }
  /** the offset this figure is ACTUALLY pinned at: the cached measurement if it
      has one (applyTop writes it), else measured now. */
  function pinOf(fig) {
    if (!fig) return top();
    var v = PINS && PINS.get(fig);
    return (v == null) ? pinFor(fig) : v;
  }

  var ScrollTrack = {
    top: function (fig) { return fig ? pinOf(fig) : top(); },
    /** the bare header offset, whatever figure is asking */
    headerTop: function () { return top(); },
    settle: SETTLE,
    applyTop: function (fig) {
      var t = pinFor(fig);
      if (PINS) PINS.set(fig, t);
      stick(fig).style.top = t + 'px';
      return t;
    },
    travel: travel,
    size: function (fig, secs) {
      var h = stick(fig).offsetHeight, vh = innerHeight;
      /* fixed pixel budget per second so a tall figure never freezes; never below 240 px of travel */
      var extra = h < 0.4 * vh ? Math.max(240, secs * 60) : Math.max(500, secs * 90);
      ScrollTrack.applyTop(fig);
      track(fig).style.height = Math.round(h + extra) + 'px';
      return extra;
    },
    progress: function (fig) {
      var r = track(fig).getBoundingClientRect();
      /* the SAME offset the block is pinned at, so p = 0 is the moment it
         settles and p = 1 the moment it lets go (see THE SETTLE RULE) */
      return Math.max(0, Math.min(1, (pinOf(fig) - r.top) / travel(fig)));
    },
    /* ---- live figures ----------------------------------------------------
       A live figure's parameter is a cut, a step or a generation, not a clock,
       so its track is sized in screens of scrolling rather than in seconds.
       Both kinds go through the same progress() and the same sticky top(). */
    screenTravel: function (fig) { return Math.max(240, innerHeight - (fig ? pinOf(fig) : top())); },
    /** shrink a live figure until the whole sticky block fits the viewport
        below the site header: a figure taller than the screen can never be seen
        whole, and its last rows of controls would be unreachable. */
    fit: function (fig, viewSel) {
      var stick = stick_(fig), view = fig.querySelector(viewSel || '.live-fig-view');
      if (!stick || !view) return 0;
      view.style.maxHeight = '';
      var chrome = stick.offsetHeight - view.offsetHeight;   /* bar + caption */
      var max = Math.max(150, innerHeight - top() - 10 - chrome);
      view.style.maxHeight = Math.round(max) + 'px';
      return max;
    },
    /** size a live figure's track for `screens` screens of scrub travel */
    sizeScreens: function (fig, screens) {
      ScrollTrack.applyTop(fig);
      var h = stick_(fig).offsetHeight;
      var extra = Math.max(240, Math.round(screens * ScrollTrack.screenTravel(fig)));
      track(fig).style.height = Math.round(h + extra) + 'px';
      return extra;
    },
    scrollTo: function (fig, p) {
      var r = track(fig).getBoundingClientRect();
      var y = pageYOffset + r.top - pinOf(fig) + Math.max(0, Math.min(1, p)) * travel(fig);
      window.scrollTo({ top: Math.round(y), behavior: 'auto' });
    }
  };
  window.ScrollTrack = ScrollTrack;
})();
