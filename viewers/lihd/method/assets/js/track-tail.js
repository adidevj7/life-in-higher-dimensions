/* track-tail.js: lets the last scroll-bound figure of the page finish its
   track.

   A sticky track reaches p = 1 only when the page can still be scrolled to
   `trackTop - stickyTop + travel`. Below the last figure on the page there may
   be nothing left to scroll into, and the end of its track would be
   unreachable. One empty, aria-hidden spacer at the foot of the figures
   (.hsfig-tail) is sized to the exact shortfall. It is measured from zero each
   time, so it never compounds. scroll-binding.js calls it again
   (window.fitTrackTail) after it has sized the live figures' tracks. */
(function () {
  function fixTail() {
    var tail = document.querySelector('.hsfig-tail');
    if (!tail) return;
    tail.style.height = '0px';
    var maxY = document.documentElement.scrollHeight - innerHeight, need = 0;
    var tracks = document.querySelectorAll('.hsfig-track');
    for (var i = 0; i < tracks.length; i++) {
      var tr = tracks[i], stk = tr.querySelector('.hsfig-stick');
      if (!stk) continue;
      var travel = Math.max(1, tr.offsetHeight - stk.offsetHeight);
      var topDoc = tr.getBoundingClientRect().top + pageYOffset;
      need = Math.max(need, (topDoc - ScrollTrack.top() + travel) - maxY);
    }
    if (need > 0) tail.style.height = Math.ceil(need + 8) + 'px';
  }
  window.fitTrackTail = fixTail;
  addEventListener('resize', fixTail);
  fixTail();
})();
