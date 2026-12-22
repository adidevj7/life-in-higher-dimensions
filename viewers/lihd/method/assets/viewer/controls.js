/* =======================================================================
 * controls.js: the control bar under every live figure.
 *
 * JetBrains Mono 11 px in capitals, letter-spacing .14em, the page's colours
 * (#191A1B ink, #8E1C30 accent, #1B4A73 blue, #86867E grey), real
 * <button>/<input type=range> elements with aria-labels. Nothing here paints a
 * background.
 *
 * A mode never builds its controls by hand: it asks its slot's `ui` for a
 * segmented group, a slider, a readout or a caption.
 *
 *   - The readout has its own row, so a slot declared data-ui="min" (no
 *     transport row) can still show one. The row is hidden until something is
 *     written into it, and it is an aria-live region, so a value that changes
 *     on screen is also announced.
 *   - ui.badge(...) builds the take-over button that every scroll-bound figure
 *     needs; core.js drives it from slot.setLatched.
 *   - segment() returns its sync function and slider() its <input>, each
 *     carrying named fields (.el, .input, .group, .sync, .set), so a mode can
 *     reach its own row without walking .parentNode.
 *   - At 768 px and below the groups row is held to a fixed number of lines
 *     and the overflow goes behind one '+ MORE' button, so the controls never
 *     take more than two lines on a phone. Nothing is removed from the
 *     document: MORE is a real button, the tab order is unchanged, and the
 *     hidden groups come back on click (or as soon as there is room).
 * ==================================================================== */

const el = (tag, cls, txt) => {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (txt != null) n.textContent = txt;
  return n;
};

/* the standard take-over wording. A mode may override it with
   slot.latchWords; keeping one wording means the reader learns one control,
   not one per figure. Two or three words: the group beside it is already
   labelled SCROLL, and the button's enabled state says who is driving. */
export const LATCH_WORDS = {
  off: noun => 'SCROLL: ' + noun,
  on: () => '↺ RE-LINK'
};

const MOBILE = '(max-width: 768px)';

export function buildBar(slot, mode) {
  /* mode: 'full' (transport + readout + groups + caption) | 'min' (no
     transport) | 'none' (no bar at all) */
  const root = el('div', 'live-fig-bar');
  const rowT = el('div', 'live-fig-row live-fig-transport');
  const rowR = el('div', 'live-fig-row live-fig-readrow');
  const rowG = el('div', 'live-fig-row live-fig-groups');
  const rowC = el('div', 'live-fig-row live-fig-cap');
  const capSpan = el('span');
  rowC.appendChild(capSpan);

  const play = el('button', 'live-fig-btn live-fig-play');
  play.type = 'button';
  play.innerHTML = '&#9654;&nbsp;PLAY';
  play.setAttribute('aria-label', 'Play');
  const scrub = el('input', 'live-fig-scrub');
  scrub.type = 'range'; scrub.min = '0'; scrub.max = '1'; scrub.step = '1'; scrub.value = '0';
  scrub.setAttribute('aria-label', 'Timeline');
  const clock = el('span', 'live-fig-clock', '0.00 / 0.00 S');
  rowT.append(play, scrub, clock);

  /* the readout: its own row, and a live region so the number is announced */
  const read = el('span', 'live-fig-read', '');
  read.setAttribute('role', 'status');
  read.setAttribute('aria-live', 'polite');
  rowR.appendChild(read);
  rowR.hidden = true;

  if (mode !== 'none') {
    if (mode === 'full') root.appendChild(rowT);
    root.append(rowR, rowG, rowC);
  }

  play.addEventListener('click', () => slot.setPlaying(!slot.state.playing));
  scrub.addEventListener('input', () => { slot.setPlaying(false); slot.show(+scrub.value, true); });

  /* ---- mobile row budget ------------------------------------------------
     At most two rows of controls under 768 px. The transport row is one of
     them when it exists, so the groups row gets the rest; anything that does
     not fit goes behind MORE. */
  const more = el('button', 'live-fig-btn live-fig-more');
  more.type = 'button';
  more.hidden = true;
  more.setAttribute('aria-expanded', 'false');
  more.textContent = '+ MORE';
  more.setAttribute('aria-label', 'Show the rest of this figure’s controls');
  let expanded = false;
  more.addEventListener('click', () => {
    expanded = !expanded;
    more.setAttribute('aria-expanded', String(expanded));
    more.textContent = expanded ? '− LESS' : '+ MORE';
    fitRows();
  });
  rowG.appendChild(more);

  const groups = () => [].slice.call(rowG.children).filter(n => n !== more);
  let fitting = false, lastFit = '';
  function fitRows(force) {
    if (fitting || mode === 'none') return;
    /* the ResizeObserver below fires on our own show/hide, so a fit that would
       change nothing is skipped: otherwise the two chase each other forever */
    const sig = Math.round(rowG.clientWidth) + '|' + expanded + '|' + rowG.children.length
      + '|' + matchMedia(MOBILE).matches;
    if (!force && sig === lastFit) return;
    lastFit = sig;
    fitting = true;
    try {
      const narrow = matchMedia(MOBILE).matches;
      const gs = groups();
      gs.forEach(g => { g.hidden = false; });
      if (!narrow || !gs.length) { more.hidden = true; fitting = false; return; }
      /* the budget is two rows of controls for the whole bar. The transport row
         uses one of them only when it has a visible control in it; a mode
         without a clock hides it, and then the groups may have both rows. */
      const tCtrls = mode === 'full'
        ? [].slice.call(rowT.querySelectorAll('button, input')).filter(c => c.offsetParent !== null)
        : [];
      const budget = tCtrls.length ? 1 : 2;
      more.hidden = false;
      if (expanded) { fitting = false; return; }
      /* Rows are counted off the controls themselves, not off the groups: a
         segmented group wraps inside itself (.live-fig-seg is flex-wrap:wrap),
         so one group can take two lines. Re-measured after every hide, because
         hiding one group reflows the rest. */
      const rowCount = () => {
        const ctrls = [].slice.call(rowG.querySelectorAll('button, input'))
          .filter(c => c.offsetParent !== null);
        const tops = [];
        for (const c of ctrls) {
          /* group by vertical centre, not by top edge: a 44 px tab and a 15 px
             button on the same line have tops about 15 px apart but the same centre. */
          const r = c.getBoundingClientRect(), t = Math.round(r.top + r.height / 2);
          if (!tops.some(x => Math.abs(x - t) < 8)) tops.push(t);
        }
        return tops.length;
      };
      for (let guard = 0; guard <= gs.length; guard++) {
        const vis = gs.filter(g => !g.hidden);
        if (rowCount() <= budget) break;
        if (!vis.length) break;
        vis[vis.length - 1].hidden = true;    /* fold the last group away */
      }
      /* nothing had to be folded: no MORE button */
      if (gs.every(g => !g.hidden)) more.hidden = true;
    } finally { fitting = false; }
  }
  const schedule = () => requestAnimationFrame(() => fitRows());
  if (mode !== 'none') {
    const ro = new ResizeObserver(schedule);
    ro.observe(rowG);
    const mq = matchMedia(MOBILE);
    if (mq.addEventListener) mq.addEventListener('change', schedule);
    addEventListener('resize', schedule, { passive: true });
  }

  /* a returned handle is both a function (or element) and a record of named
     fields: `const sync = ui.segment(...)` and
     `const {el, sync} = ui.segment(...)` both work. */
  function handle(fn, fields) {
    for (const k in fields) fn[k] = fields[k];
    return fn;
  }

  const ui = {
    root, rowTransport: rowT, rowReadout: rowR, rowGroups: rowG, rowCaption: rowC,
    play, scrub, clock, read, more,

    /* an empty labelled group, for a mode that builds its own control.
       Always inserted before the mobile MORE button. */
    group(label) {
      const grp = el('div', 'live-fig-grp');
      if (label != null) grp.appendChild(el('span', 't', label));
      rowG.insertBefore(grp, more);
      schedule();
      return grp;
    },

    /* a labelled segmented control.
       Returns sync() with .el (the group div), .group (alias), .buttons, .sync */
    segment(label, items, get, set) {
      const grp = el('div', 'live-fig-grp');
      grp.appendChild(el('span', 't', label));
      const host = el('span', 'live-fig-seg');
      host.setAttribute('role', 'group');
      host.setAttribute('aria-label', label);
      const btns = items.map(it => {
        const b = el('button', null, it.label);
        b.type = 'button';
        b.setAttribute('aria-pressed', 'false');
        b.addEventListener('click', () => { set(it.key); sync(); });
        host.appendChild(b);
        return b;
      });
      grp.appendChild(host);
      rowG.insertBefore(grp, more);
      function sync() {
        const cur = get();
        btns.forEach((b, i) => {
          const on = items[i].key === cur;
          b.classList.toggle('on', on);
          b.setAttribute('aria-pressed', String(on));
        });
      }
      sync();
      schedule();
      return handle(sync, { el: grp, group: grp, buttons: btns, sync });
    },

    /* a labelled slider for a mode parameter.
       Returns the <input> carrying .input, .group, .sync(v), .set(v).
       Unless opts.latch is false, touching it takes the parameter over from
       the scroll. */
    slider(label, opts, oninput) {
      const grp = el('div', 'live-fig-grp');
      grp.appendChild(el('span', 't', label));
      const s = el('input', 'live-fig-scrub');
      s.type = 'range';
      s.min = String(opts.min); s.max = String(opts.max); s.step = String(opts.step || 1);
      s.value = String(opts.value != null ? opts.value : opts.min);
      s.style.flex = '0 0 ' + (opts.width || 150) + 'px';
      s.setAttribute('aria-label', opts.ariaLabel || label);
      const take = () => { if (opts.latch !== false && slot.setLatched) slot.setLatched(true); };
      s.addEventListener('pointerdown', take);
      s.addEventListener('keydown', take);
      s.addEventListener('input', () => { take(); oninput(+s.value); });
      grp.appendChild(s);
      rowG.insertBefore(grp, more);
      schedule();
      s.input = s;
      s.group = grp;
      s.sync = v => { if (document.activeElement !== s) s.value = String(v); };
      s.set = v => { s.value = String(v); };
      return s;
    },

    /* the take-over badge: one button, in the standard wording, in its own
       group. core.js creates it for every slot marked data-scroll="1" and
       drives it from slot.setLatched. onRelink is called when a latched badge
       is clicked. */
    badge(label, onRelink) {
      const grp = el('div', 'live-fig-grp live-fig-latch');
      grp.appendChild(el('span', 't', label || 'SCROLL'));
      const b = el('button', 'live-fig-btn live-fig-badge');
      b.type = 'button';
      b.addEventListener('click', () => { if (!b.disabled) onRelink(); });
      grp.appendChild(b);
      rowG.insertBefore(grp, more);
      schedule();
      const h = {
        el: grp, group: grp, button: b,
        set(latched, words, noun) {
          const w = latched ? words.on : words.off;
          b.textContent = typeof w === 'function' ? w(noun || 'THE PARAMETER') : w;
          b.disabled = !latched;
          b.style.color = latched ? 'var(--hs-accent)' : 'var(--hs-grey)';
          b.style.cursor = latched ? 'pointer' : 'default';
          b.setAttribute('aria-label', latched
            ? 'Re-link this figure to the page scroll'
            : 'The page scroll is driving this figure; grab a control to take over');
          grp.classList.toggle('on', latched);
        }
      };
      ui.latchBadge = h;
      return h;
    },

    setCaption(txt) { capSpan.textContent = txt; },
    setReadout(txt) {
      read.textContent = txt || '';
      rowR.hidden = !txt;
    },
    setClock(txt) { clock.textContent = txt; },
    setPlaying(v) {
      play.innerHTML = v ? '&#10074;&#10074;&nbsp;PAUSE' : '&#9654;&nbsp;PLAY';
      play.setAttribute('aria-label', v ? 'Pause' : 'Play');
    },
    setScrubRange(max) { scrub.max = String(max); },
    setScrub(v) { scrub.value = String(v); },
    fit: fitRows,
    hasTransport: mode === 'full'
  };
  return ui;
}
