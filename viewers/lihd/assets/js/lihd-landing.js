/* lihd-landing.js: the landing view of "Life in Higher Dimensions".
   Paths are relative to the entry page (one level above lihd/).

   The page opens (no hash, or #home) on cards only: one per tab, in the order
   of LIHD_CONFIG.tabs, the body tabs first and Method and Explore set apart,
   as on the tab strip. Each card shows a small pre-rendered still of the tab
   (lihd/assets/img/preview_<tab id>.webp, rendered
   from the real viewer),
   the tab label and one short line. No data pack is loaded here.

   API (called by lihd-shell.js)
     window.LIHD_LANDING.mount(container, config, open)
         container : the element to fill (<section id="lihd-panel-home">)
         config    : window.LIHD_CONFIG
         open      : function (tabId), called when a card is chosen
     window.LIHD_LANDING.unmount()

   Optional config fields read here (all have defaults):
     creatures[id].short    the card line (default: the caption up to its first colon)
     creatures[id].preview  the card picture (default: lihd/assets/img/preview_<id>.webp,
                            then creatures[id].picture if that fails)
     landing.method / landing.explore   the card lines of Method and Explore
   Classic script; no library; loads lihd/assets/css/lihd-landing.css itself if the
   page has not. */
(function () {
  'use strict';

  var CSS = 'lihd/assets/css/lihd-landing.css';
  var IMG = 'lihd/assets/img/preview_';
  var DIM_COLOUR = { 2: '#440154', 3: '#31688e', 4: '#1f9e89', 5: '#5cb83f' };
  var SIDE_LINE = {
    method: 'How the bodies are built, evolved and trained.',
    explore: 'Every champion, from any side, cut and coloured.'
  };
  // thin ink drawings, 24 x 24, stroke = currentColor
  var ICON = {
    // one of the paper's cells: the octahedron of the 3D lattice, a projected wireframe
    // (the three edges behind are dashed)
    method:
      '<svg class="lihd-land-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false">' +
      '<g fill="none" stroke="currentColor" stroke-width="1.1" stroke-linejoin="round" stroke-linecap="round">' +
      '<path d="M12 2.5 L3.5 12.5 L10 15.5 Z M12 2.5 L10 15.5 L20.5 11.5 Z M12 21.5 L3.5 12.5 L10 15.5 Z M12 21.5 L10 15.5 L20.5 11.5 Z"/>' +
      '<path d="M12 2.5 L14 8.5 M12 21.5 L14 8.5 M3.5 12.5 L14 8.5 L20.5 11.5" stroke-dasharray="1.4 1.6" stroke-width="0.9"/>' +
      '</g></svg>',
    // a magnifying glass
    explore:
      '<svg class="lihd-land-icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false">' +
      '<g fill="none" stroke="currentColor" stroke-width="1.2" stroke-linecap="round">' +
      '<circle cx="10" cy="10" r="6.5"/><path d="M14.8 14.8 L21 21" stroke-width="1.6"/>' +
      '</g></svg>'
  };

  var root = null, offs = [];

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (ch) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch];
    });
  }
  // the word "ralker" is always shown in italics
  function words(s) { return esc(s).replace(/\b(ralkers?)\b/gi, '<em>$1</em>'); }

  function shortLine(c) {
    if (c.short) return c.short;
    var s = String(c.caption || '');
    var i = s.indexOf(':');
    s = (i > 0 ? s.slice(0, i) : s).trim();
    return s ? s.replace(/[.,;]$/, '') + '.' : '';
  }

  function ensureCss() {
    var links = document.querySelectorAll('link[rel="stylesheet"]');
    for (var i = 0; i < links.length; i++) {
      if ((links[i].getAttribute('href') || '').indexOf('lihd-landing.css') >= 0) return;
    }
    var l = document.createElement('link');
    l.rel = 'stylesheet'; l.href = CSS;
    document.head.appendChild(l);
  }

  function on(el, ev, fn) { el.addEventListener(ev, fn); offs.push(function () { el.removeEventListener(ev, fn); }); }

  function card(id, C, open, side) {
    var creatures = C.creatures || {};
    var c = creatures[id] || {};
    var label, line, pics, colour = '';
    if (side) {
      label = id === 'method' ? (C.methodName || 'Method') : (C.exploreName || 'Explore');
      line = (C.landing && C.landing[id]) || SIDE_LINE[id] || '';
      pics = [IMG + id + '.webp'];
    } else {
      label = c.label || id;
      line = shortLine(c);
      pics = [c.preview || IMG + id + '.webp'];
      if (c.picture) pics.push(c.picture);
      colour = DIM_COLOUR[c.dim] || '';
    }

    var li = document.createElement('li');
    li.className = 'lihd-land-item' + (side ? ' lihd-land-side' : '') + (id === (C.tabs || [])[0] ? ' lihd-land-first' : '');
    var a = document.createElement('a');
    a.className = 'lihd-land-card';
    a.href = '#' + encodeURIComponent(id);
    a.setAttribute('data-tab', id);
    if (colour) a.style.setProperty('--card-colour', colour);

    var fig = document.createElement('span');
    fig.className = 'lihd-land-pic';
    var img = document.createElement('img');
    img.alt = '';                      // the label says what it is
    img.decoding = 'async';
    img.width = 480; img.height = 270;
    var k = 0;
    img.onerror = function () {
      k++;
      if (k < pics.length) img.src = pics[k];
      else { img.remove(); fig.classList.add('lihd-land-pic-empty'); }
    };
    img.src = pics[0];
    fig.appendChild(img);
    if (pics.length > 1) img.addEventListener('load', function () {
      if (k > 0) fig.classList.add('lihd-land-pic-thumb');   // the small tab picture stands in
    });

    var txt = document.createElement('span');
    txt.className = 'lihd-land-text';
    txt.innerHTML =
      '<span class="lihd-land-label">' + (side ? (ICON[id] || '') : '') +
      '<span class="lihd-land-name">' + words(label) + '</span></span>' +
      (line ? '<span class="lihd-land-line">' + words(line) + '</span>' : '');

    a.appendChild(fig);
    a.appendChild(txt);
    on(a, 'click', function (e) {
      if (e.button !== 0 || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey) return;  // new tab etc.: let the link work
      e.preventDefault();
      open(id);
    });
    li.appendChild(a);
    return li;
  }

  function mount(container, config, open) {
    unmount();
    ensureCss();
    var C = config || window.LIHD_CONFIG || {};
    open = open || function (id) { location.hash = '#' + id; };
    var creatures = C.creatures || {};
    var tabs = (C.tabs || []).filter(function (id) {
      return creatures[id] || id === 'method' || id === 'explore';
    });
    var bodies = tabs.filter(function (id) { return creatures[id]; });
    var sides = tabs.filter(function (id) { return !creatures[id]; });

    root = document.createElement('div');
    root.className = 'lihd-landing';
    root.setAttribute('data-n', String(bodies.length));
    var nav = document.createElement('nav');
    nav.setAttribute('aria-label', 'Views');

    var ul = document.createElement('ul');
    ul.className = 'lihd-land-grid lihd-land-bodies';
    ul.style.setProperty('--n', String(Math.max(1, bodies.length)));
    bodies.forEach(function (id) { ul.appendChild(card(id, C, open, false)); });
    nav.appendChild(ul);

    if (sides.length) {
      var ul2 = document.createElement('ul');
      ul2.className = 'lihd-land-grid lihd-land-sides';
      sides.forEach(function (id) { ul2.appendChild(card(id, C, open, true)); });
      nav.appendChild(ul2);
    }
    root.appendChild(nav);
    container.appendChild(root);
  }

  function unmount() {
    offs.forEach(function (f) { f(); });
    offs = [];
    if (root && root.parentNode) root.parentNode.removeChild(root);
    root = null;
  }

  window.LIHD_LANDING = { mount: mount, unmount: unmount };
})();
