/* lihd-shell.js (paths are relative to the entry page, one level above lihd/):
   landing view, tabs, stage and lazy parts of the "Life in Higher Dimensions" page.
   Landing view, option chips (A · B · C, ?opt=B), small synchronised panels
   under the main view (1:3 in 4D, 1:2:2 in 5D), an optional body switch
   (?body=<key>, for a tab that lists extra bodies), "ralker" always in italics.

   Reads window.LIHD_CONFIG (site.config.js) and window.LIHD (lihd-viewer.js).
   One viewer is alive at a time. The address:
     (no hash) or #home   the landing view (lihd-landing.js, loaded when needed)
     #4d_ralker           that tab
     #explore/<id>        Explore with that body
     ?opt=B               option B of the open tab (the chips write it)
     ?body=<key>          an extra body listed in a tab's `bodies` (none in the shipped config)
     ?edit=1 etc.         passed to Explore as LIHD_CONFIG.flags
   Text set here is escaped and "ralker(s)" is put in <em> (LIHD.ralkerHTML). */
(function () {
  'use strict';
  var C = window.LIHD_CONFIG || {};
  var creatures = C.creatures || {};
  var tabs = (C.tabs || []).filter(function (id) {
    return id === 'method' || id === 'explore' || creatures[id];
  });
  var $ = function (id) { return document.getElementById(id); };
  var AXN = ['x', 'y', 'z', 'w', 'v'];

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"]/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c];
    });
  }
  function ralkerHTML(s) { return esc(s).replace(/\b([Rr]alkers?)\b/g, '<em>$1</em>'); }
  function clone(o) { return JSON.parse(JSON.stringify(o)); }
  function merge(dst, src) {
    for (var k in src) {
      if (!Object.prototype.hasOwnProperty.call(src, k)) continue;
      var v = src[k];
      if (v && typeof v === 'object' && !Array.isArray(v) && dst[k] && typeof dst[k] === 'object' && !Array.isArray(dst[k])) merge(dst[k], v);
      else dst[k] = (v && typeof v === 'object') ? clone(v) : v;
    }
    return dst;
  }

  // query flags, passed through to Explore
  function readFlags() {
    C.flags = {};
    new URLSearchParams(location.search).forEach(function (v, k) { C.flags[k] = v; });
  }
  readFlags();
  function setParam(k, v) {
    var u = new URL(location.href);
    if (v == null) u.searchParams.delete(k); else u.searchParams.set(k, v);
    history.replaceState(history.state, '', u.pathname + u.search + u.hash);
    readFlags();
  }

  if (C.title) { $('lihd-title').textContent = C.title; }
  var links = C.links || {};
  $('lihd-link-arxiv').href = links.arxiv || '#';
  $('lihd-link-video').href = links.video || '#';
  ['lihd-link-arxiv', 'lihd-link-video'].forEach(function (id) {
    var a = $(id);
    if (a.getAttribute('href') !== '#') { a.target = '_blank'; a.rel = 'noopener'; }
  });

  // ------------------------------------------------------------- tab strip
  var buttons = {};
  var homeBtn = document.createElement('button');
  homeBtn.type = 'button'; homeBtn.className = 'lihd-tab lihd-tab-home'; homeBtn.id = 'lihd-tab-home';
  homeBtn.innerHTML = '<span aria-hidden="true" class="lihd-home-icon"></span><span>All views</span>';
  homeBtn.title = 'Back to all views';
  homeBtn.addEventListener('click', goHome);
  $('lihd-tabs-main').appendChild(homeBtn);
  $('lihd-title').addEventListener('click', function (e) { e.preventDefault(); goHome(); });

  tabs.forEach(function (id) {
    var b = document.createElement('button');
    b.type = 'button'; b.className = 'lihd-tab'; b.id = 'lihd-tab-' + id;
    b.setAttribute('role', 'tab'); b.setAttribute('aria-selected', 'false'); b.tabIndex = -1;
    b.dataset.tab = id;
    if (id === 'method' || id === 'explore') {
      b.classList.add('lihd-tab-side');
      b.textContent = id === 'method' ? (C.methodName || 'Method') : (C.exploreName || 'Explore');
      b.setAttribute('aria-controls', 'lihd-panel-' + id);
      $('lihd-tabs-side').appendChild(b);
    } else {
      var c = creatures[id];
      var col = (window.LIHD && LIHD.DIM_COLOURS[c.dim]) || '#191A1B';
      b.style.setProperty('--tab-colour', col);
      b.setAttribute('aria-controls', 'lihd-panel-creature');
      if (c.picture) {
        var img = document.createElement('img');
        img.src = c.picture; img.alt = ''; img.width = 34; img.height = 34; img.decoding = 'async';
        b.appendChild(img);
      }
      var s = document.createElement('span'); s.innerHTML = ralkerHTML(c.label || id); b.appendChild(s);
      $('lihd-tabs-main').appendChild(b);
    }
    b.addEventListener('click', function () { go(id, true); });
    buttons[id] = b;
  });

  // keyboard: arrows move along the strip, Home/End jump
  $('lihd-tabs').addEventListener('keydown', function (e) {
    var i = tabs.indexOf(document.activeElement && document.activeElement.dataset.tab);
    if (i < 0) return;
    var j = { ArrowRight: i + 1, ArrowLeft: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
    if (j === undefined) return;
    e.preventDefault();
    j = (j + tabs.length) % tabs.length;
    buttons[tabs[j]].focus();
    go(tabs[j], true);
  });

  // ---------------------------------------------------------------- panels
  var current = null, viewer = null, exploreMounted = false, landingMounted = false;
  var stage = $('lihd-stage'), status = $('lihd-status'), playBtn = $('lihd-playbtn');
  var block = $('lihd-stageblock'), smalls = $('lihd-smalls');

  function setPlayLabel(on) {
    playBtn.textContent = on ? 'Pause' : 'Play';
    playBtn.setAttribute('aria-pressed', on ? 'false' : 'true');
  }
  playBtn.addEventListener('click', function () {
    if (!viewer) return;
    if (viewer.playing) viewer.pause(); else viewer.play();
  });

  function leave(id) {
    if (!id) return;
    if (creatures[id] && viewer) { viewer.destroy(); viewer = null; }
    if (id === 'explore' && exploreMounted && window.LIHD_EXPLORE && LIHD_EXPLORE.unmount) {
      try { LIHD_EXPLORE.unmount(); } catch (e) { console.warn(e); }
      exploreMounted = false;
    }
    if (id === 'home' && landingMounted && window.LIHD_LANDING && LIHD_LANDING.unmount) {
      try { LIHD_LANDING.unmount(); } catch (e) { console.warn(e); }
      landingMounted = false;
    }
  }

  // ---- creature tabs: options, bodies, panels
  var bodyOK = {};     // pack url -> Promise<boolean> (does the json load?)
  function packExists(url) {
    if (!bodyOK[url]) {
      bodyOK[url] = fetch(url, { cache: 'no-cache' }).then(function (r) { return r.ok; }, function () { return false; });
    }
    return bodyOK[url];
  }
  function optionKeys(c) { return Object.keys(c.options || {}); }
  function currentOption(c) {
    var keys = optionKeys(c), q = (C.flags.opt || '').toUpperCase();
    if (keys.indexOf(q) >= 0) return q;
    return keys.indexOf(c.option) >= 0 ? c.option : (keys[0] || null);
  }
  function dropLabel(axes, D) {
    var dr = [];
    for (var k = 0; k < D; k++) if (axes.indexOf(k) < 0) dr.push(AXN[k]);
    var drawn = axes.filter(function (k) { return k >= 0; }).map(function (k) { return AXN[k]; }).join(' ');
    return '<b>drop ' + dr.join(', ') + '</b><span class="lihd-plabel-axes"> &middot; ' + drawn + '</span>';
  }

  function renderSwitches(id, c, optKey, bodyKey, bodies) {
    var box = $('lihd-switches');
    box.innerHTML = '';
    if (bodies.length > 1) {
      var g = document.createElement('div');
      g.className = 'lihd-chips lihd-bodysw'; g.setAttribute('role', 'group'); g.setAttribute('aria-label', 'Body');
      bodies.forEach(function (b, i) {
        if (i) { var s = document.createElement('span'); s.className = 'lihd-chip-sep'; s.textContent = '|'; s.setAttribute('aria-hidden', 'true'); g.appendChild(s); }
        var bt = document.createElement('button');
        bt.type = 'button'; bt.className = 'lihd-chip'; bt.innerHTML = ralkerHTML(b.label);
        if (b.title) bt.title = b.title;
        bt.setAttribute('aria-pressed', b.key === bodyKey ? 'true' : 'false');
        bt.addEventListener('click', function () {
          if (b.key === bodyKey) return;
          setParam('body', b.key === 'paper' ? null : b.key);
          reopen(id);
        });
        g.appendChild(bt);
      });
      box.appendChild(g);
    }
    var keys = optionKeys(c);
    if (keys.length > 1) {
      var o = document.createElement('div');
      o.className = 'lihd-chips lihd-optsw'; o.setAttribute('role', 'group'); o.setAttribute('aria-label', 'Options');
      keys.forEach(function (k, i) {
        if (i) { var s = document.createElement('span'); s.className = 'lihd-chip-sep'; s.textContent = '·'; s.setAttribute('aria-hidden', 'true'); o.appendChild(s); }
        var bt = document.createElement('button');
        bt.type = 'button'; bt.className = 'lihd-chip'; bt.textContent = k;
        var oo = c.options[k] || {};
        bt.title = k + ': ' + (oo.title || oo.label || '');
        bt.setAttribute('aria-label', 'Option ' + k + ': ' + (oo.title || oo.label || ''));
        bt.setAttribute('aria-pressed', k === optKey ? 'true' : 'false');
        bt.addEventListener('click', function () {
          if (k === optKey) return;
          setParam('opt', k);
          reopen(id);
        });
        o.appendChild(bt);
      });
      box.appendChild(o);
      // the active option's few words, visible without hover 
      var lab = document.createElement('span');
      lab.className = 'lihd-optlabel';
      var cur = c.options[optKey] || {};
      lab.innerHTML = ralkerHTML(cur.label || cur.title || '');
      o.appendChild(lab);
    }
  }

  function reopen(id) {
    var t = viewer ? viewer.time : null, wasPlaying = viewer ? viewer.playing : true;
    if (viewer) { viewer.destroy(); viewer = null; }
    openCreature(id, { time: t, playing: wasPlaying });
  }

  // ---- fit the multi-panel block to the window (desktop/tablet; phones scroll)
  // The block's height is linear in its width (aspect ratios plus fixed gaps), so two
  // measurements give the width at which block + the line under it fit below the tab strip.
  var panelC = $('lihd-panel-creature');
  function fitBlock() {
    panelC.classList.remove('lihd-fit');
    panelC.style.removeProperty('--lihd-fitw');
    if (!block.classList.contains('lihd-multi') || window.innerWidth <= 700 || panelC.hidden) return;
    var full = block.clientWidth;
    var h1 = block.offsetHeight;
    panelC.classList.add('lihd-fit');
    panelC.style.setProperty('--lihd-fitw', Math.round(full * 0.6) + 'px');
    var w2 = block.clientWidth, h2 = block.offsetHeight;
    var slope = (h1 - h2) / Math.max(1, full - w2), icpt = h1 - slope * full;
    var under = document.querySelector('#lihd-panel-creature .lihd-under');
    var top = block.getBoundingClientRect().top + window.scrollY;
    var avail = window.innerHeight - top - (under ? under.offsetHeight : 44) - 12;
    var w = slope > 0 ? Math.floor((avail - icpt) / slope) : full;
    if (w >= full) { panelC.classList.remove('lihd-fit'); panelC.style.removeProperty('--lihd-fitw'); return; }
    panelC.style.setProperty('--lihd-fitw', Math.max(Math.min(full, 420), w) + 'px');
  }
  window.addEventListener('resize', function () { if (viewer) fitBlock(); });

  var openSeq = 0;
  function openCreature(id, keep) {
    var seq = ++openSeq;
    var c = creatures[id];
    // bodies: the paper champion plus any extra bodies listed for the tab whose pack exists
    var extras = c.bodies || [];
    Promise.all(extras.map(function (b) { return packExists(b.pack); })).then(function (ok) {
      if (seq !== openSeq || current !== id) return;
      var bodies = [{ key: 'paper', label: c.bodyLabel || 'paper champion', pack: c.pack, caption: c.caption }];
      extras.forEach(function (b, i) { if (ok[i]) bodies.push(b); });
      var want = C.flags.body || 'paper', body = bodies[0];
      bodies.forEach(function (b) { if (b.key === want) body = b; });
      build(id, c, body, bodies, keep || {});
    });
  }

  function build(id, c, body, bodies, keep) {
    var optKey = currentOption(c), o = optKey ? (c.options[optKey] || {}) : {};
    var view = merge(clone(c.view || {}), o.view || {});
    if (body.view) merge(view, body.view);
    var small = o.small || c.small || [];
    var smallColour = o.smallColour || (view.colour && view.colour.by === 'drop' ? { by: 'drop' } : null);
    $('lihd-caption').innerHTML = ralkerHTML(body.caption || c.caption || '');
    renderSwitches(id, c, optKey, body.key, bodies);
    status.textContent = 'Loading';
    setPlayLabel(false);
    if (!window.LIHD) { status.textContent = 'The viewer did not load'; return; }

    smalls.innerHTML = '';
    smalls.className = 'lihd-smalls lihd-smalls-' + small.length;
    block.classList.toggle('lihd-multi', small.length > 0);
    var panels = small.map(function (s) {
      var d = document.createElement('div');
      d.className = 'lihd-small' + (o.swap ? ' lihd-small-swap' : '');
      if (o.swap) d.title = 'Tap to show this view large';
      smalls.appendChild(d);
      var pv = { axes: s.axes };
      var col = s.colour || smallColour || view.colour;
      if (col) pv.colour = clone(col);
      if (s.camera) pv.camera = s.camera;
      return { el: d, view: pv, label: dropLabel(s.axes, c.dim) };
    });
    fitBlock();
    var v = LIHD.createViewer(stage, {
      pack: body.pack, view: view, controls: 'min', host: block,
      panels: panels.length ? panels : null,
      label: panels.length ? dropLabel(view.axes || [], c.dim) : null,
      measure: C.flags.measure === '1'
    });
    viewer = v;
    if (o.swap) v.on('panelclick', function (i) { if (i > 0) v.swapPanels(0, i); });
    v.on('play', function () { if (viewer === v) setPlayLabel(true); });
    v.on('pause', function () { if (viewer === v) setPlayLabel(false); });
    v.ready.then(function () {
      if (viewer !== v) return;
      status.textContent = '';
      if (keep.time != null) v.seek(keep.time);
      if (keep.playing === false) v.pause();
      setPlayLabel(v.playing);
    }, function (err) {
      if (viewer !== v) return;
      status.textContent = /WebGL/.test(String(err)) ? 'This view needs WebGL 2' : 'Could not load this body';
      console.warn(err);
    });
  }

  var methodLoaded = false;
  function openMethod() {
    if (methodLoaded) return;
    methodLoaded = true;
    var panel = $('lihd-panel-method'), msg = $('lihd-method-status');
    fetch('lihd/method/index.html').then(function (r) {
      if (!r.ok) throw new Error(r.status);
      var f = document.createElement('iframe');
      f.className = 'lihd-method-frame'; f.title = C.methodName || 'Method';
      f.src = 'lihd/method/index.html' + (location.search || '');
      panel.appendChild(f); msg.hidden = true;
    }).catch(function () { msg.textContent = 'In preparation'; methodLoaded = false; });
  }

  function loadScript(src) {
    return new Promise(function (res) {
      var s = document.createElement('script');
      s.src = src; s.onload = function () { res(true); }; s.onerror = function () { res(false); };
      document.body.appendChild(s);
    });
  }
  var exploreScript = null;
  function openExplore() {
    var box = $('lihd-explore'), msg = $('lihd-explore-status');
    function mount() {
      if (window.LIHD_EXPLORE && LIHD_EXPLORE.mount) {
        msg.hidden = true;
        try { LIHD_EXPLORE.mount(box, C); exploreMounted = true; } catch (e) { console.warn(e); }
      } else { msg.hidden = false; }
    }
    if (window.LIHD_EXPLORE) { mount(); return; }
    if (!exploreScript) {
      exploreScript = loadScript('lihd/assets/js/lihd-explore.js').then(function (ok) { if (!ok) exploreScript = null; });
    }
    exploreScript.then(function () { if (current === 'explore') mount(); });
  }

  // ---- landing view
  var landingScript = null;
  function openLanding() {
    var box = $('lihd-panel-home');
    function fallback() {
      box.innerHTML = '';
      var ul = document.createElement('ul'); ul.className = 'lihd-fallback';
      tabs.forEach(function (t) {
        var li = document.createElement('li'), a = document.createElement('a');
        a.href = '#' + t;
        a.innerHTML = creatures[t] ? ralkerHTML(creatures[t].label || t)
                                   : esc(t === 'method' ? (C.methodName || 'Method') : (C.exploreName || 'Explore'));
        a.addEventListener('click', function (e) { e.preventDefault(); openFromLanding(t); });
        li.appendChild(a); ul.appendChild(li);
      });
      box.appendChild(ul);
    }
    function mount() {
      if (current !== 'home') return;
      if (window.LIHD_LANDING && LIHD_LANDING.mount) {
        try { box.innerHTML = ''; LIHD_LANDING.mount(box, C, openFromLanding); landingMounted = true; return; }
        catch (e) { console.warn(e); }
      }
      fallback();
    }
    if (window.LIHD_LANDING) { mount(); return; }
    if (!document.querySelector('link[href="lihd/assets/css/lihd-landing.css"]')) {
      var l = document.createElement('link'); l.rel = 'stylesheet'; l.href = 'lihd/assets/css/lihd-landing.css';
      document.head.appendChild(l);
    }
    if (!landingScript) landingScript = loadScript('lihd/assets/js/lihd-landing.js');
    landingScript.then(mount);
  }
  function openFromLanding(id) {
    history.pushState(null, '', location.pathname + location.search + '#' + id);
    go(id, false);
  }
  function goHome() {
    if (current === 'home') return;
    var u = new URL(location.href);
    u.searchParams.delete('opt'); u.searchParams.delete('body');
    history.pushState(null, '', u.pathname + u.search);
    readFlags();
    go('home', false);
  }

  function go(id, push) {
    // '#explore/5d_ralker' = the Explore tab with that creature open (so shared links reopen it)
    var parts = String(id || '').split('/'), sub = parts[1] || null;
    id = parts[0];
    if (!id || id === 'home') id = 'home';
    else if (tabs.indexOf(id) < 0) { id = 'home'; sub = null; }
    // Explore accepts any body id (creatures or explore.bodies); Explore itself validates it
    if (id !== 'explore') sub = null;
    C.exploreInitial = sub;
    if (id === current) {
      if (sub && exploreMounted && window.LIHD_EXPLORE && LIHD_EXPLORE.choose) LIHD_EXPLORE.choose(sub);
      return;
    }
    // ?opt and ?body belong to the tab they were set on
    if (current && current !== 'home' && (C.flags.opt || C.flags.body)) {
      var u = new URL(location.href);
      u.searchParams.delete('opt'); u.searchParams.delete('body');
      history.replaceState(history.state, '', u.pathname + u.search + u.hash);
      readFlags();
    }
    leave(current);
    current = id;
    var home = id === 'home';
    document.body.classList.toggle('lihd-at-home', home);
    $('lihd-tabs').hidden = home;
    tabs.forEach(function (t) {
      var on = t === id;
      buttons[t].setAttribute('aria-selected', on ? 'true' : 'false');
      buttons[t].tabIndex = on ? 0 : -1;
    });
    var kind = home ? 'home' : (creatures[id] ? 'creature' : id);
    ['home', 'creature', 'method', 'explore'].forEach(function (k) {
      var p = $('lihd-panel-' + k);
      p.hidden = k !== kind;
      if (k === kind && !home) p.setAttribute('aria-labelledby', 'lihd-tab-' + id);
    });
    if (home) { openLanding(); return; }
    var b = buttons[id];
    if (b.parentNode.scrollWidth > b.parentNode.clientWidth) {
      b.parentNode.scrollLeft = Math.max(0, b.offsetLeft - b.parentNode.offsetLeft - 24);
    }
    if (push && location.hash !== '#' + id) history.replaceState(null, '', location.pathname + location.search + '#' + id);
    if (kind === 'creature') openCreature(id);
    else if (kind === 'method') openMethod();
    else openExplore();
  }

  function route() { readFlags(); go(location.hash.slice(1), false); }
  window.addEventListener('hashchange', route);
  window.addEventListener('popstate', route);
  route();

  // for the Explore and landing modules and for debugging
  window.LIHD_SHELL = {
    current: function () { return current; },
    viewer: function () { return viewer; },
    open: function (id) { if (current === 'home') openFromLanding(id); else go(id, true); },
    home: goHome,
    ralkerHTML: ralkerHTML
  };
})();
