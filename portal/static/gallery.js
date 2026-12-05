// Gallery module (portal/modules/gallery.py serves this file as /gallery/gallery.js). No inline script anywhere.
// - Gallery / compare pages (#cj-gallery): loads each conversion's marks (GET /gallery/<cid>/api/state), paints them on the
//   tiles and montage boxes, filters (mark / sample / grid / reason), and opens a full-size viewer on a click.
//   Viewer keys: left / right = previous / next, K keep, M maybe, R reject (again = clear), 0-5 stars, T reasons,
//   N note, Esc close. Marks are saved one at a time (POST /gallery/<cid>/api/event); the server stamps who and when.
//   The scalebar is drawn from the image's data-nm (nm per pixel of the image file).
//   "Select tiles" (feedback #38): tap tiles / montage boxes, drag over a montage, or Select all, then mark them all at once.
// - Report page: the Print button. Text from the server only ever goes in through textContent.
(function () {
  'use strict';
  if (location.protocol !== 'http:' && location.protocol !== 'https:') return;

  var pr = document.querySelector('[data-print]');
  if (pr) pr.addEventListener('click', function () { window.print(); });

  var root = document.getElementById('cj-gallery');
  if (!root) return;
  var cids = (root.dataset.cids || '').split(' ').filter(Boolean);
  var TAGS = [];
  try { TAGS = JSON.parse(root.dataset.tags || '[]'); } catch (e) { TAGS = []; }
  var NICE = [5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000];
  var S = {};                       // cid -> key -> {flag, stars, tags, note}
  var msg = document.getElementById('cj-gallery-msg');
  var sum = document.getElementById('cj-gallery-sum');
  var filt = {flag: '', sample: '', grid: '', tag: ''};
  var cur = null, view = null, noteTimer = null;

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = String(text);
    return e;
  }
  function say(t) { if (msg) msg.textContent = t || ''; }
  function entry(cid, k) { var s = S[cid] || (S[cid] = {}); return s[k] || {flag: '', stars: 0, tags: [], note: ''}; }
  function each(sel, fn) { Array.prototype.forEach.call(root.querySelectorAll(sel), fn); }
  function sel2(cid, k) {
    var out = [];
    each('[data-cid="' + cid + '"][data-k]', function (e) { if (e.dataset.k === k) out.push(e); });
    return out;
  }

  // ---- painting
  var LET = {keep: 'K', maybe: 'M', reject: 'R'};
  function paint(cid, k) {
    var e = entry(cid, k);
    sel2(cid, k).forEach(function (n) {
      n.dataset.flag = e.flag; n.dataset.stars = String(e.stars);
      var b = n.querySelector('.cj-gallery-badge');
      if (b) b.textContent = (LET[e.flag] || '') + (e.stars ? (e.flag ? ' ' : '') + '★' + e.stars : '');
    });
  }
  function names(cid) {
    var out = {};
    each('.cj-gallery-tile[data-cid="' + cid + '"]', function (n) { out[n.dataset.k] = 1; });
    return out;
  }
  function counts(tiles, cid) {
    var c = {n: 0, keep: 0, maybe: 0, reject: 0};
    tiles.forEach(function (n) { c.n++; var f = entry(cid, n.dataset.k).flag; if (c[f] != null) c[f]++; });
    return c;
  }
  function line(c) {
    return c.keep + ' keep · ' + c.maybe + ' maybe · ' + c.reject + ' reject · ' + (c.n - c.keep - c.maybe - c.reject) + ' unmarked of ' + c.n;
  }
  function recount() {
    var all = {n: 0, keep: 0, maybe: 0, reject: 0};
    each('.cj-gallery-mont', function (m) {
      var tiles = Array.prototype.slice.call(m.querySelectorAll('.cj-gallery-tile')), c = counts(tiles, m.dataset.cid);
      var s = m.querySelector('.cj-gallery-counts'); if (s) s.textContent = line(c);
    });
    cids.forEach(function (cid) {
      var tiles = Array.prototype.slice.call(root.querySelectorAll('.cj-gallery-tile[data-cid="' + cid + '"]')), c = counts(tiles, cid);
      for (var k in all) all[k] += c[k];
    });
    if (sum) sum.textContent = line(all);
    var an = document.getElementById('cj-gallery-analyse');
    if (an) {                                   // "Analyse kept tiles (N)": same tally as the counts line
      var ac = counts(Array.prototype.slice.call(root.querySelectorAll('.cj-gallery-tile[data-cid="' + an.dataset.cid + '"]')), an.dataset.cid);
      var nk = an.querySelector('[data-n-keep]'), nmb = an.querySelector('[data-n-maybe]'), ml = an.querySelector('[data-maybe-label]');
      if (nk) nk.textContent = ac.keep;
      if (nmb) nmb.textContent = ac.maybe;
      if (ml) ml.hidden = ac.maybe < 1;
      an.hidden = ac.keep < 1;
    }
  }
  function paintAll() {
    cids.forEach(function (cid) { each('[data-cid="' + cid + '"][data-k]', function (n) { paint(cid, n.dataset.k); }); });
    recount(); applyFilters();
  }

  // ---- filters
  function match(n) {
    var e = entry(n.dataset.cid, n.dataset.k);
    if (filt.flag === 'none' ? e.flag !== '' : (filt.flag && e.flag !== filt.flag)) return false;
    if (filt.tag && e.tags.indexOf(filt.tag) < 0) return false;
    return true;
  }
  function applyFilters() {
    each('.cj-gallery-group', function (g) {
      var hide = (filt.grid && g.dataset.g !== filt.grid) || (filt.sample && g.dataset.s !== filt.sample);
      g.hidden = !!hide;
    });
    each('.cj-gallery-tile', function (n) { n.hidden = !match(n); });
    var narrowed = !!(filt.flag || filt.tag);
    each('.cj-gallery-mont', function (m) {
      var any = m.querySelector('.cj-gallery-tile:not([hidden])');
      m.hidden = narrowed && !any;
    });
    each('.cj-gallery-box', function (b) { b.classList.toggle('cj-gallery-dim', narrowed && !match(b)); });
    var rs = root.querySelector('[data-filter-reset]');
    if (rs) rs.hidden = !(filt.flag || filt.sample || filt.grid || filt.tag);
    if (selMode && !busy) prunePicks();                 // a tile the filters now hide is no longer picked
  }
  each('[data-filter]', function (s) {
    s.addEventListener('change', function () { filt[s.dataset.filter] = s.value; applyFilters(); });
  });
  var reset = root.querySelector('[data-filter-reset]');
  if (reset) reset.addEventListener('click', function () {
    filt = {flag: '', sample: '', grid: '', tag: ''};
    each('[data-filter]', function (s) { s.value = ''; });
    applyFilters();
  });

  // ---- saving
  function post(cid, k, f, v) {
    return fetch('/gallery/' + cid + '/api/event', {
      method: 'POST', credentials: 'same-origin', cache: 'no-store',
      headers: {'Content-Type': 'application/json', 'X-Requested-With': 'gallery'},
      body: JSON.stringify({k: k, f: f, v: v})
    }).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (j) {
        if (!r.ok) throw new Error(j.error || 'Not saved (' + r.status + ')');
        return j;
      });
    });
  }
  // Only the field that was changed is applied, confirmed or reverted: a slow save of one field never overwrites a
  // newer change to another (stars, a reason, the note) on the same image.
  function setField(cid, k, f, v) {
    var s = S[cid] || (S[cid] = {}), e = s[k];
    if (!e) e = s[k] = {flag: '', stars: 0, tags: [], note: ''};
    e[f] = v;
    paint(cid, k); recount(); applyFilters(); refresh();
  }
  function set(cid, k, f, v) {
    var prev = JSON.parse(JSON.stringify(entry(cid, k)[f]));
    setField(cid, k, f, v);
    say('');
    return post(cid, k, f, v).then(function (j) {
      if (j.entry && j.entry[f] !== undefined) setField(cid, k, f, j.entry[f]);
    }).catch(function (err) {
      setField(cid, k, f, prev);
      say(err.message || 'Not saved.');
    });
  }

  // ---- the viewer
  function buildView() {
    var v = el('div', 'cj-gallery-view'); v.hidden = true;
    v.setAttribute('role', 'dialog'); v.setAttribute('aria-modal', 'true'); v.setAttribute('aria-label', 'Full-size image');
    var stage = el('div', 'cj-gallery-vstage'), wrap = el('div', 'cj-gallery-vwrap');
    var img = el('img'); img.alt = '';
    var bar = el('div', 'cj-gallery-sbar'); bar.appendChild(el('i')); bar.appendChild(el('b'));
    wrap.appendChild(img); wrap.appendChild(bar); stage.appendChild(wrap);
    var side = el('div', 'cj-gallery-vside');
    var title = el('p', 'cj-gallery-vtitle'), pos = el('p', 'cj-mut');
    var flags = el('div', 'cj-gallery-vflags'); flags.setAttribute('role', 'group'); flags.setAttribute('aria-label', 'Mark');
    ['keep', 'maybe', 'reject'].forEach(function (f) {
      var b = el('button', 'cj-gallery-btn', f.charAt(0).toUpperCase() + f.slice(1) + ' (' + LET[f] + ')');
      b.type = 'button'; b.dataset.flag = f;
      b.addEventListener('click', function () { toggleFlag(f); });
      flags.appendChild(b);
    });
    var stars = el('div', 'cj-gallery-vstars'); stars.setAttribute('role', 'group'); stars.setAttribute('aria-label', 'Stars');
    for (var i = 0; i <= 5; i++) {
      (function (n) {
        var b = el('button', 'cj-gallery-btn', n === 0 ? '0' : '★' + n);
        b.type = 'button'; b.dataset.stars = String(n); b.setAttribute('aria-label', n + ' stars');
        b.addEventListener('click', function () { setStars(n); });
        stars.appendChild(b);
      })(i);
    }
    var tags = el('div', 'cj-gallery-vtags'); tags.setAttribute('role', 'group'); tags.setAttribute('aria-label', 'Reasons (T)');
    TAGS.forEach(function (t) {
      var b = el('button', 'cj-gallery-chip', t); b.type = 'button'; b.dataset.tag = t;
      b.addEventListener('click', function () { toggleTag(t); });
      tags.appendChild(b);
    });
    var lab = el('label', 'cj-gallery-vnote', 'Note (N)'), note = el('textarea'); note.rows = 4; note.maxLength = 1000;
    lab.appendChild(note);
    note.addEventListener('input', function () {
      clearTimeout(noteTimer); noteTimer = setTimeout(saveNote, 700);
    });
    note.addEventListener('blur', saveNote);
    var nav = el('div', 'cj-gallery-vnav');
    var prev = el('button', 'cj-gallery-btn', '← Prev'), next = el('button', 'cj-gallery-btn', 'Next →'),
        close = el('button', 'cj-gallery-btn', 'Close (Esc)');
    prev.type = next.type = close.type = 'button';
    prev.addEventListener('click', function () { step(-1); });
    next.addEventListener('click', function () { step(1); });
    close.addEventListener('click', closeView);
    nav.appendChild(prev); nav.appendChild(next); nav.appendChild(close);
    var open = el('a', 'cj-gallery-btn', 'Open image in a tab'); open.target = '_blank'; open.rel = 'noopener';
    var vmsg = el('p', 'cj-gallery-msg'); vmsg.setAttribute('role', 'status');
    [title, pos, flags, stars, tags, lab, nav, open, vmsg].forEach(function (n) { side.appendChild(n); });
    v.appendChild(stage); v.appendChild(side);
    v.addEventListener('click', function (e) { if (e.target === v || e.target === stage) closeView(); });
    img.addEventListener('load', bar_);
    window.addEventListener('resize', bar_);
    document.body.appendChild(v);
    return {root: v, img: img, bar: bar, title: title, pos: pos, flags: flags, stars: stars, tags: tags, note: note,
            open: open, msg: vmsg};
  }
  function findItem(cid, k) {                           // by comparison, not a selector: k is data from a file
    var all = root.querySelectorAll('[data-item]');
    for (var i = 0; i < all.length; i++) if (all[i].dataset.cid === cid && all[i].dataset.k === k) return all[i];
    return null;
  }
  function bar_() {
    if (!view || view.root.hidden || !cur) return;
    var nm = parseFloat(cur.dataset.nm), w = view.img.clientWidth, nw = view.img.naturalWidth, b = view.bar;
    if (!nm || !w || !nw || cur.hasAttribute('data-sb')) { b.hidden = true; return; }   // data-sb: the montage JPG has its own
    var per = nm * nw / w, best = 0;                  // nm per shown pixel
    NICE.forEach(function (n) { if (n / per <= w * 0.25) best = n; });
    if (!best) { b.hidden = true; return; }
    b.hidden = false;
    b.firstChild.style.width = (best / per) + 'px';
    b.lastChild.textContent = best >= 1000 ? (best / 1000) + ' µm' : best + ' nm';
  }
  function items() {
    return Array.prototype.filter.call(root.querySelectorAll('[data-item]'), function (n) {
      return !n.hidden && !n.closest('[hidden]');
    });
  }
  function refresh() {
    if (!view || view.root.hidden || !cur) return;
    var e = entry(cur.dataset.cid, cur.dataset.k);
    Array.prototype.forEach.call(view.flags.children, function (b) { b.setAttribute('aria-pressed', String(e.flag === b.dataset.flag)); });
    Array.prototype.forEach.call(view.stars.children, function (b) { b.setAttribute('aria-pressed', String(e.stars === parseInt(b.dataset.stars, 10))); });
    Array.prototype.forEach.call(view.tags.children, function (b) { b.setAttribute('aria-pressed', String(e.tags.indexOf(b.dataset.tag) >= 0)); });
    if (document.activeElement !== view.note) view.note.value = e.note;
    view.msg.textContent = msg ? msg.textContent : '';
  }
  function show(n) {
    if (!view) view = buildView();
    saveNote();
    cur = n;
    var list = items(), i = list.indexOf(n);
    view.title.textContent = n.dataset.kind === 'm' ? 'Montage ' + n.dataset.k : (n.title || n.dataset.k);
    view.pos.textContent = (i >= 0 ? (i + 1) + ' of ' + list.length + ' shown' : '');
    view.img.src = n.getAttribute('href');
    view.open.href = n.getAttribute('href');
    view.root.hidden = false;
    document.body.classList.add('cj-gallery-lock');
    view.bar.hidden = true;
    refresh();
    if (view.img.complete) bar_();
  }
  function closeView() {
    if (!view || view.root.hidden) return;
    saveNote();
    view.root.hidden = true; view.img.removeAttribute('src');
    document.body.classList.remove('cj-gallery-lock');
    var back = cur; cur = null;
    if (back) { var t = findItem(back.dataset.cid, back.dataset.k); if (t) t.focus(); }
  }
  function step(d) {
    var list = items(), i = list.indexOf(cur);
    if (i < 0 || !list.length) return;
    show(list[(i + d + list.length) % list.length]);
  }
  function toggleFlag(f) {
    if (!cur) return;
    var e = entry(cur.dataset.cid, cur.dataset.k);
    set(cur.dataset.cid, cur.dataset.k, 'flag', e.flag === f ? '' : f);
  }
  function setStars(n) { if (cur) set(cur.dataset.cid, cur.dataset.k, 'stars', n); }
  function toggleTag(t) {
    if (!cur) return;
    var e = entry(cur.dataset.cid, cur.dataset.k), tags = e.tags.slice(), i = tags.indexOf(t);
    if (i >= 0) tags.splice(i, 1); else tags.push(t);
    set(cur.dataset.cid, cur.dataset.k, 'tags', tags);
  }
  function saveNote() {
    clearTimeout(noteTimer);
    if (!view || !cur) return;
    var e = entry(cur.dataset.cid, cur.dataset.k);
    if (view.note.value !== e.note) set(cur.dataset.cid, cur.dataset.k, 'note', view.note.value);
  }

  // ---- select mode (feedback #38): pick several tiles (tap a box or a strip tile, drag over a montage, Select all),
  //      then Reject / Maybe / Keep / Clear mark them in one go. Picking never opens the viewer. Each tile is still saved
  //      as its own event (the same POST as the viewer), at most 4 in flight; a tile whose save fails is put back.
  var selMode = false, picked = {}, busy = false, dragged = false, drag = null, sbar = null;
  var selBtn = root.querySelector('[data-select-mode]');
  var DONE = {reject: 'Rejected', maybe: 'Marked maybe:', keep: 'Kept', '': 'Cleared the mark on'};
  function pid(cid, k) { return cid + '\n' + k; }
  function pickable(cid, k) {                           // the strip tile is the truth: hidden there = filtered out
    var t = findItem(cid, k);
    return !!(t && t.dataset.kind === 't' && !t.hidden && !t.closest('[hidden]'));
  }
  function nPicked() { return Object.keys(picked).length; }
  function setPick(cid, k, on) {
    if (on && !pickable(cid, k)) return;
    if (on) picked[pid(cid, k)] = {cid: cid, k: k}; else delete picked[pid(cid, k)];
    sel2(cid, k).forEach(function (n) { n.classList.toggle('cj-gallery-sel', !!on); });
  }
  function clearPicks() {
    Object.keys(picked).forEach(function (id) { setPick(picked[id].cid, picked[id].k, false); });
    updateBar();
  }
  function prunePicks() {
    Object.keys(picked).forEach(function (id) {
      var p = picked[id]; if (!pickable(p.cid, p.k)) setPick(p.cid, p.k, false);
    });
    updateBar();
  }
  function buildBar() {
    var b = el('div', 'cj-gallery-selbar'); b.hidden = true;
    b.setAttribute('role', 'region'); b.setAttribute('aria-label', 'Selected tiles');
    var n = el('span', 'cj-gallery-seln'); b.appendChild(n);
    var btns = [];
    [['reject', 'Reject'], ['maybe', 'Maybe'], ['keep', 'Keep'], ['', 'Clear mark']].forEach(function (x) {
      var bt = el('button', 'cj-gallery-btn', x[1]); bt.type = 'button'; bt.dataset.bulk = x[0];
      bt.addEventListener('click', function () { bulk(x[0]); });
      b.appendChild(bt); btns.push(bt);
    });
    var des = el('button', 'cj-gallery-btn', 'Deselect'); des.type = 'button';
    des.addEventListener('click', clearPicks); b.appendChild(des); btns.push(des);
    var done = el('button', 'cj-gallery-btn', 'Done'); done.type = 'button';
    done.addEventListener('click', function () { setMode(false); }); b.appendChild(done);
    var st = el('span', 'cj-gallery-selst'); st.setAttribute('role', 'status'); b.appendChild(st);
    document.body.appendChild(b);
    return {root: b, n: n, btns: btns, st: st};
  }
  function updateBar() {
    if (!sbar) return;
    var n = nPicked();
    sbar.root.hidden = !selMode;
    sbar.n.textContent = n ? n + ' selected' : 'Tap or drag over tiles to select';
    sbar.btns.forEach(function (b) { b.disabled = busy || !n; });
  }
  function setMode(on) {
    selMode = !!on;
    if (!selMode) clearPicks();
    if (!sbar) sbar = buildBar();
    root.classList.toggle('cj-gallery-selecting', selMode);
    if (selBtn) selBtn.setAttribute('aria-pressed', String(selMode));
    each('[data-select-all]', function (b) { b.hidden = !selMode; });
    if (selMode) sbar.st.textContent = '';
    updateBar();
  }
  if (selBtn) selBtn.addEventListener('click', function () { setMode(!selMode); });
  each('[data-select-all]', function (b) {
    b.addEventListener('click', function () {
      var m = b.closest('.cj-gallery-mont'), list = [];
      if (!m) return;
      Array.prototype.forEach.call(m.querySelectorAll('.cj-gallery-tile'), function (t) {
        if (pickable(t.dataset.cid, t.dataset.k)) list.push(t);
      });
      var all = list.length && list.every(function (t) { return picked[pid(t.dataset.cid, t.dataset.k)]; });
      list.forEach(function (t) { setPick(t.dataset.cid, t.dataset.k, !all); });   // all picked already: unpick them
      updateBar();
    });
  });
  // One flag for every picked tile. Every picked tile already has this flag: the button clears it instead (so a second
  // Reject undoes the first). Shown at once, saved per tile, put back per tile when its save fails; one repaint at the end.
  function bulk(f) {
    var list = Object.keys(picked).map(function (id) { return picked[id]; });
    if (busy || !list.length) return;
    var v = list.every(function (p) { return entry(p.cid, p.k).flag === f; }) ? '' : f;
    busy = true; updateBar(); say(''); sbar.st.textContent = 'Saving ' + list.length + '…';
    var jobs = list.map(function (p) {
      var e = entry(p.cid, p.k), s = S[p.cid] || (S[p.cid] = {});
      var job = {cid: p.cid, k: p.k, prev: e.flag};
      if (!s[p.k]) s[p.k] = {flag: '', stars: 0, tags: [], note: ''};
      s[p.k].flag = v; paint(p.cid, p.k);
      return job;
    });
    recount();
    var next = 0, ok = 0, bad = 0;
    function one() {
      if (next >= jobs.length) return Promise.resolve();
      var j = jobs[next++];
      return post(j.cid, j.k, 'flag', v).then(function (r) {
        if (r.entry && r.entry.flag !== undefined) S[j.cid][j.k].flag = r.entry.flag;
        ok++;
      }, function () {
        S[j.cid][j.k].flag = j.prev; bad++;
      }).then(one);
    }
    var lanes = [];
    for (var i = 0; i < Math.min(4, jobs.length); i++) lanes.push(one());
    Promise.all(lanes).then(function () {
      busy = false;
      clearPicks();
      paintAll();
      sbar.st.textContent = DONE[v] + ' ' + ok + (ok === 1 ? ' tile.' : ' tiles.');
      if (bad) say(bad + (bad === 1 ? ' tile was' : ' tiles were') + ' not saved and kept their old mark. Try again.');
    });
  }
  // drag over a montage = pick every box the rectangle touches (adds to the picks)
  function boxesIn(stage, r) {
    return Array.prototype.filter.call(stage.querySelectorAll('.cj-gallery-box'), function (b) {
      var q = b.getBoundingClientRect();
      return q.right > r.left && q.left < r.right && q.bottom > r.top && q.top < r.bottom;
    });
  }
  root.addEventListener('pointerdown', function (e) {
    if (!selMode || busy || !e.isPrimary || (e.pointerType === 'mouse' && e.button !== 0)) return;
    var stage = e.target.closest ? e.target.closest('.cj-gallery-stage') : null;
    if (!stage || !root.contains(stage)) return;
    if (e.pointerType === 'mouse') e.preventDefault();          // no native link / image drag, no text selection
    drag = {stage: stage, x: e.clientX, y: e.clientY, id: e.pointerId, on: false, box: null};
  });
  root.addEventListener('pointermove', function (e) {
    if (!drag || e.pointerId !== drag.id) return;
    var dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (!drag.on) {
      if (dx * dx + dy * dy < 36) return;                       // 6 px: below that it is a tap / click
      drag.on = true;
      try { drag.stage.setPointerCapture(e.pointerId); } catch (err) { /* already released */ }
      drag.box = el('div', 'cj-gallery-lasso'); drag.stage.appendChild(drag.box);
    }
    var s = drag.stage.getBoundingClientRect();
    var x0 = Math.min(drag.x, e.clientX), y0 = Math.min(drag.y, e.clientY);
    drag.box.style.left = (x0 - s.left) + 'px'; drag.box.style.top = (y0 - s.top) + 'px';
    drag.box.style.width = Math.abs(dx) + 'px'; drag.box.style.height = Math.abs(dy) + 'px';
  });
  function endDrag(e, keep) {
    if (!drag || e.pointerId !== drag.id) return;
    var d = drag; drag = null;
    if (!d.on) return;
    if (d.box) d.box.remove();
    dragged = true; setTimeout(function () { dragged = false; }, 0);   // eat the click that follows the drag
    if (!keep) return;
    var r = {left: Math.min(d.x, e.clientX), right: Math.max(d.x, e.clientX),
             top: Math.min(d.y, e.clientY), bottom: Math.max(d.y, e.clientY)};
    boxesIn(d.stage, r).forEach(function (b) { setPick(b.dataset.cid, b.dataset.k, true); });
    updateBar();
  }
  root.addEventListener('pointerup', function (e) { endDrag(e, true); });
  root.addEventListener('pointercancel', function (e) { endDrag(e, false); });
  root.addEventListener('dragstart', function (e) { if (selMode) e.preventDefault(); });
  document.addEventListener('keydown', function (e) {
    if (e.key !== 'Escape' || !selMode || (view && !view.root.hidden)) return;
    e.preventDefault();
    if (nPicked()) clearPicks(); else setMode(false);
  });

  root.addEventListener('click', function (e) {
    if (selMode) {                                      // before the modifier check: Shift-click must not open a window
      var t = e.target.closest ? e.target.closest('a[data-k]') : null;
      if (dragged) { e.preventDefault(); dragged = false; return; }
      if (t && root.contains(t) && t.dataset.kind === 't') {
        e.preventDefault();
        if (!busy && !e.button) { setPick(t.dataset.cid, t.dataset.k, !picked[pid(t.dataset.cid, t.dataset.k)]); updateBar(); }
        return;
      }
      if (t && t.classList.contains('cj-gallery-mimg')) { e.preventDefault(); return; }   // the montage behind the boxes
    }
    if (e.button || e.ctrlKey || e.metaKey || e.shiftKey || e.altKey) return;
    var a = e.target.closest ? e.target.closest('a[data-k]') : null;
    if (!a || !root.contains(a)) return;
    var n = a;
    if (!a.hasAttribute('data-item')) {                 // a box / the montage image: open the matching list entry
      n = findItem(a.dataset.cid, a.dataset.k);
      if (!n || n.hidden || n.closest('[hidden]')) n = a;     // filtered out: still opens, just not in the next / prev list
    }
    e.preventDefault();
    show(n);
  });
  document.addEventListener('keydown', function (e) {
    if (!view || view.root.hidden || e.ctrlKey || e.metaKey || e.altKey) return;
    var k = e.key, typing = e.target && (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'INPUT');
    if (k === 'Escape') { e.preventDefault(); if (typing) { e.target.blur(); } else closeView(); return; }
    if (typing) return;
    if (k === 'ArrowRight') { e.preventDefault(); step(1); }
    else if (k === 'ArrowLeft') { e.preventDefault(); step(-1); }
    else if (k === 'k' || k === 'K') { e.preventDefault(); toggleFlag('keep'); }
    else if (k === 'm' || k === 'M') { e.preventDefault(); toggleFlag('maybe'); }
    else if (k === 'r' || k === 'R') { e.preventDefault(); toggleFlag('reject'); }
    else if (/^[0-5]$/.test(k)) { e.preventDefault(); setStars(parseInt(k, 10)); }
    else if (k === 't' || k === 'T') { e.preventDefault(); var c = view.tags.querySelector('button'); if (c) c.focus(); }
    else if (k === 'n' || k === 'N') { e.preventDefault(); view.note.focus(); }
  });

  // ---- start: the marks of every conversion on the page
  Promise.all(cids.map(function (cid) {
    return fetch('/gallery/' + cid + '/api/state', {cache: 'no-store', credentials: 'same-origin'})
      .then(function (r) { if (!r.ok) throw new Error(String(r.status)); return r.json(); })
      .then(function (j) { S[cid] = j.state || {}; });
  })).then(paintAll).catch(function () { say('The marks could not be loaded. Reload the page before marking anything.'); });
})();
