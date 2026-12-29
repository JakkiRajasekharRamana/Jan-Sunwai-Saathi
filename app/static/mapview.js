/* Jan Sunwai Saathi: real-map view + start scene. No libraries. Tiles: OpenStreetMap standard layer. */
(function () {
  "use strict";
  const TILE = "https://tile.openstreetmap.org/";
  const NS = "http://www.w3.org/2000/svg";
  const INK = "#14181b", BLUE = "#1b41c4", YEL = "#ffe14a";
  const still = function () {
    return window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  };
  function h(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined) n.textContent = text;
    return n;
  }
  function s(tag, attrs, text) {
    const n = document.createElementNS(NS, tag);
    Object.keys(attrs || {}).forEach(function (k) { n.setAttribute(k, String(attrs[k])); });
    if (text !== undefined) n.textContent = text;
    return n;
  }
  function clear(n) { while (n.firstChild) n.removeChild(n.firstChild); }
  function mx(lng) { return (lng + 180) / 360; }
  function my(lat) {
    const r = (lat * Math.PI) / 180;
    return (1 - Math.log(Math.tan(r) + 1 / Math.cos(r)) / Math.PI) / 2;
  }
  function km(v, approx) { return approx ? "about " + v.toFixed(1) + " km" : v.toFixed(2) + " km"; }

  /* Draw into root (position:relative). opts: { inset:{l,r,t,b}, maxLabels, priority(shape), step, onPick } */
  function renderMap(root, ms, opts) {
    opts = opts || {};
    clear(root);
    const W = Math.max(280, root.clientWidth), H = Math.max(240, root.clientHeight);
    const inset = Object.assign({ l: 24, r: 24, t: 24, b: 24 }, opts.inset || {});
    const site = ms.site_point, approx = Boolean(ms.is_approximate_site);
    const ringKm = typeof ms.none_within_radius_km === "number" && ms.none_within_radius_km <= 15
      ? ms.none_within_radius_km : 10; // 10 km: the usual study area in these reports
    const shapes = (ms.shapes || []).filter(function (x) { return x.nearest_point; });
    let rKm = ringKm * 1.04;
    shapes.forEach(function (x) { rKm = Math.max(rKm, (x.distance_km || 0) * 1.15); });
    const cos = Math.cos((site.lat * Math.PI) / 180);
    const iw = W - inset.l - inset.r, ih = H - inset.t - inset.b;
    const pxKm = Math.min(iw, ih) / (2 * rKm);
    const world = pxKm * 40075.017 * cos;
    const cx = inset.l + iw / 2, cy = inset.t + ih / 2;
    const ox = mx(site.lng) * world - cx, oy = my(site.lat) * world - cy;
    const P = function (pt) { return { x: mx(pt.lng) * world - ox, y: my(pt.lat) * world - oy }; };

    const tiles = h("div", "mv-tiles");
    const z = Math.max(3, Math.min(16, Math.ceil(Math.log2(world / 256) - 0.35)));
    const n = Math.pow(2, z), size = world / n;
    for (let tx = Math.floor(ox / size); tx * size < ox + W; tx += 1) {
      for (let ty = Math.floor(oy / size); ty * size < oy + H; ty += 1) {
        if (ty < 0 || ty >= n) continue;
        const im = document.createElement("img");
        im.alt = ""; im.decoding = "async";
        im.style.left = (tx * size - ox).toFixed(2) + "px";
        im.style.top = (ty * size - oy).toFixed(2) + "px";
        im.style.width = im.style.height = (size + 0.6).toFixed(2) + "px";
        im.addEventListener("error", function () { im.remove(); });
        im.src = TILE + z + "/" + (((tx % n) + n) % n) + "/" + ty + ".png";
        tiles.appendChild(im);
      }
    }
    root.appendChild(tiles);
    const svg = s("svg", { width: W, height: H, viewBox: "0 0 " + W + " " + H, class: "mv-svg", role: "img",
      "aria-label": "Map of the project site and the places we measured" });
    root.appendChild(svg);

    const R = ringKm * pxKm;
    {
      const g = s("g", { class: "mv-ring" });
      g.appendChild(s("path", { d: "M0 0H" + W + "V" + H + "H0Z M" + (cx - R) + " " + cy + "a" + R + " " + R + " 0 1 0 " + 2 * R + " 0a" + R + " " + R + " 0 1 0 " + -2 * R + " 0Z",
        "fill-rule": "evenodd", fill: "rgba(20,24,27,0.16)" }));
      g.appendChild(s("circle", { cx: cx, cy: cy, r: R, fill: "none", stroke: INK, "stroke-width": 7 }));
      g.appendChild(s("circle", { cx: cx, cy: cy, r: R, fill: "none", stroke: YEL, "stroke-width": 4 }));
      g.appendChild(s("text", { x: cx, y: cy + R - 20, "text-anchor": "middle", class: "mv-scale" }, ringKm + " km around the site"));
      svg.appendChild(g);
    }
    shapes.forEach(function (x) {
      const key = x.claim_id || "water:" + x.name;
      const area = x.kind === "water" || x.kind === "protected_area";
      if (!(x.lines || []).length) return;
      const d = x.lines.filter(function (l) { return l.length > 1; }).map(function (l) {
        return "M" + l.map(function (p) { const q = P(p); return q.x.toFixed(1) + " " + q.y.toFixed(1); }).join("L") + (area ? "Z" : "");
      }).join("");
      svg.appendChild(s("path", { d: d, class: "mv-shape mv-" + x.kind, "data-key": key,
        fill: x.kind === "water" ? "rgba(40,120,200,0.55)" : x.kind === "protected_area" ? "rgba(30,130,70,0.55)" : "none",
        stroke: x.kind === "water" ? "#0f4f91" : x.kind === "protected_area" ? "#12602f" : x.kind === "river" ? "#1f6fb5" : "#4a5358",
        "stroke-width": area ? 1.6 : 3 }));
    });

    const pri = opts.priority || function () { return 0; };
    const items = shapes.map(function (x) {
      const q = P(x.nearest_point);
      return { x: q.x, y: q.y, sh: x, key: x.claim_id || "water:" + x.name };
    }).sort(function (a, b) { return pri(a.sh) - pri(b.sh) || (a.sh.distance_km || 99) - (b.sh.distance_km || 99); });

    items.forEach(function (it, i) {
      const len = Math.hypot(it.x - cx, it.y - cy);
      [[INK, 5], [BLUE, 3]].forEach(function (c) {
        const ln = s("line", { x1: cx, y1: cy, x2: it.x, y2: it.y, stroke: c[0], "stroke-width": c[1], "data-key": it.key, class: "mv-line" });
        if (c[0] === INK) ln.setAttribute("stroke", "#ffffff");
        ln.style.strokeDasharray = len + 1; ln.style.setProperty("--len", String(len + 1));
        ln.style.animationDelay = i * 260 + "ms";
        svg.appendChild(ln);
      });
    });
    const boxes = [{ a: cx - 14, b: cy - 14, c: cx + 14, d: cy + 14 },
      { a: cx - 72, b: cy + R - 34, c: cx + 72, d: cy + R - 14 }];
    items.forEach(function (it) {
      svg.appendChild(s("circle", { cx: it.x, cy: it.y, r: 6, fill: BLUE, stroke: "#fff", "stroke-width": 2, "data-key": it.key }));
      boxes.push({ a: it.x - 8, b: it.y - 8, c: it.x + 8, d: it.y + 8, own: it });
    });

    let shown = 0;
    items.forEach(function (it, i) {
      if (shown >= (opts.maxLabels || 6)) return;
      const g = s("g", { class: "mv-label", "data-key": it.key });
      const nm = it.sh.name;
      const t1 = s("text", { x: 0, y: 0, class: "mv-name" }, nm.length > 40 ? nm.slice(0, 39) + "…" : nm);
      const t2 = s("text", { x: 0, y: 19, class: "mv-km" }, typeof it.sh.distance_km === "number" ? km(it.sh.distance_km, approx) : "");
      g.appendChild(t1); g.appendChild(t2); svg.appendChild(g);
      const w = Math.max(t1.getBBox().width, t2.getBBox().width) || nm.length * 7.4;
      const T = 13, B = 24, best = { s: 1e9 };
      const out = Math.atan2(it.y - cy, it.x - cx);
      [12, 34, 62, 95].forEach(function (r) {
        for (let k = 0; k < 16; k += 1) {
          const a = (k * Math.PI) / 8, ax = it.x + Math.cos(a) * r, ay = it.y + Math.sin(a) * r;
          const lx = Math.cos(a) > 0.3 ? ax : Math.cos(a) < -0.3 ? ax - w : ax - w / 2;
          const ly = Math.sin(a) > 0.3 ? ay + T : Math.sin(a) < -0.3 ? ay - B : ay - (B - T) / 2;
          const bx = { a: lx - 3, b: ly - T, c: lx + w + 3, d: ly + B };
          if (bx.a < 6 || bx.c > W - 6 || bx.b < 6 || bx.d > H - 34) continue;
          let sc = r * 0.5 + Math.abs(Math.atan2(Math.sin(a - out), Math.cos(a - out))) * 14, hit = false;
          boxes.forEach(function (o) { if (o.own !== it && bx.a < o.c && bx.c > o.a && bx.b < o.d && bx.d > o.b) hit = true; });
          if (hit) continue;
          items.forEach(function (o) {
            for (let m = 1; m < 12; m += 1) {
              const qx = cx + ((o.x - cx) * m) / 12, qy = cy + ((o.y - cy) * m) / 12;
              if (qx > bx.a && qx < bx.c && qy > bx.b && qy < bx.d) sc += 9;
            }
          });
          if (sc < best.s) Object.assign(best, { s: sc, lx: lx, ly: ly, bx: bx, r: r });
        }
      });
      if (best.s === 1e9) { g.remove(); return; }
      shown += 1; boxes.push(best.bx);
      if (best.r > 30) {
        const ex = Math.max(best.bx.a, Math.min(best.bx.c, it.x)), ey = Math.max(best.bx.b, Math.min(best.bx.d, it.y));
        svg.insertBefore(s("line", { x1: it.x, y1: it.y, x2: ex, y2: ey, stroke: INK, "stroke-width": 1.4, class: "mv-leader" }), g);
      }
      g.setAttribute("transform", "translate(" + best.lx.toFixed(1) + " " + best.ly.toFixed(1) + ")");
      g.style.animationDelay = i * 260 + 380 + "ms";
    });

    svg.appendChild(s("rect", { x: cx - 8, y: cy - 8, width: 16, height: 16, fill: INK, stroke: "#fff", "stroke-width": 2.5 }));
    const nice = [0.5, 1, 2, 5, 10].filter(function (k) { return k * pxKm <= 140; }).pop() || 0.5;
    svg.appendChild(s("path", { d: "M16 " + (H - 20) + "v6h" + nice * pxKm + "v-6", fill: "none", stroke: INK, "stroke-width": 2.5 }));
    svg.appendChild(s("text", { x: 22, y: H - 20, class: "mv-scale" }, nice + " km"));
    const cr = h("a", "mv-credit", "© OpenStreetMap contributors");
    cr.href = "https://www.openstreetmap.org/copyright"; cr.target = "_blank"; cr.rel = "noopener noreferrer";
    root.appendChild(cr);
    root.classList.remove("mv-play");
    if (!still() && !opts.quiet) { void root.offsetWidth; root.classList.add("mv-play"); }
  }

  function highlight(root, key) {
    root.querySelectorAll("[data-key]").forEach(function (n) {
      n.classList.toggle("is-dim", Boolean(key) && n.getAttribute("data-key") !== key);
    });
  }

  /* The report's own sentence, cut from the page image and highlighted, in a box of fixed height. */
  function pageCrop(crop, page, url, rects, alt) {
    clear(crop);
    const img = document.createElement("img"); img.alt = alt || ""; img.src = url; crop.appendChild(img);
    const min = function (f) { return Math.min.apply(null, rects.map(f)); }, max = function (f) { return Math.max.apply(null, rects.map(f)); };
    const y0 = min(function (r) { return r.y; }), y1 = max(function (r) { return r.y + r.h; });
    let x0 = min(function (r) { return r.x; }), x1 = max(function (r) { return r.x + r.w; });
    const cw = crop.clientWidth, ch = crop.clientHeight, want = Math.max(0.6, x1 - x0 + 0.03), mid = (x0 + x1) / 2;
    x0 = Math.max(0, Math.min(1 - want, mid - want / 2));
    const k = cw / want, ih = (k * page.height) / page.width, hh = (y1 - y0) * ih;
    const top = hh < ch ? y0 * ih - (ch - hh) / 2 : y0 * ih - 3;
    img.style.width = k + "px"; img.style.left = -x0 * k + "px"; img.style.top = -top + "px";
    rects.forEach(function (r) {
      const b = h("i", "scene-hl");
      b.style.left = (r.x - x0) * k + "px"; b.style.top = r.y * ih - top + "px"; b.style.width = r.w * k + "px"; b.style.height = r.h * ih + "px";
      crop.appendChild(b);
    });
  }

  /* Ink line from the report's sentence to the measured point on the map. */
  function connect(wrap, slip, root, key) {
    const old = wrap.querySelector(".slip-link"); if (old) old.remove();
    const dot = key && Array.from(root.querySelectorAll("circle[data-key], [data-key] circle")).find(function (c) {
      const o = c.closest("[data-key]"); return o && o.getAttribute("data-key") === key;
    });
    if (!dot) return;
    const w = wrap.getBoundingClientRect(), a = slip.getBoundingClientRect(), d = dot.getBoundingClientRect();
    const x = d.left + d.width / 2 - w.left, y = d.top - w.top - 1, y0 = a.bottom - w.top;
    if (y <= y0 + 4) return;
    const svg = s("svg", { class: "slip-link", width: w.width, height: w.height, "aria-hidden": "true" });
    svg.appendChild(s("line", { x1: x, y1: y0, x2: x, y2: y, stroke: INK, "stroke-width": 2, "stroke-dasharray": "5 4" }));
    wrap.appendChild(svg);
  }

  /* Start scene: 1 the sentence, 2 the map, 3 the question. Everything comes from the recording. */
  function startScene(root, evt, pageUrl) {
    const d = evt.data, ev = evt.evidence || {}, ms = d.map_shapes;
    const c = (d.claims || []).find(function (x) {
      return x.operator === "none_within" && x.quote_verified && x.measurements && x.measurements.length && ev.claim_rects && (ev.claim_rects[x.claim_id] || []).length;
    });
    if (!c || !ms || !ms.site_point) return null;
    const rects = ev.claim_rects[c.claim_id], pg = ev.pages[String(c.matched_pdf_page)];
    const m0 = c.measurements[0], dist = m0.geodesic_km;
    clear(root); root.classList.add("scene");
    const mapEl = h("div", "scene-map"); root.appendChild(mapEl);
    const slip = h("div", "scene-slip");
    slip.appendChild(h("div", "scene-tag", "What the report says, page " + c.matched_pdf_page));
    const crop = h("div", "scene-crop"); slip.appendChild(crop);
    const img = document.createElement("img"); img.alt = c.exact_quote; img.src = pageUrl; crop.appendChild(img);
    const y0 = Math.min.apply(null, rects.map(function (r) { return r.y; })), y1 = Math.max.apply(null, rects.map(function (r) { return r.y + r.h; }));
    const x0 = Math.min.apply(null, rects.map(function (r) { return r.x; })), x1 = Math.max.apply(null, rects.map(function (r) { return r.x + r.w; }));
    rects.forEach(function (r, i) {
      const b = h("i", "scene-hl"); crop.appendChild(b); b._r = r; b.style.animationDelay = 500 + i * 520 + "ms";
    });
    root.appendChild(slip);
    const found = h("div", "scene-found");
    found.appendChild(h("div", "scene-tag is-blue", "What the map shows"));
    found.appendChild(h("p", "scene-big", m0.feature_matched_name + ", " + km(dist, ms.is_approximate_site) + " away."));
    const miss = (d.nearby_water || []).filter(function (w) { return !w.mentioned; });
    if (miss.length) found.appendChild(h("p", "scene-small", miss.length === 1 ? "1 water body nearby is not mentioned either." : miss.length + " water bodies nearby are not mentioned either."));
    root.appendChild(found);
    const steps = h("div", "scene-steps");
    ["Gemini reads it", "The map checks it", "You ask about it"].forEach(function (t, i) { const b = h("span", "", i + 1 + " " + t); steps.appendChild(b); });
    root.appendChild(steps);
    const ask = h("div", "scene-ask");
    ask.appendChild(h("div", "scene-tag is-ink", "What you can ask"));
    ask.appendChild(h("p", "", "“Page " + c.matched_pdf_page + " says none within " + c.claimed_distance_km + " km. Why is " + m0.feature_matched_name + " not mentioned?”"));
    root.appendChild(ask);

    function layout() {
      const pad = 0.02, cw = crop.clientWidth, k = cw / (x1 - x0 + pad * 2), ih = (k * pg.height) / pg.width;
      img.style.width = k + "px"; img.style.left = -(x0 - pad) * k + "px";
      const top = (y0 - 0.003) * ih; img.style.top = -top + "px"; crop.style.height = (y1 - y0 + 0.006) * ih + "px";
      crop.querySelectorAll(".scene-hl").forEach(function (b) {
        const r = b._r;
        b.style.left = (r.x - x0 + pad) * k + "px"; b.style.top = r.y * ih - top + "px"; b.style.width = r.w * k + "px"; b.style.height = r.h * ih + "px";
      });
      const narrow = root.clientWidth < 560;
      renderMap(mapEl, ms, { quiet: true, inset: { l: 20, r: 20, t: slip.offsetHeight + (narrow ? 18 : 34), b: narrow ? 176 : 158 }, maxLabels: narrow ? 3 : 5,
        priority: function (x) { return x.kind === "protected_area" && x.distance_km === ms.shapes[0].distance_km ? 0 : x.kind === "water" ? 1 : 2; } });
    }
    let timer = null;
    function go(n) {
      root.setAttribute("data-step", String(n));
      steps.childNodes.forEach(function (b, i) { b.className = i + 1 === n ? "is-on" : ""; });
      if (n === 2) { mapEl.classList.remove("mv-play"); void mapEl.offsetWidth; mapEl.classList.add("mv-play"); }
    }
    layout();
    let t = null;
    new ResizeObserver(function () { clearTimeout(t); t = setTimeout(function () { if (root.clientWidth) layout(); }, 120); }).observe(root);
    if (still()) { go(3); return { stop: function () {} }; }
    const wait = [0, 3600, 4800, 4600]; let n = 1;
    (function loop() { go(n); timer = setTimeout(function () { n = (n % 3) + 1; loop(); }, wait[n]); })();
    return { stop: function () { clearTimeout(timer); } };
  }
  window.JSSMap = { renderMap: renderMap, highlight: highlight, startScene: startScene, pageCrop: pageCrop, connect: connect };
})();
