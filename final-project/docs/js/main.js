// How Movies Imagine AI: the page's only script.
// It plays the word cloud, and adds pointing, finding and picking to the
// drawn pieces. Without it the page still reads in full.
(function () {
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ---------- shared tag (pink paper label) ----------
  function showTag(stage, tag, title, line, x, y) {
    tag.replaceChildren();
    var b = document.createElement("b"); b.textContent = title; tag.appendChild(b);
    var s = document.createElement("span"); s.textContent = line; tag.appendChild(s);
    tag.hidden = false;
    var w = stage.clientWidth, tw = tag.offsetWidth, th = tag.offsetHeight;
    tag.style.left = Math.min(Math.max(0, x + 14), w - tw) + "px";
    tag.style.top = (y - th - 12 < 0 ? y + 14 : y - th - 12) + "px";
  }
  function centerIn(el, stage) {
    var r = el.getBoundingClientRect(), s = stage.getBoundingClientRect();
    return [r.left - s.left + r.width / 2, r.top - s.top + r.height / 2];
  }

  // ---------- piece 1: the word cloud, one five-year span every second ----------
  var CLOUD = window.CLOUD || [];
  var cloud = document.getElementById("cloud");
  if (cloud && CLOUD.length) {
    var stageC = cloud.querySelector(".cloud-stage");
    var yearEl = cloud.querySelector(".cloud-year");
    var metaEl = cloud.querySelector(".cloud-meta");
    var playBtn = cloud.querySelector('[data-act="play"]');
    var scrub = cloud.querySelector(".scrub");
    var ctx = document.createElement("canvas").getContext("2d");
    var spans = {};           // word -> {el, x, y}
    var idx = 0, playing = !reduce, inView = false, timer = null;
    var STEP_MS = 1500;
    var KIND = { b: "#ffffff", s: "#d7a6e5" };   // body words white, software or mind words lilac, on the ink panel

    function hash(s) { var h = 0; for (var i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) | 0; return Math.abs(h); }
    function hits(a, list) {
      for (var i = 0; i < list.length; i++) {
        var b = list[i];
        if (a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y) return true;
      }
      return false;
    }

    function render() {
      var fr = CLOUD[idx];
      yearEl.textContent = fr.a + "–" + fr.b;
      metaEl.textContent = fr.n ? fr.n + (fr.n === 1 ? " film" : " films") + " released in these years" : "No films released in these years";
      scrub.value = idx;
      var W = stageC.clientWidth, H = stageC.clientHeight, cx = W / 2, cy = H / 2;
      var k = Math.min(1, W / 1100);
      var placed = [], seen = {};
      fr.w.forEach(function (pair) {
        var word = pair[0], share = pair[1], kind = pair[2];
        // steeper than area: the most used words stand well apart from the rest
        var size = Math.max(11, (12 + 150 * Math.pow(share, 0.8)) * k);
        var weight = share >= 0.25 ? 500 : 400;
        var alpha = 0.32 + 0.68 * Math.min(1, Math.sqrt(share / 0.4));
        ctx.font = weight + " " + size + 'px "Stack Sans Headline", system-ui, sans-serif';
        var bw = ctx.measureText(word).width + 10, bh = size * 1.02 + 4;
        var prev = spans[word];
        var spot = null;
        function box(x, y) { return { x: x - bw / 2, y: y - bh / 2, w: bw, h: bh }; }
        function fits(b) { return b.x >= 4 && b.y >= 4 && b.x + b.w <= W - 4 && b.y + b.h <= H - 4 && !hits(b, placed); }
        if (prev && fits(box(prev.x, prev.y))) spot = [prev.x, prev.y];
        var t0 = (hash(word) % 628) / 100;
        for (var t = 0; !spot && t < 900; t += 0.3) {
          var r = 2.2 * t, x = cx + r * Math.cos(t + t0) * 1.7, y = cy + r * Math.sin(t + t0);
          if (fits(box(x, y))) spot = [x, y];
        }
        if (!spot) return;
        placed.push(box(spot[0], spot[1]));
        seen[word] = true;
        var s = prev;
        if (!s) {
          var el = document.createElement("span");
          el.className = "cw";
          el.textContent = word;
          el.style.opacity = "0";
          el.style.transform = "translate(" + spot[0] + "px," + spot[1] + "px) translate(-50%,-50%)";
          el.style.fontSize = size + "px";
          stageC.appendChild(el);
          s = spans[word] = { el: el };
          void el.offsetWidth;
        }
        s.x = spot[0]; s.y = spot[1];
        s.el.style.transform = "translate(" + spot[0] + "px," + spot[1] + "px) translate(-50%,-50%)";
        s.el.style.fontSize = size + "px";
        s.el.style.fontWeight = weight;
        s.el.style.color = KIND[kind] || "";
        s.el.style.opacity = alpha.toFixed(2);
        s.el.title = word + ": " + Math.round(share * 100) + "% of these films";
      });
      Object.keys(spans).forEach(function (word) {
        if (seen[word]) return;
        var el = spans[word].el;
        delete spans[word];
        el.style.opacity = "0";
        setTimeout(function () { el.remove(); }, reduce ? 0 : 450);
      });
      var empty = stageC.querySelector(".cloud-empty");
      if (!fr.n && !empty) {
        empty = document.createElement("p"); empty.className = "cloud-empty"; empty.textContent = "No films in this set were released in these years"; stageC.appendChild(empty);
      } else if (fr.n && empty) empty.remove();
    }

    function go(i) { idx = (i + CLOUD.length) % CLOUD.length; render(); }
    function schedule() {
      clearInterval(timer); timer = null;
      if (playing && inView) timer = setInterval(function () { go(idx + 1); }, STEP_MS);
    }
    function setPlaying(p) {
      playing = p;
      playBtn.textContent = p ? "Pause" : "Play";
      playBtn.setAttribute("aria-label", p ? "Pause" : "Play");
      schedule();
    }
    cloud.querySelector('[data-act="back"]').addEventListener("click", function () { go(idx - 1); schedule(); });
    cloud.querySelector('[data-act="fwd"]').addEventListener("click", function () { go(idx + 1); schedule(); });
    playBtn.addEventListener("click", function () { setPlaying(!playing); });
    scrub.addEventListener("input", function () { go(+scrub.value); schedule(); });
    if ("IntersectionObserver" in window) {
      new IntersectionObserver(function (es) { inView = es[0].isIntersecting; schedule(); }, { threshold: 0.25 }).observe(cloud);
    } else { inView = true; }
    var rt; window.addEventListener("resize", function () { clearTimeout(rt); rt = setTimeout(render, 150); });
    setPlaying(playing);
    (document.fonts && document.fonts.ready ? document.fonts.ready : Promise.resolve()).then(render);
  }

  // ---------- piece 2: body or software ----------
  var FILMS = window.FILMS || [];
  var byId = {};
  FILMS.forEach(function (f) { byId[f.i] = f; });
  var FORM = { b: "AI with a body", s: "AI as software", x: "AI as body and software" };
  var stage2 = document.getElementById("bodies-stage");
  if (stage2) {
    var svg = stage2.querySelector("svg");
    var tag2 = stage2.querySelector(".tag");
    var found = null;
    function point(el) {
      var f = byId[el.getAttribute("data-i")];
      if (!f) return;
      var p = centerIn(el, stage2);
      showTag(stage2, tag2, f.t, f.y + " · " + FORM[f.f], p[0], p[1]);
    }
    svg.addEventListener("pointerover", function (e) { var el = e.target.closest("[data-i]"); if (el) point(el); });
    svg.addEventListener("pointerleave", function () { if (found) point(found); else tag2.hidden = true; });

    var form = document.getElementById("find");
    var input = document.getElementById("find-input");
    var status = form.querySelector(".find-status");
    form.addEventListener("submit", function (e) {
      e.preventDefault();
      var q = input.value.trim().toLowerCase();
      if (found) { found.classList.remove("is-found"); found = null; }
      tag2.hidden = true;
      if (q.length < 2) { status.textContent = "Type at least two letters."; return; }
      var list = FILMS.filter(function (f) { return f.t.toLowerCase().indexOf(q) >= 0; });
      list.sort(function (a, b) { return (b.t.toLowerCase() === q) - (a.t.toLowerCase() === q) || a.y - b.y; });
      if (!list.length) { status.textContent = "No film in this set matches “" + input.value.trim() + "”."; return; }
      var el = svg.querySelector('[data-i="' + list[0].i + '"]');
      if (!el) return;
      found = el;
      el.classList.add("is-found");
      el.parentNode.appendChild(el);
      var p = centerIn(el, stage2);
      var sc = stage2.parentNode;
      if (sc.scrollWidth > sc.clientWidth) sc.scrollLeft = Math.max(0, p[0] - sc.clientWidth / 2);
      point(el);
      status.textContent = list.length > 1 ? "Showing " + list[0].t + " (" + list[0].y + "), 1 of " + list.length + " matches." : "";
    });
  }

  // ---------- piece 4: story types over time, one small chart each ----------
  var MULT = window.MULT || [];
  Array.prototype.slice.call(document.querySelectorAll(".mpanel")).forEach(function (panel) {
    var t = +panel.getAttribute("data-t");
    var stage = panel.querySelector(".mstage"), svgM = stage.querySelector("svg"), tagM = stage.querySelector(".tag");
    var guideM = document.createElement("div"); guideM.className = "guide"; guideM.hidden = true; stage.appendChild(guideM);
    var name = panel.querySelector(".mname").textContent;
    svgM.addEventListener("pointermove", function (e) {
      if (!MULT.length) return;
      var r = svgM.getBoundingClientRect(), vb = svgM.viewBox.baseVal;
      var vx = (e.clientX - r.left) / r.width * vb.width;
      var span = MULT[MULT.length - 1].y - MULT[0].y;
      var k = Math.max(0, Math.min(MULT.length - 1, Math.round((vx - 4) / (vb.width - 8) * span)));
      var row = MULT[k];
      var gx = (4 + k / span * (vb.width - 8)) / vb.width * r.width;
      guideM.hidden = false; guideM.style.left = gx + "px"; guideM.style.height = r.height * (vb.height - 18) / vb.height + "px";
      showTag(stage, tagM, name, row.y + " · " + Math.round(row.v[t] * 100) + "% of the average plot (films " + row.a + " to " + row.b + ", " + row.n + " films)", gx, e.clientY - r.top);
    });
    svgM.addEventListener("pointerleave", function () { tagM.hidden = true; guideM.hidden = true; });
  });

  // ---------- piece 3: the two topic maps ----------
  var TOPICS = window.TOPICS || [], POINTS = window.POINTS || [], OVERALL = window.OVERALL || [];
  var section3 = document.getElementById("topics");
  if (section3 && TOPICS.length) {
    var sel = null, per = "";
    var dots = Array.prototype.slice.call(section3.querySelectorAll(".dots circle"));
    var circles = Array.prototype.slice.call(section3.querySelectorAll(".topic"));
    var keys = Array.prototype.slice.call(section3.querySelectorAll(".tkey"));
    var nums = Array.prototype.slice.call(section3.querySelectorAll(".tnum"));
    var list = section3.querySelector(".terms-list");
    var title = section3.querySelector(".terms-title");

    function bars() {
      // the words alone, in order: most telling first
      list.replaceChildren();
      var rows = sel === null ? OVERALL : TOPICS[sel].words;
      rows.forEach(function (r) {
        var li = document.createElement("li");
        li.textContent = r[0];
        list.appendChild(li);
      });
      list.style.setProperty("--tc", sel === null ? "#151515" : TOPICS[sel].color);
      title.textContent = sel === null ? "Most common words, all story types" : "Most telling words, " + TOPICS[sel].name;
    }
    function apply() {
      var lit = [];
      dots.forEach(function (d) {
        var off = (sel !== null && +d.getAttribute("data-t") !== sel) || (per && d.getAttribute("data-p") !== per);
        d.classList.toggle("is-dim", off);
        if (!off) lit.push(d);
      });
      if (lit.length < dots.length) lit.forEach(function (d) { d.parentNode.appendChild(d); });
      circles.forEach(function (c) {
        var t = +c.getAttribute("data-t");
        c.classList.toggle("is-sel", sel === t);
        c.classList.toggle("is-dim", sel !== null && sel !== t);
        if (sel === t) c.parentNode.appendChild(c);
      });
      nums.forEach(function (n) { n.classList.toggle("is-dim", sel !== null && sel !== +n.getAttribute("data-t")); });
      keys.forEach(function (k) { k.setAttribute("aria-pressed", sel === +k.getAttribute("data-t") ? "true" : "false"); });
      bars();
    }
    function pick(t) { sel = sel === t ? null : t; apply(); }
    keys.forEach(function (k) { k.addEventListener("click", function () { pick(+k.getAttribute("data-t")); }); });
    circles.forEach(function (c) {
      c.addEventListener("click", function () { pick(+c.getAttribute("data-t")); });
      c.addEventListener("keydown", function (e) { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); pick(+c.getAttribute("data-t")); } });
    });

    var stageT = document.getElementById("tsne-stage");
    var tagT = stageT.querySelector(".tag");
    stageT.querySelector(".dots").addEventListener("pointerover", function (e) {
      var d = e.target.closest("circle");
      if (!d || d.classList.contains("is-dim")) return;
      var p = POINTS[+d.getAttribute("data-k")];
      if (!p) return;
      var xy = centerIn(d, stageT);
      showTag(stageT, tagT, p.t, (p.y || "no year") + " · " + p.m + " · " + TOPICS[p.d].name, xy[0], xy[1]);
    });
    stageT.addEventListener("pointerleave", function () { tagT.hidden = true; });


  }
})();
