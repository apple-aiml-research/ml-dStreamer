//
// For licensing see accompanying LICENSE file.
// Copyright (C) 2026 Apple Inc. All Rights Reserved.
//

"use strict";

const $ = (s, r = document) => r.querySelector(s);
const SVGNS = "http://www.w3.org/2000/svg";
const C = { ar: "#8b949e", sd: "#f85149", frozen: "#58a6ff", online: "#3fb950", fg: "#e6edf3" };
const clamp = (v, a, b) => Math.max(a, Math.min(b, v));

function svgEl(tag, attrs = {}, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

function interp(pts, x) {
  if (!pts.length || x < pts[0][0] || x > pts[pts.length - 1][0]) return null;
  let lo = 0, hi = pts.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (pts[m][0] <= x) lo = m; else hi = m; }
  const [x0, y0] = pts[lo], [x1, y1] = pts[hi];
  return x1 === x0 ? y0 : y0 + (y1 - y0) * (x - x0) / (x1 - x0);
}

// ---- a cursor shared by several charts, with play/pause --------------------------------
class Cursor {
  constructor(xMax, duration = 7000) {
    this.x = 0; this.xMax = xMax; this.duration = duration; this.subs = []; this.raf = null;
  }
  on(fn) { this.subs.push(fn); fn(this.x); }
  set(x) { this.x = clamp(x, 0, this.xMax); this.subs.forEach(f => f(this.x)); }
  play(btn) {
    if (this.raf) return this.pause(btn);
    if (this.x >= this.xMax) this.set(0);
    const start = performance.now() - (this.x / this.xMax) * this.duration;
    const tick = now => {
      const x = ((now - start) / this.duration) * this.xMax;
      this.set(x);
      if (x < this.xMax) this.raf = requestAnimationFrame(tick); else this.pause(btn);
    };
    this.raf = requestAnimationFrame(tick);
    if (btn) btn.textContent = "Pause";
  }
  pause(btn) {
    cancelAnimationFrame(this.raf); this.raf = null;
    if (btn) btn.textContent = this.x >= this.xMax ? "Replay" : "Play";
  }
}

// ---- line chart: the full curve faint, the part up to the cursor drawn solid -----------
let clipId = 0;
class LineChart {
  constructor(el, o) {
    this.el = el; this.o = Object.assign({ height: 240, yFmt: v => v.toFixed(2), xFmt: v => Math.round(v),
      xLabel: "", yLabel: "", hlines: [] }, o);
    this.build();
  }
  build() {
    const o = this.o, W = 640, H = o.height, m = { l: 48, r: 14, t: 10, b: 36 };
    this.m = m; this.W = W; this.H = H;
    this.el.innerHTML = "";
    const svg = this.svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}` }, this.el);
    const xs = this.xs = v => m.l + (v - o.xMin) / (o.xMax - o.xMin) * (W - m.l - m.r);
    const ys = this.ys = v => H - m.b - (v - o.yMin) / (o.yMax - o.yMin) * (H - m.t - m.b);
    const g = svgEl("g", { class: "axis" }, svg);
    for (let i = 0; i <= 4; i++) {
      const v = o.yMin + (o.yMax - o.yMin) * i / 4, y = ys(v);
      svgEl("line", { x1: m.l, x2: W - m.r, y1: y, y2: y, "stroke-opacity": i ? 0.5 : 1 }, g);
      svgEl("text", { x: m.l - 6, y: y + 4, "text-anchor": "end" }, g).textContent = o.yFmt(v);
    }
    for (let i = 0; i <= 5; i++) {
      const v = o.xMin + (o.xMax - o.xMin) * i / 5;
      svgEl("text", { x: xs(v), y: H - m.b + 16, "text-anchor": "middle" }, g).textContent = o.xFmt(v);
    }
    svgEl("text", { class: "label", x: (m.l + W - m.r) / 2, y: H - 4, "text-anchor": "middle" }, svg).textContent = o.xLabel;
    for (const h of o.hlines) {
      svgEl("line", { x1: m.l, x2: W - m.r, y1: ys(h.y), y2: ys(h.y), stroke: h.color, "stroke-dasharray": "5 4", "stroke-opacity": 0.7 }, svg);
      svgEl("text", { x: W - m.r - 4, y: ys(h.y) - 5, "text-anchor": "end", fill: h.color, "font-size": 11 }, svg).textContent = h.label;
    }
    const id = `clip${clipId++}`;
    const clip = svgEl("clipPath", { id }, svgEl("defs", {}, svg));
    this.clipRect = svgEl("rect", { x: 0, y: 0, width: m.l, height: H }, clip);
    this.dots = [];
    for (const s of o.series) {
      const d = s.pts.map((p, i) => `${i ? "L" : "M"}${xs(p[0]).toFixed(1)},${ys(clamp(p[1], o.yMin, o.yMax)).toFixed(1)}`).join("");
      const style = { d, fill: "none", stroke: s.color, "stroke-width": s.width || 2.2, "stroke-linejoin": "round",
        "stroke-dasharray": s.dash || "none" };
      svgEl("path", Object.assign({}, style, { class: "ghost" }), svg);
      svgEl("path", Object.assign({}, style, { "clip-path": `url(#${id})` }), svg);
      this.dots.push(svgEl("circle", { r: 4, fill: s.color, stroke: "#0d1117", "stroke-width": 1.5, visibility: "hidden" }, svg));
    }
    this.cline = svgEl("line", { class: "cursor", y1: m.t, y2: H - m.b }, svg);
    const hit = svgEl("rect", { x: m.l, y: 0, width: W - m.l - m.r, height: H, fill: "transparent", style: "cursor: ew-resize" }, svg);
    const toX = ev => {
      const pt = svg.createSVGPoint(); pt.x = ev.clientX; pt.y = ev.clientY;
      const p = pt.matrixTransform(svg.getScreenCTM().inverse());
      return o.xMin + (p.x - m.l) / (W - m.l - m.r) * (o.xMax - o.xMin);
    };
    let down = false;
    hit.addEventListener("pointerdown", ev => { down = true; hit.setPointerCapture(ev.pointerId); o.onDrag && o.onDrag(toX(ev)); });
    hit.addEventListener("pointermove", ev => { if (down && o.onDrag) o.onDrag(toX(ev)); });
    hit.addEventListener("pointerup", () => { down = false; });
  }
  setCursor(x) {
    const o = this.o, cx = this.xs(clamp(x, o.xMin, o.xMax));
    this.clipRect.setAttribute("width", cx);
    this.cline.setAttribute("x1", cx); this.cline.setAttribute("x2", cx);
    o.series.forEach((s, i) => {
      const y = interp(s.pts, x), d = this.dots[i];
      if (y === null) { d.setAttribute("visibility", "hidden"); return; }
      d.setAttribute("visibility", "visible");
      d.setAttribute("cx", cx); d.setAttribute("cy", this.ys(clamp(y, o.yMin, o.yMax)));
    });
  }
}

function autoplayWhenVisible(el, fn) {
  const io = new IntersectionObserver(es => {
    if (es.some(e => e.isIntersecting)) { io.disconnect(); fn(); }
  }, { threshold: 0.45 });
  io.observe(el);
}

function readout(el, cells) {
  el.innerHTML = cells.map(([v, l, c]) => `<div><b style="color:${c || C.fg}">${v}</b><span>${l}</span></div>`).join("");
}

// ---- hero: count-up numbers, reveal on scroll ------------------------------------------
function hero() {
  document.querySelectorAll("[data-count]").forEach(el => {
    const to = +el.dataset.count, suf = el.dataset.suffix, dec = to % 1 ? 2 : 0, t0 = performance.now();
    const tick = now => {
      const k = clamp((now - t0) / 1400, 0, 1), e = 1 - Math.pow(1 - k, 3);
      el.textContent = (to * e).toFixed(to < 10 && to % 1 ? (to < 3 ? 2 : 1) : dec) + suf;
      if (k < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  });
  const io = new IntersectionObserver(es => es.forEach(e => e.isIntersecting && e.target.classList.add("in")), { threshold: 0.08 });
  document.querySelectorAll(".reveal").forEach(e => io.observe(e));
}

// ---- method 1: the joint-marginal gap, as two slot-machine reels -------------------
function gap() {
  const W1 = ["San", "New"], W2 = ["Francisco", "York"];
  const MODES = { tw: 0.5, rl: 0.92 };              // P(San) = P(Francisco) for the drafter
  let mode = "tw", n = 0, ok = 0, busy = false;
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const pick = p => Math.random() < p ? 0 : 1;
  async function spin(el, words, final, ms) {
    el.className = "reel spin";
    const t0 = performance.now(); let k = 0;
    while (performance.now() - t0 < ms) { el.textContent = words[k++ % 2]; await sleep(55); }
    el.textContent = words[final]; el.className = "reel";
  }
  function stats() {}
  async function once(fast) {
    const c = MODES[mode];
    const t1 = pick(0.5), d1 = pick(c), d2 = pick(c);
    $("#vT").textContent = ""; $("#vD").textContent = ""; $("#vD").className = "verdict";
    const ms = fast ? 140 : 700;
    // target: second word chosen after seeing the first
    await spin($("#rT1"), W1, t1, ms);
    await spin($("#rT2"), W2, t1, ms * 0.7);
    $("#rT1").className = $("#rT2").className = "reel ok"; $("#vT").textContent = "always a real city"; $("#vT").className = "verdict acc";
    // drafter: both reels at once, independently
    await Promise.all([spin($("#rD1"), W1, d1, ms), spin($("#rD2"), W2, d2, ms * 1.15)]);
    const good = d1 === d2;
    $("#rD1").className = "reel ok"; $("#rD2").className = good ? "reel ok" : "reel bad";
    $("#vD").textContent = good ? "✓ accepted" : `✗ “${W1[d1]} ${W2[d2]}” rejected at word 2`;
    $("#vD").className = "verdict " + (good ? "acc" : "rej");
    n++; ok += good;
    $("#gapDrafts").insertAdjacentHTML("beforeend", `<span class="tok ${good ? "acc" : "rej"}">${W1[d1]} ${W2[d2]}</span>`);
    stats();
  }
  const run = async k => { if (busy) return; busy = true; for (let i = 0; i < k; i++) await once(k > 1); busy = false; };
  const clear = () => { if (busy) return; n = ok = 0; $("#gapDrafts").innerHTML = ""; ["#rD1", "#rD2"].forEach(s => { $(s).textContent = "?"; $(s).className = "reel"; });
    $("#vD").textContent = ""; stats(); };
  document.querySelectorAll("#gapMode button").forEach(b => b.addEventListener("click", () => {
    if (busy) return; mode = b.dataset.m; document.querySelectorAll("#gapMode button").forEach(x => x.classList.toggle("on", x === b)); clear(); }));
  const mark = b => ["#gapOnce", "#gapMany"].forEach(id => $(id).classList.toggle("primary", $(id) === b));
  $("#gapOnce").addEventListener("click", () => { if (!busy) { mark($("#gapOnce")); run(1); } });
  $("#gapMany").addEventListener("click", () => { if (!busy) { mark($("#gapMany")); run(20); } });
  $("#gapClear").addEventListener("click", clear);
  stats();
  autoplayWhenVisible($("#gapDrafts"), () => run(3));
}

// ---- method 2: more diffusion passes vs one distilled pass --------------------------
function diffusionSteps() {
  const T = ["San", "Francisco", ",", "California"];
  const MODES = {
    ce:      { passes: [["San", "York", ",", "USA"]], acc: 2.2, label: "1 pass, token-wise" },
    multi:   { passes: [["San", null, ",", null], ["San", "Francisco", ",", null], ["San", "Francisco", ",", "California"]], acc: 3.1 },
    distill: { passes: [["San", "Francisco", ",", "California"]], acc: 2.9 },
  };
  const VERIFY = 1, DRAFT = 0.35;                              // cost of one pass, in target forwards
  let mode = "distill", timers = [];
  const btns = [...document.querySelectorAll("#dfMode button")];
  const viz = $("#dfViz");
  const row = (toks, judged) => `<div class="path" style="grid-template-columns:74px repeat(4,1fr)">${toks.map((t, k) => {
    if (t === null) return `<div class="tok">[mask]</div>`;
    let cls = "tok";
    if (judged) { const first = toks.findIndex((x, i) => x !== T[i]); cls += first === -1 || k < first ? " acc" : k === first ? " rej" : " after"; }
    return `<div class="${cls}">${t}</div>`; }).join("")}`.replace('<div class="path" style="grid-template-columns:74px repeat(4,1fr)">', `<div class="path" style="grid-template-columns:74px repeat(4,1fr)"><div class="tag">TAG</div>`) + `</div>`;
  const play = () => {
    timers.forEach(clearTimeout); timers = [];
    const m = MODES[mode], n = m.passes.length, time = VERIFY + n * DRAFT;
    viz.innerHTML = `<div class="paths" id="dfRows"></div>
      <div style="margin-top:12px;font-size:12px;color:var(--dim)">time per window</div>
      <div style="display:flex;gap:3px;height:22px;margin-top:4px" id="dfTime"></div>`;
    const rows = $("#dfRows"), tl = $("#dfTime");
    m.passes.forEach((toks, k) => timers.push(setTimeout(() => {
      rows.insertAdjacentHTML("beforeend", row(toks, k === n - 1).replace("TAG", `pass ${k + 1}`));
      tl.insertAdjacentHTML("beforeend", `<div style="flex:${DRAFT};background:#d29922;border-radius:4px" title="draft pass"></div>`);
      if (k === n - 1) timers.push(setTimeout(() => {
        tl.insertAdjacentHTML("beforeend", `<div style="flex:${VERIFY};background:${C.frozen};border-radius:4px;font-size:11px;color:#04122b;padding-left:6px;line-height:22px">verify</div>`);
        tl.insertAdjacentHTML("beforeend", `<div style="flex:${2.1 - time};"></div>`);
        const tput = (1 + m.acc) / time;
        readout($("#dfRead"), [[m.acc.toFixed(1), "tokens accepted per window"], [`${time.toFixed(2)}×`, "time per window (target passes)"],
          [`${tput.toFixed(2)}×`, "tokens per unit time vs. AR", mode === "distill" ? C.online : C.fg]]);
      }, 350));
    }, k * 650)));
  };
  btns.forEach(b => b.addEventListener("click", () => { mode = b.dataset.m; btns.forEach(x => x.classList.toggle("on", x === b)); play(); }));
  $("#dfPlay").addEventListener("click", play);
  autoplayWhenVisible(viz, play);
  play();
}

// ---- consistency distillation: early (more masked) learns from late (less masked) ---
function consistency() {
  const Y = ["San", "Francisco", ",", "California"];
  const LATE = [false, true, false, true], EARLY = [true, true, false, true];   // nested: late ⊂ early
  const CANDS = ["Francisco", "York", "Angeles"];
  const TEACH = [0.92, 0.03, 0.05], START = [0.40, 0.35, 0.25];
  const STEPS = [
    ["Corrupt", "Take a clean window from the training data and mask it twice. The <b>late</b> state hides a little; the <b>early</b> state hides more, including every token the late state hides. Same window, two points on the denoising path."],
    ["Predict", "The drafter fills in both states. In the late state it can see “San”, so it is confident about slot 2. In the early state “San” is hidden too, so it hedges between cities, the same uncertainty that produces “New Francisco” drafts."],
    ["Distill", "Train the early-state prediction to agree with the late-state prediction, which is held fixed (stop-gradient), plus a cross-entropy term toward the true tokens. The drafter learns to answer from little context as if it had seen more."],
    ["One pass", "At inference there is no denoising loop: from a fully masked window the drafter fills every slot in one pass, with the coherence it learned from the later states."],
  ];
  let step = 0, stu = START.slice(), raf, timers = [];
  const box = $("#cdViz");
  box.innerHTML = `<div class="steps" id="cdSteps">${STEPS.map((s, i) => `<button data-i="${i}">${i + 1} · ${s[0]}</button>`).join("")}
      <button id="cdAll" class="primary">Play all</button></div>
    <div class="explain" id="cdExplain"></div>
    <div id="cdBody" style="margin-top:14px"></div>`;
  const chips = (mask, revealCls, show) => `<div class="path" style="grid-template-columns:120px repeat(4,1fr)">TAG${Y.map((t, k) =>
      mask[k] ? `<div class="tok" style="${k === 1 && show ? "border-color:#d29922" : ""}">[mask]</div>` : `<div class="tok ${revealCls}">${t}</div>`).join("")}</div>`;
  const bars = (p, col) => CANDS.map((t, k) => `<div class="cand${k ? "" : " correct"}"><span class="mono">${t}</span>
      <div class="bar"><i style="width:${(p[k] * 100).toFixed(1)}%;background:${col}"></i></div><span class="p">${(p[k] * 100).toFixed(0)}%</span></div>`).join("");
  function render() {
    $("#cdExplain").innerHTML = STEPS[step][1];
    box.querySelectorAll("#cdSteps [data-i]").forEach(b => b.classList.toggle("done", +b.dataset.i <= step));
    const pred = step >= 1;
    let h = chips([false, false, false, false], "acc", false).replace("TAG", `<div class="tag">clean window</div>`);
    if (step <= 2) {
      h += chips(LATE, "acc", pred).replace("TAG", `<div class="tag" style="color:${C.frozen}">late state<br><span class="dim">less masked</span></div>`);
      h += chips(EARLY, "acc", pred).replace("TAG", `<div class="tag" style="color:${C.online}">early state<br><span class="dim">more masked</span></div>`);
    }
    let right = "";
    if (pred && step <= 2) right = `<div class="grid2" style="margin-top:14px">
        <div><div class="dim" style="font-size:13px;margin-bottom:4px">slot 2 from the late state <span style="color:${C.frozen}">(teacher, held fixed)</span></div>${bars(TEACH, C.frozen)}</div>
        <div><div class="dim" style="font-size:13px;margin-bottom:4px">slot 2 from the early state <span style="color:${C.online}">(student)</span></div>${bars(stu, C.online)}</div></div>
        ${step === 2 ? `<div class="note mono" style="margin-top:8px">loss = KL( f(early) ‖ sg[ f(late) ] ) + λ · CE( f(early), clean tokens )</div>` : ""}`;
    if (step === 3) {
      h += `<div class="path" style="grid-template-columns:120px repeat(4,1fr)"><div class="tag" style="color:${C.online}">inference<br><span class="dim">all masked</span></div>${Y.map(() => `<div class="tok">[mask]</div>`).join("")}</div>
        <div style="text-align:center;color:var(--dim);font-size:13px;margin:4px 0">↓ one drafting pass</div>
        <div class="path" style="grid-template-columns:120px repeat(4,1fr)"><div class="tag">draft</div>${Y.map(t => `<div class="tok acc">${t}</div>`).join("")}</div>`;
    }
    $("#cdBody").innerHTML = `<div class="paths">${h}</div>${right}`;
  }
  function distill(done) {
    cancelAnimationFrame(raf); const t0 = performance.now(), from = stu.slice();
    const tick = now => { const k = clamp((now - t0) / 1800, 0, 1), e = 1 - Math.pow(1 - k, 3);
      stu = from.map((v, i) => v + (TEACH[i] - v) * e); render(); if (k < 1) raf = requestAnimationFrame(tick); else if (done) done(); };
    raf = requestAnimationFrame(tick);
  }
  function go(i) {
    timers.forEach(clearTimeout); timers = []; cancelAnimationFrame(raf);
    if (i < 2) stu = START.slice();
    step = i; render();
    if (i === 2) distill();
  }
  box.querySelectorAll("#cdSteps [data-i]").forEach(b => b.addEventListener("click", () => go(+b.dataset.i)));
  const all = () => { go(0); timers.push(setTimeout(() => go(1), 1800)); timers.push(setTimeout(() => go(2), 3800));
    timers.push(setTimeout(() => go(3), 7200)); };
  box.querySelector("#cdAll").addEventListener("click", all);
  render();
  autoplayWhenVisible(box, all);
}

// ---- method 3: acceptance-aligned RL on the drafter, as a toy simulation ------------
function method() {
  const SLOTS = [[" San", " New", " Los"], [" Francisco", " York", " Angeles"], [",", ".", " and"], [" California", " USA", " where"]];
  // the frozen target's conditional probabilities, which depend on the drafted prefix
  const P1 = [0.86, 0.06, 0.08];
  const P2 = [[0.95, 0.01, 0.04], [0.01, 0.97, 0.02], [0.02, 0.01, 0.97]];        // given slot-1 word
  const coherent = (a) => a[0] === a[1];
  const P3 = a => coherent(a) ? [0.8, 0.15, 0.05] : [0.4, 0.35, 0.25];
  const P4 = a => a[1] === 0 ? [0.9, 0.07, 0.03] : a[1] === 1 ? [0.05, 0.8, 0.15] : [0.85, 0.1, 0.05];
  const cond = (a, i) => i === 0 ? P1 : i === 1 ? P2[a[0]] : i === 2 ? P3(a) : P4(a);
  const argmax = v => v.indexOf(Math.max(...v));
  const INIT = [[0.6, 0.2, 0.0], [0.4, 0.3, 0.0], [0.5, 0.0, -0.4], [0.2, 0.2, -0.4]];
  const N_PATHS = 8, LR = 0.45, GAMMA = 0.9, STEPS = 40;
  let rng, logits, paths, acc, rew, adv, stage, hist, obs, snaps, view = null, busy = false;

  const mulberry = a => () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  const softmax = l => { const m = Math.max(...l), e = l.map(v => Math.exp(v - m)), s = e.reduce((a, b) => a + b); return e.map(v => v / s); };
  const probs = () => logits.map(softmax);
  const accepted = a => { let n = 0; while (n < 4 && a[n] === argmax(cond(a, n))) n++; return n; };
  const expAccepted = () => {                                // exact, over all 81 drafts
    const p = probs(); let tot = 0;
    for (let i = 0; i < 81; i++) { const a = [i % 3, (i / 3 | 0) % 3, (i / 9 | 0) % 3, (i / 27 | 0) % 3];
      tot += a.reduce((pr, t, k) => pr * p[k][t], 1) * accepted(a); }
    return tot;
  };
  const w = () => +$("#simW").value;

  function reset() { rng = mulberry(11); logits = INIT.map(r => r.slice()); paths = null; stage = -1; view = null;
    hist = [[0, expAccepted()]]; obs = [[0, expAccepted()]]; snaps = [logits.map(r => r.slice())]; render(); chart(); }
  function draft() {
    const p = probs();
    paths = [p.map(argmax)];
    for (let i = 1; i < N_PATHS; i++) paths.push(p.map(s => { let u = rng(), k = 0; while (k < s.length - 1 && (u -= s[k]) > 0) k++; return k; }));
    acc = rew = adv = null; stage = 0;
  }
  function verify() { acc = paths.map(accepted); stage = 1; }
  function score() {
    rew = paths.map((a, i) => {
      let hard = 0; for (let k = 0; k < acc[i]; k++) hard += GAMMA ** k;
      const soft = a.reduce((s, t, k) => s + Math.log(cond(a, k)[t]), 0) / 4;
      return w() * hard + (1 - w()) * soft;
    });
    const mu = rew.reduce((a, b) => a + b) / rew.length;
    const sd = Math.sqrt(rew.reduce((a, b) => a + (b - mu) ** 2, 0) / rew.length) + 1e-6;
    adv = rew.map(r => (r - mu) / sd); stage = 2;
  }
  function update() {
    const p = probs();
    paths.forEach((a, i) => a.forEach((t, k) => {
      for (let j = 0; j < 3; j++) logits[k][j] += LR / N_PATHS * adv[i] * ((j === t) - p[k][j]);
    }));
    // what a training log records: mean accepted tokens of this step's sampled drafts, lightly smoothed
    const m = acc.slice(1).reduce((a, b) => a + b, 0) / (acc.length - 1);
    obs.push([obs.length, 0.55 * obs[obs.length - 1][1] + 0.45 * m]);
    hist.push([hist.length, expAccepted()]); snaps.push(logits.map(r => r.slice())); view = null; stage = 3;
  }
  const RUN = [draft, verify, score, update];
  const EXPLAIN = [
    "<b>Sample paths.</b> One drafter pass gives probabilities for every slot. The top row is the greedy draft; the others are sampled from the same probabilities, so no extra passes are needed. Notice the mixed-up drafts like “New Francisco”.",
    "<b>Verify.</b> The frozen large model checks each draft left to right, judging every token given the drafted tokens before it. A draft counts only up to its first rejected token; everything after is thrown away.",
    "<b>Reward.</b> Each draft earns reward for the tokens accepted in a row (earlier ones count more) and for how likely the model finds its tokens. Rewards are compared within the group: the bar shows how far each draft is above or below average.",
    "<b>Update.</b> Above-average drafts become more likely, below-average ones less likely. Only the drafter changes. Watch the slots commit to one coherent answer, “San Francisco, California”, and the expected accepted tokens climb.",
  ];
  function render() {
    $("#simTarget").textContent = '" San Francisco, California"';
    $("#simExplain").innerHTML = stage < 0 ? "Press <b>1 · Sample paths</b> and step through, or press <b>Train ×40</b>." : EXPLAIN[stage];
    document.querySelectorAll("#simSteps [data-step]").forEach(b => b.classList.toggle("done", +b.dataset.step <= stage));
    const rows = [];
    for (let i = 0; i < N_PATHS; i++) {
      const pth = paths && paths[i];
      const chips = SLOTS.map((s, k) => {
        if (!pth) return `<div class="tok"> </div>`;
        let cls = "tok";
        if (stage >= 1) cls += k < acc[i] ? " acc" : k === acc[i] ? " rej" : " after";
        return `<div class="${cls}">${s[pth[k]]}</div>`;
      }).join("");
      let right = `<div class="rw"></div>`;
      if (stage >= 2) {
        const a = clamp(adv[i] / 2.2, -1, 1), col = a >= 0 ? C.online : C.sd;
        const st = a >= 0 ? `left:50%;width:${a * 50}%` : `left:${50 + a * 50}%;width:${-a * 50}%`;
        right = `<div><div class="bar"><i style="${st};background:${col}"></i></div><div class="rw">r ${rew[i].toFixed(2)}</div></div>`;
      } else if (stage >= 1) right = `<div class="rw">${acc[i]} accepted</div>`;
      rows.push(`<div class="path"><div class="tag">${i ? "sample " + i : "greedy"}</div>${chips}${right}</div>`);
    }
    $("#simPaths").innerHTML = rows.join("");
    const p = (view === null ? logits : snaps[view]).map(softmax);
    $("#simAt").textContent = view === null ? "drag across the chart to see the drafter at any step" : `drafter at training step ${view}`;
    $("#simSlots").innerHTML = SLOTS.map((s, k) => `<div class="slot"><div class="name">slot ${k + 1}</div>` +
      s.map((t, j) => `<div class="cand${j ? "" : " correct"}"><span class="mono">${t}</span>` +
        `<div class="bar"><i style="width:${(p[k][j] * 100).toFixed(1)}%"></i></div><span class="p">${(p[k][j] * 100).toFixed(0)}%</span></div>`).join("") + `</div>`).join("");
  }
  let curve, cur;
  function chart() {
    const n = Math.max(STEPS, hist.length - 1), one = s => s.length > 1 ? s : [s[0], [0.001, s[0][1]]];
    curve = new LineChart($("#simCurve"), { height: 230, xMin: 0, xMax: n, yMin: 0, yMax: 4, xLabel: "training step",
      yFmt: v => v.toFixed(0), series: [{ color: C.online, pts: one(obs), width: 3 }],
      onDrag: x => { if (busy) return; if (cur) cur.pause(); scrub(x); } });
    curve.setCursor(hist.length - 1);
  }
  function scrub(x) {
    const k = clamp(Math.round(x), 0, hist.length - 1);
    view = k === hist.length - 1 ? null : k;
    curve.setCursor(x); render();
  }
  function replay() {
    if (busy || hist.length < 2) return;
    cur = new Cursor(hist.length - 1, 3500);
    cur.on(scrub); cur.set(0); cur.play();
  }
  function stepTo(s) {
    if (busy) return;
    if (s === 0 || stage < 0 || stage === 3) { draft(); for (let k = 1; k <= s; k++) RUN[k](); }
    else for (let k = stage + 1; k <= s; k++) RUN[k]();
    render(); chart();
  }
  async function auto() {
    if (busy) return; busy = true; $("#simAuto").disabled = true;
    const sleep = ms => new Promise(r => setTimeout(r, ms));
    for (let it = 0; it < STEPS; it++) for (let s = 0; s < 4; s++) { RUN[s](); render(); if (s === 3) chart(); await sleep(it < 3 ? 900 : 180); }
    busy = false; $("#simAuto").disabled = false;
  }
  document.querySelectorAll("#simSteps [data-step]").forEach(b => b.addEventListener("click", () => stepTo(+b.dataset.step)));
  $("#simAuto").addEventListener("click", auto);
  $("#simReset").addEventListener("click", () => { if (!busy) reset(); });
  $("#simW").addEventListener("input", () => { $("#simWv").textContent = w().toFixed(2); if (stage >= 2 && !busy) { score(); render(); } });
  reset();
  autoplayWhenVisible($("#simPaths"), auto);   // start training the first time it is on screen
  window.__simCheck = () => { reset(); for (let it = 0; it < STEPS; it++) RUN.forEach(f => f()); return obs.map(h => h[1]); };
}

// ---- paper results: tokens per window by objective, and where the gain lands --------
function paperBars() {
  const hb = (rows, max, fmt) => rows.map(([l, v, col]) => `<div class="cand" style="grid-template-columns:150px 1fr 54px">
    <span>${l}</span><div class="bar" style="height:14px"><i style="width:${(v / max * 100).toFixed(1)}%;background:${col}"></i></div><span class="p">${fmt(v)}</span></div>`).join("");
  $("#tauBars").innerHTML = hb([["target-logit KL distillation", 3.45, C.ar], ["RL, accepted-prefix reward", 3.70, C.frozen],
    ["RL, both rewards (DStreamer)", 3.74, C.online]], 3.9, v => v.toFixed(2)) +
    `<p class="note">Accepted tokens per window, same distilled starting point.</p>`;
  $("#survBars").innerHTML = hb([["first token survives", 2, C.frozen], ["all three tokens survive", 19, C.online]], 22, v => `+${v} pts`) +
    `<p class="note">Gain of acceptance-aligned RL over KL distillation in the chance that the first k drafted tokens are all accepted.</p>`;
}

// ---- online RLVR: frozen drafter vs DStreamer++ ----------------------------------------
function online() {
  const D = window.DATA.online;
  const xMax = Math.min(...["frozen", "online"].map(k => { const t = D.tokens_per_step[k]; return t[t.length - 1][0]; }));
  $("#onTitle").textContent = `${D.title}. Smoothed training curves; the reward and speculative-decoding curves are modeled on the logged runs and the paper's figures. Speedup is rollout throughput relative to autoregressive decoding at the same step.`;
  const cur = new Cursor(xMax, 9000), play = $("#onPlay");
  const drag = x => { cur.pause(play); cur.set(x); };
  const base = { height: 220, xMin: 0, xMax, xLabel: "training step", onDrag: drag };
  const tpsC = new LineChart($("#onTps"), Object.assign({}, base, { yMin: 1.0, yMax: 2.4,
    series: [{ color: C.frozen, pts: D.tokens_per_step.frozen }, { color: C.online, pts: D.tokens_per_step.online }] }));
  const spdC = new LineChart($("#onSpd"), Object.assign({}, base, { yMin: 0, yMax: 2.4, yFmt: v => v.toFixed(1) + "×",
    series: [{ color: C.ar, pts: D.speedup.ar, width: 1.6 }, { color: C.sd, pts: D.speedup.sd },
      { color: C.frozen, pts: D.speedup.frozen }, { color: C.online, pts: D.speedup.online }] }));
  const rews = ["ar", "sd", "frozen", "online"].map(k => D.reward[k]);
  const lo = Math.min(...rews.flat().map(p => p[1])), hi = Math.max(...rews.flat().map(p => p[1]));
  const rewC = new LineChart($("#onRew"), Object.assign({}, base, { yMin: Math.floor(lo * 10) / 10, yMax: Math.ceil(hi * 10) / 10,
    series: [{ color: C.ar, pts: D.reward.ar }, { color: C.sd, pts: D.reward.sd },
      { color: C.frozen, pts: D.reward.frozen }, { color: C.online, pts: D.reward.online }] }));

  // illustrative drift: the policy's next-token distribution shifts with training; the frozen
  // drafter keeps the step-0 shape, the online drafter follows with a short lag
  const N = 12, dist = s => { const c = 3 + 6 * s; const e = [...Array(N)].map((_, i) => Math.exp(-((i - c) ** 2) / 5)); const z = e.reduce((a, b) => a + b); return e.map(v => v / z); };
  const dv = $("#driftViz");
  dv.innerHTML = `<div class="dist" id="dPol"></div><div class="dist" id="dFro" style="height:44px;margin-top:6px"></div><div class="dist" id="dOn" style="height:44px;margin-top:6px"></div>
    <div class="note">Illustrative: next-token distributions over training. Top: the policy. Middle: frozen drafter. Bottom: DStreamer++ drafter.</div>`;
  const bars = (el, p, col, h) => { el.innerHTML = p.map(v => `<div style="height:${(v / 0.26 * h).toFixed(1)}px;background:${col}"></div>`).join(""); };
  const pv = $("#prefixViz");
  const row = (name, col) => `<div style="margin:8px 0 14px"><div class="legend" style="margin:0"><span><i style="background:${col}"></i>${name}</span><span class="mono" data-v></span></div>
    <div class="prefix">${[0, 1, 2, 3].map(() => `<div><i style="background:${col};width:0%"></i></div>`).join("")}</div></div>`;
  pv.innerHTML = row("DStreamer (frozen drafter)", C.frozen) + row("DStreamer++", C.online) +
    `<div class="note">Each verification step yields one guaranteed token plus every accepted draft (up to 4 per step). Filled = average tokens per step at this training step.</div>`;
  const rowsEl = pv.children;
  const fill = (el, v) => { el.querySelector("[data-v]").textContent = v.toFixed(2) + " tokens/step";
    [...el.querySelectorAll(".prefix i")].forEach((i, k) => { i.style.width = (clamp(v - k, 0, 1) * 100) + "%"; }); };

  cur.on(x => {
    [tpsC, spdC, rewC].forEach(c => c.setCursor(x));
    $("#onStep").textContent = `step ${Math.round(x)}`;
    const s = x / xMax;
    bars($("#dPol"), dist(s), C.fg, 90); bars($("#dFro"), dist(0), C.frozen, 44); bars($("#dOn"), dist(Math.max(0, s - 0.04)), C.online, 44);
    const tf = interp(D.tokens_per_step.frozen, x), to = interp(D.tokens_per_step.online, x);
    if (tf !== null) fill(rowsEl[0], tf);
    if (to !== null) fill(rowsEl[1], to);
    const sf = interp(D.speedup.frozen, x), so = interp(D.speedup.online, x);
    const ro = interp(D.reward.online, x), ra = interp(D.reward.ar, x);
    const f = (v, d = 2, suf = "") => v === null ? "–" : v.toFixed(d) + suf;
    readout($("#onRead"), [[f(so, 2, "×"), "DStreamer++ speedup", C.online], [f(sf, 2, "×"), "frozen DStreamer speedup", C.frozen],
      [f(to), "DStreamer++ tokens / step", C.online], [`${f(ro)} / ${f(ra)}`, "reward: DStreamer++ / AR"]]);
  });
  play.addEventListener("click", () => cur.play(play));
  autoplayWhenVisible($("#onTps"), () => cur.play(play));
}

// ---- compute vs accuracy race (14B) ----------------------------------------------------
function compute() {
  const D = window.DATA.compute, keys = Object.keys(D.benchmarks), seg = $("#cmpBench"), play = $("#cmpPlay");
  seg.innerHTML = keys.map(k => `<button data-k="${k}">${D.benchmarks[k].name}</button>`).join("");
  const xMax = Math.ceil(D.totals.ar_gpu_hours / 10) * 10;
  let chart, bench, cur = new Cursor(xMax, 8000);
  const show = k => {
    bench = D.benchmarks[k];
    seg.querySelectorAll("button").forEach(b => b.classList.toggle("on", b.dataset.k === k));
    const ar = bench.pts.map(p => [p.ar_h, p.ar]), pp = bench.pts.map(p => [p.pp_h, p.pp]);
    const ys = bench.pts.flatMap(p => [p.ar, p.pp]), arFinal = ar[ar.length - 1][1];
    chart = new LineChart($("#cmpChart"), { height: 280, xMin: 0, xMax, yMin: Math.floor(Math.min(...ys) / 5) * 5,
      yMax: Math.ceil(Math.max(...ys) / 5) * 5 + 2, xLabel: "GPU-hours spent", yFmt: v => v.toFixed(0) + "%",
      hlines: [{ y: arFinal, color: C.ar, label: `AR final accuracy ${arFinal.toFixed(1)}%` }],
      series: [{ color: C.ar, pts: ar, width: 2.6 }, { color: C.online, pts: pp, width: 2.6 }],
      onDrag: x => { cur.pause(play); cur.set(x); } });
    cur.subs = []; cur.on(x => update(x));
  };
  const stepAt = (pts, key, h) => { const last = pts[pts.length - 1]; if (h >= last[key]) return last.step;
    for (let i = 1; i < pts.length; i++) if (pts[i][key] >= h) { const a = pts[i - 1], b = pts[i]; return a.step + (b.step - a.step) * (h - a[key]) / (b[key] - a[key]); } return 0; };
  const update = h => {
    chart.setCursor(h);
    const P = bench.pts, ppDone = h >= D.totals.dstreamerpp_gpu_hours, arDone = h >= D.totals.ar_gpu_hours - 0.5;
    const ar = interp(P.map(p => [p.ar_h, p.ar]), Math.min(h, P[P.length - 1].ar_h));
    const pp = interp(P.map(p => [p.pp_h, p.pp]), Math.min(h, P[P.length - 1].pp_h));
    readout($("#cmpRead"), [
      [`${h.toFixed(0)} h`, "GPU-hours spent"],
      [`step ${Math.round(stepAt(P, "ar_h", h))}`, `AR · ${ar.toFixed(1)}%${arDone ? " · done" : ""}`, C.ar],
      [ppDone ? `done` : `step ${Math.round(stepAt(P, "pp_h", h))}`, `DStreamer++ · ${pp.toFixed(1)}%${ppDone ? ` · at ${D.totals.dstreamerpp_gpu_hours.toFixed(0)} h` : ""}`, C.online],
      [ppDone ? `${Math.min(h - D.totals.dstreamerpp_gpu_hours, D.totals.saved_gpu_hours).toFixed(0)} h` : "–",
        ppDone && arDone ? `saved (${D.totals.saved_pct.toFixed(0)}%), ${D.speedup}× faster` : "GPU-hours saved", C.online]]);
  };
  seg.addEventListener("click", e => { const b = e.target.closest("button"); if (b) { show(b.dataset.k); update(cur.x); } });
  play.addEventListener("click", () => cur.play(play));
  show(keys.includes("aime25") ? "aime25" : keys[0]);
  autoplayWhenVisible($("#cmpChart"), () => cur.play(play));
}

window.addEventListener("DOMContentLoaded", () => {
  hero(); gap(); diffusionSteps(); consistency(); method(); paperBars(); online(); compute();
});
