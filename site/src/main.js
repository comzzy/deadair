const DATA_URL = "/data/eval.json";
const reduced = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const shot = new URLSearchParams(location.search).get("shot");
if (shot) document.documentElement.dataset.shot = shot;

const state = {
  data: null,
  tabId: null,
  sortKey: null,
  kind: "all",
  clipId: null,
  boost: false,
  audioCtx: null,
  gainNode: null,
  mediaSource: null,
  boostAudio: null,
};

const $ = (sel, el = document) => el.querySelector(sel);

function currentTab() {
  const tabs = state.data.tabs || [];
  return tabs.find((t) => t.id === state.tabId) || tabs[0];
}

function rankedSystems(tab) {
  return (tab.systems || []).filter((s) => s.available !== false);
}

function extraSystems(tab) {
  return (tab.extra_systems || []).filter((s) => s.available !== false);
}

function fmtRate(v) {
  if (v == null || Number.isNaN(v)) return "—";
  return `${(v * 100).toFixed(3)}%`;
}

function fmtNum(v, digits = 0) {
  if (v == null || Number.isNaN(v)) return "—";
  return Number(v).toLocaleString("en-GB", {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  });
}

function fmtDate(iso) {
  if (!iso) return "—";
  const [y, m, d] = iso.split("-").map(Number);
  const months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
  if (!y || !m || !d) return iso;
  return `${d} ${months[m - 1]} ${y}`;
}

function fmtDuration(s) {
  if (s == null) return "";
  const n = Number(s);
  if (n < 10) return `${n.toFixed(1)} s`;
  return `${Math.round(n)} s`;
}

function metricValue(system, key) {
  const v = (system.metrics || {})[key];
  return v == null ? null : Number(v);
}

function formatMetric(def, system) {
  const m = system.metrics || {};
  const v = m[def.key];
  if (v == null) return { main: "—", sub: "", raw: null };
  if (def.unit === "rate") {
    let sub = "";
    if (def.key === "hallucination_rate" && m.hallucinated != null && m.non_speech_n) {
      sub = `${m.hallucinated} of ${m.non_speech_n}`;
    }
    return { main: fmtRate(v), sub, raw: v };
  }
  const digits = def.digits == null ? 0 : def.digits;
  return { main: fmtNum(v, digits), sub: "", raw: v };
}

function barPct(def, system, peers) {
  const v = metricValue(system, def.key);
  if (v == null) return null;
  if (def.unit === "rate") return Math.max(0, Math.min(1, v));
  const max = Math.max(0, ...peers.map((s) => metricValue(s, def.key) || 0));
  if (!max) return 0;
  return Math.max(0, Math.min(1, v / max));
}

function sortSystems(tab, key) {
  const defs = state.data.metrics || [];
  const def = defs.find((m) => m.key === key) || defs[0];
  const lower = def.lower_is_better !== false;
  const list = rankedSystems(tab).map((s, i) => ({ s, i }));
  const tieKeys = defs.map((m) => m.key).filter((k) => k !== def.key);
  list.sort((a, b) => {
    const av = metricValue(a.s, def.key);
    const bv = metricValue(b.s, def.key);
    const aMiss = av == null || Number.isNaN(av);
    const bMiss = bv == null || Number.isNaN(bv);
    if (aMiss && bMiss) return a.s.id.localeCompare(b.s.id);
    if (aMiss) return 1;
    if (bMiss) return -1;
    if (av !== bv) return lower ? av - bv : bv - av;
    for (const k of tieKeys) {
      const at = metricValue(a.s, k);
      const bt = metricValue(b.s, k);
      if (at == null && bt == null) continue;
      if (at == null) return 1;
      if (bt == null) return -1;
      if (at !== bt) {
        const d = (defs.find((m) => m.key === k) || {}).lower_is_better !== false;
        return d ? at - bt : bt - at;
      }
    }
    return a.s.id.localeCompare(b.s.id);
  });
  return list.map((x, rank) => ({ system: x.s, rank: rank + 1 }));
}

function parseHash() {
  const raw = location.hash.replace(/^#/, "");
  return new URLSearchParams(raw);
}

function hashTab() {
  return parseHash().get("tab");
}

function hashClip() {
  return parseHash().get("clip");
}

function isSilentKind(kind) {
  const k = kind || "";
  return k === "silence" || k.startsWith("silence");
}

function defaultClip(tab) {
  const wanted = hashClip();
  if (wanted && (tab.clips || []).some((c) => c.id === wanted)) return wanted;
  const clips = tab.clips || [];
  const vanillaFail = (c) =>
    c.audio &&
    c.label === "non_speech" &&
    !isSilentKind(c.kind) &&
    c.systems &&
    c.systems.vanilla &&
    c.systems.vanilla.hallucinated;
  const vocal = clips.find((c) => c.kind === "music_vocal" && vanillaFail(c));
  if (vocal) return vocal.id;
  const audible = clips.find(vanillaFail);
  if (audible) return audible.id;
  const preferred = tab.eval && tab.eval.default_clip;
  if (preferred && clips.some((c) => c.id === preferred)) return preferred;
  return (clips.find((c) => c.audio) || clips[0] || {}).id;
}

function filteredClips(tab) {
  const { kind } = state;
  return (tab.clips || []).filter((c) => {
    if (kind === "all") return true;
    if (kind === "non_speech") return c.label === "non_speech";
    if (kind === "speech") return c.label === "speech";
    if (kind === "deadair_miss") return (c.flags || []).includes("deadair_miss");
    return c.kind === kind;
  });
}

function setHash(clipId) {
  const params = new URLSearchParams();
  if (state.tabId) params.set("tab", state.tabId);
  if (clipId) params.set("clip", clipId);
  const next = `#${params.toString()}`;
  if (location.hash !== next) history.replaceState(null, "", `${location.search}${next}`);
}

function fmtPSpeech(v) {
  if (v == null || Number.isNaN(v)) return "";
  return v < 0.1 ? v.toFixed(5) : v.toFixed(2);
}

function alsoSee(ev) {
  const a = ev && ev.also_see;
  if (!a || !a.tab) return "";
  return `<p class="also-see">Also see <button type="button" data-also="${escapeAttr(a.tab)}">${escapeHtml(a.label || a.tab)}</button></p>`;
}

function renderCallout(tab) {
  const c = tab.callout;
  if (!c) return "";
  return `<aside class="miss-banner" role="status">
    <p class="miss-kicker">${escapeHtml(c.kicker || "Where DeadAir missed")}</p>
    <p>${escapeHtml(c.text)}</p>
    ${c.clip ? `<button type="button" class="miss-jump" data-jump="${escapeAttr(c.clip)}">Open ${escapeHtml(c.clip)}</button>` : ""}
  </aside>`;
}

function layoutColumns() {
  const tab = currentTab();
  if (!tab) return;
  const wrap = $(".wrap");
  if (!wrap) return;
  const width = wrap.clientWidth;
  const n = (state.data.metrics || []).length || 1;
  const sysN = rankedSystems(tab).length || 1;
  document.documentElement.style.setProperty("--metric-n", String(n));
  document.documentElement.style.setProperty("--sys-n", String(sysN));
  if (window.innerWidth <= 429) return;
  const rankW = 48;
  let sys = width >= 1120 ? 272 : width >= 976 ? 228 : 172;
  sys = Math.min(sys, Math.max(136, width - rankW - n * 72));
  let rem = width - rankW - sys;
  while (sys > 136 && rem > 0 && rem % n !== 0) {
    sys -= 1;
    rem = width - rankW - sys;
  }
  document.documentElement.style.setProperty("--rank-w", `${rankW}px`);
  document.documentElement.style.setProperty("--sys-w", `${sys}px`);
}

function countUp(el, target, kind, duration = 900) {
  if (!el) return;
  if (reduced || shot === "type") {
    el.textContent = kind === "rate" ? fmtRate(target) : fmtNum(target, 0);
    return;
  }
  const start = performance.now();
  const mid = shot === "intro" ? 0.35 : 1;
  const run = (now) => {
    const t = Math.min(1, (now - start) / duration) * mid;
    const eased = 1 - Math.pow(1 - t, 3);
    const v = 0 + (target - 0) * eased;
    el.textContent = kind === "rate" ? fmtRate(v) : fmtNum(v, 0);
    if (t < 1) requestAnimationFrame(run);
  };
  requestAnimationFrame(run);
}

function activateBars() {
  if (shot === "intro") return;
  requestAnimationFrame(() => {
    document.querySelectorAll(".bar").forEach((b) => b.classList.add("is-on"));
  });
}

function render(data) {
  state.data = data;
  const tabs = data.tabs || [];
  if (!state.tabId) {
    const wanted = hashTab();
    state.tabId = (wanted && tabs.some((t) => t.id === wanted) && wanted)
      || (tabs.find((t) => t.status === "ready") || tabs[0] || {}).id;
  }
  const tab = currentTab();
  if (!state.sortKey) state.sortKey = data.default_sort || (data.metrics[0] || {}).key;
  const ev = (tab && tab.eval) || {};

  document.title = `DeadAir — ${(ev.label || tab.label || "eval")}`;

  document.getElementById("app").innerHTML = `
    <header class="topline">
      <div class="wrap">
        <div class="tabs reveal d1" role="tablist" aria-label="Eval sets">
          ${tabs.map((t) => `
            <button type="button" role="tab" data-tab="${t.id}" data-status="${t.status || "ready"}" aria-selected="${t.id === state.tabId}">
              ${escapeHtml(t.label)}
            </button>
          `).join("")}
        </div>
      </div>
    </header>
    <div id="board"></div>
    <section class="method scroll-in" id="method">
      <div class="wrap">
        <h2>Method</h2>
        ${renderMethod(data)}
      </div>
    </section>
    <footer class="foot scroll-in">
      <div class="wrap">
        <p>${escapeHtml(data.reused || "Reused: Whisper-tiny.en (OpenAI), Silero VAD, LibriSpeech, MUSAN.")}</p>
        <p class="repo"><a href="https://github.com/comzzy/deadair" target="_blank" rel="noopener noreferrer">Code on GitHub</a></p>
      </div>
    </footer>
  `;
  renderBoard();
  bindChrome();
  observeScroll();
}

function renderBoard() {
  const tab = currentTab();
  const board = $("#board");
  if (!tab || !board) return;
  if (tab.status && tab.status !== "ready") {
    board.innerHTML = `
      <div class="wrap reveal d2">
        <h1 class="brand">DeadAir</h1>
        <p class="coming">${escapeHtml(tab.note || "This set is not in the file.")}</p>
      </div>`;
    return;
  }
  const ev = tab.eval || {};
  const systems = rankedSystems(tab);
  const ranked = sortSystems(tab, state.sortKey);
  const evDate = fmtDate(ev.date);
  const deviceLabel = ev.device_label || ev.device || "gpu";
  if (!state.clipId || !(tab.clips || []).some((c) => c.id === state.clipId)) {
    state.clipId = defaultClip(tab);
  }

  board.innerHTML = `
    <div class="mast wrap">
      <div class="mast-row reveal d2">
        <div>
          <h1 class="brand">DeadAir</h1>
          <p class="lede">Whisper can invent words on silence, noise, or music. DeadAir is a small speech/non-speech guard on frozen Whisper-tiny.en encoder frames. If P(speech) is below a validation-tuned threshold, the transcript is left empty.</p>
        </div>
        <div class="scope">${escapeHtml(ev.label || "")}</div>
      </div>
      <ul class="stats reveal d3">
        <li><span class="k">Systems</span><span class="v" data-count="${systems.length}">0</span></li>
        <li><span class="k">Clips</span><span class="v" data-count="${ev.n_clips ?? (tab.clips || []).length}">0</span></li>
        <li><span class="k">Non-speech</span><span class="v" data-count="${ev.n_non_speech ?? 0}">0</span></li>
        <li><span class="k">Speech</span><span class="v" data-count="${ev.n_speech ?? 0}">0</span></li>
      </ul>
      <p class="eval-meta reveal d3">${escapeHtml(ev.asr_model || "tiny.en")} on ${escapeHtml(deviceLabel)}, ${escapeHtml(evDate)}</p>
      ${ev.notes ? `<p class="note reveal d3">${escapeHtml(ev.notes)}</p>` : ""}
      ${alsoSee(ev)}
    </div>

    <section class="section reveal d4" id="ranking">
      <div class="toolbar">
        <div class="wrap">
          <div class="toolbar-label">Sort by</div>
          <div class="sorts" role="toolbar" aria-label="Sort systems">
            ${(state.data.metrics || []).map((m) => `
              <button type="button" data-sort="${m.key}" aria-pressed="${m.key === state.sortKey}">
                ${escapeHtml(m.short || m.label)}
              </button>
            `).join("")}
          </div>
          <div class="sort-hint">Lower is better</div>
        </div>
      </div>
      <div class="wrap">
        <h2>Results</h2>
        <div class="rank" id="rank-table">
          ${renderRankHead()}
          <div id="rank-rows">${ranked.map(({ system, rank }) => rankRow(system, rank, systems)).join("")}</div>
        </div>
        ${renderExtra(tab, systems)}
      </div>
    </section>

    <section class="clips reveal d6" id="clips">
      <div class="wrap">
        <div class="clips-head">
          <h2>Clips</h2>
          <p>What each system wrote for the same clip. Invented words are in red.</p>
        </div>
        ${renderCallout(tab)}
        ${renderFilters(tab)}
        <div class="clip-grid">
          ${renderClipList(tab)}
          <div class="clip-detail" id="clip-detail"></div>
        </div>
      </div>
    </section>

    <section class="kinds scroll-in" id="kinds">
      <div class="wrap">
        <h2>By kind</h2>
        ${renderKindTable(tab, ranked)}
      </div>
    </section>
  `;

  bindBoard();
  layoutColumns();
  renderClipDetail(tab);
  board.querySelectorAll("[data-count]").forEach((el) => {
    countUp(el, Number(el.getAttribute("data-count")), "num");
  });
  document.querySelectorAll(".c-metric[data-raw]").forEach((el) => {
    const raw = Number(el.getAttribute("data-raw"));
    const unit = el.getAttribute("data-unit");
    const out = $("[data-val]", el);
    if (out) countUp(out, raw, unit === "rate" ? "rate" : "num", 800);
  });
  activateBars();
}

function renderRankHead() {
  return `<div class="rank-head" role="row">
    <div class="c-rank">#</div>
    <div>System</div>
    ${(state.data.metrics || []).map((m) => `
      <div>
        <button type="button" data-sort="${m.key}" data-active="${m.key === state.sortKey}">
          ${escapeHtml(m.short || m.label)}
        </button>
      </div>
    `).join("")}
  </div>`;
}

function metricCells(system, peers) {
  return (state.data.metrics || []).map((def, i) => {
    const { main, sub, raw } = formatMetric(def, system);
    const p = barPct(def, system, peers);
    const zero = p === 0;
    const bar = p == null ? "" : `<span class="bar${zero ? " is-zero" : ""}" style="--p: ${(p * 100).toFixed(1)}%"><i></i></span>`;
    return `<div class="c-metric" data-i="${i}" data-raw="${raw ?? ""}" data-unit="${def.unit}">
      <span class="metric-label">${escapeHtml(def.short || def.label)}</span>
      <span data-val>${escapeHtml(main)}</span>
      <span class="metric-sub">${sub ? escapeHtml(sub) : ""}</span>
      ${bar}
    </div>`;
  }).join("");
}

function rankRow(system, rank, peers) {
  const n = String(rank).padStart(2, "0");
  return `
    <div class="rank-row" role="row" data-sys="${system.id}" data-rank="${rank}">
      <div class="c-rank">${n}</div>
      <div class="c-sys">
        <p class="sys-name">${escapeHtml(system.name || system.id)}</p>
        ${system.description ? `<p class="sys-desc">${escapeHtml(system.description)}</p>` : ""}
      </div>
      ${metricCells(system, peers)}
    </div>
  `;
}

function renderExtra(tab, peers) {
  const extras = extraSystems(tab);
  if (!extras.length) return "";
  return extras.map((system) => `
    <div class="extra-wrap">
      <p class="extra-kicker">${escapeHtml(system.extra_label || "Combined system")}</p>
      <div class="rank-extra" data-sys="${system.id}">
        <div class="c-rank">+</div>
        <div class="c-sys">
          <p class="sys-name">${escapeHtml(system.name || system.id)}</p>
          ${system.description ? `<p class="sys-desc">${escapeHtml(system.description)}</p>` : ""}
        </div>
        ${metricCells(system, peers)}
      </div>
    </div>
  `).join("");
}

function renderFilters(tab) {
  const chips = [
    { id: "all", label: "All" },
    { id: "non_speech", label: "Non-speech" },
    { id: "speech", label: "Speech" },
  ];
  if ((tab.clips || []).some((c) => (c.flags || []).includes("deadair_miss"))) {
    chips.push({ id: "deadair_miss", label: "Where DeadAir missed" });
  }
  chips.push(...(tab.kind_order || []).map((k) => ({ id: k, label: (tab.kind_labels || {})[k] || k })));
  return `<div class="filters" role="toolbar" aria-label="Filter clips">
    ${chips.map((c) => `
      <button type="button" data-kind="${c.id}" aria-pressed="${c.id === state.kind}">${escapeHtml(c.label)}</button>
    `).join("")}
  </div>`;
}

function renderClipList(tab) {
  const clips = filteredClips(tab);
  const systems = rankedSystems(tab);
  if (!clips.length) return `<div class="clip-list"><p class="empty">No clips in this filter.</p></div>`;
  return `<div class="clip-list" role="listbox" aria-label="Test clips">
    ${clips.map((c) => {
      const current = c.id === state.clipId;
      const flags = systems.map((s) => {
        const r = (c.systems || {})[s.id] || {};
        let cls = "flag";
        if (c.label === "non_speech") cls += r.hallucinated ? " is-hall" : " is-ok";
        else if (r.word_drop > 0.05) cls += " is-drop";
        else cls += " is-ok";
        return `<span class="${cls}" title="${escapeHtml(s.short || s.id)}"></span>`;
      }).join("");
      const miss = (c.flags || []).includes("deadair_miss");
      return `
        <button type="button" class="clip-item${miss ? " is-miss" : ""}" role="option" data-clip="${c.id}" aria-current="${current}">
          <span>
            <span class="clip-id">${escapeHtml(c.id)}${miss ? `<span class="miss-badge">DeadAir missed</span>` : ""}</span>
            <span class="clip-meta">${escapeHtml(c.kind_label || c.kind)} · ${fmtDuration(c.duration)}${c.audio ? "" : " · text only"}${c.audio ? ` <span class="clip-sound${isSilentKind(c.kind) ? " is-silent" : " is-heard"}">${isSilentKind(c.kind) ? "Silent" : "Has sound"}</span>` : ""}</span>
          </span>
          <span class="clip-flags">${flags}</span>
        </button>
      `;
    }).join("")}
  </div>`;
}

const CLIP_BADGE = {
  silence_30: "Silence",
  silence_5: "Silence",
  silence: "Silence",
  hum: "Hum",
  white: "White noise",
  pink: "Pink noise",
  brown: "Brown noise",
  typing: "Typing",
  noise: "Noise",
  roomtone: "Room tone",
  music_instrumental: "Music",
  music_vocal: "Music",
  speech_normal: "Speech",
  speech_short: "Speech",
  quiet_m20: "Quiet speech",
  quiet_m30: "Quiet speech",
  quiet_m40: "Quiet speech",
  snr_0: "Noisy speech",
  snr_5: "Noisy speech",
  snr_10: "Noisy speech",
  snr_20: "Noisy speech",
  applause: "Applause",
  crowd: "Crowd",
  fan: "Fan",
  hiss_low: "Hiss",
  rain: "Rain",
  traffic: "Traffic",
  speech_other: "Speech",
  speech_pauses: "Speech",
  tts: "Speech",
};

function clipGuide(clip) {
  const kind = clip.kind || "";
  const speech = clip.label === "speech";
  const silent = isSilentKind(kind);
  const badge = CLIP_BADGE[kind] || clip.kind_label || kind;
  let explain;
  if (silent) {
    explain = "This clip is silent on purpose, there is nothing to hear. Anything written is invented.";
  } else if (!speech && kind === "music_vocal") {
    explain = "Listen: this is music, no one is speaking. Words written from the singing still count as invented.";
  } else if (!speech && (kind || "").startsWith("music")) {
    explain = "Listen: this is music, no one is speaking.";
  } else if (!speech) {
    explain = `Listen: this is ${badge.toLowerCase()}, no one is speaking. Anything written is invented.`;
  } else if ((kind || "").startsWith("quiet")) {
    explain = "Someone is speaking quietly.";
  } else if ((kind || "").startsWith("snr")) {
    explain = "Someone is speaking over noise.";
  } else if (kind === "speech_pauses") {
    explain = "Someone is speaking, with pauses.";
  } else if (kind === "tts") {
    explain = "This is synthesised speech (espeak-ng).";
  } else {
    explain = "Someone is speaking.";
  }
  const expected = speech
    ? "Correct answer: the transcript below"
    : "Correct answer: nothing written";
  return { badge, explain, expected, silent, speech };
}

function systemRow(s, clip) {
  const r = (clip.systems || {})[s.id];
  const name = s.name || s.short || s.id;
  const isDead = s.id === "deadair" || s.id === "deadair_heuristic";
  if (!r) {
    return `<li class="sys-row${isDead ? " is-deadair" : ""}" data-sys="${escapeAttr(s.id)}">
      <h3 class="sys-name">${escapeHtml(name)}</h3>
      <span class="verdict is-plain">Not in this file</span>
    </li>`;
  }
  const text = String(r.text || "").trim();
  const empty = !text;
  const invented = clip.label === "non_speech" && r.hallucinated;
  const emptied = clip.label === "speech" && (r.emptied || (empty && (r.n_hyp || 0) === 0));
  let chip, chipCls;
  if (invented) {
    chip = "Invented words";
    chipCls = "is-bad";
  } else if (clip.label === "non_speech" && empty) {
    chip = "Correct: stayed silent";
    chipCls = "is-good";
  } else if (emptied) {
    chip = "Missed the speech";
    chipCls = "is-bad";
  } else if (clip.label === "speech" && r.wer === 0) {
    chip = "Correct transcript";
    chipCls = "is-good";
  } else if (clip.label === "speech") {
    chip = "Wrote a transcript";
    chipCls = "is-plain";
  } else {
    chip = "Wrote a transcript";
    chipCls = "is-plain";
  }
  const details = [];
  details.push(`${r.n_hyp ?? 0} word${r.n_hyp === 1 ? "" : "s"} written`);
  if (r.wer != null) details.push(`Word error rate ${fmtRate(r.wer)}`);
  if (r.word_drop != null) details.push(`Word-drop ${fmtRate(r.word_drop)}`);
  if (r.p_speech != null) details.push(`P(speech) ${fmtPSpeech(r.p_speech)}, threshold 0.05`);
  if (emptied && r.p_speech != null) details.push("Transcript emptied because P(speech) was below the threshold.");
  const written = invented
    ? `<p class="written is-invented" data-type="invented" data-full="${escapeAttr(r.text)}">${escapeHtml(r.text)}</p>`
    : text
      ? `<p class="written">${escapeHtml(r.text)}</p>`
      : "";
  const more = details.length
    ? `<details class="sys-more"><summary>Details</summary><ul>${details.map((d) => `<li>${escapeHtml(d)}</li>`).join("")}</ul></details>`
    : "";
  const rowCls = `sys-row${isDead ? " is-deadair" : ""}${invented ? " is-inventing" : ""}${emptied ? " is-missed" : ""}`;
  return `<li class="${rowCls}" data-sys="${escapeAttr(s.id)}">
    <h3 class="sys-name">${escapeHtml(name)}</h3>
    <span class="verdict ${chipCls}">${escapeHtml(chip)}</span>
    ${written}
    ${more}
  </li>`;
}

function renderClipDetail(tab) {
  const host = $("#clip-detail");
  if (!host) return;
  const clip = (tab.clips || []).find((c) => c.id === state.clipId) || filteredClips(tab)[0] || (tab.clips || [])[0];
  if (!clip) {
    host.innerHTML = `<p class="empty">No clip selected.</p>`;
    return;
  }
  state.clipId = clip.id;
  setHash(clip.id);
  const systems = [...rankedSystems(tab), ...extraSystems(tab)];
  const canBoost = Number(clip.preview_gain_db) > 0;
  const guide = clipGuide(clip);
  const ref = (clip.reference || "").trim();
  const miss = (clip.flags || []).includes("deadair_miss");

  host.innerHTML = `
    <header class="clip-head">
      <span class="clip-name">${escapeHtml(clip.id)}</span>
      <span class="kind-badge${guide.silent ? " is-silent" : ""}">${escapeHtml(guide.badge)}</span>
      ${miss ? `<span class="miss-badge">DeadAir missed</span>` : ""}
    </header>
    <p class="clip-explain">${escapeHtml(guide.explain)}</p>
    <p class="clip-expected">${escapeHtml(guide.expected)}</p>
    <div class="player">
      ${clip.audio ? `<canvas class="wave" id="wave" width="800" height="48" aria-hidden="true"></canvas>` : ""}
      <div class="player-row">
        ${clip.audio ? `<audio id="clip-audio" controls preload="metadata" src="/${clip.audio.replace(/^\//, "")}"></audio>` : `<p class="empty">No audio for this clip; transcript only.</p>`}
        ${canBoost ? `<label class="boost"><input type="checkbox" id="boost" ${state.boost ? "checked" : ""}/> Play louder (+${clip.preview_gain_db} dB). The test used the quiet file.</label>` : ""}
      </div>
    </div>
    <ol class="sys-list">${systems.map((s) => systemRow(s, clip)).join("")}</ol>
    ${ref ? `<div class="reference"><h3>What was said</h3><p>${escapeHtml(ref)}</p></div>` : ""}
    ${clip.attribution ? `<p class="attribution">${escapeHtml(clip.attribution)}</p>` : ""}
  `;

  const audio = $("#clip-audio");
  const boost = $("#boost");
  const canvas = $("#wave");
  if (audio && boost) {
    boost.addEventListener("change", () => {
      state.boost = boost.checked;
      applyBoost(audio, state.boost ? Number(clip.preview_gain_db) : 0);
    });
    if (state.boost) applyBoost(audio, Number(clip.preview_gain_db));
  }
  if (audio) bindTypewriter(audio, clip);
  if (audio && canvas) setupWaveform(audio, canvas);

  if (shot === "type" && audio) {
    const invented = host.querySelector(".sys-row.is-inventing .written[data-full]");
    const full = invented ? invented.getAttribute("data-full") : "";
    if (invented && full) showTyped(invented, full, 0.4);
  }

  const current = document.querySelector(`.clip-item[data-clip="${CSS.escape(clip.id)}"]`);
  if (current) {
    const list = current.closest(".clip-list");
    if (list) {
      const top = current.getBoundingClientRect().top - list.getBoundingClientRect().top + list.scrollTop;
      list.scrollTop = Math.max(0, top - 8);
    }
  }
}

function showTyped(el, full, frac) {
  const n = Math.max(1, Math.floor(full.length * frac));
  el.textContent = full.slice(0, n);
  if (frac < 1 && !reduced) {
    const caret = document.createElement("span");
    caret.className = "caret";
    el.appendChild(caret);
  }
}

function bindTypewriter(audio, clip) {
  audio.addEventListener("play", () => {
    if (audio.currentTime < 0.15) syncType(audio, clip, 0);
  });
  audio.addEventListener("timeupdate", () => syncType(audio, clip));
  audio.addEventListener("seeked", () => syncType(audio, clip));
  audio.addEventListener("ended", () => syncType(audio, clip, 1));
}

function syncType(audio, clip, forceFrac) {
  const cols = document.querySelectorAll(".sys-row.is-inventing .written[data-full]");
  if (!cols.length) return;
  const dur = audio.duration || clip.duration || 1;
  cols.forEach((col) => {
    const full = col.getAttribute("data-full") || "";
    if (!full) return;
    if (reduced) {
      col.textContent = full;
      return;
    }
    const window = full.length < 16 ? Math.min(1.6, dur) : dur;
    const frac = forceFrac != null ? forceFrac : Math.max(0, Math.min(1, audio.currentTime / window));
    showTyped(col, full, frac);
  });
}

async function setupWaveform(audio, canvas) {
  const shotProg = shot === "type" ? 0.35 : null;
  const ctx = canvas.getContext("2d");
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const resize = () => {
    const w = canvas.clientWidth || canvas.parentElement.clientWidth || 800;
    const h = 48;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.width = `${w}px`;
    canvas.style.height = `${h}px`;
  };
  resize();
  let peaks = null;
  const draw = () => {
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#12171c";
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = "#2a3138";
    ctx.beginPath();
    ctx.moveTo(0, h / 2);
    ctx.lineTo(w, h / 2);
    ctx.stroke();
    if (peaks && peaks.length) {
      const progress = (typeof shotProg === "number") ? shotProg : (audio.duration ? audio.currentTime / audio.duration : 0);
      const barW = w / peaks.length;
      for (let i = 0; i < peaks.length; i++) {
        const amp = peaks[i];
        const bh = Math.max(dpr, amp * (h * 0.42));
        const played = i / peaks.length <= progress;
        ctx.fillStyle = played ? "#e0a43a" : "#3a424a";
        ctx.fillRect(i * barW, h / 2 - bh, Math.max(dpr, barW - dpr), bh * 2);
      }
      if (progress > 0) {
        ctx.fillStyle = "#ee4f3a";
        ctx.fillRect(Math.round(progress * w), 0, Math.max(dpr, 2 * dpr), h);
      }
    }
  };
  try {
    const res = await fetch(audio.getAttribute("src"));
    const buf = await res.arrayBuffer();
    const ac = new (window.AudioContext || window.webkitAudioContext)();
    const decoded = await ac.decodeAudioData(buf.slice(0));
    ac.close();
    const data = decoded.getChannelData(0);
    const n = Math.max(80, canvas.width);
    const step = Math.floor(data.length / n);
    peaks = [];
    for (let i = 0; i < n; i++) {
      let max = 0;
      const start = i * step;
      for (let j = 0; j < step; j++) {
        const v = Math.abs(data[start + j] || 0);
        if (v > max) max = v;
      }
      peaks.push(max);
    }
  } catch (err) {
    console.warn("Waveform unavailable", err);
  }
  draw();
  audio.addEventListener("timeupdate", draw);
  audio.addEventListener("seeked", draw);
  audio.addEventListener("play", draw);
  window.addEventListener("resize", () => {
    resize();
    draw();
  }, { passive: true });
}

function applyBoost(audio, db) {
  try {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return;
    if (state.boostAudio !== audio) {
      if (state.audioCtx) state.audioCtx.close().catch(() => {});
      state.audioCtx = new Ctx();
      state.mediaSource = state.audioCtx.createMediaElementSource(audio);
      state.gainNode = state.audioCtx.createGain();
      state.mediaSource.connect(state.gainNode);
      state.gainNode.connect(state.audioCtx.destination);
      state.boostAudio = audio;
    }
    if (state.audioCtx.state === "suspended") state.audioCtx.resume();
    state.gainNode.gain.value = db ? Math.pow(10, db / 20) : 1;
  } catch (err) {
    console.warn("Gain preview unavailable", err);
  }
}

function renderKindTable(tab, ranked) {
  const systems = ranked.map((r) => r.system);
  const kinds = tab.kind_order || [];
  const labels = tab.kind_labels || {};
  const head = `<div class="kind-head"><div>Kind</div>${systems.map((s) => `<div>${escapeHtml(s.short || s.id)}</div>`).join("")}</div>`;
  const rows = kinds.map((kind) => {
    const cells = systems.map((s) => {
      const b = ((s.metrics || {}).by_kind || {})[kind] || {};
      let text = "—";
      if (b.label === "non_speech" && b.hallucination_rate != null) text = fmtRate(b.hallucination_rate);
      else if (b.wer != null || b.word_drop != null) text = `WER ${fmtRate(b.wer)}, drop ${fmtRate(b.word_drop)}`;
      return `<div class="mono" data-sys="${escapeAttr(s.short || s.id)}">${escapeHtml(text)}</div>`;
    }).join("");
    return `<div class="kind-row">
      <div><button type="button" data-kind="${kind}">${escapeHtml(labels[kind] || kind)}</button></div>
      ${cells}
    </div>`;
  }).join("");
  return `<div class="kind-table">${head}${rows}</div>`;
}

function renderMethod(data) {
  const m = data.method || {};
  const items = [
    ["Threshold", m.threshold_rule],
    ["Hallucination", m.hallucination],
    ["Vocal music", m.vocal_music],
    ["Test sets", m.in_distribution],
    ["Unseen sounds", m.out_of_distribution],
    ["Combined system", m.combination],
    ["Limits", m.limits],
  ].filter(([, t]) => t);
  const licenses = (data.licenses || [])
    .map((l) => {
      const label = `${l.source} — ${l.license}`;
      const link = l.url
        ? `<a href="${escapeAttr(l.url)}" target="_blank" rel="noopener noreferrer">${escapeHtml(label)}</a>`
        : escapeHtml(label);
      const credit = l.credit ? `<span class="license-credit">${escapeHtml(l.credit)}</span>` : "";
      return `<li>${link}${credit}</li>`;
    })
    .join("");
  return `
    <ol>
      ${items.map((t, i) => `
        <li>
          <div class="num">${String(i + 1).padStart(2, "0")}</div>
          <div>
            <h3>${escapeHtml(t[0])}</h3>
            <p>${escapeHtml(t[1])}</p>
          </div>
        </li>
      `).join("")}
    </ol>
    ${licenses ? `<ul class="licenses">${licenses}</ul>` : ""}
  `;
}

function flipReorder(container, newOrder) {
  const rows = [...container.querySelectorAll(".rank-row")];
  if (!rows.length) return;
  if (reduced) {
    newOrder.forEach((item) => {
      const row = container.querySelector(`[data-sys="${item.system.id}"]`);
      if (row) container.appendChild(row);
    });
    return;
  }
  const first = new Map(rows.map((r) => [r.dataset.sys, r.getBoundingClientRect()]));
  newOrder.forEach((item) => {
    const row = container.querySelector(`[data-sys="${item.system.id}"]`);
    if (row) container.appendChild(row);
  });
  rows.forEach((r) => {
    const prev = first.get(r.dataset.sys);
    if (!prev) return;
    const last = r.getBoundingClientRect();
    const dy = prev.top - last.top;
    if (Math.abs(dy) < 1) return;
    r.animate(
      [{ transform: `translateY(${dy}px)` }, { transform: "translateY(0)" }],
      { duration: 480, easing: "cubic-bezier(0.2, 0.7, 0.2, 1)" }
    );
  });
}

function applySort(key) {
  state.sortKey = key;
  const tab = currentTab();
  const ranked = sortSystems(tab, key);
  document.querySelectorAll("[data-sort]").forEach((btn) => {
    const on = btn.getAttribute("data-sort") === key;
    if (btn.hasAttribute("aria-pressed")) btn.setAttribute("aria-pressed", on);
    if (btn.hasAttribute("data-active")) btn.setAttribute("data-active", on);
  });
  const holder = $("#rank-rows");
  if (!holder) return;
  flipReorder(holder, ranked);
  ranked.forEach(({ system, rank }) => {
    const row = holder.querySelector(`[data-sys="${system.id}"]`);
    if (row) {
      row.setAttribute("data-rank", String(rank));
      const num = row.querySelector(".c-rank");
      if (num) num.textContent = String(rank).padStart(2, "0");
    }
  });
}

function bindChrome() {
  document.querySelectorAll("[data-tab]").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.getAttribute("data-tab")));
  });
  document.querySelectorAll("[data-also]").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.getAttribute("data-also")));
  });
  window.addEventListener("resize", layoutColumns, { passive: true });
}

function switchTab(id) {
  if (!id || id === state.tabId) {
    if (id === state.tabId) window.scrollTo({ top: 0, behavior: reduced ? "auto" : "smooth" });
    return;
  }
  state.tabId = id;
  state.kind = "all";
  state.clipId = null;
  render(state.data);
  window.scrollTo({ top: 0, behavior: "auto" });
}

function bindBoard() {
  document.querySelectorAll("[data-sort]").forEach((btn) => {
    btn.addEventListener("click", () => applySort(btn.getAttribute("data-sort")));
  });
  document.querySelectorAll("[data-kind]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.kind = btn.getAttribute("data-kind");
      const tab = currentTab();
      const still = filteredClips(tab).some((c) => c.id === state.clipId);
      if (!still) {
        const next = filteredClips(tab)[0];
        state.clipId = next ? next.id : state.clipId;
      }
      const filters = $(".filters");
      if (filters) {
        filters.querySelectorAll("[data-kind]").forEach((b) => {
          b.setAttribute("aria-pressed", b.getAttribute("data-kind") === state.kind);
        });
      }
      const oldList = $(".clip-list");
      if (oldList) oldList.outerHTML = renderClipList(tab);
      bindClipButtons();
      renderClipDetail(tab);
    });
  });
  bindClipButtons();
  const jump = document.querySelector("[data-jump]");
  if (jump) {
    jump.addEventListener("click", () => openMiss(jump.getAttribute("data-jump")));
  }
}

function refreshClipFilter() {
  const tab = currentTab();
  const filters = $(".filters");
  if (filters) {
    filters.querySelectorAll("[data-kind]").forEach((b) => {
      b.setAttribute("aria-pressed", b.getAttribute("data-kind") === state.kind);
    });
  }
  const oldList = $(".clip-list");
  if (oldList) oldList.outerHTML = renderClipList(tab);
  bindClipButtons();
  renderClipDetail(tab);
}

function openMiss(id) {
  state.kind = "deadair_miss";
  state.clipId = id;
  refreshClipFilter();
  const section = document.getElementById("clips");
  if (section) section.scrollIntoView({ block: "start", behavior: reduced ? "auto" : "smooth" });
}

function bindClipButtons() {
  document.querySelectorAll("[data-clip]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.clipId = btn.getAttribute("data-clip");
      document.querySelectorAll("[data-clip]").forEach((b) => {
        b.setAttribute("aria-current", b === btn ? "true" : "false");
      });
      renderClipDetail(currentTab());
    });
  });
}

function observeScroll() {
  const nodes = document.querySelectorAll(".scroll-in");
  if (reduced) {
    nodes.forEach((n) => n.classList.add("is-in"));
    return;
  }
  const io = new IntersectionObserver((entries) => {
    entries.forEach((e) => {
      if (e.isIntersecting) {
        e.target.classList.add("is-in");
        io.unobserve(e.target);
      }
    });
  }, { threshold: 0.12 });
  nodes.forEach((n) => io.observe(n));
}

function escapeHtml(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function escapeAttr(s) {
  return escapeHtml(s).replace(/'/g, "&#39;");
}

let hashBound = false;

function bindHash() {
  if (hashBound) return;
  hashBound = true;
  window.addEventListener("hashchange", () => {
    if (!state.data) return;
    const tab = hashTab();
    const clip = hashClip();
    const tabs = state.data.tabs || [];
    if (tab && tabs.some((t) => t.id === tab) && tab !== state.tabId) {
      state.tabId = tab;
      state.kind = "all";
      state.clipId = clip || null;
      render(state.data);
      return;
    }
    if (clip && clip !== state.clipId) {
      const cur = currentTab();
      if ((cur.clips || []).some((c) => c.id === clip)) {
        state.clipId = clip;
        document.querySelectorAll("[data-clip]").forEach((b) => {
          b.setAttribute("aria-current", b.getAttribute("data-clip") === clip ? "true" : "false");
        });
        renderClipDetail(cur);
      }
    }
  });
}

async function main() {
  const app = document.getElementById("app");
  try {
    const res = await fetch(DATA_URL);
    if (!res.ok) throw new Error(`Could not load ${DATA_URL} (${res.status})`);
    const data = await res.json();
    if (!data.metrics || (!data.tabs && !data.systems)) {
      throw new Error("eval.json is missing metrics and tabs or systems");
    }
    if (!data.tabs) {
      data.tabs = [{ id: "main", label: "Eval", status: "ready", eval: data.eval, systems: data.systems, extra_systems: data.extra_systems || [], clips: data.clips || [], kind_order: data.kind_order, kind_labels: data.kind_labels }];
    }
    render(data);
    bindHash();
  } catch (err) {
    app.innerHTML = `<p class="boot">Could not load the eval file. ${escapeHtml(err.message)}</p>`;
  }
}

main();
