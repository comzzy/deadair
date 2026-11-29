import { spawn } from "node:child_process";
import { writeFile, mkdir } from "node:fs/promises";

const PORT = 9226;
const BASE = "http://127.0.0.1:4173";
const OUT = "/workspace/deadair-site/screenshots";
const USER = "/tmp/da-chrome-qa2";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function waitJson(url, tries = 50) {
  for (let i = 0; i < tries; i++) {
    try {
      const res = await fetch(url);
      if (res.ok) return await res.json();
    } catch {}
    await sleep(150);
  }
  throw new Error(`CDP not ready: ${url}`);
}

class Cdp {
  constructor(ws) {
    this.ws = ws;
    this.id = 0;
    this.sessionId = null;
    this.pending = new Map();
    this.events = new Map();
    ws.addEventListener("message", (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(JSON.stringify(msg.error)));
        else resolve(msg.result);
      } else if (msg.method) {
        (this.events.get(msg.method) || []).forEach((fn) => fn(msg.params || {}));
      }
    });
  }
  send(method, params = {}, session = true) {
    const id = ++this.id;
    const payload = { id, method, params };
    if (session && this.sessionId && !method.startsWith("Target.")) payload.sessionId = this.sessionId;
    this.ws.send(JSON.stringify(payload));
    return new Promise((resolve, reject) => this.pending.set(id, { resolve, reject }));
  }
  on(method, fn) {
    const arr = this.events.get(method) || [];
    arr.push(fn);
    this.events.set(method, arr);
  }
}

async function connect(url) {
  const ws = new WebSocket(url);
  await new Promise((resolve, reject) => {
    ws.addEventListener("open", resolve, { once: true });
    ws.addEventListener("error", reject, { once: true });
  });
  return new Cdp(ws);
}

async function measure(cdp) {
  const { result } = await cdp.send("Runtime.evaluate", {
    awaitPromise: true,
    returnByValue: true,
    expression: `(() => {
      const w = window.innerWidth;
      const doc = document.documentElement;
      const overflowX = doc.scrollWidth - doc.clientWidth;
      const wraps = [...document.querySelectorAll('.wrap')].map(el => {
        const b = el.getBoundingClientRect();
        const cs = getComputedStyle(el);
        const padL = parseFloat(cs.paddingLeft)||0;
        const padR = parseFloat(cs.paddingRight)||0;
        return { w: Math.round(b.width), inner: Math.round(b.width-padL-padR), x: Math.round(b.left), pad: padL };
      });
      const uniqueInner = [...new Set(wraps.map(x => x.inner))];
      const rows = [...document.querySelectorAll('.rank-row, .rank-extra')];
      const align = rows.slice(0,2).map(r => [...r.children].map(c => {
        const b = c.getBoundingClientRect();
        return { cls: (c.className||'').toString().split(' ')[0], x: Math.round(b.left), w: Math.round(b.width) };
      }));
      const overlap = (a, b) => a.left < b.right - 0.5 && b.left < a.right - 0.5 && a.top < b.bottom - 0.5 && b.top < a.bottom - 0.5;
      const box = (el) => {
        const r = el.getBoundingClientRect();
        return { left: r.left, right: r.right, top: r.top, bottom: r.bottom, w: r.width, h: r.height, t: (el.innerText||'').trim().slice(0,40) };
      };
      const issues = [];
      if (overflowX > 1) issues.push('overflowX=' + overflowX);
      const headCells = [...document.querySelectorAll('.rank-head > *')].filter(el => getComputedStyle(el).display !== 'none').map(box);
      for (let i = 0; i < headCells.length; i++) {
        for (let j = i+1; j < headCells.length; j++) {
          if (overlap(headCells[i], headCells[j])) issues.push('head overlap: '+headCells[i].t+' / '+headCells[j].t);
        }
      }
      document.querySelectorAll('.rank-row, .rank-extra').forEach((row) => {
        const cells = [...row.querySelectorAll('.c-metric, .c-sys, .c-rank')].map(box);
        for (let i = 0; i < cells.length; i++) {
          for (let j = i+1; j < cells.length; j++) {
            if (overlap(cells[i], cells[j])) issues.push((row.dataset.sys||'row')+' cell overlap: '+cells[i].t+' / '+cells[j].t);
          }
        }
        row.querySelectorAll('.c-metric').forEach((cell) => {
          const label = cell.querySelector('.metric-label');
          const val = cell.querySelector('[data-val]');
          const sub = cell.querySelector('.metric-sub');
          if (label && getComputedStyle(label).display !== 'none' && val && overlap(box(label), box(val))) {
            issues.push((row.dataset.sys||'row')+' label/value overlap: '+label.textContent+' / '+val.textContent);
          }
          if (label && sub && getComputedStyle(label).display !== 'none' && overlap(box(label), box(sub))) {
            issues.push((row.dataset.sys||'row')+' label/sub overlap: '+label.textContent+' / '+sub.textContent);
          }
          const textOverflow = [...cell.querySelectorAll('.metric-label, [data-val], .metric-sub')].filter((el) => {
            if (getComputedStyle(el).display === 'none') return false;
            return el.scrollWidth > el.clientWidth + 1;
          }).map((el) => el.textContent.trim());
          if (textOverflow.length) issues.push((row.dataset.sys||'row')+' text overflow: '+textOverflow.join(' | '));
        });
      });
      const cardMode = getComputedStyle(document.querySelector('.rank-head')||document.body).display === 'none';
      return {
        innerWidth: w,
        clientWidth: doc.clientWidth,
        scrollWidth: doc.scrollWidth,
        overflowX,
        uniqueInner,
        wraps: wraps[0],
        cardMode,
        systems: [...document.querySelectorAll('.rank-row .sys-name, .rank-extra .sys-name')].map(e => e.textContent.trim()),
        metrics: [...document.querySelectorAll('.rank-row[data-sys="deadair"] [data-val]')].map(e => e.textContent.trim()),
        vanillaMetrics: [...document.querySelectorAll('.rank-row[data-sys="vanilla"] [data-val]')].map(e => e.textContent.trim()),
        tabs: [...document.querySelectorAll('[data-tab]')].map(b => b.textContent.trim() + ':' + b.getAttribute('aria-selected')),
        clip: document.querySelector('.clip-kicker') && document.querySelector('.clip-kicker').textContent.trim(),
        invented: [...document.querySelectorAll('.tcol')].map(c => ({sys: c.dataset.sys, t: (c.querySelector('.tbody')||{}).textContent})),
        banner: (document.querySelector('.miss-banner')||{}).innerText || '',
        align,
        bg: getComputedStyle(document.body).backgroundColor,
        font: getComputedStyle(document.body).fontFamily,
        issues,
      };
    })()`,
  });
  return result.value;
}

async function setViewport(cdp, width, height, mobile) {
  try { await cdp.send("Emulation.clearDeviceMetricsOverride"); } catch {}
  await cdp.send("Emulation.setDeviceMetricsOverride", {
    width,
    height,
    deviceScaleFactor: 1,
    mobile: !!mobile,
    screenWidth: width,
    screenHeight: height,
  });
}

async function goto(cdp, url, waitMs, vp) {
  await cdp.send("Page.navigate", { url });
  await Promise.race([
    new Promise((resolve) => cdp.on("Page.loadEventFired", () => resolve())),
    sleep(8000),
  ]);
  if (vp) await setViewport(cdp, vp.w, vp.h, vp.mobile);
  await cdp.send("Runtime.evaluate", {
    awaitPromise: true,
    expression: `Promise.all([
      document.fonts && document.fonts.ready,
      (async () => {
        const start = Date.now();
        while (!document.querySelector('.brand, .coming') && Date.now()-start < 6000) {
          await new Promise(r => setTimeout(r, 50));
        }
      })()
    ])`,
  });
  if (vp) await setViewport(cdp, vp.w, vp.h, vp.mobile);
  await cdp.send("Runtime.evaluate", { expression: "window.scrollTo(0,0)" });
  await sleep(waitMs);
}

async function screenshot(cdp, path, width, height, full = false, opts = {}) {
  if (!opts.keepScroll) {
    await cdp.send("Runtime.evaluate", { expression: "window.scrollTo(0,0)" });
    await sleep(50);
  }
  if (full) {
    const { result } = await cdp.send("Runtime.evaluate", {
      returnByValue: true,
      expression: `Math.max(document.documentElement.scrollHeight, document.body.scrollHeight)`,
    });
    const h = Math.min(Math.max(result.value || 2000, height), 16000);
    await setViewport(cdp, width, h, width <= 600);
    await sleep(250);
    const { data } = await cdp.send("Page.captureScreenshot", {
      format: "png",
      fromSurface: true,
      captureBeyondViewport: false,
    });
    await writeFile(path, Buffer.from(data, "base64"));
    await setViewport(cdp, width, height, width <= 600);
  } else {
    const { data } = await cdp.send("Page.captureScreenshot", {
      format: "png",
      fromSurface: true,
      captureBeyondViewport: false,
    });
    await writeFile(path, Buffer.from(data, "base64"));
  }
  console.log("wrote", path);
}

async function main() {
  await mkdir(OUT, { recursive: true });
  const chrome = spawn("google-chrome", [
    "--headless=new",
    "--disable-gpu",
    "--no-sandbox",
    "--disable-dev-shm-usage",
    `--remote-debugging-port=${PORT}`,
    `--user-data-dir=${USER}`,
    "--hide-scrollbars",
    "--window-size=1440,900",
    "about:blank",
  ], { stdio: ["ignore", "pipe", "pipe"] });
  chrome.stderr.on("data", (d) => {
    const s = d.toString();
    if (/DevTools listening|FATAL/i.test(s)) process.stderr.write(s);
  });
  try {
    const ver = await waitJson(`http://127.0.0.1:${PORT}/json/version`);
    const cdp = await connect(ver.webSocketDebuggerUrl);
    await cdp.send("Target.setDiscoverTargets", { discover: true }, false);
    const { targetId } = await cdp.send("Target.createTarget", { url: "about:blank" }, false);
    const { sessionId } = await cdp.send("Target.attachToTarget", { targetId, flatten: true }, false);
    cdp.sessionId = sessionId;
    await cdp.send("Page.enable");
    await cdp.send("Runtime.enable");

    const viewports = [
      { w: 360, h: 800, mobile: true, name: "mobile-360" },
      { w: 390, h: 844, mobile: true, name: "mobile-390" },
      { w: 412, h: 915, mobile: true, name: "mobile-412" },
      { w: 768, h: 1024, mobile: false, name: "tablet-768" },
      { w: 1024, h: 900, mobile: false, name: "tablet-1024" },
      { w: 1440, h: 900, mobile: false, name: "desktop-1440" },
      { w: 1920, h: 1080, mobile: false, name: "desktop-1920" },
    ];

    const report = {};
    for (const vp of viewports) {
      await goto(cdp, `${BASE}/?shot=1`, 1700, vp);
      report[vp.name] = await measure(cdp);
      await screenshot(cdp, `${OUT}/${vp.name}.png`, vp.w, vp.h, false);
      if ([360, 390, 412, 768, 1440, 1920].includes(vp.w)) {
        await screenshot(cdp, `${OUT}/${vp.name}-full.png`, vp.w, vp.h, true);
      }
    }

    await goto(cdp, `${BASE}/?shot=intro`, 800, { w: 1440, h: 900, mobile: false });
    report["frame-intro"] = await measure(cdp);
    await screenshot(cdp, `${OUT}/frame-intro.png`, 1440, 900, false);

    await goto(cdp, `${BASE}/?shot=type#clip=test-silence_30-0001`, 900, { w: 1440, h: 900, mobile: false });
    await cdp.send("Runtime.evaluate", { expression: `document.getElementById('clips')?.scrollIntoView()` });
    await sleep(300);
    report["frame-type"] = await measure(cdp);
    await screenshot(cdp, `${OUT}/frame-type.png`, 1440, 900, false, { keepScroll: true });

    await goto(cdp, `${BASE}/?shot=1#clip=test-silence_30-0001`, 1700, { w: 1440, h: 900, mobile: false });
    await cdp.send("Runtime.evaluate", { expression: `document.getElementById('clips')?.scrollIntoView()` });
    await sleep(300);
    await screenshot(cdp, `${OUT}/desktop-1440-clips.png`, 1440, 900, false, { keepScroll: true });

    await goto(cdp, `${BASE}/?shot=1#tab=ood&clip=ood-snr_0-0007`, 1800, { w: 1440, h: 900, mobile: false });
    report["ood-1440"] = await measure(cdp);
    await screenshot(cdp, `${OUT}/ood-1440.png`, 1440, 900, false);
    await cdp.send("Runtime.evaluate", { expression: `document.getElementById('clips')?.scrollIntoView()` });
    await sleep(300);
    await screenshot(cdp, `${OUT}/ood-1440-miss.png`, 1440, 900, false, { keepScroll: true });

    await goto(cdp, `${BASE}/?shot=1#tab=ood&clip=ood-snr_0-0007`, 1800, { w: 390, h: 844, mobile: true });
    report["ood-390"] = await measure(cdp);
    await screenshot(cdp, `${OUT}/ood-390.png`, 390, 844, false);
    await screenshot(cdp, `${OUT}/ood-390-full.png`, 390, 844, true);
    await cdp.send("Runtime.evaluate", { expression: `document.getElementById('clips')?.scrollIntoView()` });
    await sleep(300);
    await screenshot(cdp, `${OUT}/ood-390-miss.png`, 390, 844, false, { keepScroll: true });

    await writeFile(`${OUT}/qa-report.json`, JSON.stringify(report, null, 2));
    await writeFile("/workspace/deadair-site-keep/qa-report.json", JSON.stringify(report, null, 2));
    for (const [k, v] of Object.entries(report)) {
      console.log(k, JSON.stringify({
        w: v.innerWidth, overflowX: v.overflowX, inner: v.uniqueInner, wrap: v.wraps,
        systems: v.systems, da: v.metrics, van: v.vanillaMetrics, cardMode: v.cardMode, issues: v.issues, banner: (v.banner||"").slice(0,80),
        bg: v.bg, font: v.font, invented: v.invented, tabs: v.tabs, clip: v.clip
      }));
    }
    cdp.ws.close();
  } finally {
    chrome.kill("SIGTERM");
  }
}

main().catch((err) => { console.error(err); process.exit(1); });
