#!/usr/bin/env python3
"""Audit text clipping and capture results-section screenshots."""
from __future__ import annotations

import json
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:4173"
OUT = Path("/workspace/deadair-site/screenshots")
OUT.mkdir(parents=True, exist_ok=True)

MOBILE = [
    {"name": "360", "w": 360, "h": 800, "mobile": True, "dsf": 2.625},
    {"name": "390", "w": 390, "h": 844, "mobile": True, "dsf": 2.625},
    {"name": "412", "w": 412, "h": 915, "mobile": True, "dsf": 2.625},
]
DESKTOP = [
    {"name": "768", "w": 768, "h": 1024, "mobile": False, "dsf": 1},
    {"name": "1024", "w": 1024, "h": 900, "mobile": False, "dsf": 1},
    {"name": "1440", "w": 1440, "h": 900, "mobile": False, "dsf": 1},
    {"name": "1920", "w": 1920, "h": 1080, "mobile": False, "dsf": 1},
]

AUDIT_JS = r"""
() => {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const flags = [];
  const round = (n) => Math.round(n * 10) / 10;

  const doc = document.documentElement;
  if (doc.scrollWidth > doc.clientWidth + 1) {
    flags.push({
      kind: "page-overflow-x",
      sel: "documentElement",
      scrollWidth: doc.scrollWidth,
      clientWidth: doc.clientWidth,
      excess: doc.scrollWidth - doc.clientWidth,
    });
  }

  const skipTag = new Set(["SCRIPT", "STYLE", "LINK", "META", "BR", "PATH", "RECT", "CIRCLE"]);
  const skipSel = (el) => {
    if (el.closest(".bar")) return true;
    if (el.matches("canvas, audio, video, svg, i")) return true;
    return false;
  };

  const cssPath = (el) => {
    if (el.id) return "#" + el.id;
    const parts = [];
    let n = el;
    while (n && n.nodeType === 1 && parts.length < 5) {
      let s = n.tagName.toLowerCase();
      if (n.className && typeof n.className === "string") {
        const c = n.className.trim().split(/\s+/).slice(0, 3).join(".");
        if (c) s += "." + c;
      }
      if (n.getAttribute("data-sys")) s += `[data-sys="${n.getAttribute("data-sys")}"]`;
      parts.unshift(s);
      n = n.parentElement;
    }
    return parts.join(" > ");
  };

  const isScrollContainer = (el) => {
    const ov = getComputedStyle(el).overflow + getComputedStyle(el).overflowY + getComputedStyle(el).overflowX;
    return /(auto|scroll)/.test(ov);
  };

  document.querySelectorAll("*").forEach((el) => {
    if (skipTag.has(el.tagName) || skipSel(el)) return;
    const cs = getComputedStyle(el);
    const r = el.getBoundingClientRect();
    if (r.width === 0 && r.height === 0) return;

    const clamp = cs.webkitLineClamp && cs.webkitLineClamp !== "none" ? cs.webkitLineClamp : "";
    const ellipsis = cs.textOverflow === "ellipsis";
    const ovX = cs.overflowX;
    const ovY = cs.overflowY;
    const hiddenX = ovX === "hidden" || ovX === "clip";
    const hiddenY = ovY === "hidden" || ovY === "clip";
    const sw = el.scrollWidth;
    const sh = el.scrollHeight;
    const cw = el.clientWidth;
    const ch = el.clientHeight;

    if (clamp) {
      flags.push({ kind: "line-clamp", sel: cssPath(el), clamp, text: (el.innerText || "").slice(0, 80) });
    }
    if (ellipsis) {
      flags.push({ kind: "ellipsis", sel: cssPath(el), text: (el.innerText || "").slice(0, 80) });
    }
    if (hiddenX && sw > cw + 1) {
      flags.push({ kind: "hidden-x", sel: cssPath(el), scrollWidth: sw, clientWidth: cw, excess: sw - cw, text: (el.innerText || "").slice(0, 80) });
    }
    if (hiddenY && sh > ch + 1 && !isScrollContainer(el)) {
      flags.push({ kind: "hidden-y", sel: cssPath(el), scrollHeight: sh, clientHeight: ch, excess: sh - ch, text: (el.innerText || "").slice(0, 80) });
    }

    // any box that extends past the viewport horizontally (layout overflow)
    const absLeft = r.left + window.scrollX;
    const absRight = r.right + window.scrollX;
    if (absRight > doc.clientWidth + 1 && r.width > 1) {
      // ignore fixed/sticky toolbars that are viewport-sized
      if (!(cs.position === "fixed" || cs.position === "sticky") && !isScrollContainer(el)) {
        // only flag if the element itself is wider than the viewport, not just a child of a scrolling area
        if (r.width > doc.clientWidth + 1 || absLeft < -1) {
          flags.push({ kind: "bbox-exceeds-viewport", sel: cssPath(el), left: round(absLeft), right: round(absRight), vw: doc.clientWidth, text: (el.innerText || "").slice(0, 40) });
        }
      }
    }
  });

  document.querySelectorAll(".rank-row, .rank-extra").forEach((card) => {
    const cr = card.getBoundingClientRect();
    const wrap = document.querySelector(".section .wrap") || document.querySelector(".wrap");
    const wr = wrap ? wrap.getBoundingClientRect() : null;
    if (card.scrollWidth > card.clientWidth + 1) {
      flags.push({ kind: "card-overflow-x", sel: cssPath(card), scrollWidth: card.scrollWidth, clientWidth: card.clientWidth, sys: card.getAttribute("data-sys") });
    }
    if (wr && (cr.left < wr.left - 1 || cr.right > wr.right + 1)) {
      flags.push({ kind: "card-exceeds-wrap", sel: cssPath(card), cardLeft: round(cr.left), cardRight: round(cr.right), wrapLeft: round(wr.left), wrapRight: round(wr.right), sys: card.getAttribute("data-sys") });
    }
    // children sticking out of the card
    card.querySelectorAll("*").forEach((el) => {
      if (el.closest(".bar")) return;
      const er = el.getBoundingClientRect();
      if (er.width === 0 && er.height === 0) return;
      if (er.right > cr.right + 1.5 || er.left < cr.left - 1.5) {
        flags.push({
          kind: "child-exceeds-card",
          sel: cssPath(el),
          sys: card.getAttribute("data-sys"),
          elLeft: round(er.left), elRight: round(er.right),
          cardLeft: round(cr.left), cardRight: round(cr.right),
          text: (el.innerText || "").slice(0, 40),
        });
      }
    });
  });

  // unique-ify
  const seen = new Set();
  const uniq = [];
  for (const f of flags) {
    const k = f.kind + "|" + f.sel + "|" + (f.text || "") + "|" + (f.sys || "");
    if (seen.has(k)) continue;
    seen.add(k);
    uniq.push(f);
  }
  return {
    innerWidth: vw,
    clientWidth: doc.clientWidth,
    scrollWidth: doc.scrollWidth,
    pageOverflowX: doc.scrollWidth - doc.clientWidth,
    wrapInner: (() => {
      const el = document.querySelector(".mast .wrap") || document.querySelector(".wrap");
      if (!el) return null;
      const cs = getComputedStyle(el);
      const b = el.getBoundingClientRect();
      return { w: Math.round(b.width), inner: Math.round(b.width - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight)), pad: parseFloat(cs.paddingLeft) };
    })(),
    nFlags: uniq.length,
    flags: uniq,
    cards: [...document.querySelectorAll(".rank-row, .rank-extra")].map((c) => {
      const b = c.getBoundingClientRect();
      return { sys: c.getAttribute("data-sys"), rank: c.getAttribute("data-rank"), w: Math.round(b.width), h: Math.round(b.height), x: Math.round(b.left) };
    }),
  };
}
"""


def apply_viewport(page, vp):
    page.set_viewport_size({"width": vp["w"], "height": vp["h"]})
    # Playwright set_viewport_size doesn't set isMobile/dsf; use CDP
    client = page.context.new_cdp_session(page)
    client.send(
        "Emulation.setDeviceMetricsOverride",
        {
            "width": vp["w"],
            "height": vp["h"],
            "deviceScaleFactor": vp["dsf"],
            "mobile": vp["mobile"],
            "screenWidth": vp["w"],
            "screenHeight": vp["h"],
        },
    )
    if vp["mobile"]:
        client.send("Emulation.setTouchEmulationEnabled", {"enabled": True})
    return client


def wait_ready(page):
    page.wait_for_selector(".brand, .coming", timeout=8000)
    page.wait_for_timeout(900)


def audit(page):
    return page.evaluate(AUDIT_JS)


def shot_results(page, prefix):
    page.evaluate("document.getElementById('ranking')?.scrollIntoView()")
    page.wait_for_timeout(200)
    ranking = page.query_selector("#ranking")
    if ranking:
        ranking.screenshot(path=str(OUT / f"{prefix}-results.png"))
    cards = page.query_selector_all(".rank-row, .rank-extra")
    for i, card in enumerate(cards, 1):
        sys_id = card.get_attribute("data-sys") or f"row{i}"
        card.scroll_into_view_if_needed()
        page.wait_for_timeout(80)
        card.screenshot(path=str(OUT / f"{prefix}-card-{sys_id}.png"))


def main():
    import sys
    tag = sys.argv[1] if len(sys.argv) > 1 else "after"
    report = {}
    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            channel="chrome",
            args=["--hide-scrollbars", "--no-sandbox", "--disable-dev-shm-usage"],
        )
        context = browser.new_context(
            device_scale_factor=1,
            has_touch=False,
            is_mobile=False,
        )
        page = context.new_page()

        viewports = MOBILE + DESKTOP
        for vp in viewports:
            # New page per viewport so device flags stay clean
            pg = context.new_page() if vp is viewports[0] else context.new_page()
            if vp["mobile"]:
                pg.close()
                ctx = browser.new_context(
                    viewport={"width": vp["w"], "height": vp["h"]},
                    device_scale_factor=vp["dsf"],
                    is_mobile=True,
                    has_touch=True,
                    user_agent="Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Mobile Safari/537.36",
                )
            else:
                pg.close()
                ctx = browser.new_context(
                    viewport={"width": vp["w"], "height": vp["h"]},
                    device_scale_factor=vp["dsf"],
                    is_mobile=False,
                    has_touch=False,
                )
            pg = ctx.new_page()
            apply_viewport(pg, vp)

            # in-distribution
            pg.goto(f"{BASE}/?shot=1", wait_until="domcontentloaded")
            wait_ready(pg)
            ind = audit(pg)
            shot_results(pg, f"{tag}-{vp['name']}-ind")

            # ood + miss clip (longest / failure)
            pg.goto(f"{BASE}/?shot=1#tab=ood&clip=ood-snr_0-0007", wait_until="domcontentloaded")
            wait_ready(pg)
            ood = audit(pg)
            shot_results(pg, f"{tag}-{vp['name']}-ood")
            # drill-down
            pg.evaluate("document.getElementById('clips')?.scrollIntoView()")
            pg.wait_for_timeout(250)
            clips = pg.query_selector("#clips")
            if clips:
                clips.screenshot(path=str(OUT / f"{tag}-{vp['name']}-ood-clips.png"))
            ood["nFlagsAfterClips"] = audit(pg)["nFlags"]
            ood["flagsAtClips"] = audit(pg)["flags"]

            # a long invented transcript on in-dist if available
            report[vp["name"]] = {
                "viewport": vp,
                "ind": {k: ind[k] for k in ind},
                "ood": {k: ood[k] for k in ood},
            }
            print(
                f"{tag} {vp['name']}: ind flags={ind['nFlags']} overflowX={ind['pageOverflowX']} "
                f"cards={len(ind['cards'])}; ood flags={ood['nFlags']} overflowX={ood['pageOverflowX']}"
            )
            for f in ind["flags"] + ood["flags"]:
                print("  ", f["kind"], f.get("sel", ""), f.get("text", "")[:60], f.get("sys", ""))
            ctx.close()

        browser.close()

    dest = OUT / f"qa-flags-{tag}.json"
    dest.write_text(json.dumps(report, indent=2))
    print("wrote", dest)
    # totals
    total = 0
    by_kind = {}
    for vp in report.values():
        for side in ("ind", "ood"):
            for f in vp[side].get("flags") or []:
                total += 1
                by_kind[f["kind"]] = by_kind.get(f["kind"], 0) + 1
    print("TOTAL flags", total, by_kind)


if __name__ == "__main__":
    main()
