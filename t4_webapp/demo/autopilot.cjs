// CX Pulse T4 demo autopilot: plays the whole demo in a clean Chrome window (no extensions), with a drawn cursor and
// a caption per scene, while Recordly (or --record) films it.
//
//   node autopilot.cjs              visible fullscreen window; start Recordly, then press Enter here
//   node autopilot.cjs --record     same, records the window itself to demo/out/cx-pulse-demo.webm (needs ffmpeg)
//   node autopilot.cjs --fast       short pauses (rehearsal)     --headless   no window (rehearsal)
//   node autopilot.cjs --no-agent   skip the agent scene         --no-captions
//
// Needs the app running: API on :8000, web on :3000 (CX_URL to change). The agent scene only plays when the agent
// answers through Bedrock; otherwise it is skipped with a warning (the demo never fakes an answer).
const puppeteer = require("puppeteer-core");
const path = require("path");
const fs = require("fs");
const readline = require("readline");

const URL = process.env.CX_URL || "http://localhost:3000";
const API = process.env.CX_API || "http://localhost:8000";
const arg = (f) => process.argv.includes(f);
const FAST = arg("--fast");
const HEADLESS = arg("--headless");
const RECORD = arg("--record");
const CAPTIONS = !arg("--no-captions");
const W = 1920, H = 1200;

const GOV = { id: "TN-42", name: "Kasserine", lon: 8.75, lat: 35.18 };
const SITE = { id: "Z42_0032" };

// PACE stretches every pause (1 = rehearsal timing). 1.45 gives about 3 min without the agent, 3.5 min with it.
const PACE = Number(process.env.DEMO_PACE || 1.45);
const sleep = (ms) => new Promise((r) => setTimeout(r, FAST ? Math.min(ms, 400) : ms * PACE));
const log = (s) => console.log(`[${new Date().toISOString().slice(11, 19)}] ${s}`);

// Drawn cursor and click ripple: puppeteer moves a virtual mouse that Recordly cannot see, so the page draws one.
const OVERLAY = `(() => {
  if (window.__cxDemo) return; window.__cxDemo = true;
  const add = () => {
    const st = document.createElement("style");
    st.textContent = \`
      #cxd-cursor{position:fixed;z-index:2147483647;left:0;top:0;width:26px;height:26px;pointer-events:none;
        transform:translate(-4px,-2px);transition:transform .05s linear;filter:drop-shadow(0 2px 3px rgb(0 0 0/.35))}
      .cxd-ripple{position:fixed;z-index:2147483646;width:44px;height:44px;margin:-22px 0 0 -22px;border-radius:50%;
        border:3px solid #ff7900;pointer-events:none;animation:cxd-r .6s ease-out forwards}
      @keyframes cxd-r{from{transform:scale(.3);opacity:1}to{transform:scale(1.4);opacity:0}}
      #cxd-cap{position:fixed;z-index:2147483645;left:50%;bottom:28px;transform:translateX(-50%);max-width:1100px;
        background:rgb(20 20 20/.86);color:#fff;font:500 22px/1.35 system-ui,sans-serif;padding:12px 22px;
        border-radius:12px;opacity:0;transition:opacity .5s;pointer-events:none;text-align:center}
      #cxd-cap b{color:#ff9a3d}\`;
    document.head.appendChild(st);
    const c = document.createElement("div"); c.id = "cxd-cursor";
    c.innerHTML = '<svg viewBox="0 0 24 24" width="26" height="26"><path d="M4 2l16 10.5-7 1.3 4 7.4-3 1.6-4-7.5-6 4.7z" fill="#111" stroke="#fff" stroke-width="1.6" stroke-linejoin="round"/></svg>';
    document.body.appendChild(c);
    const cap = document.createElement("div"); cap.id = "cxd-cap"; document.body.appendChild(cap);
    const pos = window.__cxdPos || [${W / 2}, ${H / 2}];
    c.style.transform = "translate(" + (pos[0] - 4) + "px," + (pos[1] - 2) + "px)";
    addEventListener("mousemove", (e) => { window.__cxdPos = [e.clientX, e.clientY];
      c.style.transform = "translate(" + (e.clientX - 4) + "px," + (e.clientY - 2) + "px)"; }, true);
    addEventListener("mousedown", (e) => { const r = document.createElement("div"); r.className = "cxd-ripple";
      r.style.left = e.clientX + "px"; r.style.top = e.clientY + "px"; document.body.appendChild(r);
      setTimeout(() => r.remove(), 700); }, true);
  };
  document.readyState === "loading" ? addEventListener("DOMContentLoaded", add) : add();
})();`;

async function main() {
  // 1) warm up every page so the dev server has compiled them before filming
  log("Warming up the pages…");
  for (const p of ["/", `/?gov=${GOV.id}`, "/actions", "/client", "/reseau", "/comparer", "/suivi"]) {
    await fetch(URL + p).catch(() => { throw new Error(`The web app does not answer on ${URL}: start it first.`); });
  }
  const agentOk = !arg("--no-agent") && (await probeAgent());
  if (!agentOk && !arg("--no-agent")) log("⚠ Agent not answering through Bedrock: the agent scene will be skipped.");

  const browser = await puppeteer.launch({
    executablePath: process.env.CHROME || "/usr/bin/google-chrome",
    headless: HEADLESS,
    defaultViewport: HEADLESS ? { width: W, height: H } : null, // visible: the page fills the fullscreen window
    userDataDir: fs.mkdtempSync("/tmp/cx-demo-profile-"), // clean profile: no extensions, no saved chat
    ignoreDefaultArgs: ["--enable-automation"],
    args: [`--window-size=${W},${H}`, "--window-position=0,0", ...(HEADLESS ? [] : ["--start-fullscreen"]),
           "--no-first-run", "--no-default-browser-check", "--disable-infobars", "--hide-scrollbars"],
  });
  const [page] = await browser.pages();
  await page.evaluateOnNewDocument(OVERLAY);
  page.on("pageerror", (e) => log("page error: " + e.message));
  await page.goto(URL + "/actions", { waitUntil: "networkidle0" }); // neutral page while you get ready

  if (!HEADLESS && !RECORD) {
    await waitEnter("Window ready. Start recording in Recordly (whole screen), then press Enter here to play the demo…");
    await sleep(1500);
  }
  let rec;
  if (RECORD) {
    fs.mkdirSync(path.join(__dirname, "out"), { recursive: true });
    rec = await recorder(page, path.join(__dirname, "out"));
    log("Recording…");
  }
  const t0 = Date.now();
  try {
    await play(page, agentOk);
  } finally {
    if (rec) await rec.stop();
    log(`Demo finished in ${Math.round((Date.now() - t0) / 1000)} s. ${RECORD ? "" : "Stop Recordly now."}`);
    await sleep(1500);
    await browser.close();
  }
}

// ---------------------------------------------------------------------------------------------- the demo itself
async function play(page, agentOk) {
  const ui = helpers(page);

  // Scene 1 — the map: globe, then Tunisia
  await page.goto(URL + "/", { waitUntil: "domcontentloaded" });
  await page.waitForFunction(() => window.__cxMap && window.__cxMap.loaded(), { timeout: 60000 });
  await ui.caption("<b>CX Pulse</b> · churn (T1), motifs de contact (T2) et QoE (T3) réunis sur une carte");
  await sleep(7000);

  await ui.caption("Couche <b>Risque de churn</b> : part de clients dans le top 5 % national à risque");
  await ui.hoverMap(GOV.lon, GOV.lat); await sleep(2500);
  await ui.layer("Dégradation radio");
  await ui.caption("Même carte, couche <b>Dégradation radio</b> : Kasserine est rouge sur les deux");
  await sleep(4000);
  await ui.layer("Score QoE (T3)"); await sleep(3000);
  await ui.layer("Risque de churn (T1)"); await sleep(1500);

  // Scene 2 — drill down: gouvernorat in 3D, then a site
  await ui.caption(`Clic sur <b>${GOV.name}</b> : les délégations montent selon leur niveau de risque`);
  await ui.clickMap(GOV.lon, GOV.lat);
  await page.waitForFunction((g) => location.search.includes(g), {}, GOV.id);
  await sleep(5500);
  const site = await page.evaluate(async (api, id) => {
    const r = await fetch(`/api/sites?layer=churn&gov=TN-42`).then((x) => x.json());
    return r.find((s) => s.site === id);
  }, API, SITE.id);
  await ui.caption(`Site <b>${SITE.id}</b> : 60 % de ses clients à risque, heures chargées dégradées semaine après semaine`);
  await ui.clickMap(site.longitude, site.latitude);
  await page.waitForFunction((s) => location.search.includes(s), { timeout: 8000 }, SITE.id).catch(() => log("site click missed"));
  await sleep(4500);
  await ui.scrollIn('[aria-label*="site" i], aside, [data-slot="sheet-content"]', 500); await sleep(4000);

  // Scene 3 — actions: who to call first in Kasserine
  await ui.caption("<b>Actions</b> : qui appeler en premier, quels sites réparer, quel segment cibler, avec les chiffres");
  await ui.click('a[href^="/actions"]'); await page.waitForFunction(() => location.pathname === "/actions");
  await sleep(2500);
  await ui.click('[aria-label="Gouvernorat"]'); await sleep(800);
  await ui.clickText("[role=option]", GOV.name);
  await page.waitForFunction((g) => location.search.includes(g), {}, GOV.id);
  await sleep(4000);
  await ui.clickText("button[role=tab]", "Quels sites réparer"); await sleep(4000);
  await ui.clickText("button[role=tab]", "Quel segment cibler"); await sleep(4000);
  await ui.clickText("button[role=tab]", "Qui appeler en premier"); await sleep(2500);

  // Scene 4 — the customer view
  await ui.caption("<b>Vue client</b> : risque de churn, prochain motif probable, QoE et ce qui la tire vers le bas");
  await ui.click('a[href^="/client/MSI_"]');
  await page.waitForFunction(() => location.pathname.startsWith("/client/MSI_"));
  log("Customer: " + (await page.evaluate(() => location.pathname.split("/").pop())));
  await sleep(5000);
  await ui.caption("Le <b>conseil commercial</b> suit des règles : motif technique + QoE basse = ne rien vendre, réparer d'abord");
  await sleep(4500);
  await ui.scrollPage(650); await sleep(4500);
  await ui.scrollPage(650); await sleep(4000);
  await ui.scrollPage(-1300); await sleep(1500);

  // Scene 5 — the agent (Bedrock), only if it really answers
  if (agentOk) {
    await ui.caption("<b>Agent CX</b> (Amazon Bedrock) : il répond avec les chiffres de l'application et leurs sources");
    await ui.click("button.aui-modal-button"); await sleep(2000);
    await ui.clickText("[role=dialog] button.text-left", "Quelle offre proposer");
    await page.waitForFunction(() => /Vérifié dans les données/.test(document.querySelector("[role=dialog]")?.innerText || ""),
      { timeout: 60000 }).catch(() => log("agent answer took too long"));
    await sleep(9000);
    await ui.click("button.aui-modal-button"); await sleep(1500);
  }

  // Scene 6 — network and comparison
  await ui.caption("<b>Réseau</b> : sites dégradés, causes, et l'effet attendu d'une réparation");
  await ui.click('a[href^="/reseau"]'); await page.waitForFunction(() => location.pathname === "/reseau");
  await sleep(5000); await ui.scrollPage(600); await sleep(4000);
  await ui.caption("<b>Comparer</b> deux gouvernorats côte à côte");
  await ui.click('a[href^="/comparer"]'); await page.waitForFunction(() => location.pathname === "/comparer");
  await sleep(6000);

  // Back to the map
  await ui.caption("<b>CX Pulse</b> · savoir pourquoi avant de vendre");
  await ui.click('a[href="/"]:not([aria-label])'); await page.waitForFunction(() => location.pathname === "/");
  await sleep(1500);
  await ui.clickText("button", "Vue initiale").catch(() => {});
  await sleep(5000);
  await ui.caption(null);
  await sleep(1000);
}

// ---------------------------------------------------------------------------------------------- helpers
function helpers(page) {
  let pos = [W / 2, H / 2];
  const moveTo = async (x, y) => {
    const steps = FAST ? 5 : Math.max(18, Math.round(Math.hypot(x - pos[0], y - pos[1]) / 22));
    for (let i = 1; i <= steps; i++) {
      const t = i / steps, e = t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2; // ease in-out
      await page.mouse.move(pos[0] + (x - pos[0]) * e, pos[1] + (y - pos[1]) * e);
      await new Promise((r) => setTimeout(r, FAST ? 2 : 14));
    }
    pos = [x, y];
  };
  const clickAt = async (x, y) => { await moveTo(x, y); await sleep(250); await page.mouse.click(x, y); };
  const center = async (h) => {
    await h.evaluate((el) => el.scrollIntoView({ block: "nearest", behavior: "instant" }));
    const b = await h.boundingBox(); if (!b) throw new Error("element not visible");
    return [b.x + b.width / 2, b.y + b.height / 2];
  };
  const project = (lon, lat) => page.evaluate((lon, lat) => {
    const p = window.__cxMap.project([lon, lat]); const r = window.__cxMap.getCanvas().getBoundingClientRect();
    return [r.left + p.x, r.top + p.y];
  }, lon, lat);
  return {
    async caption(html) {
      if (!CAPTIONS) return;
      await page.evaluate((html) => {
        const c = document.getElementById("cxd-cap"); if (!c) return;
        if (!html) { c.style.opacity = "0"; return; }
        c.style.opacity = "0"; setTimeout(() => { c.innerHTML = html; c.style.opacity = "1"; }, 300);
      }, html);
    },
    async click(sel) { const h = await page.waitForSelector(sel, { visible: true, timeout: 15000 }); await clickAt(...(await center(h))); },
    async clickText(sel, text) {
      await page.waitForFunction((s, t) => [...document.querySelectorAll(s)].some((e) => e.innerText.includes(t)), { timeout: 15000 }, sel, text);
      const hs = await page.$$(sel);
      for (const h of hs) if ((await h.evaluate((e) => e.innerText)).includes(text)) return clickAt(...(await center(h)));
    },
    async layer(name) {
      await this.click('[aria-label="Couche de la carte"]'); await sleep(700);
      await this.clickText("[role=option]", name); await sleep(400);
    },
    async hoverMap(lon, lat) { await moveTo(...(await project(lon, lat))); },
    async clickMap(lon, lat) { await clickAt(...(await project(lon, lat))); },
    async scrollPage(dy) {
      await page.evaluate((dy) => {
        const m = document.querySelector("main") ; const t = m && m.scrollHeight > m.clientHeight + 10 ? m : document.scrollingElement;
        t.scrollBy({ top: dy, behavior: "smooth" });
      }, dy);
    },
    async scrollIn(sel, dy) {
      await page.evaluate((sel, dy) => {
        const els = [...document.querySelectorAll(sel)].flatMap((e) => [e, ...e.querySelectorAll("*")]);
        const t = els.find((e) => e.scrollHeight > e.clientHeight + 40 && getComputedStyle(e).overflowY.match(/auto|scroll/));
        t?.scrollBy({ top: dy, behavior: "smooth" });
      }, sel, dy);
    },
  };
}

async function probeAgent() {
  try {
    const r = await fetch(API + "/agent/chat", { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ messages: [{ role: "user", content: "Combien de clients ?" }] }), signal: AbortSignal.timeout(60000) });
    const j = await r.json();
    return r.ok && j.mode === "bedrock";
  } catch { return false; }
}

// Our own recorder: every frame Chrome paints is saved with its timestamp, then ffmpeg builds an MP4 with the real
// durations (still moments keep their length; nothing depends on encoding speed during the demo).
async function recorder(page, outDir) {
  const { execFileSync } = require("child_process");
  const dir = fs.mkdtempSync("/tmp/cx-demo-frames-");
  const cdp = await page.createCDPSession();
  const frames = [];
  cdp.on("Page.screencastFrame", ({ data, metadata, sessionId }) => {
    const f = path.join(dir, `${String(frames.length).padStart(6, "0")}.jpg`);
    fs.writeFileSync(f, Buffer.from(data, "base64"));
    frames.push([f, metadata.timestamp]);
    cdp.send("Page.screencastFrameAck", { sessionId }).catch(() => {});
  });
  await cdp.send("Page.startScreencast", { format: "jpeg", quality: 92, maxWidth: W, maxHeight: H, everyNthFrame: 1 });
  return {
    async stop() {
      await cdp.send("Page.stopScreencast").catch(() => {});
      const end = Date.now() / 1000;
      const list = frames.map(([f, t], i) => `file '${f}'\nduration ${((frames[i + 1]?.[1] ?? end) - t).toFixed(4)}`);
      list.push(`file '${frames.at(-1)[0]}'`);
      fs.writeFileSync(path.join(dir, "list.txt"), list.join("\n") + "\n");
      const out = path.join(outDir, "cx-pulse-demo.mp4");
      log(`Encoding ${frames.length} frames…`);
      execFileSync("ffmpeg", ["-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", path.join(dir, "list.txt"),
        "-vf", "fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", out]);
      fs.rmSync(dir, { recursive: true, force: true });
      log("Video: " + out);
    },
  };
}

function waitEnter(msg) {
  const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
  return new Promise((res) => rl.question(msg + " ", () => { rl.close(); res(); }));
}

main().catch((e) => { console.error(e.message || e); process.exit(1); });
