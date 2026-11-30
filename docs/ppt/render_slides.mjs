/**
 * Render docs/ppt/slides.html into 1920x1080 PNGs (one per <section class=slide>).
 *
 * The PPTX is assembled from these PNGs by build_ppt.py, so any number change in
 * slides.html must be re-rendered here before the deck is rebuilt.
 *
 * Usage:
 *   node docs/ppt/render_slides.mjs
 *   PLAYWRIGHT_PATH=/tmp/pw/node_modules/playwright node docs/ppt/render_slides.mjs
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const ROOT = process.env.DEMO_ROOT || '/workspace/qwen3_5_0.8B_ascend';
const HTML = path.join(ROOT, 'docs/ppt/slides.html');
const OUT = path.join(ROOT, 'docs/ppt/slides');
const PW = process.env.PLAYWRIGHT_PATH || 'playwright';

const { chromium } = await import(pathToFileURL(path.join(PW, 'index.mjs')).href);

const browser = await chromium.launch({
  args: ['--force-device-scale-factor=1', '--hide-scrollbars'],
});
const page = await browser.newPage({
  viewport: { width: 1920, height: 1080 },
  deviceScaleFactor: 1,
});
await page.goto(pathToFileURL(HTML).href, { waitUntil: 'networkidle' });
await page.evaluate(() => document.fonts.ready);

const n = await page.locator('section.slide').count();
if (!n) throw new Error('no section.slide elements found in slides.html');
await fs.mkdir(OUT, { recursive: true });

for (let i = 1; i <= n; i += 1) {
  const sel = `section.slide:nth-of-type(${i})`;
  const el = page.locator(sel);
  await el.screenshot({ path: path.join(OUT, `s${i}.png`) });
  console.log(`[png] s${i}.png`);
}
await browser.close();
console.log(`rendered ${n} slides at 1920x1080`);
