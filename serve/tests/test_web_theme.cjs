"use strict";
/* The theme script: the system's setting by default, a kept choice, live changes, one signal per change, and private mode. */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const web = f => fs.readFileSync(path.join(__dirname, "../web/" + f), "utf8");

function boot({ light = false, kept, storage } = {}) {
  const attrs = {}, meta = { content: "" }, store = new Map(kept ? [["wavefire.theme", kept]] : []);
  const media = { matches: light, addEventListener(_t, fn) { this.fn = fn; } };
  const ctx = {
    console, matchMedia: () => media,
    localStorage: storage || { getItem: k => store.get(k) ?? null, setItem: (k, v) => store.set(k, v), removeItem: k => store.delete(k) },
    document: { documentElement: { setAttribute(k, v) { attrs[k] = v; }, getAttribute: k => attrs[k] ?? null }, querySelector: () => ({ setAttribute: (_k, v) => { meta.content = v; } }) },
  };
  ctx.window = ctx;
  vm.runInNewContext(web("theme.js"), ctx);
  return { T: ctx.BTTheme, attrs, meta, store, system: on => { media.matches = on; media.fn(); } };
}

// no choice kept: the system's setting, followed live
{
  const t = boot({ light: false }), seen = [];
  t.T.onChange(x => seen.push(x));
  assert.deepEqual([t.T.pref(), t.T.dark(), t.attrs["data-theme"], t.meta.content], ["system", true, "dark", "#0D1117"]);
  t.system(true);
  assert.deepEqual([t.T.dark(), t.attrs["data-theme"], t.meta.content], [false, "light", "#F3F4F6"]);
  // a choice is kept and no longer follows the system
  t.T.set("dark");
  assert.deepEqual([t.store.get("wavefire.theme"), t.attrs["data-theme"]], ["dark", "dark"]);
  t.system(false); t.system(true);
  assert.equal(t.attrs["data-theme"], "dark");
  t.T.set("system");
  assert.deepEqual([t.store.has("wavefire.theme"), t.attrs["data-theme"]], [false, "light"]);
  assert.deepEqual(seen, ["light", "dark", "light"], "one signal per change of the theme shown");
}
// a kept choice wins over the system on load; anything else kept there is ignored
assert.equal(boot({ light: true, kept: "dark" }).attrs["data-theme"], "dark");
assert.equal(boot({ light: false, kept: "light" }).attrs["data-theme"], "light");
assert.equal(boot({ light: false, kept: "sepia" }).T.pref(), "system");
// private mode: the choice holds for the page
{
  const no = () => { throw new Error("SecurityError"); };
  const t = boot({ storage: { getItem: no, setItem: no, removeItem: no } });
  t.T.set("light");
  assert.equal(t.attrs["data-theme"], "light");
}
// the page sets the theme before the stylesheet is read, and both themes give every colour the other does
{
  const html = web("index.html"), css = web("app.css");
  assert.ok(html.indexOf('<script src="web/theme.js"></script>') > 0 && html.indexOf("web/theme.js") < html.indexOf("web/app.css"));
  const vars = block => [...block.matchAll(/(--[\w-]+):/g)].map(m => m[1]);
  const dark = vars(css.split(":root {")[1].split("\n}")[0]), light = vars(css.split(':root[data-theme="light"] {')[1].split("\n}")[0]);
  const shared = new Set(["--vw", "--vh", "--font-sans", "--font-mono", "--fs-meta", "--fs-body", "--fs-ui", "--fs-fig", "--fill", "--fill-hover", "--gut", "--head", "--foot", "--chat-w"]);
  assert.deepEqual(dark.filter(v => !shared.has(v) && !light.includes(v)), [], "a dark colour without its light one");
  assert.deepEqual(light.filter(v => !dark.includes(v)), []);
  const used = new Set([...(css + web("app.js") + web("topbar.js")).matchAll(/var\((--[\w-]+)/g)].map(m => m[1]));
  for (const v of ["--c", "--p", "--cols", "--secs"]) used.delete(v);          // set inline by the scripts
  assert.deepEqual([...used].filter(v => !dark.includes(v)), [], "a variable that no theme defines");
}
console.log("Web theme: passed");
