/* The colour theme, set before the stylesheet paints so a page never opens in the wrong one.

   The choice is "light", "dark" or "system" (the default: follow prefers-color-scheme, live). It is kept in localStorage under
   wavefire.theme; "system" removes the entry. The resolved theme is <html data-theme="light|dark">, which app.css reads; colours in a
   canvas are drawn by the scripts, so they redraw on BTTheme.onChange(fn). The top bar's theme menu (topbar.js) is the switch. */
'use strict';
(function () {
  var KEY = 'wavefire.theme', PAGE = { dark: '#0D1117', light: '#F3F4F6' };
  var media = window.matchMedia('(prefers-color-scheme: light)'), listeners = [], pref = 'system';
  try { var kept = localStorage.getItem(KEY); if (kept === 'light' || kept === 'dark') pref = kept; } catch (e) { /* private mode: this page only */ }
  function resolved() { return pref === 'system' ? (media.matches ? 'light' : 'dark') : pref; }
  function apply() {
    var now = resolved(), was = document.documentElement.getAttribute('data-theme');
    document.documentElement.setAttribute('data-theme', now);
    var meta = document.querySelector('meta[name="theme-color"]');
    if (meta) meta.setAttribute('content', PAGE[now]);
    if (was !== now) listeners.slice().forEach(function (fn) { try { fn(now); } catch (e) { console.error(e); } });
  }
  window.BTTheme = {
    pref: function () { return pref; },
    dark: function () { return resolved() === 'dark'; },
    set: function (value) {
      pref = value === 'light' || value === 'dark' ? value : 'system';
      try { if (pref === 'system') localStorage.removeItem(KEY); else localStorage.setItem(KEY, pref); } catch (e) { /* private mode */ }
      apply();
    },
    onChange: function (fn) { listeners.push(fn); }
  };
  media.addEventListener('change', apply);
  apply();
})();
