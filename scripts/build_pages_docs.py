#!/usr/bin/env python3
"""Build the unified multi-language LPCodec API documentation site for GitHub Pages.

Generates:
  - /index.html          Landing portal across all language bindings & specifications
  - /rust/               rustdoc API reference (lpcodec, lpcodec_zarrs, lpcodec_micro, lpcodec_wasm)
  - /python/             pdoc API reference (lpcodec, lpcodec.zarr3, lpcodec.numcodecs, lpcodec._types)
  - /c/index.html        C99 / C++11 FFI (lpcodec.h) & Embedded MCU C99 (lpcodec_micro.h) API reference
  - /wasm/index.html     WebAssembly & zarrita.js TypeScript/JS API reference
  - /cli/index.html      Command-line interface (lpcodec) reference
  - /spec/index.html     Frozen LPCodec1 wire format specification
  - /verification/       Verus deductive formal verification & TCB reference
  - /paper/main.pdf      Technical paper PDF
  - /.nojekyll           Disables Jekyll processing on GitHub Pages
"""

from __future__ import annotations

import argparse
import html
import os
import re
import shutil
import subprocess
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

import markdown

REPO_ROOT = Path(__file__).resolve().parent.parent

RUST_CRATES = [
    ("lpcodec", "lpcodec", "Formally verified core ND lossless & error-bounded codec, sub-chunk directory, partial box decode, and zero-drift dither-preserving re-encode."),
    ("lpcodec-zarrs", "lpcodec_zarrs", "Zarr v3 array-to-bytes codec plugin for Rust zarrs (sync & async partial sub-chunk decoding, complex64/128 adapter)."),
    ("lpcodec-micro", "lpcodec_micro", "#![no_std], zero-FPU Rust encoder & zero-transcode multi-packet Zarr v3 chunk muxer for RV32IMAC / ESP32-C6 MCUs."),
    ("lpcodec-wasm", "lpcodec_wasm", "Zero-dependency wasm32-unknown-unknown exports powering browser & Node.js LPCodec1 encode, decode, and HTTP Range box reads."),
]


@dataclass
class ApiItem:
    module: str
    kind: str
    name: str
    anchor: str
    doc: str
    signature: str


SHARED_CSS = """
:root {
  --bg: #ffffff;
  --bg-alt: #f6f8fa;
  --bg-card: #ffffff;
  --fg: #1f2328;
  --fg-muted: #59636e;
  --border: #d1d9e0;
  --accent: #0969da;
  --accent-soft: #ddf4ff;
  --code-bg: #f6f8fa;
  --badge-ok-bg: #dafbe1;
  --badge-ok-fg: #1a7f37;
  --badge-warn-bg: #fff8c5;
  --badge-warn-fg: #9a6700;
  --badge-warn-border: #d4a72c;
  --shadow: 0 1px 3px rgba(31, 35, 40, 0.06);
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #0d1117;
    --bg-alt: #161b22;
    --bg-card: #161b22;
    --fg: #e6edf3;
    --fg-muted: #8b949e;
    --border: #30363d;
    --accent: #58a6ff;
    --accent-soft: rgba(56, 139, 253, 0.15);
    --code-bg: #161b22;
    --badge-ok-bg: rgba(46, 160, 67, 0.18);
    --badge-ok-fg: #3fb950;
    --badge-warn-bg: rgba(187, 128, 9, 0.16);
    --badge-warn-fg: #e3b341;
    --badge-warn-border: rgba(210, 153, 34, 0.55);
    --shadow: 0 1px 3px rgba(0, 0, 0, 0.35);
  }
}
* { box-sizing: border-box; }
body {
  margin: 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  background: var(--bg);
  color: var(--fg);
  line-height: 1.6;
}
a { color: var(--accent); text-decoration: none; }
a:hover { text-decoration: underline; }
code, pre {
  font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace;
  font-size: 0.9em;
}
code {
  background: var(--code-bg);
  padding: 0.15em 0.38em;
  border-radius: 5px;
  border: 1px solid var(--border);
}
pre {
  background: var(--code-bg);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 0.9rem 1.1rem;
  overflow-x: auto;
  line-height: 1.45;
}
pre code {
  background: none;
  padding: 0;
  border: none;
  font-size: 0.88rem;
}
.topbar {
  position: sticky;
  top: 0;
  z-index: 20;
  background: var(--bg-alt);
  border-bottom: 1px solid var(--border);
  padding: 0.65rem 1.5rem;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
}
.topbar-brand {
  display: flex;
  align-items: center;
  gap: 0.6rem;
  font-weight: 700;
  font-size: 1.05rem;
  color: var(--fg);
}
.topbar-brand:hover { text-decoration: none; }
.badge {
  display: inline-block;
  font-size: 0.75rem;
  font-weight: 600;
  padding: 0.12rem 0.5rem;
  border-radius: 999px;
  background: var(--accent-soft);
  color: var(--accent);
}
.badge-ok {
  background: var(--badge-ok-bg);
  color: var(--badge-ok-fg);
}
.badge-warn {
  background: var(--badge-warn-bg);
  color: var(--badge-warn-fg);
  border: 1px solid var(--badge-warn-border);
}
.retirement-banner {
  background: var(--badge-warn-bg);
  border-bottom: 1px solid var(--badge-warn-border);
  padding: 0.85rem 1.5rem;
  font-size: 0.92rem;
  line-height: 1.55;
}
.retirement-banner-inner {
  max-width: 1200px;
  margin: 0 auto;
}
.retirement-banner strong.banner-lead {
  color: var(--badge-warn-fg);
}
.gh-alert {
  margin: 1rem 0 1.25rem;
  padding: 0.85rem 1.05rem;
  border-radius: 8px;
  border-left: 4px solid var(--badge-warn-border);
  background: var(--badge-warn-bg);
  font-size: 0.93rem;
}
.gh-alert > p:first-child { margin-top: 0; }
.gh-alert > :last-child { margin-bottom: 0; }
.topnav {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem 0.9rem;
  font-size: 0.9rem;
}
.topnav a {
  color: var(--fg-muted);
  font-weight: 500;
  padding: 0.2rem 0.45rem;
  border-radius: 6px;
}
.topnav a.active, .topnav a:hover {
  color: var(--accent);
  background: var(--accent-soft);
  text-decoration: none;
}
.container {
  max-width: 1200px;
  margin: 0 auto;
  padding: 2rem 1.5rem 3.5rem;
}
.hero {
  padding: 1.25rem 0 1.75rem;
  border-bottom: 1px solid var(--border);
  margin-bottom: 2rem;
}
.hero h1 {
  margin: 0 0 0.6rem;
  font-size: 2.1rem;
  letter-spacing: -0.02em;
}
.hero p {
  margin: 0.4rem 0 1rem;
  color: var(--fg-muted);
  font-size: 1.06rem;
  max-width: 880px;
}
.pill-row {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  margin-top: 0.8rem;
}
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
  gap: 1.15rem;
  margin-bottom: 2.2rem;
}
.card {
  background: var(--bg-card);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 1.2rem 1.3rem;
  box-shadow: var(--shadow);
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}
.card h2 {
  margin: 0 0 0.4rem;
  font-size: 1.18rem;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
}
.card p {
  margin: 0 0 0.85rem;
  color: var(--fg-muted);
  font-size: 0.93rem;
}
.symbol-links {
  display: flex;
  flex-wrap: wrap;
  gap: 0.35rem;
  margin-top: 0.4rem;
}
.symbol-links a {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.78rem;
  background: var(--bg-alt);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 0.15rem 0.45rem;
}
.doc-layout {
  max-width: 1280px;
  margin: 0 auto;
  display: grid;
  grid-template-columns: 235px minmax(0, 1fr);
  gap: 1.6rem;
  padding: 1.5rem;
}
.doc-layout > main {
  min-width: 0;
}
@media (max-width: 720px) {
  .doc-layout { grid-template-columns: 1fr; }
  .sidebar { position: static !important; max-height: none !important; }
}
.sidebar {
  position: sticky;
  top: 4.1rem;
  align-self: start;
  max-height: calc(100vh - 5.2rem);
  overflow-y: auto;
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 0.9rem;
  background: var(--bg-alt);
}
.sidebar input[type="search"] {
  width: 100%;
  padding: 0.45rem 0.65rem;
  border: 1px solid var(--border);
  border-radius: 6px;
  background: var(--bg);
  color: var(--fg);
  font-size: 0.88rem;
  margin-bottom: 0.75rem;
}
.sidebar h3 {
  margin: 0.7rem 0 0.3rem;
  font-size: 0.76rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--fg-muted);
}
.sidebar ul {
  list-style: none;
  padding: 0;
  margin: 0;
}
.sidebar li {
  margin: 0.14rem 0;
}
.sidebar a {
  display: block;
  font-size: 0.84rem;
  padding: 0.18rem 0.4rem;
  border-radius: 4px;
  color: var(--fg);
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}
.sidebar a code {
  background: none;
  border: none;
  padding: 0;
  font-size: 0.83rem;
}
.sidebar a:hover {
  background: var(--accent-soft);
  color: var(--accent);
  text-decoration: none;
}
.api-item {
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 1rem 1.2rem;
  margin-bottom: 1rem;
  background: var(--bg-card);
  scroll-margin-top: 4.8rem;
}
.api-item-header {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  gap: 0.55rem;
  margin-bottom: 0.45rem;
}
.api-kind {
  font-size: 0.72rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  padding: 0.12rem 0.45rem;
  border-radius: 4px;
  background: var(--accent-soft);
  color: var(--accent);
}
.api-name {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 1.05rem;
  font-weight: 700;
}
.api-module {
  font-size: 0.8rem;
  color: var(--fg-muted);
  margin-left: auto;
}
.api-doc {
  margin: 0.45rem 0 0.7rem;
  color: var(--fg);
  font-size: 0.94rem;
  white-space: pre-line;
}
.md-content h1, .md-content h2, .md-content h3 {
  scroll-margin-top: 4.8rem;
}
.md-content table {
  border-collapse: collapse;
  width: 100%;
  margin: 1rem 0 1.4rem;
  font-size: 0.9rem;
}
.md-content th, .md-content td {
  border: 1px solid var(--border);
  padding: 0.45rem 0.7rem;
  text-align: left;
}
.md-content th { background: var(--bg-alt); }
.tex-display {
  display: block;
  margin: 0.75rem 0;
  overflow-x: auto;
}
footer {
  border-top: 1px solid var(--border);
  padding: 1.4rem 1.5rem;
  text-align: center;
  color: var(--fg-muted);
  font-size: 0.86rem;
}
"""

FILTER_JS = """
<script>
(function() {
  const input = document.getElementById('api-filter');
  if (!input) return;
  const items = Array.from(document.querySelectorAll('.api-item'));
  const navLinks = Array.from(document.querySelectorAll('.sidebar li[data-symbol]'));
  input.addEventListener('input', function() {
    const q = input.value.trim().toLowerCase();
    items.forEach(function(el) {
      const hay = (el.getAttribute('data-search') || '').toLowerCase();
      el.style.display = (!q || hay.includes(q)) ? '' : 'none';
    });
    navLinks.forEach(function(li) {
      const hay = (li.getAttribute('data-symbol') || '').toLowerCase();
      li.style.display = (!q || hay.includes(q)) ? '' : 'none';
    });
  });
})();
</script>
"""

MATHJAX_JS = """
<script>
(function() {
  const elements = Array.from(document.querySelectorAll('.tex-math'));
  if (!elements.length) return;
  const MATHJAX_ROOT = 'https://cdnjs.cloudflare.com/ajax/libs/mathjax/2.7.5';
  window.MathJax = {
    root: MATHJAX_ROOT,
    skipStartupTypeset: true,
    'HTML-CSS': {
      preferredFont: 'TeX',
      availableFonts: ['STIX', 'TeX'],
      linebreaks: { automatic: true },
      EqnChunk: 50
    },
    tex2jax: {
      inlineMath: [['$', '$'], ['\\\\(', '\\\\)']],
      displayMath: [['$$', '$$'], ['\\\\[', '\\\\]']],
      processEscapes: true
    },
    TeX: {
      extensions: ['begingroup.js'],
      noErrors: { style: { color: 'inherit' } },
      noUndefined: { attributes: { mathcolor: 'red', mathbackground: '#FFEEEE', mathsize: '90%' } },
      Macros: { href: '{}' }
    },
    messageStyle: 'none',
    styles: { '.MathJax_Display, .MathJax_Preview, .MathJax_Preview > *': { background: 'inherit' } },
    AuthorInit: function() {
      window.MathJax.Hub.Register.StartupHook('End', function() {
        window.MathJax.Hub.Queue(['Typeset', window.MathJax.Hub, elements]);
      });
    }
  };
  const script = document.createElement('script');
  script.src = MATHJAX_ROOT + '/MathJax.js?config=TeX-AMS_HTML-full';
  document.head.appendChild(script);
})();
</script>
"""


PDOC_DARK_CSS = """<meta name="color-scheme" content="light dark">
<style>
@media (prefers-color-scheme: dark) {
  :root {
    --pdoc-background: #0d1117;
  }
  body {
    color: #e6edf3;
    background-color: var(--pdoc-background);
  }
  .pdoc {
    --text: #e6edf3;
    --muted: #8b949e;
    --link: #58a6ff;
    --link-hover: #79c0ff;
    --code: #161b22;
    --active: rgba(210, 153, 34, 0.25);
    --accent: #161b22;
    --accent2: #30363d;
    --nav-hover: rgba(255, 255, 255, 0.08);
    --name: #79c0ff;
    --def: #ff7b72;
    --annotation: #7ee787;
  }
  nav.pdoc {
    box-shadow: none;
  }
  nav.pdoc input[type=search] {
    background-color: #0d1117;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 0.28rem 0.5rem;
  }
  .pdoc .pdoc-button {
    border-color: var(--accent2);
    color: var(--text);
  }
  .pdoc-code {
    background: #161b22;
    color: #e6edf3;
  }
  .pdoc-code .hll { background-color: rgba(210, 153, 34, 0.25); }
  .pdoc-code .c, .pdoc-code .ch, .pdoc-code .cm, .pdoc-code .cpf, .pdoc-code .c1, .pdoc-code .cs { color: #8b949e; }
  .pdoc-code .k, .pdoc-code .kc, .pdoc-code .kd, .pdoc-code .kn, .pdoc-code .kp, .pdoc-code .kr, .pdoc-code .ow { color: #ff7b72; }
  .pdoc-code .o, .pdoc-code .m, .pdoc-code .mb, .pdoc-code .mf, .pdoc-code .mh, .pdoc-code .mi, .pdoc-code .mo, .pdoc-code .il { color: #79c0ff; }
  .pdoc-code .s, .pdoc-code .sa, .pdoc-code .sb, .pdoc-code .sc, .pdoc-code .dl, .pdoc-code .sd, .pdoc-code .s2, .pdoc-code .sh, .pdoc-code .s1 { color: #a5d6ff; }
  .pdoc-code .se, .pdoc-code .si, .pdoc-code .sr { color: #79c0ff; }
  .pdoc-code .nb, .pdoc-code .bp, .pdoc-code .nt, .pdoc-code .sx { color: #7ee787; }
  .pdoc-code .nc, .pdoc-code .nf, .pdoc-code .fm, .pdoc-code .nn, .pdoc-code .nd { color: #d2a8ff; }
  .pdoc-code .nv, .pdoc-code .vc, .pdoc-code .vg, .pdoc-code .vi, .pdoc-code .vm, .pdoc-code .ss { color: #ffa657; }
  .pdoc-code .kt, .pdoc-code .no, .pdoc-code .ne { color: #ff7b72; }
  .pdoc-code .cp, .pdoc-code .na, .pdoc-code .nl { color: #d29922; }
  .pdoc-code .go, .pdoc-code .ni { color: #8b949e; }
  .pdoc .alert.note { color: #79c0ff; background-color: rgba(56, 139, 253, 0.15); border-color: rgba(56, 139, 253, 0.4); }
  .pdoc .alert.tip { color: #7ee787; background-color: rgba(46, 160, 67, 0.15); border-color: rgba(46, 160, 67, 0.4); }
  .pdoc .alert.important { color: #d2a8ff; background-color: rgba(163, 113, 247, 0.15); border-color: rgba(163, 113, 247, 0.4); }
  .pdoc .alert.warning { color: #e3b341; background-color: rgba(187, 128, 9, 0.15); border-color: rgba(187, 128, 9, 0.4); }
  .pdoc .alert.caution, .pdoc .alert.danger { color: #ff7b72; background-color: rgba(248, 81, 73, 0.15); border-color: rgba(248, 81, 73, 0.4); }
  .pdoc .attr:hover { filter: none; }
}
</style>
"""


def read_workspace_version() -> str:
    cargo_toml = tomllib.loads((REPO_ROOT / "Cargo.toml").read_text(encoding="utf-8"))
    return str(cargo_toml["workspace"]["package"]["version"])


NEW_DOCS_LINKS: dict[str, tuple[str, str, str, str]] = {
    "overview": (
        "https://hamk-uas.github.io/LPCodec/",
        "Current LPCodec API Documentation (v2.0.0+)",
        "https://github.com/hamk-uas/LPCodec/blob/main/README.md",
        "README.md",
    ),
    "rust": (
        "https://hamk-uas.github.io/LPCodec/rust/index.html",
        "Current Rust Crates API Reference",
        "https://github.com/hamk-uas/LPCodec/blob/main/crates/lpcodec/README.md",
        "crates/lpcodec/README.md",
    ),
    "python": (
        "https://hamk-uas.github.io/LPCodec/python/lpcodec.html",
        "Current Python API Reference",
        "https://github.com/hamk-uas/LPCodec/blob/main/crates/lpcodec-py/README.md",
        "crates/lpcodec-py/README.md",
    ),
    "c": (
        "https://hamk-uas.github.io/LPCodec/c/index.html",
        "Current C99 / C++11 & Embedded Reference",
        "https://github.com/hamk-uas/LPCodec/blob/main/crates/lpcodec-capi/README.md",
        "crates/lpcodec-capi/README.md",
    ),
    "wasm": (
        "https://hamk-uas.github.io/LPCodec/wasm/index.html",
        "Current WebAssembly & zarrita.js Reference",
        "https://github.com/hamk-uas/LPCodec/blob/main/crates/lpcodec-wasm/README.md",
        "crates/lpcodec-wasm/README.md",
    ),
    "cli": (
        "https://hamk-uas.github.io/LPCodec/cli/index.html",
        "Current CLI Reference",
        "https://github.com/hamk-uas/LPCodec/blob/main/crates/lpcodec-cli/README.md",
        "crates/lpcodec-cli/README.md",
    ),
    "spec": (
        "https://hamk-uas.github.io/LPCodec/spec/index.html",
        "LPCodec2 Wire Format Specification",
        "https://github.com/hamk-uas/LPCodec/blob/main/docs/format_spec.md",
        "docs/format_spec.md",
    ),
    "verification": (
        "https://hamk-uas.github.io/LPCodec/verification/index.html",
        "Current Formal Verification & Trust Model",
        "https://github.com/hamk-uas/LPCodec/blob/main/docs/verification.md",
        "docs/verification.md",
    ),
}


def render_retirement_banner(active: str) -> str:
    pages_url, pages_label, gh_url, gh_label = NEW_DOCS_LINKS.get(active, NEW_DOCS_LINKS["overview"])
    return f"""<div class="retirement-banner" role="region" aria-label="LPCodec1 retirement and repository migration notice">
  <div class="retirement-banner-inner">
    <strong class="banner-lead">Warning — Repository Archived &amp; <code>LPCodec1</code> Retired — Active Development Moved to <a href="https://github.com/hamk-uas/LPCodec"><code>hamk-uas/LPCodec</code></a> (<code>v2.0.0+</code> / <code>LPCodec2</code>).</strong>
    Current version: <a href="{pages_url}"><strong>{html.escape(pages_label)} ↗</strong></a>
    (<a href="{gh_url}"><code>{html.escape(gh_label)}</code></a>)
  </div>
</div>"""


def render_topbar(root_rel: str, version: str, active: str) -> str:
    r = root_rel.rstrip("/")
    prefix = f"{r}/" if r else ""
    links = [
        ("overview", "Overview", f"{prefix}index.html"),
        ("rust", "Rust", f"{prefix}rust/index.html"),
        ("python", "Python", f"{prefix}python/lpcodec.html"),
        ("c", "C / Embedded", f"{prefix}c/index.html"),
        ("wasm", "WASM / JS", f"{prefix}wasm/index.html"),
        ("cli", "CLI", f"{prefix}cli/index.html"),
        ("spec", "LPCodec1 Spec", f"{prefix}spec/index.html"),
        ("verification", "Verification", f"{prefix}verification/index.html"),
        ("paper", "Paper (PDF)", f"{prefix}paper/main.pdf"),
        ("lpcodec2", "Current Docs (v2.0.0+) ↗", "https://hamk-uas.github.io/LPCodec/"),
        ("github", "Archived GitHub ↗", "https://github.com/OlliNiemitalo/LPCodec"),
    ]
    nav_html = "".join(
        f'<a href="{href}" class="{"active" if key == active else ""}">{label}</a>'
        for key, label, href in links
    )
    return f"""<header class="topbar">
  <a class="topbar-brand" href="{prefix}index.html">
    <span>LPCodec Docs</span>
    <span class="badge">v{html.escape(version)}</span>
    <span class="badge badge-warn">LPCodec1 · Retired</span>
  </a>
  <nav class="topnav">{nav_html}</nav>
</header>"""


def page_shell(title: str, root_rel: str, version: str, active: str, body: str, extra_js: str = "") -> str:
    scripts = extra_js
    if 'class="tex-math' in body:
        scripts += MATHJAX_JS
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light dark">
  <title>{html.escape(title)} — LPCodec v{html.escape(version)} (Retired LPCodec1 Archive)</title>
  <style>{SHARED_CSS}</style>
</head>
<body>
  {render_topbar(root_rel, version, active)}
  {render_retirement_banner(active)}
  {body}
  <footer>
    Archived LPCodec v{html.escape(version)} · Retired wire format <code>LPCodec1</code> ·
    <a href="https://github.com/OlliNiemitalo/LPCodec">OlliNiemitalo/LPCodec</a> (no further development) ·
    Active development &amp; frozen <code>LPCodec2</code> (<code>v2.0.0+</code>):
    <a href="https://github.com/hamk-uas/LPCodec">hamk-uas/LPCodec</a> &amp;
    <a href="https://hamk-uas.github.io/LPCodec/">hamk-uas.github.io/LPCodec</a>
  </footer>
  {scripts}
</body>
</html>
"""


def clean_doc_comment(raw: str) -> str:
    lines = []
    for line in raw.strip().splitlines():
        s = line.strip()
        s = re.sub(r"^/\*\*+\s?", "", s)
        s = re.sub(r"\*+/$", "", s)
        s = re.sub(r"^\*\s?", "", s)
        lines.append(s)
    return "\n".join(lines).strip()


def slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9-]+", "-", text).strip("-").lower()


def parse_c_header(header_path: Path, module_label: str) -> list[ApiItem]:
    src = header_path.read_text(encoding="utf-8")
    items: list[ApiItem] = []
    pattern = re.compile(r"(/\*\*(?:(?!\*/).)*\*/)\s*", re.DOTALL)
    pos = 0
    while True:
        m = pattern.search(src, pos)
        if not m:
            break
        doc = clean_doc_comment(m.group(1))
        rest = src[m.end():]
        pos = m.end()
        if not rest.strip():
            break

        if rest.startswith("#define "):
            line_end = rest.find("\n")
            stmt = rest[:line_end if line_end != -1 else len(rest)].strip()
            parts = stmt.split()
            name = parts[1].split("(")[0]
            items.append(ApiItem(module_label, "macro", name, slugify(f"{module_label}-{name}"), doc, stmt))
            continue

        if rest.startswith("typedef enum") or rest.startswith("typedef struct"):
            brace_open = rest.find("{")
            semi = rest.find(";")
            if brace_open != -1 and (semi == -1 or brace_open < semi):
                depth = 0
                end_idx = brace_open
                for idx in range(brace_open, len(rest)):
                    if rest[idx] == "{":
                        depth += 1
                    elif rest[idx] == "}":
                        depth -= 1
                        if depth == 0:
                            semi_after = rest.find(";", idx)
                            end_idx = semi_after + 1 if semi_after != -1 else idx + 1
                            break
                decl = rest[:end_idx].strip()
                pos = m.end() + end_idx
            else:
                decl = rest[:semi + 1].strip()
                pos = m.end() + semi + 1
            m_name = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*;\s*$", decl)
            name = m_name.group(1) if m_name else "typedef"
            kind = "enum" if rest.startswith("typedef enum") else "struct"
            items.append(ApiItem(module_label, kind, name, slugify(f"{module_label}-{name}"), doc, decl))
            continue

        if rest.startswith("typedef "):
            semi = rest.find(";")
            if semi != -1:
                decl = rest[:semi + 1].strip()
                pos = m.end() + semi + 1
                m_fp = re.search(r"\(\*\s*([A-Za-z_][A-Za-z0-9_]*)\s*\)", decl)
                m_name = m_fp or re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*;\s*$", decl)
                name = m_name.group(1) if m_name else "typedef"
                items.append(ApiItem(module_label, "typedef", name, slugify(f"{module_label}-{name}"), doc, decl))
                continue

        if rest.startswith("LPCODEC_API ") or rest.startswith("static inline "):
            semi = rest.find(";")
            brace = rest.find("{")
            if brace != -1 and (semi == -1 or brace < semi):
                decl = rest[:brace].strip() + ";"
            elif semi != -1:
                decl = rest[:semi + 1].strip()
            else:
                continue
            m_fn = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*\(", decl)
            name = m_fn.group(1) if m_fn else "function"
            items.append(ApiItem(module_label, "function", name, slugify(f"{module_label}-{name}"), doc, decl))
    return items


def parse_dts_file(dts_path: Path, module_label: str) -> list[ApiItem]:
    src = dts_path.read_text(encoding="utf-8")
    items: list[ApiItem] = []
    pattern = re.compile(r"(/\*\*(?:(?!\*/).)*\*/)\s*", re.DOTALL)
    pos = 0
    while True:
        m = pattern.search(src, pos)
        if not m:
            break
        doc = clean_doc_comment(m.group(1))
        rest = src[m.end():]
        pos = m.end()
        if not rest.startswith("export "):
            continue

        brace = rest.find("{")
        semi = rest.find(";")
        # Type aliases may contain inline `{ mode: ... }` unions; interfaces/classes open a top-level `{` before `;`.
        if rest.startswith("export interface ") or rest.startswith("export declare class "):
            depth = 0
            end_idx = brace
            for idx in range(brace, len(rest)):
                if rest[idx] == "{":
                    depth += 1
                elif rest[idx] == "}":
                    depth -= 1
                    if depth == 0:
                        end_idx = idx + 1
                        break
            decl = rest[:end_idx].strip()
            pos = m.end() + end_idx
        elif rest.startswith("export type "):
            # Read until the semicolon that terminates the type alias at brace depth 0.
            depth = 0
            end_idx = len(rest)
            for idx, ch in enumerate(rest):
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth = max(0, depth - 1)
                elif ch == ";" and depth == 0:
                    end_idx = idx + 1
                    break
            decl = rest[:end_idx].strip()
            pos = m.end() + end_idx
        else:
            depth = 0
            end_idx = len(rest)
            for idx, ch in enumerate(rest):
                if ch in "{(":
                    depth += 1
                elif ch in "})":
                    depth = max(0, depth - 1)
                elif ch == ";" and depth == 0:
                    end_idx = idx + 1
                    break
            decl = rest[:end_idx].strip()
            pos = m.end() + end_idx

        m_head = re.match(
            r"export\s+(?:declare\s+)?(type|interface|const|class|function)\s+([A-Za-z_][A-Za-z0-9_]*)",
            decl,
        )
        if not m_head:
            continue
        kind, name = m_head.group(1), m_head.group(2)
        items.append(ApiItem(module_label, kind, name, slugify(f"{module_label}-{name}"), doc, decl))
    return items


def rewrite_repo_links(html_body: str, md_path: Path) -> str:
    internal_map = {
        (REPO_ROOT / "docs" / "lpcodec1_spec.md").resolve(): "../spec/index.html",
        (REPO_ROOT / "docs" / "verification.md").resolve(): "../verification/index.html",
        (REPO_ROOT / "crates" / "lpcodec-cli" / "README.md").resolve(): "../cli/index.html",
        (REPO_ROOT / "crates" / "lpcodec-capi" / "README.md").resolve(): "../c/index.html",
        (REPO_ROOT / "crates" / "lpcodec-micro" / "README.md").resolve(): "../c/index.html",
        (REPO_ROOT / "crates" / "lpcodec-wasm" / "README.md").resolve(): "../wasm/index.html",
    }

    def repl(match: re.Match[str]) -> str:
        href = match.group(1)
        if href.startswith(("http://", "https://", "mailto:", "#", "javascript:")):
            return match.group(0)
        path_part, sep, frag = href.partition("#")
        if not path_part:
            return match.group(0)
        candidate = (md_path.parent / path_part).resolve()
        frag_suffix = f"#{frag}" if sep else ""
        if candidate in internal_map:
            return f'href="{internal_map[candidate]}{frag_suffix}"'
        try:
            rel = candidate.relative_to(REPO_ROOT.resolve()).as_posix()
        except ValueError:
            return match.group(0)
        if candidate.is_dir():
            return f'href="https://github.com/OlliNiemitalo/LPCodec/tree/main/{rel}{frag_suffix}"'
        if candidate.exists():
            return f'href="https://github.com/OlliNiemitalo/LPCodec/blob/main/{rel}{frag_suffix}"'
        return match.group(0)

    return re.sub(r'href="([^"]+)"', repl, html_body)


_UNESCAPED_DOLLAR = r"(?<!\\)(?:\\\\)*"
_CODE_OR_GFM_MATH_RE = re.compile(
    r"(?P<mathblock>```math[ \t]*\r?\n(?P<mathblock_body>[\s\S]*?)```)"
    r"|(?P<fenced>```[\s\S]*?```)"
    r"|(?P<gfm_inline>(?<![\\`])\$`(?P<gfm_body>[^`\n]+?)`\$)"
    r"|(?P<codespan>`[^`\n]+`)"
)
_DOLLAR_MATH_RE = re.compile(
    rf"(?P<prefix>{_UNESCAPED_DOLLAR})"
    r"(?:"
    r"\$\$(?P<display>[\s\S]+?)\$\$"
    r"|\$(?!\s)(?P<inline>[^$\n]+?)(?<!\s)(?<!\\)\$"
    r")"
)


def _math_span_html(tex: str, display: bool) -> str:
    escaped = html.escape(tex.strip() if display else tex, quote=False)
    delim = "$$" if display else "$"
    cls = "tex-math tex-display" if display else "tex-math"
    return f'<span class="{cls}">{delim}{escaped}{delim}</span>'


def prepare_math_markdown(md_text: str) -> tuple[str, list[str]]:
    """Stash LaTeX math spans before Markdown conversion so emphasis/tables/escapes do not mangle TeX."""
    stash: list[str] = []
    code_stash: list[str] = []

    def stash_math(tex: str, display: bool) -> str:
        idx = len(stash)
        stash.append(_math_span_html(tex, display))
        return f"@@MB{idx}@@" if display else f"@@MI{idx}@@"

    def repl_code_or_gfm(match: re.Match[str]) -> str:
        if match.group("mathblock") is not None:
            return stash_math(match.group("mathblock_body"), True)
        if match.group("gfm_inline") is not None:
            return stash_math(match.group("gfm_body"), False)
        idx = len(code_stash)
        code_stash.append(match.group(0))
        return f"@@MC{idx}@@"

    text = _CODE_OR_GFM_MATH_RE.sub(repl_code_or_gfm, md_text)

    def repl_dollar(match: re.Match[str]) -> str:
        prefix = match.group("prefix")
        if match.group("display") is not None:
            return prefix + stash_math(match.group("display"), True)
        return prefix + stash_math(match.group("inline"), False)

    text = _DOLLAR_MATH_RE.sub(repl_dollar, text)
    text = re.sub(r"@@MC(\d+)@@", lambda m: code_stash[int(m.group(1))], text)
    return text, stash


def restore_stashed_math(html_body: str, stash: list[str]) -> str:
    if not stash:
        return html_body
    html_body = re.sub(r"<p>@@MB(\d+)@@</p>", lambda m: stash[int(m.group(1))], html_body)
    return re.sub(r"@@M[BI](\d+)@@", lambda m: stash[int(m.group(1))], html_body)


def convert_gh_alerts(html_body: str) -> str:
    """Convert GitHub-style `> [!WARNING]` blockquotes into styled `.gh-alert` boxes."""
    return re.sub(
        r"<blockquote>\s*<p>\[!(?:WARNING|IMPORTANT|NOTE|TIP|CAUTION)\]\s*(.*?)</p>((?:(?!<blockquote>).)*?)</blockquote>",
        lambda m: f'<div class="gh-alert"><p>{m.group(1)}</p>{m.group(2)}</div>',
        html_body,
        flags=re.DOTALL,
    )


def render_markdown(md_text: str, md_path: Path | None = None) -> tuple[str, str]:
    prepared, math_stash = prepare_math_markdown(md_text)
    md = markdown.Markdown(extensions=["tables", "fenced_code", "toc"])
    html_body = convert_gh_alerts(restore_stashed_math(md.convert(prepared), math_stash))
    if md_path is not None:
        html_body = rewrite_repo_links(html_body, md_path)
    toc_html = getattr(md, "toc", "")
    return html_body, toc_html


def render_api_reference_page(
    *,
    title: str,
    subtitle: str,
    version: str,
    active: str,
    groups: list[tuple[str, str, list[ApiItem]]],
    guide_markdowns: list[tuple[str, Path]],
) -> str:
    sidebar_parts = ['<input id="api-filter" type="search" placeholder="Filter symbols..." aria-label="Filter symbols">']
    main_parts = [
        f'<div class="hero" style="margin-bottom:1.5rem;padding-top:0.25rem;">'
        f"<h1>{html.escape(title)}</h1>"
        f"<p>{subtitle}</p>"
        f"</div>"
    ]

    for group_id, group_title, group_items in groups:
        sidebar_parts.append(f"<h3>{html.escape(group_title)}</h3><ul>")
        main_parts.append(f'<h2 id="{html.escape(group_id)}">{html.escape(group_title)}</h2>')
        for item in group_items:
            search_blob = f"{item.name} {item.kind} {item.module} {item.doc}"
            sidebar_parts.append(
                f'<li data-symbol="{html.escape(search_blob)}">'
                f'<a href="#{html.escape(item.anchor)}"><code>{html.escape(item.name)}</code></a></li>'
            )
            main_parts.append(
                f'<section class="api-item" id="{html.escape(item.anchor)}" data-search="{html.escape(search_blob)}">'
                f'  <div class="api-item-header">'
                f'    <span class="api-kind">{html.escape(item.kind)}</span>'
                f'    <a class="api-name" href="#{html.escape(item.anchor)}">{html.escape(item.name)}</a>'
                f'    <span class="api-module">{html.escape(item.module)}</span>'
                f"  </div>"
                f'  <div class="api-doc">{html.escape(item.doc)}</div>'
                f"  <pre><code>{html.escape(item.signature)}</code></pre>"
                f"</section>"
            )
        sidebar_parts.append("</ul>")

    if guide_markdowns:
        sidebar_parts.append("<h3>Usage Guides</h3><ul>")
        for guide_title, md_path in guide_markdowns:
            gid = f"guide-{slugify(guide_title)}"
            sidebar_parts.append(f'<li><a href="#{gid}">{html.escape(guide_title)}</a></li>')
            md_html, _ = render_markdown(md_path.read_text(encoding="utf-8"), md_path)
            main_parts.append(
                f'<hr style="border:none;border-top:1px solid var(--border);margin:2.2rem 0;">'
                f'<section id="{gid}" class="md-content">{md_html}</section>'
            )
        sidebar_parts.append("</ul>")

    body = (
        f'<div class="doc-layout">'
        f'  <aside class="sidebar">{"".join(sidebar_parts)}</aside>'
        f'  <main>{"".join(main_parts)}</main>'
        f"</div>"
    )
    return page_shell(title, "..", version, active, body, extra_js=FILTER_JS)


def render_markdown_doc_page(title: str, md_path: Path, version: str, active: str) -> str:
    md_html, toc_html = render_markdown(md_path.read_text(encoding="utf-8"), md_path)
    body = (
        f'<div class="doc-layout">'
        f'  <aside class="sidebar"><h3>Contents</h3>{toc_html}</aside>'
        f'  <main class="md-content">{md_html}</main>'
        f"</div>"
    )
    return page_shell(title, "..", version, active, body)


def build_rust_docs(out_dir: Path, version: str, skip_cargo_doc: bool) -> None:
    if not skip_cargo_doc:
        env = os.environ.copy()
        env["RUSTDOCFLAGS"] = "-D warnings"
        cmd = ["cargo", "doc", "--no-deps"]
        for pkg, _, _ in RUST_CRATES:
            cmd.extend(["-p", pkg])
        print("[docs] Running:", " ".join(cmd))
        subprocess.run(cmd, cwd=REPO_ROOT, env=env, check=True)

    rust_src = REPO_ROOT / "target" / "doc"
    rust_dst = out_dir / "rust"
    if rust_dst.exists():
        shutil.rmtree(rust_dst)
    shutil.copytree(rust_src, rust_dst)

    mod_to_pkg = {mod_dir: pkg for pkg, mod_dir, _ in RUST_CRATES}
    for html_file in rust_dst.rglob("*.html"):
        rel_parts = html_file.relative_to(rust_dst).parts
        if not rel_parts or rel_parts == ("index.html",):
            continue
        txt = html_file.read_text(encoding="utf-8", errors="ignore")
        m_main = re.search(r'<section id="main-content"[^>]*>', txt)
        if not m_main:
            continue
        mod_dir = rel_parts[0] if rel_parts[0] in mod_to_pkg else None
        if mod_dir is not None:
            pkg = mod_to_pkg[mod_dir]
            new_rust_url = f"https://hamk-uas.github.io/LPCodec/rust/{mod_dir}/index.html"
            new_gh_url = f"https://github.com/hamk-uas/LPCodec/blob/main/crates/{pkg}/README.md"
            deep_label = f"Current {mod_dir} rustdoc ↗"
            gh_label = f"crates/{pkg}/README.md"
        else:
            new_rust_url = "https://hamk-uas.github.io/LPCodec/rust/index.html"
            new_gh_url = "https://github.com/hamk-uas/LPCodec/blob/main/README.md"
            deep_label = "Current Rust API Reference ↗"
            gh_label = "README.md"
        rel_portal = os.path.relpath(out_dir / "index.html", html_file.parent).replace("\\", "/")
        rust_banner = (
            f'<div style="margin:0 0 1.1rem;padding:0.75rem 1rem;border-radius:8px;'
            f'border:1px solid rgba(210,153,34,0.65);background:rgba(210,153,34,0.14);font-size:0.9rem;line-height:1.5;">'
            f'<strong>Warning — Repository Archived &amp; <code>LPCodec1</code> Retired — Active Development Moved to '
            f'<a href="https://github.com/hamk-uas/LPCodec"><code>hamk-uas/LPCodec</code></a> '
            f'(<code>v2.0.0+</code> / <code>LPCodec2</code>).</strong> '
            f'Current docs: <a href="{new_rust_url}"><strong>{html.escape(deep_label)}</strong></a> '
            f'(<a href="{new_gh_url}"><code>{html.escape(gh_label)}</code></a>) · '
            f'<a href="{rel_portal}">← Archived v{html.escape(version)} Portal</a>'
            f"</div>"
        )
        insert_at = m_main.end()
        txt = txt[:insert_at] + rust_banner + txt[insert_at:]
        html_file.write_text(txt, encoding="utf-8")

    cards_html = []
    for pkg, mod_dir, desc in RUST_CRATES:
        cards_html.append(
            f'<div class="card">'
            f"  <div>"
            f'    <h2><a href="./{mod_dir}/index.html"><code>{html.escape(pkg)}</code></a>'
            f'    <span class="badge">rustdoc</span></h2>'
            f"    <p>{html.escape(desc)}</p>"
            f"  </div>"
            f'  <div><a href="./{mod_dir}/index.html">Open {html.escape(mod_dir)} rustdoc →</a></div>'
            f"</div>"
        )
    body = f"""<div class="container">
  <div class="hero">
    <h1>Rust Crates API Reference</h1>
    <p>Generated with <code>cargo doc --no-deps</code> from workspace version <code>v{html.escape(version)}</code>.
        Note that <code>lpcodec-capi</code> exposes a C99/C++11 ABI documented under <a href="../c/index.html">C / Embedded API</a>.</p>
  </div>
  <div class="grid">{''.join(cards_html)}</div>
</div>"""
    (rust_dst / "index.html").write_text(
        page_shell("Rust API Reference", "..", version, "rust", body),
        encoding="utf-8",
    )


def build_python_docs(out_dir: Path, version: str, python_exe: str) -> None:
    py_dst = out_dir / "python"
    if py_dst.exists():
        shutil.rmtree(py_dst)
    py_dst.mkdir(parents=True, exist_ok=True)
    cmd = [
        python_exe,
        "-m",
        "pdoc",
        "--no-show-source",
        "--footer-text",
        f"LPCodec v{version} Python API",
        "-o",
        str(py_dst),
        "lpcodec",
        "lpcodec.zarr3",
        "lpcodec.numcodecs",
        "lpcodec._types",
    ]
    print("[docs] Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)

    # Inject dark-mode theme overrides, return link, and LPCodec1 retirement / LPCodec2 deep-link banner into pdoc's HTML pages.
    for html_file in py_dst.rglob("*.html"):
        rel_root = os.path.relpath(out_dir / "index.html", html_file.parent).replace("\\", "/")
        rel_py = html_file.relative_to(py_dst).as_posix()
        new_py_url = f"https://hamk-uas.github.io/LPCodec/python/{rel_py}"
        txt = html_file.read_text(encoding="utf-8")
        if "</head>" in txt:
            txt = txt.replace("</head>", f"{PDOC_DARK_CSS}</head>", 1)
        nav_banner = (
            f'<div style="padding:0.55rem 0.75rem;margin-bottom:0.55rem;border-radius:6px;'
            f'background:rgba(56,139,253,0.15);font-size:0.84rem;font-weight:600;">'
            f'<a href="{rel_root}" style="text-decoration:none;color:var(--link);">← Archived v{html.escape(version)} Portal</a>'
            f"</div>"
            f'<div style="padding:0.55rem 0.75rem;margin-bottom:0.75rem;border-radius:6px;'
            f'border:1px solid rgba(210,153,34,0.55);background:rgba(210,153,34,0.15);font-size:0.82rem;line-height:1.45;">'
            f'<strong>LPCodec1 Retired:</strong> See <a href="{new_py_url}"><strong>Current Docs (v2.0.0+) ↗</strong></a>'
            f"</div>"
        )
        if '<nav class="pdoc">' in txt:
            txt = txt.replace('<nav class="pdoc">', f'<nav class="pdoc">{nav_banner}', 1)
        main_banner = (
            f'<div class="alert warning" style="margin:0 0 1.2rem;padding:0.75rem 1rem;border-radius:8px;'
            f'border:1px solid rgba(210,153,34,0.6);background:rgba(210,153,34,0.14);font-size:0.92rem;line-height:1.5;">'
            f'<strong>Warning — Repository Archived &amp; <code>LPCodec1</code> Retired — Active Development Moved to '
            f'<a href="https://github.com/hamk-uas/LPCodec"><code>hamk-uas/LPCodec</code></a> '
            f'(<code>v2.0.0+</code> / <code>LPCodec2</code>).</strong> '
            f'Current version: <a href="{new_py_url}"><strong><code>python/{html.escape(rel_py)}</code> ↗</strong></a> '
            f'(<a href="https://github.com/hamk-uas/LPCodec/blob/main/crates/lpcodec-py/README.md"><code>crates/lpcodec-py/README.md</code></a>)'
            f"</div>"
        )
        if '<main class="pdoc">' in txt:
            txt = txt.replace('<main class="pdoc">', f'<main class="pdoc">{main_banner}', 1)
        html_file.write_text(txt, encoding="utf-8")


def build_c_docs(out_dir: Path, version: str) -> None:
    capi_items = parse_c_header(
        REPO_ROOT / "crates" / "lpcodec-capi" / "include" / "lpcodec.h",
        "lpcodec.h",
    )
    micro_items = parse_c_header(
        REPO_ROOT / "crates" / "lpcodec-micro" / "include" / "lpcodec_micro.h",
        "lpcodec_micro.h",
    )
    c_dir = out_dir / "c"
    c_dir.mkdir(parents=True, exist_ok=True)
    html_out = render_api_reference_page(
        title="C99 / C++11 & Embedded MCU C API Reference",
        subtitle=(
            "Complete header reference for <code>lpcodec.h</code> (<code>liblpcodec</code> panic-safe FFI backed by "
            "the Verus-verified Rust core) and <code>lpcodec_micro.h</code> (zero-heap, zero-FPU single-header C99 "
            "encoder for ESP32-C6 / RV32IMAC microcontrollers)."
        ),
        version=version,
        active="c",
        groups=[
            ("lpcodec-h", "liblpcodec C99 / C++11 FFI (include/lpcodec.h)", capi_items),
            ("lpcodec-micro-h", "Embedded MCU Single-Header Encoder (include/lpcodec_micro.h)", micro_items),
        ],
        guide_markdowns=[
            ("liblpcodec C FFI Guide", REPO_ROOT / "crates" / "lpcodec-capi" / "README.md"),
            ("LPCodec-Micro Embedded Guide", REPO_ROOT / "crates" / "lpcodec-micro" / "README.md"),
        ],
    )
    (c_dir / "index.html").write_text(html_out, encoding="utf-8")


def build_wasm_docs(out_dir: Path, version: str) -> None:
    core_items = parse_dts_file(
        REPO_ROOT / "crates" / "lpcodec-wasm" / "js" / "index.d.ts",
        "lpcodec-wasm",
    )
    zarrita_items = parse_dts_file(
        REPO_ROOT / "crates" / "lpcodec-wasm" / "js" / "zarrita.d.ts",
        "lpcodec-wasm/zarrita",
    )
    wasm_dir = out_dir / "wasm"
    wasm_dir.mkdir(parents=True, exist_ok=True)
    html_out = render_api_reference_page(
        title="WebAssembly & zarrita.js TypeScript / JavaScript API Reference",
        subtitle=(
            "Zero-dependency browser and Node.js WebAssembly bindings (<code>lpcodec-wasm</code>) and Zarr v3 "
            "<code>zarrita.js</code> codec adapter (<code>lpcodec-wasm/zarrita</code>) with HTTP Range sub-chunk "
            "partial decoding."
        ),
        version=version,
        active="wasm",
        groups=[
            ("wasm-core", "Core WebAssembly API (lpcodec-wasm)", core_items),
            ("wasm-zarrita", "Zarr v3 zarrita.js Adapter & HTTP Range Box Reader (lpcodec-wasm/zarrita)", zarrita_items),
        ],
        guide_markdowns=[
            ("WebAssembly & zarrita Usage Guide", REPO_ROOT / "crates" / "lpcodec-wasm" / "README.md"),
        ],
    )
    (wasm_dir / "index.html").write_text(html_out, encoding="utf-8")


def build_portal_index(out_dir: Path, version: str) -> None:
    body = f"""<div class="container">
  <section class="hero">
    <h1>LPCodec API Documentation <span class="badge badge-warn" style="vertical-align:middle;font-size:0.9rem;">Archived v{html.escape(version)} · LPCodec1 Retired</span></h1>
    <p>Unified multi-language API reference and wire-format documentation for <strong>LPCodec v{html.escape(version)}</strong>
       (retired <code>LPCodec1</code> format) — a formally verified multi-dimensional lossless and error-bounded array codec for Zarr v3,
       scientific computing, browsers, and embedded sensors.</p>
    <div class="pill-row">
      <span class="badge badge-warn">LPCodec1 Retired · Moved to hamk-uas/LPCodec (v2.0.0+ / LPCodec2)</span>
      <span class="badge badge-ok">3,243 Verus Verified Items · 0 Errors</span>
      <span class="badge">0D–15D Arrays · Int8–Int64, F16, BF16, F32, F64, Complex64/128</span>
      <span class="badge">HTTP Range Partial Sub-Chunk Decoding</span>
    </div>
  </section>

  <section class="grid">
    <div class="card">
      <div>
        <h2><a href="./rust/lpcodec/index.html">Rust Core &amp; zarrs</a> <span class="badge">rustdoc</span></h2>
        <p>Zero-dependency, Verus-verified <code>lpcodec</code> crate, <code>lpcodec-zarrs</code> Zarr v3 plugin, and
           <code>#![no_std]</code> <code>lpcodec-micro</code> crate.</p>
        <div class="symbol-links">
          <a href="./rust/lpcodec/fn.encode_array.html">encode_array</a>
          <a href="./rust/lpcodec/fn.decode_array.html">decode_array</a>
          <a href="./rust/lpcodec/fn.decode_array_as.html">decode_array_as</a>
          <a href="./rust/lpcodec/fn.reencode_preserving_dither.html">reencode_preserving_dither</a>
          <a href="./rust/lpcodec/struct.DecodeOutputSpec.html">DecodeOutputSpec</a>
          <a href="./rust/lpcodec/struct.ChunkDirectory.html">ChunkDirectory</a>
          <a href="./rust/lpcodec/enum.Tolerance.html">Tolerance</a>
          <a href="./rust/lpcodec_zarrs/struct.LpcodecCodec.html">lpcodec_zarrs::LpcodecCodec</a>
          <a href="./rust/lpcodec_zarrs/fn.retrieve_subset_as.html">retrieve_subset_as</a>
          <a href="./rust/lpcodec_micro/index.html">lpcodec_micro</a>
        </div>
      </div>
      <div style="margin-top:1rem;"><a href="./rust/index.html">Browse all Rust crates →</a></div>
    </div>

    <div class="card">
      <div>
        <h2><a href="./python/lpcodec.html">Python, Zarr v3 &amp; NumCodecs</a> <span class="badge">pdoc</span></h2>
        <p>Zero-<code>unsafe</code> PyO3 (<code>abi3-py311</code>) bindings for NumPy, Zarr-Python v3
           (<code>"lpcodec"</code>), <code>numcodecs</code>, reader-side <code>out_dtype</code> views, sub-chunk streaming, and zero-drift re-encoding.</p>
        <div class="symbol-links">
          <a href="./python/lpcodec.html#encode">lpcodec.encode</a>
          <a href="./python/lpcodec.html#decode">lpcodec.decode</a>
          <a href="./python/lpcodec.html#iter_subchunks">lpcodec.iter_subchunks</a>
          <a href="./python/lpcodec.html#zarr_view">lpcodec.zarr_view</a>
          <a href="./python/lpcodec.html#iter_zarr_subchunks">lpcodec.iter_zarr_subchunks</a>
          <a href="./python/lpcodec.html#reencode">lpcodec.reencode</a>
          <a href="./python/lpcodec.html#Tolerance">Tolerance</a>
          <a href="./python/lpcodec.html#Dither">Dither</a>
          <a href="./python/lpcodec/zarr3.html#LpcodecCodec">zarr3.LpcodecCodec</a>
          <a href="./python/lpcodec/numcodecs.html#LPCodec">numcodecs.LPCodec</a>
        </div>
      </div>
      <div style="margin-top:1rem;"><a href="./python/lpcodec.html">Open Python API reference →</a></div>
    </div>

    <div class="card">
      <div>
        <h2><a href="./c/index.html">C99 / C++11 &amp; Embedded MCU</a> <span class="badge">Headers</span></h2>
        <p>Panic-safe C ABI (<code>liblpcodec</code> + <code>lpcodec.h</code>) and single-header zero-FPU C99 encoder
           (<code>lpcodec_micro.h</code>) for ESP32-C6 / RV32IMAC microcontrollers.</p>
        <div class="symbol-links">
          <a href="./c/index.html#lpcodec-h-lpcodec-encode">lpcodec_encode</a>
          <a href="./c/index.html#lpcodec-h-lpcodec-decode">lpcodec_decode</a>
          <a href="./c/index.html#lpcodec-h-lpcodec-decode-ex">lpcodec_decode_ex</a>
          <a href="./c/index.html#lpcodec-h-lpcodec-decode-subchunks-ex-cb">lpcodec_decode_subchunks_ex_cb</a>
          <a href="./c/index.html#lpcodec-h-lpcodec-box-plan-create">lpcodec_box_plan_create</a>
          <a href="./c/index.html#lpcodec-micro-h-lpc-micro-encode-subchunk">lpc_micro_encode_subchunk</a>
          <a href="./c/index.html#lpcodec-micro-h-lpc-micro-encode-chunk">lpc_micro_encode_chunk</a>
        </div>
      </div>
      <div style="margin-top:1rem;"><a href="./c/index.html">Open C &amp; Embedded reference →</a></div>
    </div>

    <div class="card">
      <div>
        <h2><a href="./wasm/index.html">WebAssembly &amp; zarrita.js</a> <span class="badge">TS / JS</span></h2>
        <p>Browser &amp; Node.js WebAssembly bindings and Zarr v3 <code>zarrita.js</code> codec with HTTP
           <code>Range</code> sub-chunk partial reads, reader-side <code>outDtype</code> rounding, and tile streaming.</p>
        <div class="symbol-links">
          <a href="./wasm/index.html#lpcodec-wasm-encode">encode</a>
          <a href="./wasm/index.html#lpcodec-wasm-decode">decode</a>
          <a href="./wasm/index.html#lpcodec-wasm-decodesubchunks">decodeSubchunks</a>
          <a href="./wasm/index.html#lpcodec-wasm-readsubchunkbox">readSubchunkBox</a>
          <a href="./wasm/index.html#lpcodec-wasm-zarrita-lpcodeczarritacodec">LpcodecZarritaCodec</a>
          <a href="./wasm/index.html#lpcodec-wasm-zarrita-getsubchunkbox">getSubchunkBox</a>
          <a href="./wasm/index.html#lpcodec-wasm-zarrita-itersubchunkbox">iterSubchunkBox</a>
        </div>
      </div>
      <div style="margin-top:1rem;"><a href="./wasm/index.html">Open WASM &amp; zarrita reference →</a></div>
    </div>

    <div class="card">
      <div>
        <h2><a href="./cli/index.html">Standalone CLI (<code>lpcodec</code>)</a> <span class="badge">CLI</span></h2>
        <p>Zero-dependency command-line tool for encoding, decoding (including <code>--box</code> &amp;
           <code>--out-dtype</code>), inspecting chunk headers, and verifying <code>.npy</code> and raw binary files.</p>
        <div class="symbol-links">
          <a href="./cli/index.html">encode</a>
          <a href="./cli/index.html">decode</a>
          <a href="./cli/index.html">inspect</a>
          <a href="./cli/index.html">verify</a>
        </div>
      </div>
      <div style="margin-top:1rem;"><a href="./cli/index.html">Open CLI reference →</a></div>
    </div>

    <div class="card">
      <div>
        <h2><a href="./spec/index.html">Wire Spec &amp; Verification</a> <span class="badge">LPCodec1</span></h2>
        <p>Frozen <code>LPCodec1</code> bitstream specification, deductive Verus formal verification architecture,
           TCB boundary table, and technical paper.</p>
        <div class="symbol-links">
          <a href="./spec/index.html">LPCodec1 Bitstream Spec</a>
          <a href="./verification/index.html">Verus Proofs &amp; TCB</a>
          <a href="./paper/main.pdf">Technical Paper (PDF)</a>
        </div>
      </div>
      <div style="margin-top:1rem;"><a href="./spec/index.html">Read LPCodec1 specification →</a></div>
    </div>
  </section>

  <h2>Historical <code>v0.5.0</code> (<code>LPCodec1</code>) Pinning</h2>
  <p style="color:var(--fg-muted);margin-top:-0.4rem;">For current <code>v2.0.0+</code> installation and migration guidance, see <a href="https://github.com/hamk-uas/LPCodec"><code>hamk-uas/LPCodec</code></a>.</p>
  <div class="grid">
    <div>
      <h3>Rust (Historical <code>v0.5.0</code>)</h3>
      <pre><code>cargo add lpcodec@=0.5.0 lpcodec-zarrs@=0.5.0</code></pre>
    </div>
    <div>
      <h3>Python (Historical <code>v0.5.0</code>)</h3>
      <pre><code>pip install "lpcodec==0.5.0"</code></pre>
    </div>
    <div>
      <h3>C / CLI / WebAssembly (Historical <code>v0.5.0</code>)</h3>
      <pre><code># https://github.com/OlliNiemitalo/LPCodec/releases/tag/v0.5.0</code></pre>
    </div>
  </div>
</div>"""
    (out_dir / "index.html").write_text(
        page_shell("API Documentation", ".", version, "overview", body),
        encoding="utf-8",
    )


def verify_internal_links(out_dir: Path) -> None:
    pages = [
        out_dir / "index.html",
        out_dir / "rust" / "index.html",
        out_dir / "c" / "index.html",
        out_dir / "wasm" / "index.html",
        out_dir / "cli" / "index.html",
        out_dir / "spec" / "index.html",
        out_dir / "verification" / "index.html",
        out_dir / "python" / "lpcodec.html",
    ]
    id_cache: dict[Path, set[str]] = {}
    broken: list[tuple[str, str, str]] = []

    def get_ids(p: Path) -> set[str]:
        if p not in id_cache:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            id_cache[p] = set(re.findall(r'\bid="([^"]+)"', txt))
        return id_cache[p]

    for page in pages:
        raw = page.read_text(encoding="utf-8")
        no_scripts = re.sub(r"<script\b[^>]*>.*?</script>", "", raw, flags=re.DOTALL | re.IGNORECASE)
        for href in re.findall(r'href="([^"]+)"', no_scripts):
            if href.startswith(("http://", "https://", "mailto:", "javascript:")):
                continue
            path_part, sep, frag = href.partition("#")
            target = (page.parent / path_part).resolve() if path_part else page
            if target.is_dir():
                target = target / "index.html"
            if not target.exists():
                broken.append((str(page.relative_to(out_dir)), href, "missing file"))
                continue
            if sep and frag and target.suffix == ".html":
                if frag not in get_ids(target):
                    broken.append((str(page.relative_to(out_dir)), href, f"missing #{frag}"))

    if broken:
        details = "\n".join(f"  - {src}: {href} ({why})" for src, href, why in broken[:25])
        raise RuntimeError(f"Broken internal documentation links ({len(broken)}):\n{details}")
    print(f"[docs] Verified all internal links and anchors across {len(pages)} top-level pages (0 broken).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build LPCodec GitHub Pages documentation site.")
    parser.add_argument("--out", default="_site", help="Output directory for generated static site")
    parser.add_argument("--python", default=sys.executable, help="Python interpreter with lpcodec, pdoc, and markdown installed")
    parser.add_argument("--skip-cargo-doc", action="store_true", help="Reuse existing target/doc output")
    args = parser.parse_args()

    out_dir = Path(args.out).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    version = read_workspace_version()
    print(f"[docs] Building LPCodec v{version} documentation site into {out_dir}")

    build_rust_docs(out_dir, version, args.skip_cargo_doc)
    build_python_docs(out_dir, version, args.python)
    build_c_docs(out_dir, version)
    build_wasm_docs(out_dir, version)

    for slug, title, md_rel, active in [
        ("cli", "CLI Reference (lpcodec)", "crates/lpcodec-cli/README.md", "cli"),
        ("spec", "LPCodec1 Wire Format Specification", "docs/lpcodec1_spec.md", "spec"),
        ("verification", "Verus Formal Verification & TCB", "docs/verification.md", "verification"),
    ]:
        sec_dir = out_dir / slug
        sec_dir.mkdir(parents=True, exist_ok=True)
        (sec_dir / "index.html").write_text(
            render_markdown_doc_page(title, REPO_ROOT / md_rel, version, active),
            encoding="utf-8",
        )

    paper_pdf = REPO_ROOT / "paper" / "main.pdf"
    if paper_pdf.exists():
        paper_dst = out_dir / "paper"
        paper_dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(paper_pdf, paper_dst / "main.pdf")

    build_portal_index(out_dir, version)
    verify_internal_links(out_dir)
    print(f"[docs] Successfully built GitHub Pages site at {out_dir}")


if __name__ == "__main__":
    main()
