// Decode build-time Base64-protected LaTeX spans (.janri-math) for 100% lossless MathJax v3 rendering,
// and render crisp, theme-aware, zoomable Mermaid diagrams without squashing wide flowcharts.
window.MathJax = {
  tex: {
    inlineMath: [['\\(', '\\)'], ['$', '$']],
    displayMath: [['\\[', '\\]'], ['$$', '$$']],
    processEscapes: true
  },
  options: {
    skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code']
  }
};

function decodeBase64Utf8(b64) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) {
    bytes[i] = bin.charCodeAt(i);
  }
  return new TextDecoder("utf-8").decode(bytes);
}

function isDarkMdBookTheme() {
  const cl = document.documentElement.classList;
  return cl.contains("navy") || cl.contains("coal") || cl.contains("ayu");
}

function getMermaidConfig(dark) {
  return {
    startOnLoad: false,
    theme: dark ? "dark" : "default",
    flowchart: {
      useMaxWidth: false,
      htmlLabels: true,
      curve: "basis",
      nodeSpacing: 34,
      rankSpacing: 42,
      padding: 14
    },
    sequence: {
      useMaxWidth: false,
      wrap: true,
      width: 210,
      messageMargin: 32
    },
    state: {
      useMaxWidth: false
    },
    themeVariables: {
      fontSize: "14px",
      fontFamily: "system-ui, -apple-system, 'Segoe UI', 'PingFang SC', 'Noto Sans CJK SC', sans-serif"
    }
  };
}

function fitMermaidSvg(svg, cardWidth) {
  if (!svg) return;
  const vb = svg.viewBox && svg.viewBox.baseVal;
  if (vb && vb.width > 0) {
    // Allow gentle fit up to container width on desktop, but never shrink below 78% of natural SVG width
    // so text never becomes tiny/unreadable (horizontal scroll + click-to-zoom handles ultra-wide views).
    const avail = Math.max(320, (cardWidth || 920) - 36);
    const minReadableWidth = Math.round(vb.width * 0.78);
    const targetWidth = vb.width <= avail ? vb.width : Math.max(avail, minReadableWidth);
    svg.style.width = targetWidth + "px";
  }
}

async function renderAllMermaid() {
  if (!window.mermaid) return;
  window.mermaid.initialize(getMermaidConfig(isDarkMdBookTheme()));
  const nodes = Array.from(document.querySelectorAll(".mermaid-card .mermaid"));
  for (let i = 0; i < nodes.length; i++) {
    const el = nodes[i];
    const src = el.getAttribute("data-mermaid-src");
    if (!src) continue;
    el.removeAttribute("data-processed");
    el.textContent = src;
  }
  await window.mermaid.run({ nodes: nodes });
  nodes.forEach(function (el) {
    const card = el.closest(".mermaid-card");
    fitMermaidSvg(el.querySelector("svg"), card ? card.clientWidth : 920);
  });
}

function openMermaidLightbox(svgEl) {
  if (!svgEl) return;
  const overlay = document.createElement("div");
  overlay.className = "mermaid-lightbox";
  const inner = document.createElement("div");
  inner.className = "mermaid-lightbox-inner";
  const clone = svgEl.cloneNode(true);
  const vb = svgEl.viewBox && svgEl.viewBox.baseVal;
  if (vb && vb.width > 0) {
    clone.style.width = Math.round(vb.width * 1.08) + "px";
  } else {
    clone.style.width = "auto";
  }
  inner.appendChild(clone);
  overlay.appendChild(inner);
  overlay.addEventListener("click", function () {
    overlay.remove();
  });
  document.addEventListener("keydown", function onEsc(ev) {
    if (ev.key === "Escape") {
      overlay.remove();
      document.removeEventListener("keydown", onEsc);
    }
  });
  document.body.appendChild(overlay);
}

document.addEventListener("DOMContentLoaded", function () {
  // 1. Hydrate all build-time Base64-protected LaTeX spans before MathJax initializes.
  document.querySelectorAll(".janri-math").forEach(function (el) {
    const b64 = el.getAttribute("data-tex-b64");
    if (!b64) return;
    const tex = decodeBase64Utf8(b64);
    el.textContent = el.getAttribute("data-display") === "1"
      ? ("\\[" + tex + "\\]")
      : ("\\(" + tex + "\\)");
  });

  // 2. Transform fenced ```mermaid``` blocks into crisp, theme-aware, zoomable diagram cards.
  const mermaidBlocks = document.querySelectorAll("pre code.language-mermaid");
  if (mermaidBlocks.length > 0) {
    mermaidBlocks.forEach(function (codeEl) {
      const pre = codeEl.parentElement;
      const card = document.createElement("div");
      card.className = "mermaid-card";

      const container = document.createElement("div");
      container.className = "mermaid";
      container.setAttribute("data-mermaid-src", codeEl.textContent.trim());
      container.textContent = codeEl.textContent.trim();
      container.addEventListener("click", function () {
        openMermaidLightbox(container.querySelector("svg"));
      });

      const hint = document.createElement("div");
      hint.className = "mermaid-zoom-hint";
      hint.textContent = "点击图表可放大查看原图";

      card.appendChild(container);
      card.appendChild(hint);
      pre.replaceWith(card);
    });

    const mermaidScript = document.createElement("script");
    mermaidScript.src = "https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js";
    mermaidScript.onload = function () {
      renderAllMermaid();
      document.querySelectorAll("#mdbook-theme-list button, #theme-list button").forEach(function (btn) {
        btn.addEventListener("click", function () {
          setTimeout(renderAllMermaid, 60);
        });
      });
    };
    document.head.appendChild(mermaidScript);
  }

  // 3. Load MathJax v3 after all .janri-math TextNodes are populated.
  if (
    !document.querySelector('script[src*="mathjax@3"]') &&
    !(window.MathJax && window.MathJax.startup)
  ) {
    const mathjaxScript = document.createElement("script");
    mathjaxScript.id = "MathJax-script";
    mathjaxScript.async = true;
    mathjaxScript.src = "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js";
    document.head.appendChild(mathjaxScript);
  }
});
