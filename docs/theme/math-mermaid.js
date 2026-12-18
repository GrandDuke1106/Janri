// Decode build-time Base64-protected LaTeX spans (.janri-math) for lossless MathJax v3 rendering,
// and render proportional, theme-aware, zoomable Mermaid diagrams (with optional inline math pass).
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
      nodeSpacing: 32,
      rankSpacing: 38,
      padding: 12,
      wrappingWidth: 230
    },
    sequence: {
      useMaxWidth: false,
      wrap: true,
      width: 200,
      messageMargin: 28
    },
    state: {
      useMaxWidth: false
    },
    themeVariables: {
      fontSize: "13.5px",
      fontFamily: "system-ui, -apple-system, 'Segoe UI', 'PingFang SC', 'Noto Sans CJK SC', sans-serif"
    }
  };
}

function fitMermaidSvg(svg, cardWidth) {
  if (!svg) return;
  const vb = svg.viewBox && svg.viewBox.baseVal;
  if (!vb || vb.width <= 0 || vb.height <= 0) return;

  // Strip Mermaid's fixed height / inline max-width so SVG scales strictly by viewBox aspect ratio.
  svg.removeAttribute("height");
  svg.style.maxWidth = "none";
  svg.style.height = "auto";

  const availW = Math.max(320, (cardWidth || 900) - 36);
  const maxComfortH = 540;
  const aspect = vb.width / vb.height;

  let targetW = Math.min(vb.width, availW);
  if (targetW / aspect > maxComfortH) {
    targetW = Math.max(
      Math.round(maxComfortH * aspect),
      Math.min(availW, Math.round(vb.width * 0.65))
    );
  }
  const minReadableW = Math.round(vb.width * 0.72);
  if (vb.width > availW && targetW < minReadableW) {
    targetW = Math.max(availW, minReadableW);
  }
  svg.style.width = Math.round(targetW) + "px";
}

function refitAllMermaidCards() {
  document.querySelectorAll(".mermaid-card .mermaid").forEach(function (el) {
    const card = el.closest(".mermaid-card");
    fitMermaidSvg(el.querySelector("svg"), card ? card.clientWidth : 900);
  });
}

async function typesetMermaidMathIfReady(nodes) {
  if (!nodes || nodes.length === 0) return;
  const mathNodes = nodes.filter(function (el) {
    const t = el.textContent || "";
    return t.indexOf("$") !== -1 || t.indexOf("\\(") !== -1 || t.indexOf("\\[") !== -1;
  });
  if (mathNodes.length === 0) return;
  if (window.MathJax && window.MathJax.typesetPromise) {
    try {
      if (window.MathJax.startup && window.MathJax.startup.promise) {
        await window.MathJax.startup.promise;
      }
      await window.MathJax.typesetPromise(mathNodes);
    } catch (_) {}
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
  await typesetMermaidMathIfReady(nodes);
  refitAllMermaidCards();
}

function openMermaidLightbox(svgEl) {
  if (!svgEl) return;
  const overlay = document.createElement("div");
  overlay.className = "mermaid-lightbox";
  const inner = document.createElement("div");
  inner.className = "mermaid-lightbox-inner";
  const clone = svgEl.cloneNode(true);
  clone.removeAttribute("height");
  clone.style.height = "auto";
  clone.style.maxWidth = "none";
  const vb = svgEl.viewBox && svgEl.viewBox.baseVal;
  if (vb && vb.width > 0) {
    clone.style.width = Math.round(vb.width * 1.06) + "px";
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

function initJanriDocsPage() {
  // 1. Hydrate all build-time Base64-protected LaTeX spans before MathJax initializes.
  document.querySelectorAll(".janri-math").forEach(function (el) {
    const b64 = el.getAttribute("data-tex-b64");
    if (!b64) return;
    const tex = decodeBase64Utf8(b64);
    el.textContent = el.getAttribute("data-display") === "1"
      ? ("\\[" + tex + "\\]")
      : ("\\(" + tex + "\\)");
  });

  // 2. Transform fenced ```mermaid``` blocks into proportional, zoomable diagram cards.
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
      window.addEventListener("resize", refitAllMermaidCards);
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
    mathjaxScript.onload = function () {
      const cards = Array.from(document.querySelectorAll(".mermaid-card .mermaid"));
      typesetMermaidMathIfReady(cards);
    };
    document.head.appendChild(mathjaxScript);
  }
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", initJanriDocsPage);
} else {
  initJanriDocsPage();
}
