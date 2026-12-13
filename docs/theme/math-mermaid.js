// Configure MathJax v3 for both inline ($...$ and \(...\)) and display ($$...$$ and \[...\]) LaTeX math,
// and dynamically render fenced ```mermaid``` blocks in standard mdBook builds without external Cargo preprocessors.
window.MathJax = {
  tex: {
    inlineMath: [['$', '$'], ['\\(', '\\)']],
    displayMath: [['$$', '$$'], ['\\[', '\\]']],
    processEscapes: true
  },
  options: {
    skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code']
  }
};

document.addEventListener("DOMContentLoaded", function () {
  // Restore underscores inside $...$ / $$...$$ that CommonMark turned into <em>...</em>
  document.querySelectorAll("#content p, #content li, #content td, #content th, #content blockquote").forEach(function (el) {
    const html = el.innerHTML;
    if (html.indexOf("$") === -1 || html.indexOf("<em>") === -1) return;
    const parts = html.split(/(<code\b[^>]*>[\s\S]*?<\/code>)/gi);
    let changed = false;
    for (let i = 0; i < parts.length; i += 2) {
      const fixed = parts[i].replace(/(\$\$[\s\S]*?\$\$|\$[^$\n]+?\$)/g, function (mathSeg) {
        if (mathSeg.indexOf("<em>") === -1) return mathSeg;
        changed = true;
        return mathSeg.replace(/<\/?em>/g, "_");
      });
      parts[i] = fixed;
    }
    if (changed) el.innerHTML = parts.join("");
  });

  const mermaidBlocks = document.querySelectorAll("pre code.language-mermaid");
  if (mermaidBlocks.length > 0) {
    mermaidBlocks.forEach(function (codeEl) {
      const pre = codeEl.parentElement;
      const container = document.createElement("div");
      container.className = "mermaid";
      container.textContent = codeEl.textContent;
      pre.replaceWith(container);
    });
    const mermaidScript = document.createElement("script");
    mermaidScript.src = "https://cdn.jsdelivr.net/npm/mermaid@10/dist/mermaid.min.js";
    mermaidScript.onload = function () {
      if (window.mermaid) {
        window.mermaid.initialize({ startOnLoad: true, theme: "neutral" });
        window.mermaid.run();
      }
    };
    document.head.appendChild(mermaidScript);
  }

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
