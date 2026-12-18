#!/usr/bin/env python3
"""mdBook preprocessor that:
1. Protects inline ($...$) and display ($$...$$) LaTeX from pulldown-cmark emphasis/backslash/table
   mangling by encoding raw TeX bytes into Base64 data attributes (.janri-math[data-tex-b64]),
   while normalizing \\_ -> _ inside TeX text macros (\\text{...}, \\mathrm{...}, etc.) so MathJax v3
   renders clean underscores without literal backslashes;
2. Converts prose **...** bold spans (outside fenced/inline code and math) directly to <strong>...</strong>
   to bypass pulldown-cmark's CommonMark 0.30 right/left-flanking failure around CJK fullwidth punctuation.
"""
import base64
import json
import re
import sys


FENCE_OR_CODE_RE = re.compile(
    r"(^ {0,3}(?:`{3,}|~{3,})[^\n]*\n[\s\S]*?^ {0,3}(?:`{3,}|~{3,})\s*$)|(`+)(?!`)(?:[\s\S]*?)(?<!`)\2(?!`)",
    re.MULTILINE,
)

DISPLAY_MATH_RE = re.compile(r"(?<!\\)\$\$([\s\S]+?)(?<!\\)\$\$")
INLINE_MATH_RE = re.compile(r"(?<!\\)\$(?!\s|\$)([^$\n]+?)(?<!\s)(?<!\\)\$(?!\$)")
SINGLE_CHAR_MATH_RE = re.compile(r"(?<!\\)\$([^$\s\\])\$(?!\$)")
TEXT_MACRO_START_RE = re.compile(r"\\(?:text|textrm|textbf|textit|texttt|operatorname)\s*\{")
BOLD_PROSE_RE = re.compile(r"(?<!\*)\*\*(?!\s)([^\n*]+?)(?<!\s)\*\*(?!\*)")


def normalize_mathjax_text(tex: str) -> str:
    """Replace `\\_` with `_` inside `\\text{...}` (supporting nested braces) for MathJax v3 HBox."""
    out = []
    i = 0
    n = len(tex)
    while i < n:
        m = TEXT_MACRO_START_RE.search(tex, i)
        if not m:
            out.append(tex[i:])
            break
        out.append(tex[i : m.end()])
        depth = 1
        j = m.end()
        buf = []
        while j < n and depth > 0:
            ch = tex[j]
            if ch == "\\" and j + 1 < n:
                nxt = tex[j + 1]
                if nxt == "_":
                    buf.append("_")
                    j += 2
                    continue
                buf.append(ch)
                buf.append(nxt)
                j += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    buf.append("}")
                    j += 1
                    break
            buf.append(ch)
            j += 1
        out.append("".join(buf))
        i = j
    return "".join(out)


def encode_span(tex: str, is_display: bool) -> str:
    cleaned = normalize_mathjax_text(tex)
    b64 = base64.b64encode(cleaned.encode("utf-8")).decode("ascii")
    cls = "janri-math janri-math-block" if is_display else "janri-math"
    disp = "1" if is_display else "0"
    return f'<span class="{cls}" data-display="{disp}" data-tex-b64="{b64}"></span>'


def protect_markdown(content: str) -> str:
    placeholders: list[str] = []

    def mask_token(s: str) -> str:
        idx = len(placeholders)
        placeholders.append(s)
        return f"\x00JANRITOK{idx}\x00"

    masked = FENCE_OR_CODE_RE.sub(lambda m: mask_token(m.group(0)), content)
    protected = DISPLAY_MATH_RE.sub(
        lambda m: mask_token(encode_span(m.group(1).strip(), True)), masked
    )
    protected = INLINE_MATH_RE.sub(
        lambda m: mask_token(encode_span(m.group(1), False)), protected
    )
    protected = SINGLE_CHAR_MATH_RE.sub(
        lambda m: mask_token(encode_span(m.group(1), False)), protected
    )

    protected = BOLD_PROSE_RE.sub(r"<strong>\1</strong>", protected)

    while "\x00JANRITOK" in protected:
        protected = re.sub(
            r"\x00JANRITOK(\d+)\x00",
            lambda m: placeholders[int(m.group(1))],
            protected,
        )
    return protected


def process_items(items: list) -> None:
    for item in items:
        if isinstance(item, dict) and "Chapter" in item:
            ch = item["Chapter"]
            if isinstance(ch.get("content"), str):
                ch["content"] = protect_markdown(ch["content"])
            if isinstance(ch.get("sub_items"), list):
                process_items(ch["sub_items"])


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "supports":
        sys.exit(0)

    raw = sys.stdin.buffer.read().decode("utf-8")
    _context, book = json.loads(raw)
    if "sections" in book:
        process_items(book["sections"])
    elif "items" in book:
        process_items(book["items"])
    sys.stdout.buffer.write(json.dumps(book, ensure_ascii=False).encode("utf-8"))


if __name__ == "__main__":
    main()
