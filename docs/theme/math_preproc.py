#!/usr/bin/env python3
"""mdBook preprocessor that:
1. Protects inline ($...$) and display ($$...$$) LaTeX from pulldown-cmark emphasis/backslash/table
   mangling by encoding raw TeX bytes into Base64 data attributes (.janri-math[data-tex-b64]),
   while normalizing \\_ -> _ inside \\text{...} / \\texttt{...} so MathJax v3 HBox renders clean underscores
   without literal backslashes;
2. Converts prose **...** bold spans (outside fenced/inline code and math) directly to <strong>...</strong>
   to bypass pulldown-cmark's CommonMark 0.30 right/left-flanking failure around CJK fullwidth punctuation
   (e.g. `**术语（Term）**是...`).
"""
import base64
import json
import re
import sys


FENCE_OR_CODE_RE = re.compile(
    r"(^ {0,3}(?:`{3,}|~{3,})[^\n]*\n[\s\S]*?^ {0,3}(?:`{3,}|~{3,})\s*$)|(`+)(?!`)(?:[\s\S]*?)(?<!`)\2(?!`)",
    re.MULTILINE,
)

MATH_RE = re.compile(
    r"(?<!\\)\$\$([\s\S]+?)(?<!\\)\$\$|(?<!\\)\$(?!\s)([^$\n]+?)(?<!\s)(?<!\\)\$"
)
SINGLE_CHAR_MATH_RE = re.compile(r"(?<!\\)\$([^$\s\\])\$")
TEXT_MACRO_RE = re.compile(r"(\\(?:text|textrm|textbf|textit|texttt)\{)([^{}]*)(\})")
BOLD_PROSE_RE = re.compile(r"(?<!\*)\*\*(?!\s)([^\n*]+?)(?<!\s)\*\*(?!\*)")


def normalize_mathjax_text(tex: str) -> str:
    # MathJax v3's built-in \text{...} (HBox InternalMath) renders characters literally without
    # running TeX text-mode macro expansion, so \_ inside \text{...} would display a literal '\'.
    return TEXT_MACRO_RE.sub(
        lambda m: m.group(1) + m.group(2).replace(r"\_", "_") + m.group(3),
        tex,
    )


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

    def replace_math(m: re.Match) -> str:
        if m.group(1) is not None:
            return mask_token(encode_span(m.group(1).strip(), True))
        return mask_token(encode_span(m.group(2), False))

    protected = MATH_RE.sub(replace_math, masked)
    protected = SINGLE_CHAR_MATH_RE.sub(
        lambda m: mask_token(encode_span(m.group(1), False)), protected
    )

    # Convert remaining prose **...** to <strong>...</strong> so CJK + fullwidth parens never fail flanking rules
    protected = BOLD_PROSE_RE.sub(r"<strong>\1</strong>", protected)

    # Unmask in reverse/iterative pass (since bold spans may wrap masked code/math tokens)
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
