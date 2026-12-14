#!/usr/bin/env python3
"""mdBook preprocessor that protects inline ($...$) and display ($$...$$) LaTeX
from pulldown-cmark emphasis/backslash/table mangling by encoding raw TeX bytes
into Base64 data attributes (.janri-math[data-tex-b64]), decoded before MathJax v3 runs.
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
# Also handle single-character inline math like $w$, $t$, $s$, $r$, $L$, $H$, $B$
SINGLE_CHAR_MATH_RE = re.compile(r"(?<!\\)\$([^$\s\\])\$")


def encode_span(tex: str, is_display: bool) -> str:
    b64 = base64.b64encode(tex.encode("utf-8")).decode("ascii")
    cls = "janri-math janri-math-block" if is_display else "janri-math"
    disp = "1" if is_display else "0"
    return f'<span class="{cls}" data-display="{disp}" data-tex-b64="{b64}"></span>'


def protect_markdown(content: str) -> str:
    placeholders: list[str] = []

    def mask_code(m: re.Match) -> str:
        idx = len(placeholders)
        placeholders.append(m.group(0))
        return f"\x00JANRICODE{idx}\x00"

    masked = FENCE_OR_CODE_RE.sub(mask_code, content)

    def replace_math(m: re.Match) -> str:
        if m.group(1) is not None:
            return encode_span(m.group(1).strip(), True)
        return encode_span(m.group(2), False)

    protected = MATH_RE.sub(replace_math, masked)
    protected = SINGLE_CHAR_MATH_RE.sub(
        lambda m: encode_span(m.group(1), False), protected
    )

    def unmask_code(m: re.Match) -> str:
        return placeholders[int(m.group(1))]

    return re.sub(r"\x00JANRICODE(\d+)\x00", unmask_code, protected)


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
