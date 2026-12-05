#!/usr/bin/env python3
"""Move every table caption (and its label) to the top of its table environment.

    python3 src/inspect/caption_top.py <file.tex>...      (rewrites the files in place)

Used by make_lattice_tables.py on every table it writes, and runnable on its own for the
hand-written tables. The caption goes right after the first \\centering of the table (or right
after \\begin{table...} when there is none); notes placed before the caption stay where they are,
under the tabular. Figures are not touched. Standard library only.

sn-jnl redefines the single-column `table` and `sidewaystable` environments to wrap their body in
threeparttable, which, once the caption comes first, hooks the next tabular to measure its width;
a tabular inside \\resizebox or adjustbox then breaks its grouping ("Missing \\endgroup"). Such
tables are switched to the starred environment, which sn-jnl leaves alone and which, in this
one-column layout, sets the table at the same width.
"""
from __future__ import annotations

import re
import sys


def _balanced(text: str, start: int) -> int:
    """Index just past the brace group that opens at text[start] == '{'."""
    depth, j = 0, start
    while j < len(text):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        j += 1
        if depth == 0:
            return j
    raise ValueError("unbalanced braces")


def caption_on_top(text: str) -> str:
    out, pos = [], 0
    for m in re.finditer(r"\\begin\{((?:sideways)?table\*?)\}(\[[^\]]*\])?", text):
        if m.start() < pos:
            continue
        env = m.group(1)
        end = text.find(f"\\end{{{env}}}", m.end())
        if end < 0:
            continue
        body = text[m.end():end]
        ci = body.find("\\caption{")
        if ci < 0:
            out.append(text[pos:end])
            pos = end
            continue
        cj = _balanced(body, ci + len("\\caption"))
        cap = body[ci:cj]
        rest = body[:ci] + body[cj:]
        lab = re.search(r"\\label\{[^}]*\}", rest)
        if lab:
            cap += "\n" + lab.group(0)
            rest = rest[:lab.start()] + rest[lab.end():]
        rest = re.sub(r"\n[ \t]*\n", "\n", rest)
        c = rest.find("\\centering")
        at = c + len("\\centering") if c >= 0 else 0
        new_body = rest[:at] + "\n" + cap + rest[at:]
        head = text[pos:m.end()]
        boxed = "\\resizebox" in body or "\\begin{adjustbox}" in body
        if boxed and not env.endswith("*"):
            head = head[:m.start() - pos] + head[m.start() - pos:].replace(f"\\begin{{{env}}}", f"\\begin{{{env}*}}", 1)
            out.append(head + new_body + f"\\end{{{env}*}}")
            pos = end + len(f"\\end{{{env}}}")
            continue
        out.append(head + new_body)
        pos = end
    out.append(text[pos:])
    return "".join(out)


if __name__ == "__main__":
    for path in sys.argv[1:]:
        src = open(path).read()
        new = caption_on_top(src)
        if new != src:
            open(path, "w").write(new)
            print("caption moved to top:", path)
