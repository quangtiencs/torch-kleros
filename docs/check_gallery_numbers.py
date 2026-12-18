"""Check the numbers of the docs against the printed output of the gallery.

The rule is in AGENTS.md, "Numbers from runs". Run this after ``sphinx-build``, which
writes the output of every example to ``docs/auto_examples``::

    python docs/check_gallery_numbers.py

It reports

1. a number in the prose of a gallery example (its docstring and its ``#`` text blocks)
   that the example does not print, with the digits printed or fewer, rounded;
2. a number in a paragraph of ``docs/user_guide`` that cites a gallery example.

Only numbers with a decimal point or a percent sign are checked; integers are mostly
sizes and counts, so an integer result ("113") is left to the reviewer. Numbers inside
``:math:``, inline literals, ``.. math::`` blocks and references are skipped.
Parameters and fixed facts of the data are listed, each with its reason, in
``docs/gallery_numbers_allowed.txt``. The exit code is 1 when anything is reported.
"""

import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
OUTPUT = ROOT / "docs" / "auto_examples"
GUIDE = ROOT / "docs" / "user_guide"
ALLOWED = ROOT / "docs" / "gallery_numbers_allowed.txt"

NUMBER = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?\s?%|\d+\.\d+)")
PRINTED = re.compile(r"\d+(?:\.\d+)?%?")
SKIP_SPANS = re.compile(r":math:`[^`]*`|``[^`]*``|:arxiv:`[^`]*`|:doi:`[^`]*`")
REFERENCE = re.compile(r"sphx_glr_auto_examples_(plot_\w+)\.py|auto_examples/(plot_\w+)\.html")
PROGRESS = re.compile(r"\d+(?:\.\d+)?%")  # a download progress line: "12.5%"


def text_lines(source: str, prose_only: bool) -> list[tuple[int, str]]:
    """Lines of prose with their numbers, without math blocks and references.

    With ``prose_only``, ``source`` is an example: its module docstring and the ``#``
    lines of its ``# %%`` text blocks are kept, without the ``#``.
    """
    lines = source.splitlines()
    kept: list[tuple[int, str]] = []
    if prose_only:
        in_doc, in_text = False, False
        for i, line in enumerate(lines, 1):
            if i == 1 and line.lstrip("r").startswith('"""'):
                in_doc = True
                if line.count('"""') == 2:
                    in_doc = False
                continue
            if in_doc:
                if '"""' in line:
                    in_doc = False
                    continue
                kept.append((i, line))
            elif line.startswith("# %%"):
                in_text = True
            elif in_text and line.startswith("#"):
                kept.append((i, line[2:] if line.startswith("# ") else line[1:]))
            else:
                in_text = False
    else:
        kept = list(enumerate(lines, 1))
    out, in_math = [], False
    for i, line in kept:
        stripped = line.strip()
        if in_math:
            if stripped and not line.startswith((" ", "\t")):
                in_math = False
            else:
                continue
        if stripped.endswith(".. math::"):
            in_math = True
            continue
        if stripped.startswith(".. ["):
            continue
        out.append((i, SKIP_SPANS.sub("", line.replace("−", "-"))))
    return out


def printed_output(name: str) -> list[str]:
    """Return the numbers of the printed output blocks of a generated example page."""
    page = OUTPUT / f"{name}.rst"
    if not page.exists():
        return []
    numbers, grab = [], False
    for line in page.read_text().splitlines():
        if line.strip() == ".. rst-class:: sphx-glr-script-out":
            grab = True
        elif line.startswith(".. "):
            grab = False
        elif grab and line.startswith("    ") and not PROGRESS.fullmatch(line.strip()):
            numbers += PRINTED.findall(line)
    return numbers


def _round(value: Decimal, decimals: int) -> Decimal:
    return value.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)


def is_printed(token: str, printed: list[str]) -> bool:
    """Whether ``token`` is a printed number, with its digits or rounded from them."""
    percent = token.endswith("%")
    text = token.rstrip("% ")
    value = Decimal(text)
    decimals = -value.as_tuple().exponent if "." in text else 0
    for number in printed:
        p_percent = number.endswith("%")
        p = Decimal(number.rstrip("%"))
        p_decimals = -p.as_tuple().exponent if "." in number else 0
        candidates = [(p, p_decimals)]
        if percent and not p_percent:  # 0.918 printed, 91.8 % in the prose
            candidates.append((p * 100, max(p_decimals - 2, 0)))
        for v, d in candidates:
            if d >= decimals and _round(v, decimals) == value:
                return True
    return False


def allowed() -> set[tuple[str, str]]:
    """Return the (file, number) pairs of the allow list."""
    pairs = set()
    for line in ALLOWED.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            file, number = (part.strip() for part in line.split(":", 1))
            pairs.add((file, number))
    return pairs


def normal(token: str) -> str:
    """Return ``token`` without spaces, as the allow list writes it."""
    return token.replace(" ", "")


def main() -> int:
    """Print what is neither printed nor allowed; return 1 if anything is."""
    if not OUTPUT.exists():
        print("docs/auto_examples is missing: run sphinx-build first")
        return 1
    ok = allowed()
    report = []
    for example in sorted(EXAMPLES.glob("plot_*.py")):
        printed = printed_output(example.stem)
        for lineno, line in text_lines(example.read_text(), prose_only=True):
            for token in NUMBER.findall(line):
                if (example.name, normal(token)) in ok or is_printed(token, printed):
                    continue
                report.append(f"examples/{example.name}:{lineno}: {token!r} is not printed")
    for page in sorted(GUIDE.glob("*.rst")):
        lines = text_lines(page.read_text(), prose_only=False)
        paragraph: list[tuple[int, str]] = []
        for lineno, line in [*lines, (0, "")]:
            if line.strip():
                paragraph.append((lineno, line))
                continue
            if any(REFERENCE.search(text) for _, text in paragraph):
                for number, text in paragraph:
                    for token in NUMBER.findall(REFERENCE.sub("", text)):
                        if (page.name, normal(token)) not in ok:
                            report.append(
                                f"docs/user_guide/{page.name}:{number}: {token!r} next to a "
                                "gallery example: describe the result in words"
                            )
            paragraph = []
    print("\n".join(report) if report else "every number of the prose is printed or allowed")
    return 1 if report else 0


if __name__ == "__main__":
    sys.exit(main())
