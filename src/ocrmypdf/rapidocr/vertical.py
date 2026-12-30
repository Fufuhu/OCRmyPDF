# SPDX-FileCopyrightText: 2026 James R. Barlow
# SPDX-License-Identifier: MPL-2.0

"""Reading order of pages of vertical Chinese, Japanese and Korean text.

Vertical text is read down each column, and the columns from right to left.

Glossary:

- A *column* is a detected line of text that reads downward.
- A *chain* is the columns that lie one below another, from top to bottom.
- A *tier* is a stretch of columns side by side. Magazines and pocket books
  often set a page in two or more tiers, each read in full before the one
  below it.
- *Ruby* is small kana beside a column, giving the pronunciation of a word.
"""

from __future__ import annotations

from collections.abc import Callable
from statistics import median

from ocrmypdf.hocrtransform import OcrElement

Lines = list[OcrElement]

#: Least height of the blank strip between tiers, in column widths. A space
#: between two phrases, as in a poem, is narrower.
TIER_GAP = 1.5
#: Least chains with text both above and below a strip that some other column
#: crosses, for the strip to separate tiers.
TIER_MIN_CHAINS = 3
#: Least width of the gutter between two facing pages, in column widths, and
#: how far from the middle of the image its centre may lie, as a fraction of
#: the image's width.
GUTTER_GAP = 3.0
GUTTER_OFF_CENTRE = 0.15
#: Ruby is set at half the size of the text. It has at most this many times
#: the height per character of the text.
RUBY_PITCH = 0.7
#: Most characters in a box of upright digits or letters within a column, and
#: its most width, in column widths.
INLINE_MAX_CHARS = 4
INLINE_MAX_WIDTH = 1.6
#: How far a last column of one character may be from the one before it, in
#: column widths from centre to centre.
LAST_COLUMN_REACH = 3.0

_CJK_RANGES = (
    (0x1100, 0x11FF),
    (0x2E80, 0x9FFF),
    (0xAC00, 0xD7AF),
    (0xF900, 0xFAFF),
    (0xFE30, 0xFE4F),
    (0xFF00, 0xFFEF),
    (0x20000, 0x3FFFF),
)


def _is_cjk(char: str) -> bool:
    return any(first <= ord(char) <= last for first, last in _CJK_RANGES)


def _is_kana(char: str) -> bool:
    return 0x3040 <= ord(char) <= 0x30FF


def _chars(line: OcrElement) -> str:
    return ''.join((line.text or '').split())


def _is_column(line: OcrElement) -> bool:
    """Whether a line is mostly CJK text that reads downward.

    Text turned sideways, as in the heading of a narrow table column, is
    usually Latin.
    """
    chars = _chars(line)
    return line.textangle is not None and 2 * sum(map(_is_cjk, chars)) > len(chars)


def _span_x(line: OcrElement) -> tuple[float, float]:
    assert line.bbox is not None
    return line.bbox.left, line.bbox.right


def _span_y(line: OcrElement) -> tuple[float, float]:
    assert line.bbox is not None
    return line.bbox.top, line.bbox.bottom


def _centre(span: tuple[float, float]) -> float:
    return (span[0] + span[1]) / 2


def _length(span: tuple[float, float]) -> float:
    return span[1] - span[0]


def _overlap(a: tuple[float, float], b: tuple[float, float]) -> float:
    return min(a[1], b[1]) - max(a[0], b[0])


def _pitch(column: OcrElement) -> float:
    """Height per character."""
    return _length(_span_y(column)) / len(_chars(column))


def _chains(columns: Lines) -> list[Lines]:
    """Group columns that lie one below another, from right to left."""
    chains: list[Lines] = []
    for column in sorted(columns, key=lambda c: -_centre(_span_x(c))):
        span = _span_x(column)
        if chains:
            last = _span_x(chains[-1][0])
            if _overlap(span, last) > 0.5 * min(_length(span), _length(last)):
                chains[-1].append(column)
                continue
        chains.append([column])
    return [sorted(chain, key=_span_y) for chain in chains]


def _gaps(spans: list[tuple[float, float]], least: float) -> list[float]:
    """Middles of the gaps of at least a given size that no span crosses."""
    middles = []
    reached: float | None = None
    for start, end in sorted(spans):
        if reached is not None and start - reached >= least:
            middles.append((reached + start) / 2)
        reached = end if reached is None else max(reached, end)
    return middles


def _crosses(chain: Lines, y: float) -> bool:
    return any(top < y < bottom for top, bottom in map(_span_y, chain))


def _both_sides(chain: Lines, y: float) -> bool:
    """Whether a chain has columns both above and below y, and none across it."""
    return not _crosses(chain, y) and _span_y(chain[0])[1] <= y <= _span_y(chain[-1])[0]


def _runs(chains: list[Lines], y: float) -> list[tuple[bool, list[Lines]]]:
    """Split chains into runs that do and do not cross y, from right to left."""
    runs: list[tuple[bool, list[Lines]]] = []
    for chain in chains:
        crosses = _crosses(chain, y)
        if runs and runs[-1][0] == crosses:
            runs[-1][1].append(chain)
        else:
            runs.append((crosses, [chain]))
    return runs


def _tiers(columns: Lines, size: float) -> list[Lines]:
    """Divide columns into tiers, each in reading order."""
    cuts = _gaps([_span_y(c) for c in columns], TIER_GAP * size)
    if cuts:
        above = [c for c in columns if _centre(_span_y(c)) < cuts[0]]
        below = [c for c in columns if _centre(_span_y(c)) >= cuts[0]]
        return _tiers(above, size) + _tiers(below, size)

    # A heading as tall as the page, or a figure's caption, may cross the
    # strip between the tiers beside it.
    chains = _chains(columns)
    candidates = [y for c in chains for y in _gaps([*map(_span_y, c)], TIER_GAP * size)]

    def tiered(y: float) -> int:
        return max(
            (
                sum(_both_sides(chain, y) for chain in run)
                for crosses, run in _runs(chains, y)
                if not crosses
            ),
            default=0,
        )

    best = max(candidates, key=tiered, default=None)
    if best is None or tiered(best) < TIER_MIN_CHAINS:
        return [[column for chain in chains for column in chain]]
    tiers: list[Lines] = []
    for crosses, run in _runs(chains, best):
        members = [column for chain in run for column in chain]
        if crosses or len(run) == len(chains):
            tiers.append(members)
        else:
            tiers.extend(_tiers(members, size))
    return tiers


def _split_ruby(columns: Lines, size: float) -> tuple[Lines, Lines]:
    """Separate ruby from the columns it annotates."""
    pitch = median(p for c in columns for p in [_pitch(c)] * len(_chars(c)))
    small = [
        c
        for c in columns
        if _pitch(c) <= RUBY_PITCH * pitch and all(map(_is_kana, _chars(c)))
    ]
    text = [c for c in columns if not any(c is s for s in small)]

    def beside_text(ruby: OcrElement) -> bool:
        return any(
            _overlap(_span_y(ruby), _span_y(c)) > 0
            and -0.5 * size < _span_x(ruby)[0] - _span_x(c)[1] < 0.5 * size
            for c in text
        )

    ruby = [c for c in small if beside_text(c)]
    return [c for c in columns if not any(c is r for r in ruby)], ruby


def _is_inline(line: OcrElement, columns: Lines, size: float) -> bool:
    """Whether a box holds a few characters of a column.

    A single character does not show that it reads downward, and a number set
    upright within a column does not. A number within a column has text above
    and below it; one with text on one side only is likely the page's. A CJK
    character may also be all there is of a paragraph's last column, and then
    starts as high as the column to its right.
    """
    span = _span_x(line)
    chars = _chars(line)
    if len(chars) > INLINE_MAX_CHARS or _length(span) > INLINE_MAX_WIDTH * size:
        return False
    top, bottom = _span_y(line)
    near = [c for c in columns if abs(_centre(_span_x(c)) - _centre(span)) < 0.5 * size]
    above = any(-size < top - _span_y(c)[1] < 2 * size for c in near)
    below = any(-size < _span_y(c)[0] - bottom < 2 * size for c in near)
    if above and below:
        return True
    if not all(map(_is_cjk, chars)) or bottom - top > 2.5 * size:
        return False
    return (
        above
        or below
        or any(
            0 < _centre(_span_x(c)) - _centre(span) < LAST_COLUMN_REACH * size
            and abs(_span_y(c)[0] - top) < 1.5 * size
            for c in columns
        )
    )


def _gutter(columns: Lines, size: float, width: float, height: float) -> float | None:
    """The middle of the gutter, if the image is of two facing pages."""
    if width <= height:
        return None
    gutters = [
        x
        for x in _gaps([_span_x(c) for c in columns], GUTTER_GAP * size)
        if abs(x / width - 0.5) <= GUTTER_OFF_CENTRE
    ]
    return min(gutters, key=lambda x: abs(x / width - 0.5), default=None)


def vertical_blocks(
    lines: Lines,
    width: float,
    height: float,
    horizontal_blocks: Callable[[Lines], list[Lines]],
) -> list[Lines] | None:
    """Arrange the lines of a page of vertical text into reading order.

    Each tier is a block of columns, from right to left. Its ruby follows it
    as a block of its own, where it can be searched for but does not break up
    the sentences. Horizontal lines, such as headings and page numbers, come
    before the first tier whose middle lies below them.

    Args:
        lines: The lines of the page.
        width: Page width.
        height: Page height.
        horizontal_blocks: Arranges horizontal lines into blocks.

    Returns:
        Blocks of lines, or None if the page is not mostly vertical text.
    """
    columns = [line for line in lines if _is_column(line)]
    others = [line for line in lines if not _is_column(line)]
    if len(columns) < 2 or (
        sum(len(_chars(c)) for c in columns) <= sum(len(_chars(o)) for o in others)
    ):
        return None
    size = median(w for c in columns for w in [_length(_span_x(c))] * len(_chars(c)))

    gutter = _gutter(columns, size, width, height)
    if gutter is not None:
        right = [line for line in lines if _centre(_span_x(line)) >= gutter]
        left = [line for line in lines if _centre(_span_x(line)) < gutter]
        blocks: list[Lines] = []
        for side in (right, left):
            # Half the image is one page, so it has no gutter of its own
            found = vertical_blocks(side, 0, height, horizontal_blocks)
            blocks.extend(horizontal_blocks(side) if found is None else found)
        return blocks

    columns, ruby = _split_ruby(columns, size)
    inline = [line for line in others if _is_inline(line, columns, size)]
    others = [line for line in others if not any(line is i for i in inline)]

    tiers = _tiers(columns + inline, size)
    middles = [
        _centre((min(_span_y(c)[0] for c in t), max(_span_y(c)[1] for c in t)))
        for t in tiers
    ]
    before: list[Lines] = [[] for _ in range(len(tiers) + 1)]
    for line in others:
        y = _centre(_span_y(line))
        slot = next((n for n, middle in enumerate(middles) if middle > y), len(tiers))
        before[slot].append(line)
    ruby_of: list[Lines] = [[] for _ in tiers]
    for small in ruby:
        # The tier that has the column to its left
        distances = [
            min(
                abs(_span_x(small)[0] - _span_x(c)[1])
                + max(0.0, -_overlap(_span_y(small), _span_y(c)))
                for c in tier
            )
            for tier in tiers
        ]
        ruby_of[distances.index(min(distances))].append(small)

    blocks = []
    for n, tier in enumerate(tiers):
        blocks.extend(horizontal_blocks(before[n]))
        blocks.append(tier)
        if ruby_of[n]:
            blocks.append([c for chain in _chains(ruby_of[n]) for c in chain])
    blocks.extend(horizontal_blocks(before[-1]))
    return blocks
