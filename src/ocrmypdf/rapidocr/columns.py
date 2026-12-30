# SPDX-FileCopyrightText: 2026 James R. Barlow
# SPDX-License-Identifier: MPL-2.0

"""Reading columns of vertical CJK text again, with their characters upright.

RapidOCR turns a column a quarter turn and reads it as a line of characters
lying on their sides. It reads most characters well that way, but leaves out
much of the punctuation and small kana. Here a column is cut into its
characters, which are set side by side, upright, as a line of horizontal text,
and read again. The new reading supplies what the first left out.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from statistics import median
from typing import Any

from ocrmypdf.rapidocr.geometry import Point, _as_quad, _is_vertical, _quad_dims
from ocrmypdf.rapidocr.ink import _longest_runs
from ocrmypdf.rapidocr.stacks import Recognizer, _Lines
from ocrmypdf.rapidocr.vertical import _is_cjk
from ocrmypdf.rapidocr.words import _align_word_results

#: Distances to try from one character to the next, as fractions of the width
#: of the column's padded box.
PITCHES = [n / 50 for n in range(22, 53)]
#: A column whose box is within these multiples of the median width has the
#: page's usual character size; its box may be narrow for want of wide
#: characters, or wide for a smudge.
USUAL_WIDTH = (0.75, 1.3)
#: The pitch is measured on at most this many of the longest usual columns.
PITCH_COLUMNS = 6
#: Height of the piece cut for one character, in character sizes, and the cost
#: of a piece whose height is off by a whole character, against that of cutting
#: through the darkest row of the column.
CELL_HEIGHT = (0.7, 1.3)
CELL_HEIGHT_COST = 0.7
#: Rows the column is divided into per character to find the cuts.
CELL_STEPS = 16
#: Height of the line of upright characters, in character sizes.
STRIP_HEIGHT = 1.15
#: Grey levels darker than the paper that count as ink.
INK_CONTRAST = 25
#: Least darkness of ink, as a fraction of the way from paper to the darkest.
INK_DEPTH = 0.35
#: An unbroken vertical line this many times longer than the column is wide is
#: a rule between columns of text, not part of a character.
RULE_LENGTH = 1.5
#: A piece whose ink is this much taller than wide, and at least
#: BAR_MIN_HEIGHT of a character, is a long vowel mark or a dash, which is
#: vertical in vertical text.
BAR_ASPECT = 3.0
BAR_MIN_HEIGHT = 0.6
#: A comma or full stop, no larger than MARK_SIZE of a character, stands to the
#: right of its column by MARK_OFFSET of one or more. In a line it stands at
#: the bottom left. A middle dot is in the middle in both.
MARK_SIZE = 0.45
MARK_OFFSET = 0.12
#: The corner brackets are also turned in vertical text. Their two strokes lie
#: along the edges of their ink, each dark along BRACKET_STROKE of its edge,
#: and at most BRACKET_REST of the ink's box outside the strokes is dark.
#: Strokes are at most BRACKET_THICKNESS of a character thick, plus a blur.
BRACKET_STROKE = 0.8
BRACKET_REST = 0.03
BRACKET_THICKNESS = 0.12
#: Fewest characters in a column for it to be read again.
MIN_CHARS = 2
#: Least score of a new reading for it to be used, and how much more than the
#: first reading's it must be for the new one to replace it altogether.
MIN_SCORE = 0.6
MUCH_BETTER = 0.1
#: What is left out when characters are read on their sides.
OFTEN_MISSED = frozenset(
    '、。，．・っゃゅょぁぃぅぇぉッャュョァィゥェォー「」『』（）！？!?,.'
)


def _crop_column(image: Any, quad: list[Point]) -> Any:
    """The part of an image inside a tall, perhaps slightly tilted, box."""
    import numpy as np

    height, width = image.shape
    tl, tr, br, bl = quad
    top = max(0, round((tl[1] + tr[1]) / 2))
    bottom = min(height, round((bl[1] + br[1]) / 2))
    across = round((tr[0] - tl[0] + br[0] - bl[0]) / 2)
    if bottom <= top or across <= 0:
        return np.empty((0, 0), dtype=np.uint8)
    rows = np.arange(top, bottom)
    left = np.rint(np.linspace(tl[0], bl[0], len(rows))).astype(int)
    columns = left[:, None] + np.arange(across)
    return image[rows[:, None], columns.clip(0, width - 1)]


def _cuts(darkness: Any, size: float) -> tuple[list[int], float]:
    """Rows at which to cut a column between its characters.

    Finds the cuts that pass through the least ink while keeping the pieces
    about as tall as a character.

    Args:
        darkness: The amount of ink in each row, from the first to the last
            that has any.
        size: Size of a character in rows.

    Returns:
        The cuts, including both ends, and their mean cost.
    """
    import numpy as np

    rows = len(darkness)
    steps = max(1, round(rows * CELL_STEPS / size))
    edges = np.linspace(0, rows, steps + 1).round().astype(int)
    at_edge = (darkness[edges[:-1]] / max(darkness.max(), 1e-9)).tolist() + [0.0]
    shortest = round(CELL_HEIGHT[0] * CELL_STEPS)
    tallest = round(CELL_HEIGHT[1] * CELL_STEPS)
    cost = [0.0] + [float('inf')] * steps
    previous = [0] * (steps + 1)
    for end in range(1, steps + 1):
        for start in range(max(0, end - tallest), end):
            off = (end - start) / CELL_STEPS - 1
            if start == 0 or end == steps:
                # The blank part of a bracket or full stop at either end of
                # the column is not in it, so the piece may be short
                off = max(0.0, off)
            elif end - start < shortest:
                break
            total = cost[start] + CELL_HEIGHT_COST * off * off + at_edge[end]
            if total < cost[end]:
                cost[end] = total
                previous[end] = start
    if cost[steps] == float('inf'):
        return [0, rows], float('inf')
    cuts = [steps]
    while cuts[-1] > 0:
        cuts.append(previous[cuts[-1]])
    return [int(edges[c]) for c in reversed(cuts)], cost[steps] / (len(cuts) - 1)


@dataclass(frozen=True, slots=True)
class _Column:
    """The pixels of a column, from its first inked row to its last."""

    pixels: Any
    ink: Any
    paper: int


def _clean_column(pixels: Any) -> _Column | None:
    """Find the ink of a column, less any rule beside it. None if it is blank."""
    import numpy as np

    if pixels.size == 0:
        return None
    paper = int(np.percentile(pixels, 90))
    darkest = int(np.percentile(pixels, 1))
    ink = pixels < paper - max(INK_CONTRAST, INK_DEPTH * (paper - darkest))
    rules = _longest_runs(ink.T) > RULE_LENGTH * ink.shape[1]
    if rules.any():
        pixels = np.where(rules, paper, pixels).astype(np.uint8)
        ink = ink & ~rules
    inked = ink.any(axis=1).nonzero()[0]
    if len(inked) == 0:
        return None
    rows = slice(int(inked[0]), int(inked[-1]) + 1)
    return _Column(pixels[rows], ink[rows], paper)


def _pitch_fraction(columns: list[tuple[_Column, float]]) -> float:
    """Distance from one character to the next, as a fraction of box width.

    Text is set at an even pitch, so cuts at the right distance pass between
    the characters all the way down, and at a wrong one soon run into them.

    Args:
        columns: Columns with characters of the same size, and their widths.
    """

    def cost(pitch: float) -> float:
        costs = [_cuts(c.ink.sum(axis=1), pitch * width)[1] for c, width in columns]
        return sum(costs) / len(costs)

    return min(PITCHES, key=cost)


def _is_turned(ink: Any, size: float) -> bool:
    """Whether a glyph is one that vertical text turns a quarter turn clockwise.

    Args:
        ink: Which pixels of the glyph's own box are dark.
        size: Size of a character.
    """
    height, width = ink.shape
    if height >= BAR_ASPECT * width:
        return height >= BAR_MIN_HEIGHT * size
    # Wider than tall, unlike an upright L
    if not height < width < size or height < 2 * BRACKET_THICKNESS * size:
        return False
    stroke = max(1, round(BRACKET_THICKNESS * size))
    # The opening bracket has strokes along its top and right, and the closing
    # one, which is the same turned half way round, along its bottom and left
    return any(
        glyph[:stroke].any(axis=0).mean() >= BRACKET_STROKE
        and glyph[:, -stroke:].any(axis=1).mean() >= BRACKET_STROKE
        and glyph[stroke:, :-stroke].mean() <= BRACKET_REST
        for glyph in (ink, ink[::-1, ::-1])
    )


def _upright_line(column: _Column, size: float) -> Any:
    """The characters of a column side by side, as a BGR image."""
    import numpy as np

    pixels, ink, paper = column.pixels, column.ink, column.paper
    side = max(1, round(STRIP_HEIGHT * size))
    margin = max(0, round((STRIP_HEIGHT - 1) * size / 2))
    cells = []
    cuts, _cost = _cuts(ink.sum(axis=1), size)
    for start, end in zip(cuts, cuts[1:], strict=False):
        rows = ink[start:end].any(axis=1).nonzero()[0]
        cell = np.full((side, side), paper, dtype=np.uint8)
        cells.append(cell)
        if len(rows) == 0:
            continue
        across = ink[start:end].any(axis=0).nonzero()[0]
        # A pixel more on each side, for the blurred edges of the strokes
        glyph = pixels[
            max(start, start + rows[0] - 1) : min(end, start + rows[-1] + 2),
            max(0, across[0] - 1) : across[-1] + 2,
        ]
        own_ink = ink[start + rows[0] : start + rows[-1] + 1]
        if _is_turned(own_ink[:, across[0] : across[-1] + 1], size):
            glyph = np.rot90(glyph)
        glyph = glyph[:side, :side]
        height, width = glyph.shape
        y, x = (side - height) // 2, (side - width) // 2
        off_centre = (across[0] + across[-1] - ink.shape[1]) / 2
        if max(height, width) <= MARK_SIZE * size and off_centre >= MARK_OFFSET * size:
            y, x = side - height - margin, margin
        cell[y : y + height, x : x + width] = glyph
    return np.repeat(np.hstack(cells)[:, :, None], 3, axis=2)


def _is_cjk_column(quad: list[Point], text: str) -> bool:
    chars = ''.join(text.split())
    return (
        len(chars) >= MIN_CHARS
        and _is_vertical(quad)
        and 2 * sum(map(_is_cjk, chars)) > len(chars)
    )


def _merge(first: str, upright: str) -> str:
    """Add to the first reading what it left out, from the upright one."""
    merged: list[str] = []
    matcher = SequenceMatcher(None, first, upright, autojunk=False)
    for tag, a, b, c, d in matcher.get_opcodes():
        old, new = first[a:b], upright[c:d]
        if tag == 'insert':
            merged.extend(char for char in new if char in OFTEN_MISSED)
        elif tag == 'replace':
            # Where the readings differ in the other characters too, keep the
            # first's, with the missed ones where they stand among them
            others = [char for char in new if char not in OFTEN_MISSED]
            if len(others) == len(old) and not OFTEN_MISSED.intersection(old):
                kept = iter(old)
                merged.extend(c if c in OFTEN_MISSED else next(kept) for c in new)
            else:
                merged.append(old)
        else:
            merged.append(old)
    return ''.join(merged)


def upright_lines(columns: Mapping[int, list[Point]], image: Any) -> dict[int, Any]:
    """Set the characters of columns side by side, upright.

    Args:
        columns: The columns' boxes, by any number.
        image: The page image, as a greyscale array.

    Returns:
        A line of horizontal text (BGR image array) for each column that is not
        blank, by the same numbers.
    """
    widths = {n: _quad_dims(quad)[0] for n, quad in columns.items()}
    usual = median(widths.values())
    cleaned = {
        n: column
        for n, quad in columns.items()
        if (column := _clean_column(_crop_column(image, quad))) is not None
    }

    def is_usual(n: int) -> bool:
        return USUAL_WIDTH[0] * usual <= widths[n] <= USUAL_WIDTH[1] * usual

    longest = sorted(
        (n for n in cleaned if is_usual(n)), key=lambda n: -len(cleaned[n].pixels)
    )[:PITCH_COLUMNS]
    if not longest:
        return {}
    pitch = _pitch_fraction([(cleaned[n], usual) for n in longest])
    return {
        n: _upright_line(column, pitch * (usual if is_usual(n) else widths[n]))
        for n, column in cleaned.items()
    }


def read_columns_upright(lines: _Lines, image: Any, recognize: Recognizer) -> _Lines:
    """Read the columns of vertical CJK text again, with upright characters.

    Args:
        lines: RapidOCR's text lines, in the pixels of image.
        image: The image RapidOCR read, as a greyscale array.
        recognize: Reads crops of lines (BGR image arrays).

    Returns:
        The lines with what the first readings of columns left out, without
        word results for those columns; or lines itself if there were none.
    """
    if lines.boxes is None:
        return lines
    columns = {
        n: quad
        for n, box in enumerate(lines.boxes)
        if _is_cjk_column(quad := _as_quad(box), lines.txts[n])
    }
    if not columns:
        return lines
    crops = upright_lines(columns, image)
    if not crops:
        return lines
    readings = list(recognize(list(crops.values())))
    if len(readings) != len(crops):
        return lines

    txts = list(lines.txts)
    scores = list(lines.scores)
    words: list[Sequence[Any] | None] = list(
        _align_word_results(lines.txts, lines.word_results)
    )
    for n, reading in zip(crops, readings, strict=True):
        if reading.score < MIN_SCORE or not reading.text.strip():
            continue
        if reading.score >= scores[n] + MUCH_BETTER:
            text = reading.text
            scores[n] = reading.score
        else:
            text = _merge(txts[n], reading.text)
        if text != txts[n]:
            txts[n] = text
            words[n] = None
    return _Lines(
        lines.boxes,
        tuple(txts),
        tuple(scores),
        words if lines.word_results is not None else None,
        lines.discarded,
    )
