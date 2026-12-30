# SPDX-FileCopyrightText: 2026 James R. Barlow
# SPDX-License-Identifier: MPL-2.0

"""Tests of vertical CJK text with the RapidOCR engine.

These use made-up line boxes and images, so they do not need RapidOCR.
"""

from __future__ import annotations

import pytest
from PIL import Image

from ocrmypdf.font.multi_font_manager import MultiFontManager
from ocrmypdf.rapidocr import engine as rapidocr_engine
from ocrmypdf.rapidocr.columns import _merge, read_columns_upright
from ocrmypdf.rapidocr.languages import rec_model_for_languages
from ocrmypdf.rapidocr.layout import rapidocr_to_ocr_tree
from ocrmypdf.rapidocr.output import ocr_tree_to_text
from ocrmypdf.rapidocr.stacks import _Lines, _Reading

np = pytest.importorskip('numpy')

SIZE = 40


def rect(left, top, right, bottom):
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def column(right, top, text, size=SIZE):
    """A column of text whose right edge and top are given."""
    return rect(right - size, top, right, top + size * len(text)), text


def read(lines, width=1000, height=1400, language='jpn_vert'):
    page = rapidocr_to_ocr_tree(
        [box for box, _ in lines],
        tuple(text for _, text in lines),
        tuple(0.99 for _ in lines),
        None,
        width=width,
        height=height,
        dpi=300,
        language=language,
    )
    return ocr_tree_to_text(page).split()


A, B, C, D = (
    'あいうえおかきくけこ',
    '山川田中村上下左右前',
    '春夏秋冬東西南北天地',
    '一二三四五六七八九十',
)


class TestOrder:
    @pytest.mark.parametrize('language', ['jpn', 'jpn_vert'])
    def test_columns_right_to_left(self, language):
        lines = [column(500, 100, C), column(700, 100, A), column(600, 100, B)]
        assert read(lines, language=language) == [A, B, C]

    def test_two_tiers(self):
        lines = [
            column(700, 100, A),
            column(600, 100, B),
            column(500, 100, C),
            column(700, 700, D),
            column(600, 700, A[::-1]),
            column(500, 700, B[::-1]),
        ]
        assert read(lines) == [A, B, C, D, A[::-1], B[::-1]]

    def test_heading_first_and_page_number_last(self):
        lines = [
            column(700, 200, A),
            column(600, 200, B),
            column(500, 200, C),
            (rect(300, 60, 600, 100), '第一章'),
            (rect(480, 900, 520, 930), '12'),
        ]
        assert read(lines) == ['第一章', A, B, C, '12']

    def test_page_number_under_a_column_is_not_part_of_it(self):
        lines = [
            column(700, 200, A),
            column(600, 200, B[:5]),
            column(500, 200, C),
            (rect(565, 440, 595, 470), '50'),
        ]
        words = read(lines)
        assert [w for w in words if w != '50'] == [A, B[:5], C]
        assert words[-1] == '50'

    def test_number_set_upright_within_a_column(self):
        lines = [
            column(700, 200, A),
            column(600, 200, '大正'),
            (rect(562, 282, 598, 318), '12'),
            column(600, 320, '年に上京した'),
            column(500, 200, C),
        ]
        assert ''.join(read(lines)) == A + '大正12年に上京した' + C

    def test_facing_pages(self):
        left = [column(700 - 60 * n, 200, t) for n, t in enumerate((C, D, A))]
        right = [column(1700 - 60 * n, 200, t) for n, t in enumerate((A, B, C))]
        assert read(left + right, width=2000) == [A, B, C, C, D, A]

    def test_horizontal_page_keeps_its_order(self):
        lines = [
            (rect(100, 100 + 60 * n, 500, 140 + 60 * n), t)
            for n, t in enumerate((A, B, C))
        ]
        assert read(lines) == [A, B, C]

    def test_vertical_labels_do_not_reorder_a_horizontal_page(self):
        lines = [(rect(300, 100 + 60 * n, 900, 140 + 60 * n), A + B) for n in range(4)]
        lines += [column(100, 100, '項目名'), column(200, 100, '分類名')]
        words = read(lines)
        assert words.index('項目名') < words.index('分類名')


def draw(cells, size=SIZE, pitch=44):
    """A column of glyphs, each given as the part of its cell that is inked."""
    image = np.full((pitch * len(cells) + 40, 100), 255, dtype=np.uint8)
    for n, (left, top, right, bottom) in enumerate(cells):
        y = 20 + n * pitch
        image[
            y + int(top * size) : y + int(bottom * size),
            30 + int(left * size) : 30 + int(right * size),
        ] = 0
    box = rect(24, 14, 30 + size + 6, 20 + pitch * len(cells))
    return image, box


FULL = (0.05, 0.05, 0.95, 0.95)
STOP = (0.7, 0.1, 0.95, 0.35)
BAR = (0.45, 0.05, 0.55, 0.95)


class TestReadUpright:
    def _run(self, cells, first, answer, score=0.99, first_score=0.95):
        image, box = draw(cells)
        crops = []

        def recognize(batch):
            crops.extend(batch)
            return [_Reading(answer, score) for _ in batch]

        lines = _Lines([box], (first,), (first_score,), None)
        return read_columns_upright(lines, image, recognize), crops, lines

    def test_adds_what_was_left_out(self):
        result, crops, _ = self._run([FULL] * 5 + [STOP], '山川田中村', '山川田中村。')
        assert result.txts == ('山川田中村。',)
        assert len(crops) == 1

    @pytest.mark.parametrize('stop_at', [3, 7])
    def test_one_square_per_character(self, stop_at):
        cells = [FULL] * 8
        cells[stop_at] = STOP
        _, (crop,), _ = self._run(cells, '山川田中村上下', '山川田中村上下')
        height, width, channels = crop.shape
        assert channels == 3
        assert width == 8 * height

    def test_full_stop_is_moved_to_the_bottom_left(self):
        _, (crop,), _ = self._run([FULL] * 4 + [STOP], '山川田中', '山川田中。')
        side = crop.shape[0]
        ys, xs = (crop[:, 4 * side :, 0] < 128).nonzero()
        assert ys.mean() > side / 2
        assert xs.mean() < side / 2

    def test_long_vowel_mark_is_turned(self):
        _, (crop,), _ = self._run([FULL, FULL, BAR, FULL], '山川田', '山川ー田')
        side = crop.shape[0]
        ys, xs = (crop[:, 2 * side : 3 * side, 0] < 128).nonzero()
        assert np.ptp(xs) > 3 * np.ptp(ys)

    def test_rule_beside_a_column_is_removed(self):
        image, box = draw([FULL] * 6)
        image[:, 26:28] = 0
        crops = []

        def recognize(batch):
            crops.extend(batch)
            return [_Reading('山川田中村上', 0.99) for _ in batch]

        read_columns_upright(
            _Lines([box], ('山川田中村上',), (0.95,), None), image, recognize
        )
        side = crops[0].shape[0]
        assert crops[0].shape[1] == 6 * side
        # The glyphs are centred, so nothing is left at the edge of a square
        assert (crops[0][:, :2] > 128).all()

    def test_poor_reading_is_ignored(self):
        result, _, lines = self._run([FULL] * 5, '山川田中村', '。。。', score=0.3)
        assert result.txts == lines.txts

    def test_much_better_reading_replaces(self):
        result, _, _ = self._run([FULL] * 5, '山川田中付', '山川田中村', 0.99, 0.6)
        assert result.txts == ('山川田中村',)
        assert result.scores == (0.99,)

    def test_blank_column(self):
        image = np.full((300, 100), 255, dtype=np.uint8)
        lines = _Lines([rect(20, 20, 60, 280)], ('山川田',), (0.9,), None)
        assert read_columns_upright(lines, image, lambda crops: []) is lines

    @pytest.mark.parametrize(
        'box, text',
        [(rect(20, 20, 280, 60), '山川田中村'), (rect(20, 20, 60, 280), 'sideways')],
        ids=['horizontal', 'latin'],
    )
    def test_other_lines_are_not_read_again(self, box, text):
        def recognize(crops):
            raise AssertionError('read again')

        image = np.zeros((300, 300), dtype=np.uint8)
        lines = _Lines([box], (text,), (0.9,), None)
        assert read_columns_upright(lines, image, recognize) is lines


class TestUprightPage:
    """Vertical text is told from the lines of a page lying on its side."""

    @pytest.mark.parametrize(
        'text, down, standing, vertical',
        [
            ('山川田中村上', 0.98, 0.97, True),
            ('山川田中村上', 0.99, 0.45, False),
            ('山川田中村上', 0.45, 0.99, False),
            ('sideways', 0.99, 0.95, False),
        ],
        ids=['vertical text', 'turned 90', 'turned 270', 'latin'],
    )
    def test_is_vertical_text(self, monkeypatch, text, down, standing, vertical):
        column, _ = draw([FULL] * 12)
        height, width = column.shape
        page = np.hstack([column] * 4)
        quads = [
            rect(24 + n * width, 14, 76 + n * width, height - 14) for n in range(4)
        ]
        monkeypatch.setattr(
            rapidocr_engine,
            '_recognize',
            lambda engine, crops: [_Reading(text, down) for _ in crops],
        )
        monkeypatch.setattr(
            rapidocr_engine, '_mean_rec_score', lambda engine, crops: standing
        )
        assert (
            rapidocr_engine._is_vertical_text(None, Image.fromarray(page), quads)
            is vertical
        )


@pytest.mark.parametrize(
    'first, upright, merged',
    [
        ('猫である名前はない', '猫である。名前はない。', '猫である。名前はない。'),
        ('あたと思た', 'あったと思った', 'あったと思った'),
        ('猫である', '描である。', '猫である。'),
        ('猫である。', '猫である', '猫である。'),
        ('猫である', '猫で山ある', '猫である'),
    ],
)
def test_merge(first, upright, merged):
    assert _merge(first, upright) == merged


@pytest.mark.parametrize('language', ['chi_sim', 'chi_tra', 'jpn', 'kor'])
def test_vertical_language_codes(language):
    vertical = f'{language}_vert'
    assert rec_model_for_languages([vertical]) == rec_model_for_languages([language])
    fonts = MultiFontManager.LANGUAGE_FONT_MAP
    assert fonts[vertical] == fonts[language]
