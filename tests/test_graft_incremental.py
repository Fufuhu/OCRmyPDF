# SPDX-FileCopyrightText: 2026 James R. Barlow
# SPDX-License-Identifier: MPL-2.0

"""The fpdf2 text layer is rendered page by page, as OCR of each page finishes."""

from __future__ import annotations

from types import SimpleNamespace

import pikepdf
import pytest
from pdfminer.high_level import extract_text

from ocrmypdf._graft import OcrGrafter
from ocrmypdf._options import ProcessingMode
from ocrmypdf.fpdf_renderer import Fpdf2MultiPageRenderer
from ocrmypdf.helpers import Resolution
from ocrmypdf.models.ocr_element import Baseline, BoundingBox, OcrClass, OcrElement
from ocrmypdf.rapidocr.output import ocr_tree_to_hocr

NAMES = ['first', 'second', 'third', 'fourth']


def _tree(text, bbox=True):
    box = BoundingBox(left=100, top=100, right=300, bottom=140)
    word = OcrElement(ocr_class=OcrClass.WORD, text=text, bbox=box)
    line = OcrElement(
        ocr_class=OcrClass.LINE,
        bbox=box,
        baseline=Baseline(slope=0.0, intercept=0),
        children=[word],
    )
    paragraph = OcrElement(ocr_class=OcrClass.PARAGRAPH, bbox=box, children=[line])
    return OcrElement(
        ocr_class=OcrClass.PAGE,
        bbox=BoundingBox(left=0, top=0, right=612, bottom=792) if bbox else None,
        dpi=72.0,
        children=[paragraph],
    )


@pytest.fixture
def grafter(tmp_path):
    origin = tmp_path / 'origin.pdf'
    with pikepdf.new() as pdf:
        for _ in NAMES:
            pdf.add_blank_page(page_size=(612, 792))
        pdf.save(origin)
    page = SimpleNamespace(rotation=0, dpi=Resolution(72, 72))
    return OcrGrafter(
        SimpleNamespace(
            origin=origin,
            pdfinfo=[page] * len(NAMES),
            get_path=lambda name: tmp_path / name,
            options=SimpleNamespace(
                pdf_renderer='fpdf2',
                mode=ProcessingMode.default,
                is_force_mode=False,
                keep_temporary_files=False,
            ),
        )
    )


def _graft(grafter, pageno, *, tree=None, hocr=None):
    grafter.graft_page(
        pageno=pageno,
        image=None,
        ocr_output=hocr,
        ocr_tree=tree,
        autorotate_correction=0,
    )


def _page_texts(pdf):
    return [extract_text(pdf, page_numbers=[n]).strip() for n in range(len(NAMES))]


def test_rendered_as_pages_arrive(grafter, monkeypatch):
    rendered = []
    add_page = Fpdf2MultiPageRenderer.add_page
    monkeypatch.setattr(
        Fpdf2MultiPageRenderer,
        'add_page',
        lambda self, page, dpi: rendered.append(page) or add_page(self, page, dpi),
    )
    for n, name in enumerate(NAMES):
        _graft(grafter, n, tree=_tree(name))
        assert len(rendered) == n + 1


def test_pages_arriving_out_of_order(grafter):
    for n in (2, 0, 3, 1):
        _graft(grafter, n, tree=_tree(NAMES[n]))
    assert _page_texts(grafter.finalize()) == NAMES


def test_hocr_pages_with_one_empty(grafter, tmp_path):
    """OCR that timed out leaves an empty hOCR file."""
    for n in (3, 1, 0, 2):
        hocr = tmp_path / f'{n}.hocr'
        hocr.write_text('' if n == 1 else ocr_tree_to_hocr(_tree(NAMES[n])), 'utf-8')
        _graft(grafter, n, hocr=hocr)
    assert _page_texts(grafter.finalize()) == ['first', '', 'third', 'fourth']


def test_page_without_size_does_not_shift_the_rest(grafter):
    for n, name in enumerate(NAMES):
        _graft(grafter, n, tree=_tree(name, bbox=n != 1))
    assert _page_texts(grafter.finalize()) == ['first', '', 'third', 'fourth']


def test_no_text_at_all(grafter):
    for n in range(len(NAMES)):
        _graft(grafter, n)
    assert _page_texts(grafter.finalize()) == [''] * len(NAMES)
