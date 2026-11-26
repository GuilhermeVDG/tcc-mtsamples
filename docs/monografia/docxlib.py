"""Helpers para gerar WordprocessingML seguindo o modelo da POLI."""
from __future__ import annotations

import re
from xml.sax.saxutils import escape

ARIAL = '<w:rFonts w:ascii="Arial" w:cs="Arial" w:eastAsia="Arial" w:hAnsi="Arial"/>'
NOBDR = ('<w:pBdr><w:top w:space="0" w:sz="0" w:val="nil"/><w:left w:space="0" w:sz="0" w:val="nil"/>'
         '<w:bottom w:space="0" w:sz="0" w:val="nil"/><w:right w:space="0" w:sz="0" w:val="nil"/>'
         '<w:between w:space="0" w:sz="0" w:val="nil"/></w:pBdr>')

_bm = [1000]


def bookmark_id():
    _bm[0] += 1
    return _bm[0]


def run(text, bold=False, italic=False, size=None, highlight=False, sup=False, mono=False):
    rpr = ""
    if mono:
        rpr += '<w:rFonts w:ascii="Courier New" w:cs="Courier New" w:eastAsia="Courier New" w:hAnsi="Courier New"/>'
    if bold:
        rpr += '<w:b w:val="1"/><w:bCs w:val="1"/>'
    if italic:
        rpr += '<w:i w:val="1"/><w:iCs w:val="1"/>'
    if size:
        rpr += f'<w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
    if highlight:
        rpr += '<w:highlight w:val="yellow"/>'
    if sup:
        rpr += '<w:vertAlign w:val="superscript"/>'
    return f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


TOKEN = re.compile(r"(\*\*.+?\*\*|\*.+?\*|\[\[.+?\]\]|`.+?`)")


def rich(text, size=None, base_bold=False):
    """Mini-markup: **negrito**, *itálico*, [[pendente]] (amarelo), `código`."""
    out = []
    for part in TOKEN.split(text):
        if not part:
            continue
        if part.startswith("**"):
            out.append(run(part[2:-2], bold=True, size=size))
        elif part.startswith("[["):
            out.append(run(part[2:-2], highlight=True, size=size, bold=base_bold))
        elif part.startswith("`"):
            out.append(run(part[1:-1], mono=True, size=(size or 24) - 2))
        elif part.startswith("*"):
            out.append(run(part[1:-1], italic=True, size=size, bold=base_bold))
        else:
            out.append(run(part, size=size, bold=base_bold))
    return "".join(out)


def para(text, align=None, indent_first=True, size=None, keep_next=False, spacing=None):
    ppr = ""
    if keep_next:
        ppr += '<w:keepNext w:val="1"/>'
    if spacing:
        ppr += spacing
    if not indent_first:
        ppr += '<w:ind w:firstLine="0"/>'
    if align:
        ppr += f'<w:jc w:val="{align}"/>'
    return f"<w:p><w:pPr>{ppr}</w:pPr>{rich(text, size)}</w:p>"


def bullet(text, level=0):
    return (f'<w:p><w:pPr><w:numPr><w:ilvl w:val="{level}"/><w:numId w:val="4"/></w:numPr>'
            f'<w:spacing w:after="60" w:before="60" w:line="360" w:lineRule="auto"/>'
            f'<w:ind w:left="{1211 + 360 * level}" w:hanging="491"/></w:pPr>{rich(text)}</w:p>')


def chapter_heading(label, title, page_break=False):
    bid = bookmark_id()
    rpr = (ARIAL + '<w:b w:val="1"/><w:bCs w:val="1"/><w:color w:val="000000"/>'
           '<w:sz w:val="52"/><w:szCs w:val="52"/>')
    br = '<w:r><w:br w:type="page"/></w:r>' if page_break else ""
    lab = (f'<w:t xml:space="preserve">{escape(label)}</w:t><w:br w:type="textWrapping"/>' if label else "")
    return (f'<w:p><w:pPr><w:keepNext w:val="1"/><w:spacing w:after="360" w:before="0" w:line="360" w:lineRule="auto"/>'
            f'<w:ind w:left="0" w:right="0" w:firstLine="0"/><w:jc w:val="left"/><w:outlineLvl w:val="0"/>'
            f'<w:rPr>{rpr}</w:rPr></w:pPr><w:bookmarkStart w:id="{bid}" w:name="_cap{bid}"/><w:bookmarkEnd w:id="{bid}"/>'
            f'{br}<w:r><w:rPr>{rpr}</w:rPr>{lab}<w:t xml:space="preserve">{escape(title)}</w:t></w:r></w:p>')


def section_heading(title, num_id, level=1):
    if level == 1:
        sp, ind, sz = 'w:after="120" w:before="480"', 'w:left="851" w:right="425" w:hanging="709"', 38
    else:
        sp, ind, sz = 'w:after="60" w:before="360"', 'w:left="992" w:right="425" w:hanging="709"', 24
    rpr = ARIAL + f'<w:b w:val="1"/><w:bCs w:val="1"/><w:color w:val="000000"/><w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
    return (f'<w:p><w:pPr><w:keepNext w:val="1"/><w:numPr><w:ilvl w:val="{level}"/><w:numId w:val="{num_id}"/></w:numPr>'
            f'{NOBDR}<w:spacing {sp} w:line="288" w:lineRule="auto"/><w:ind {ind}/><w:jc w:val="both"/>'
            f'<w:outlineLvl w:val="{level}"/><w:rPr>{rpr}</w:rPr></w:pPr>'
            f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(title)}</w:t></w:r></w:p>')


def unnumbered_heading(title, size=28):
    """Nível abaixo de subseção: não numerado (orientação do modelo)."""
    rpr = f'<w:b w:val="1"/><w:bCs w:val="1"/><w:sz w:val="{size}"/><w:szCs w:val="{size}"/>'
    return (f'<w:p><w:pPr><w:keepNext w:val="1"/><w:spacing w:after="60" w:before="240" w:line="288" w:lineRule="auto"/>'
            f'<w:ind w:firstLine="0"/><w:rPr>{rpr}</w:rPr></w:pPr><w:r><w:rPr>{rpr}</w:rPr>'
            f'<w:t xml:space="preserve">{escape(title)}</w:t></w:r></w:p>')


def caption(kind, number, text, keep_next=False):
    """'Figura N. texto' com campo SEQ (gera o índice automático no Word)."""
    rprb = ARIAL + '<w:b w:val="1"/><w:bCs w:val="1"/><w:sz w:val="22"/><w:szCs w:val="22"/>'
    kn = '<w:keepNext w:val="1"/>' if keep_next else ""
    return (f'<w:p><w:pPr>{kn}<w:spacing w:after="120" w:before="120" w:line="276" w:lineRule="auto"/>'
            f'<w:ind w:left="0" w:firstLine="0"/><w:jc w:val="center"/></w:pPr>'
            f'<w:r><w:rPr>{rprb}</w:rPr><w:t xml:space="preserve">{kind} </w:t></w:r>'
            f'<w:r><w:rPr>{rprb}</w:rPr><w:fldChar w:fldCharType="begin"/></w:r>'
            f'<w:r><w:rPr>{rprb}</w:rPr><w:instrText xml:space="preserve"> SEQ {kind} \\* ARABIC </w:instrText></w:r>'
            f'<w:r><w:rPr>{rprb}</w:rPr><w:fldChar w:fldCharType="separate"/></w:r>'
            f'<w:r><w:rPr>{rprb}</w:rPr><w:t>{number}</w:t></w:r>'
            f'<w:r><w:rPr>{rprb}</w:rPr><w:fldChar w:fldCharType="end"/></w:r>'
            f'<w:r><w:rPr>{rprb}</w:rPr><w:t xml:space="preserve">. </w:t></w:r>'
            f'{rich(text, 22)}</w:p>')


def source_line(text):
    return (f'<w:p><w:pPr><w:spacing w:after="240" w:before="0" w:line="240" w:lineRule="auto"/>'
            f'<w:ind w:firstLine="0"/><w:jc w:val="center"/></w:pPr>{rich(text, 20)}</w:p>')


def image(rid, cx_emu, cy_emu, pic_id, name):
    return (f'<w:p><w:pPr><w:keepNext w:val="1"/><w:spacing w:after="0" w:before="120"/><w:ind w:firstLine="0"/>'
            f'<w:jc w:val="center"/></w:pPr><w:r><w:drawing><wp:inline distB="0" distT="0" distL="0" distR="0">'
            f'<wp:extent cx="{cx_emu}" cy="{cy_emu}"/><wp:effectExtent b="0" l="0" r="0" t="0"/>'
            f'<wp:docPr id="{pic_id}" name="{name}"/><a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
            f'<pic:pic><pic:nvPicPr><pic:cNvPr id="{pic_id}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
            f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
            f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx_emu}" cy="{cy_emu}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
            f'</wp:inline></w:drawing></w:r></w:p>')


def table(header, rows, widths, font=18, align=None, bold_first_col=False, highlight_cells=None):
    """Tabela com bordas simples; widths em DXA (soma = largura da tabela)."""
    total = sum(widths)
    align = align or (["left"] + ["center"] * (len(header) - 1))
    border = ('<w:tblBorders><w:top w:val="single" w:sz="8" w:color="000000"/>'
              '<w:bottom w:val="single" w:sz="8" w:color="000000"/>'
              '<w:insideH w:val="single" w:sz="4" w:color="BFBFBF"/></w:tblBorders>')
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)

    def cell(txt, w, al, head=False, hl=False):
        shade = '<w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>' if head else ""
        bdr = ('<w:tcBorders><w:bottom w:val="single" w:sz="8" w:color="000000"/></w:tcBorders>' if head else "")
        t = str(txt)
        content = rich(f"**{t}**" if head and t else (f"[[{t or '...'}]]" if hl else t), font)
        return (f'<w:tc><w:tcPr><w:tcW w:w="{w}" w:type="dxa"/>{bdr}{shade}<w:vAlign w:val="center"/></w:tcPr>'
                f'<w:p><w:pPr><w:spacing w:after="30" w:before="30" w:line="240" w:lineRule="auto"/>'
                f'<w:ind w:firstLine="0"/><w:jc w:val="{al}"/></w:pPr>{content}</w:p></w:tc>')

    trs = ['<w:tr><w:trPr><w:tblHeader/></w:trPr>' + "".join(cell(h, w, "center", True) for h, w in zip(header, widths)) + "</w:tr>"]
    for i, r in enumerate(rows):
        cells = []
        for j, (v, w) in enumerate(zip(r, widths)):
            hl = highlight_cells is not None and (i, j) in highlight_cells
            txt = f"**{v}**" if (bold_first_col and j == 0 and v) else v
            cells.append(cell(txt, w, align[j], False, hl))
        trs.append("<w:tr><w:trPr><w:cantSplit/></w:trPr>" + "".join(cells) + "</w:tr>")
    return (f'<w:tbl><w:tblPr><w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/>{border}'
            f'<w:tblLayout w:type="fixed"/><w:tblCellMar><w:left w:w="70" w:type="dxa"/><w:right w:w="70" w:type="dxa"/>'
            f'</w:tblCellMar><w:tblLook w:val="04A0"/></w:tblPr><w:tblGrid>{grid}</w:tblGrid>{"".join(trs)}</w:tbl>')


def sect_break(header_rid, footer_rid=None, page_start=None):
    f = f'<w:footerReference r:id="{footer_rid}" w:type="default"/>' if footer_rid else ""
    pg = f'<w:pgNumType w:start="{page_start}"/>' if page_start else ""
    return (f'<w:p><w:pPr><w:sectPr><w:headerReference r:id="{header_rid}" w:type="default"/>{f}'
            f'<w:type w:val="nextPage"/><w:pgSz w:h="16840" w:w="11907" w:orient="portrait"/>'
            f'<w:pgMar w:bottom="1134" w:top="1701" w:left="1701" w:right="1134" w:header="624" w:footer="720" w:gutter="0"/>'
            f'{pg}</w:sectPr></w:pPr></w:p>')


def toc_field(instr, static_lines):
    """Campo TOC com resultado estático (o Word atualiza ao abrir)."""
    first = (f'<w:p><w:pPr><w:ind w:firstLine="0"/><w:jc w:val="left"/></w:pPr>'
             f'<w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r>'
             f'<w:r><w:instrText xml:space="preserve"> {instr} </w:instrText></w:r>'
             f'<w:r><w:fldChar w:fldCharType="separate"/></w:r>')
    out = []
    for i, (txt, lvl) in enumerate(static_lines):
        ind = 400 * lvl
        b = lvl == 0
        body = run(txt, bold=b, size=22)
        if i == 0:
            out.append(first.replace('<w:ind w:firstLine="0"/>', f'<w:ind w:left="{ind}" w:firstLine="0"/>') + body
                       + ("</w:p>" if len(static_lines) > 1 else '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>'))
        elif i == len(static_lines) - 1:
            out.append(f'<w:p><w:pPr><w:spacing w:after="40" w:before="40"/><w:ind w:left="{ind}" w:firstLine="0"/><w:jc w:val="left"/></w:pPr>{body}'
                       '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>')
        else:
            out.append(f'<w:p><w:pPr><w:spacing w:after="40" w:before="40"/><w:ind w:left="{ind}" w:firstLine="0"/><w:jc w:val="left"/></w:pPr>{body}</w:p>')
    return "".join(out)


def ref_item(text):
    """Item da bibliografia, lista numerada [n] do modelo (numId 2)."""
    return (f'<w:p><w:pPr><w:numPr><w:ilvl w:val="0"/><w:numId w:val="2"/></w:numPr>'
            f'<w:spacing w:after="120" w:before="0" w:line="276" w:lineRule="auto"/>'
            f'<w:ind w:left="709" w:hanging="709"/><w:jc w:val="left"/></w:pPr>{rich(text, 22)}</w:p>')


def page_title(title, page_break=True):
    br = '<w:r><w:br w:type="page"/></w:r>' if page_break else ""
    return (f'<w:p><w:pPr><w:ind w:firstLine="0"/><w:rPr><w:sz w:val="52"/></w:rPr></w:pPr>{br}'
            f'<w:r><w:rPr><w:b w:val="1"/><w:bCs w:val="1"/><w:sz w:val="52"/><w:szCs w:val="52"/></w:rPr>'
            f'<w:t xml:space="preserve">{escape(title)}</w:t></w:r></w:p>')
