"""Build the formatted Final Project Report (.docx and .pdf via LibreOffice).

Strictly enforces Section 1.3 and Canvas formatting guidelines:
- Paper size: A4 (210 mm x 297 mm = 11906 x 16838 twips)
- Margins: 2.5 cm all around (1417 twips)
- Font: Times New Roman, 12 pt for text, tables, captions, and page numbers
- Spacing: single-line spacing (240 twips)
- Length: 4-6 pages excluding references (References start on a dedicated final page)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import xml.sax.saxutils as sax
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "report"
FIGURES_DIR = PROJECT_ROOT / "results" / "figures"
_DEFAULT_SOFFICE = r"D:\tools\LibreOffice\program\soffice.com"
SOFFICE_EXE = Path(os.environ.get("SOFFICE_EXE") or shutil.which("soffice") or _DEFAULT_SOFFICE)


def _esc(text: str) -> str:
    return sax.escape(text)


class DocxBuilder:
    """Minimal, dependency-free OOXML .docx builder with exact A4/2.5cm/12pt TNR geometry."""

    def __init__(self) -> None:
        self.body_xml: List[str] = []
        self.images: List[Tuple[str, Path]] = []  # (rId, path)
        self._img_counter = 0
        self._docpr_id = 1
        self.links: List[Tuple[str, str]] = []

    def add_title_block(
        self, title: str, subtitle: str, authors: str, repository_url: str, code_commit: str
    ) -> None:
        self.links.extend([
            ("rIdRepository", repository_url),
            ("rIdCodeCommit", f"{repository_url}/tree/{code_commit}"),
        ])
        self.body_xml.append(
            f"""<w:p>
              <w:pPr><w:pStyle w:val="Title"/><w:jc w:val="center"/><w:spacing w:before="0" w:after="40" w:line="240" w:lineRule="auto"/></w:pPr>
              <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:b/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr>
              <w:t>{_esc(title)}</w:t></w:r>
            </w:p>"""
        )
        self.body_xml.append(
            f"""<w:p>
              <w:pPr><w:jc w:val="center"/><w:spacing w:before="0" w:after="30" w:line="240" w:lineRule="auto"/></w:pPr>
              <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr>
              <w:t>{_esc(subtitle)}</w:t></w:r>
            </w:p>"""
        )
        self.body_xml.append(
            f"""<w:p>
              <w:pPr><w:jc w:val="center"/><w:spacing w:before="0" w:after="20" w:line="240" w:lineRule="auto"/></w:pPr>
              <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr>
              <w:t>{_esc(authors)}</w:t></w:r>
            </w:p>"""
        )
        self.body_xml.append(
            f"""<w:p>
              <w:pPr><w:jc w:val="center"/><w:spacing w:before="0" w:after="20" w:line="240" w:lineRule="auto"/></w:pPr>
              <w:r><w:t xml:space="preserve">Code repository </w:t></w:r>
              <w:hyperlink r:id="rIdRepository">
                <w:r><w:rPr><w:u w:val="single"/></w:rPr><w:t>{_esc(repository_url)}</w:t></w:r>
              </w:hyperlink>
            </w:p>"""
        )
        self.body_xml.append(
            f"""<w:p>
              <w:pPr><w:jc w:val="center"/><w:spacing w:before="0" w:after="100" w:line="240" w:lineRule="auto"/></w:pPr>
              <w:r><w:t xml:space="preserve">Code commit </w:t></w:r>
              <w:hyperlink r:id="rIdCodeCommit">
                <w:r><w:rPr><w:u w:val="single"/></w:rPr><w:t>{_esc(code_commit)}</w:t></w:r>
              </w:hyperlink>
            </w:p>"""
        )

    def add_heading(self, text: str) -> None:
        self.body_xml.append(
            f"""<w:p>
              <w:pPr><w:keepNext/><w:spacing w:before="120" w:after="40" w:line="240" w:lineRule="auto"/></w:pPr>
              <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:b/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr>
              <w:t>{_esc(text)}</w:t></w:r>
            </w:p>"""
        )

    def add_paragraph(
        self,
        runs: List[Tuple[str, bool, bool]],  # (text, bold, italic)
        space_after: int = 60,
        size_half_pt: int = 24,
        align: str = "both",
        hanging_indent: int = 0,
    ) -> None:
        ind_xml = f'<w:ind w:left="{hanging_indent}" w:hanging="{hanging_indent}"/>' if hanging_indent else ""
        r_xml = []
        for txt, bold, italic in runs:
            b_xml = "<w:b/>" if bold else ""
            i_xml = "<w:i/>" if italic else ""
            r_xml.append(
                f"""<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>{b_xml}{i_xml}<w:sz w:val="{size_half_pt}"/><w:szCs w:val="{size_half_pt}"/></w:rPr>
                <w:t xml:space="preserve">{_esc(txt)}</w:t></w:r>"""
            )
        self.body_xml.append(
            f"""<w:p>
              <w:pPr><w:jc w:val="{align}"/>{ind_xml}<w:spacing w:before="0" w:after="{space_after}" w:line="240" w:lineRule="auto"/></w:pPr>
              {"".join(r_xml)}
            </w:p>"""
        )

    def add_page_break(self) -> None:
        self.body_xml.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')

    def add_image(self, image_path: Path, width_cm: float, height_cm: float, caption: str) -> None:
        self._img_counter += 1
        rid = f"rIdImg{self._img_counter}"
        self.images.append((rid, image_path))
        cx = int(width_cm * 360_000)
        cy = int(height_cm * 360_000)
        docpr_id = self._docpr_id
        self._docpr_id += 1

        self.body_xml.append(
            f"""<w:p>
              <w:pPr><w:jc w:val="center"/><w:keepNext/><w:spacing w:before="60" w:after="20" w:line="240" w:lineRule="auto"/></w:pPr>
              <w:r><w:drawing>
                <wp:inline distT="0" distB="0" distL="0" distR="0"
                  xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing">
                  <wp:extent cx="{cx}" cy="{cy}"/>
                  <wp:docPr id="{docpr_id}" name="Picture {docpr_id}"/>
                  <a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">
                    <a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">
                      <pic:pic xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture">
                        <pic:nvPicPr>
                          <pic:cNvPr id="{docpr_id}" name="{_esc(image_path.name)}"/>
                          <pic:cNvPicPr/>
                        </pic:nvPicPr>
                        <pic:blipFill>
                          <a:blip r:embed="{rid}" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"/>
                          <a:stretch><a:fillRect/></a:stretch>
                        </pic:blipFill>
                        <pic:spPr>
                          <a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>
                          <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
                        </pic:spPr>
                      </pic:pic>
                    </a:graphicData>
                  </a:graphic>
                </wp:inline>
              </w:drawing></w:r>
            </w:p>"""
        )
        self.add_paragraph(
            [(caption, False, True)],
            space_after=80,
            align="both",
        )

    def add_table(
        self,
        headers: List[str],
        rows: List[List[str]],
        col_widths_twips: List[int],
        caption: str,
    ) -> None:
        self.body_xml.append(
            f"""<w:p>
              <w:pPr><w:jc w:val="left"/><w:keepNext/><w:spacing w:before="0" w:after="30" w:line="240" w:lineRule="auto"/></w:pPr>
              <w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/><w:b/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr>
              <w:t xml:space="preserve">{_esc(caption)}</w:t></w:r>
            </w:p>"""
        )
        grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in col_widths_twips)

        def _row_xml(cells: List[str], is_header: bool, keep_with_next: bool = False) -> str:
            tcs = []
            keep_tag = "<w:keepNext/>" if keep_with_next else ""
            for idx, (val, w) in enumerate(zip(cells, col_widths_twips)):
                jc = "left" if idx == 0 else "center"
                b_tag = "<w:b/>" if is_header else ""
                shd = '<w:shd w:val="clear" w:color="auto" w:fill="EFEFEF"/>' if is_header else ""
                lines = val.split("\n")
                runs_xml = []
                for li, line in enumerate(lines):
                    br = "<w:br/>" if li > 0 else ""
                    runs_xml.append(
                        f'<w:r><w:rPr><w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>'
                        f'{b_tag}<w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr>'
                        f'{br}<w:t xml:space="preserve">{_esc(line)}</w:t></w:r>'
                    )
                tcs.append(
                    f"""<w:tc>
                      <w:tcPr>
                        <w:tcW w:w="{w}" w:type="dxa"/>{shd}<w:vAlign w:val="center"/>
                        <w:tcMar><w:top w:w="30" w:type="dxa"/><w:bottom w:w="30" w:type="dxa"/>
                        <w:left w:w="35" w:type="dxa"/><w:right w:w="35" w:type="dxa"/></w:tcMar>
                      </w:tcPr>
                      <w:p>
                        <w:pPr><w:jc w:val="{jc}"/>{keep_tag}<w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>
                        {"".join(runs_xml)}
                      </w:p>
                    </w:tc>"""
                )
            hdr_tag = "<w:tblHeader/>" if is_header else ""
            return f"<w:tr><w:trPr><w:cantSplit/>{hdr_tag}</w:trPr>{''.join(tcs)}</w:tr>"

        rows_xml = [_row_xml(headers, True, keep_with_next=True)] + [
            _row_xml(r, False, keep_with_next=(i < len(rows) - 1)) for i, r in enumerate(rows)
        ]
        total_w = sum(col_widths_twips)
        self.body_xml.append(
            f"""<w:tbl>
              <w:tblPr>
                <w:tblW w:w="{total_w}" w:type="dxa"/>
                <w:jc w:val="center"/>
                <w:tblLayout w:type="fixed"/>
                <w:tblBorders>
                  <w:top w:val="single" w:sz="8" w:space="0" w:color="222222"/>
                  <w:bottom w:val="single" w:sz="8" w:space="0" w:color="222222"/>
                  <w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>
                  <w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>
                </w:tblBorders>
              </w:tblPr>
              <w:tblGrid>{grid}</w:tblGrid>
              {"".join(rows_xml)}
            </w:tbl>"""
        )
        # Small spacer after table
        self.body_xml.append(
            '<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/></w:pPr></w:p>'
        )

    def save(self, out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # A4: 11906 x 16838 twips; 2.5 cm margins: 1417 twips all around
        document_xml = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
            xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">
  <w:body>
    {"".join(self.body_xml)}
    <w:sectPr>
      <w:footerReference w:type="default" r:id="rIdFooter"/>
      <w:pgSz w:w="11906" w:h="16838"/>
      <w:pgMar w:top="1417" w:right="1417" w:bottom="1417" w:left="1417" w:header="708" w:footer="708" w:gutter="0"/>
    </w:sectPr>
  </w:body>
</w:document>"""

        footer_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:p>
    <w:pPr><w:jc w:val="center"/><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>
    <w:r><w:t xml:space="preserve">CS5491 Final Project Report - Page </w:t></w:r>
    <w:r><w:fldChar w:fldCharType="begin"/></w:r>
    <w:r><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r>
    <w:r><w:fldChar w:fldCharType="separate"/></w:r>
    <w:r><w:t>1</w:t></w:r>
    <w:r><w:fldChar w:fldCharType="end"/></w:r>
  </w:p>
</w:ftr>"""

        rels_entries = [
            '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
            '<Relationship Id="rIdFooter" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>',
        ]
        for rid, url in self.links:
            rels_entries.append(
                f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/'
                'officeDocument/2006/relationships/hyperlink" '
                f'Target={sax.quoteattr(url)} TargetMode="External"/>'
            )
        for rid, img_path in self.images:
            rels_entries.append(
                f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="media/{img_path.name}"/>'
            )
        doc_rels_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
            + "\n".join(rels_entries)
            + "\n</Relationships>"
        )

        root_rels_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>"""

        content_types_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>
</Types>"""

        styles_xml = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
  <w:docDefaults>
    <w:rPrDefault>
      <w:rPr>
        <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>
        <w:sz w:val="24"/><w:szCs w:val="24"/>
      </w:rPr>
    </w:rPrDefault>
    <w:pPrDefault>
      <w:pPr><w:spacing w:before="0" w:after="60" w:line="240" w:lineRule="auto"/></w:pPr>
    </w:pPrDefault>
  </w:docDefaults>
  <w:style w:type="paragraph" w:styleId="Title">
    <w:name w:val="Title"/>
    <w:rPr><w:b/><w:color w:val="000000"/></w:rPr>
  </w:style>
</w:styles>"""

        with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("[Content_Types].xml", content_types_xml)
            zf.writestr("_rels/.rels", root_rels_xml)
            zf.writestr("word/document.xml", document_xml)
            zf.writestr("word/footer1.xml", footer_xml)
            zf.writestr("word/_rels/document.xml.rels", doc_rels_xml)
            zf.writestr("word/styles.xml", styles_xml)
            for _rid, img_path in self.images:
                zf.write(img_path, f"word/media/{img_path.name}")


def build_docx() -> Path:
    """Write the formatted, editable report from the saved figure assets."""
    doc = DocxBuilder()

    # Title block with course label, group members, and public repository URL
    doc.add_title_block(
        title="Thoughts Augmented FunSearch for Online Bin Packing",
        subtitle="CS5491 Final Project Report",
        authors="CHEN Yanhe (72655889)   |   REN Xiaoyang (72655515)",
        repository_url="https://github.com/chen-yanhe/5491",
        code_commit="c96454bf64c4e079f198201d9d3328b0d5eab658",
    )

    # 1. Motivation & Problem Statement
    doc.add_heading("1. Introduction and Problem Motivation")
    doc.add_paragraph(
        [
            (
                "One-dimensional online bin packing is a classical combinatorial optimization problem in which "
                "a sequence of items of sizes s₁, …, sₙ ≤ C arrives one by one and must be assigned "
                "irrevocably to either an open bin with sufficient remaining capacity or a newly opened bin of "
                "capacity C, minimizing total bins used. Strong handcrafted baselines such as Best Fit (BF) "
                "and First Fit (FF) are hard to beat consistently across distributions. FunSearch ",
                False, False,
            ),
            ("(Romera-Paredes et al., 2024)", False, False),
            (
                " showed that pairing a large language model (LLM) with an evolutionary program database can "
                "discover bin-priority heuristics that outperform Best Fit, while Evolution of Heuristics (EoH) ",
                False, False,
            ),
            ("(Liu et al., 2024)", False, False),
            (
                " proposed co-evolving natural-language thoughts alongside code.",
                False, False,
            ),
        ]
    )
    doc.add_paragraph(
        [
            (
                "However, co-evolving strategy descriptions creates a fundamental fixed-budget tradeoff: "
                "natural-language rationale may preserve useful algorithmic abstractions across mutations, "
                "yet it consumes prompt and completion tokens that could otherwise evaluate additional code "
                "candidates. Prior work rarely isolates whether gains come from adding descriptions at all or "
                "from imposing a structured template under a strict total-token budget. We design a controlled "
                "three-arm study comparing ",
                False, False,
            ),
            ("(A) code-only FunSearch", True, False),
            (", ", False, False),
            ("(B) code + free-form strategy descriptions", True, False),
            (", and ", False, False),
            ("(C) code + structured 3-field strategy cards", True, False),
            (
                " under a shared nominal allowance of 500,000 tokens per run, including input, output, "
                "and repairs. Comparing B with A measures the net benefit of descriptions under the "
                "budget. Comparing C with B measures the effect of requiring the structured fields "
                "and their prescribed content.",
                False, False,
            ),
        ]
    )

    # 2. Method & Experimental Protocol
    doc.add_heading("2. Method and Controlled Experimental Design")
    doc.add_paragraph(
        [
            ("Heuristic interface and isolated execution. ", True, False),
            (
                "Each candidate implements a deterministic Python function priority(item, bins) → scores "
                "over currently open feasible bins (remaining capacity ≥ item). Feasibility checks, new-bin "
                "opening, and earliest-bin tie-breaking (np.argmax) remain fixed outside evolved code. "
                "Every candidate undergoes static AST validation (permitting only numpy/math, blocking I/O "
                "and randomness) and executes inside a persistent isolated subprocess with a 10 s timeout. "
                "Fitness is strictly the negative mean bin count on the search split; strategy text never "
                "enters fitness evaluation.",
                False, False,
            ),
        ]
    )
    doc.add_paragraph(
        [
            ("Controlled three-arm architecture. ", True, False),
            (
                "All arms share the Best Fit seed heuristic (-(bins - item)), a 4-island FunSearch database "
                "with Boltzmann cluster sampling (T_init = 0.5, periodic resets every 150 evaluations), "
                "code-length preference within score clusters (excluding prose length so selection stays "
                "identical), 2 parents per prompt, DeepSeek-V4.1-Flash (deepseek-flash, thinking disabled, "
                "T = 0.8, top_p = 0.95), and a shared 1-attempt error-repair loop. Arm A outputs code only. "
                "Arm B pairs each program with a free-form STRATEGY block (≤ 80 words). Arm C pairs each "
                "program with a STRATEGY CARD (≤ 80 words total) with three fixed headings: Packing rule, "
                "Change from parent, and Expected tradeoff. B and C share identical 80-word truncation and "
                "parent-retention rules.",
                False, False,
            ),
        ]
    )
    doc.add_paragraph(
        [
            ("Datasets, split hygiene, and statistical unit. ", True, False),
            (
                "Using the FunSearch Weibull(k=3, scale=45, C=100) generator with disjoint RNG seeds, we "
                "create search/validation/test splits of 100/50/200 sequences (1,000 items each). Prompts "
                "freeze after a separate 20,000-token pilot. The 15 main runs used 4,891 LLM calls and "
                "7,516,527 tokens including repairs, at an estimated cost of $3.76 within the $15 budget. "
                "The call count exceeded the proposal's 3,000-call estimate. Completing the last "
                "request put each run at 500,269 to 502,442 tokens. Validation selects one finalist "
                "per (arm, seed). All choices freeze before single-pass "
                "evaluation on Weibull Test (200 sequences) and two out-of-distribution generalization "
                "sets: Uniform U[20,100], C=150 (100 x 1,000 items) and official OR-Library "
                "binpack1-binpack4 (u120, u250, u500, u1000; 80 instances, C=150) with fixed seeded "
                "arrival orders. The search seed is the experimental unit (n = 5). Test instances are "
                "fixed and reused across arms and seeds; treating test instances as independent "
                "replicates would understate search-to-search uncertainty (pseudo-replication). We "
                "therefore report mean bin counts, % difference vs. Best Fit (negative is better), and "
                "paired by-seed contrasts with 95% bootstrap confidence intervals (10,000 resamples) and "
                "paired t-tests as the basis for claims; instance-level intervals are reported only as "
                "conditional descriptions of test-set performance for the frozen finalists.",
                False, False,
            ),
        ]
    )

    # 3. Main Results
    doc.add_heading("3. Experimental Results")
    doc.add_paragraph(
        [
            ("Validation trajectory and frozen test performance. ", True, False),
            (
                "Figure 1 shows validation quality at shared token checkpoints. Arm C reached -0.18% "
                "by 50,000 tokens and ended at -0.37%. Arm A improved more slowly after 200,000 tokens "
                "and ended at -0.55%. Arm B continued to improve at later checkpoints, reaching -0.78% with the "
                "lowest cross-seed variance. Table 1 and Figure 2 confirm this mean ranking on the frozen "
                "Weibull Test and Uniform generalization benchmarks: Arm B achieves the lowest mean bin "
                "count on both benchmarks (-0.781% ± 0.206% on Weibull Test; -1.014% ± 0.374% on Uniform). "
                "We base our search-level claims on the five-seed paired analysis rather than instance-level "
                "intervals. On Weibull Test across the five search seeds, the predeclared primary C − B "
                "contrast favors Arm B (+0.400%, 95% bootstrap CI [+0.134%, +0.627%], paired t-test "
                "p = 0.044; unadjusted across benchmarks and imprecise with n = 5), whereas B − A "
                "(-0.229%, 95% CI [-0.558%, +0.102%], p = 0.296) is not statistically resolved at the "
                "seed level despite Arm B outperforming Arm A on 4/5 seeds. The narrower instance-level "
                "intervals in Table 2 describe test-set uncertainty conditional on these five frozen "
                "finalists per arm, not variation across fresh searches.",
                False, False,
            ),
        ]
    )

    doc.add_image(
        FIGURES_DIR / "fig1_val_curve.png",
        width_cm=14.6,
        height_cm=8.5,
        caption="Figure 1. Mean validation difference from Best Fit by token budget. Shaded bands show standard deviations across five seeds.",
    )

    # Table 1: Main Test & Generalization Summary
    doc.add_table(
        headers=["Benchmark", "First Fit", "A", "B", "C"],
        rows=[
            ["Weibull", "+0.450", "-0.552 ± 0.327", "-0.781 ± 0.206", "-0.381 ± 0.356"],
            ["Uniform", "+0.362", "-0.793 ± 0.598", "-1.014 ± 0.374", "-0.585 ± 0.571"],
            ["OR-Library", "+0.430", "-0.475 ± 0.367", "-0.516 ± 0.471", "-0.368 ± 0.337"],
        ],
        col_widths_twips=[1770, 1320, 1980, 1980, 1980],
        caption="Table 1. Test percentage difference from Best Fit. A, B and C show mean ± SD across five seeds.",
    )
    doc.add_paragraph(
        [("Mean Best Fit counts were 421.29 on Weibull, 420.23 on Uniform and 197.76 on OR-Library. "
          "Their mean L1 lower bounds were 402.51, 400.87 and 188.09, respectively.", False, False)]
    )

    doc.add_table(
        headers=["Benchmark", "Unit", "C − B", "B − A"],
        rows=[
            ["Weibull", "Seed", "+0.400 [+0.134, +0.627]", "-0.229 [-0.558, +0.102]"],
            ["Weibull", "Instance", "+0.399 [+0.378, +0.422]", "-0.228 [-0.248, -0.208]"],
            ["Uniform", "Seed", "+0.429 [+0.015, +0.843]", "-0.221 [-0.762, +0.316]"],
            ["Uniform", "Instance", "+0.430 [+0.391, +0.469]", "-0.221 [-0.257, -0.184]"],
            ["OR-Library", "Seed", "+0.148 [-0.296, +0.531]", "-0.040 [-0.426, +0.307]"],
            ["OR-Library", "Instance", "-0.235 [-0.424, -0.057]", "+0.191 [+0.055, +0.334]"],
        ],
        col_widths_twips=[1510, 1100, 3220, 3220],
        caption="Table 2. Paired differences and 95% bootstrap intervals in percentage points. A positive C − B favors B.",
    )

    doc.add_table(
        headers=["Seed", "A", "B", "C"],
        rows=[
            ["101", "-0.514%", "-0.921%", "-0.538%"],
            ["202", "-0.802%", "-0.446%", "-0.045%"],
            ["303", "-0.695%", "-0.974%", "-0.463%"],
            ["404", "-0.750%", "-0.779%", "-0.853%"],
            ["505", "0.000%", "-0.784%", "-0.007%"],
        ],
        col_widths_twips=[1300, 2550, 2550, 2550],
        caption="Table 3. Weibull test difference from Best Fit for each search seed.",
    )
    doc.add_paragraph(
        [("For C − B and B − A, respectively, the paired seed-level t-tests gave p = 0.044 and 0.296 "
          "on Weibull, 0.150 and 0.516 on Uniform, and 0.568 and 0.857 on OR-Library.", False, False)]
    )

    doc.add_image(
        FIGURES_DIR / "fig2_test_generalization.png",
        width_cm=14.4,
        height_cm=6.8,
        caption="Figure 2. Test performance relative to Best Fit. Bars show means and standard deviations across five seeds. Dots show individual seed results.",
    )

    doc.add_paragraph(
        [
            ("Horizon-length generalization on OR-Library. ", True, False),
            (
                "Tables 1 and 2 show how weighting affects the OR-Library comparison. Arm B achieves the lowest overall "
                "mean bin count (196.743, -0.516% vs. Arm A 196.822 and Arm C 197.035), yet the unweighted "
                "per-instance percentage favors Arm C (C − B = -0.235%). Decomposing OR-Library by sequence "
                "length explains why: all heuristics were evolved on 1,000-item streams, where opening an "
                "extra bin to avoid dead-zone slivers amortizes over long horizons. On short u120 sequences "
                "(20 instances), all arms pay an early-opening penalty vs. Best Fit (A +0.821%, B +1.624%, "
                "C +0.478%), led by Weibull specialist B-Seed-303 (-0.974% on Weibull Test, +3.534% on u120). "
                "As horizon grows to u1000 (matching training length), the ranking cleanly reverts to "
                "Arm B (-1.093%) > Arm A (-0.857%) > Arm C (-0.581%), with B-Seed-101 generalizing strongly "
                "everywhere (-0.921% Weibull, -1.490% Uniform, -0.803% OR-Library). At the seed level the "
                "OR-Library contrast is also unresolved (C − B = +0.148%, p = 0.568; B − A = -0.040%, "
                "p = 0.857), and the sign of C − B depends on weighting: -0.235% unweighted per instance "
                "(C loses less on short u120 sequences) vs. +0.148% by aggregate bin count across seeds "
                "(B's gains on u1000 dominate total bins). We therefore report both metrics and do not "
                "claim a single OR-Library ranking.",
                False, False,
            ),
        ]
    )

    # 4. Mechanistic Analysis & Consistency Audit
    doc.add_heading("4. Mechanistic Insights, Consistency Audit, and Discussion")

    doc.add_table(
        headers=["Arm", "Candidates", "First try", "Tok./cand.", "Cost (USD)", "Time (s)"],
        rows=[
            ["A", "332.6", "96.8%", "1,523", "1.29", "2,286"],
            ["B", "326.6", "99.9%", "1,536", "1.24", "2,049"],
            ["C", "309.2", "99.9%", "1,625", "1.23", "1,874"],
        ],
        col_widths_twips=[690, 1760, 1550, 1730, 1720, 1590],
        caption="Table 4. Mean search efficiency per run and total cost per arm.",
    )
    doc.add_paragraph(
        [("After repairs, validity reached 99.0% for A and 99.9% for both B and C.", False, False)]
    )

    doc.add_image(
        FIGURES_DIR / "fig3_search_efficiency.png",
        width_cm=13.4,
        height_cm=6.1,
        caption="Figure 3. Execution validity and mean token use per candidate. Of 4,842 candidates, 4,824 were valid after repair.",
    )

    doc.add_paragraph(
        [
            ("Why free-form descriptions (B) achieved the lowest mean bin count and highest efficiency. ", True, False),
            (
                "Contrary to the expectation that prose heavily taxes the 500k budget, Arm B averaged only "
                "1,536 tokens/candidate vs. 1,523 in Arm A (+0.85%; 326.6 vs. 332.6 candidates; Fig. 3). "
                "Two compensating effects erased the prose tax: (1) writing a brief rationale before coding "
                "nearly eliminated syntax/runtime bugs (99.9% vs. 96.8% first-try validity; 0 vs. 81,372 "
                "repair tokens), and (2) Arm B generated noticeably more concise code (mean 933 vs. 1,264 "
                "characters in Arm A). Crucially, Arm B also explored more boldly across generations "
                "(mean parent-child SequenceMatcher code similarity 0.340 vs. 0.409 in A), escaping the "
                "dominant linear Best-Fit basin (score = -r) on all 5/5 seeds (vs. 4/5 in A, where Seed 505 "
                "never improved on validation). Overall, 22.1% of Arm B's valid candidates beat Best Fit by "
                "≥ 0.5% on search, compared to only 9.6% in Arm A.",
                False, False,
            ),
        ]
    )
    doc.add_paragraph(
        [
            ("Why rigid 3-field structuring (C) trailed free-form descriptions (B). ", True, False),
            (
                "Arm C achieved 100.0% schema compliance and 99.9% first-try validity, yet trailed Arm B by "
                "+0.399% on Weibull Test and +0.430% on Uniform. Log diagnostics pinpoint three mechanisms. "
                "First, conservative incrementalism: requiring an explicit Change from parent field anchored "
                "the LLM to local parameter edits (highest parent-child code similarity: 0.426 vs. 0.340 in B). "
                "Consequently, Arm C beat Best Fit marginally more often (52.6% vs. 42.3% of valid candidates), "
                "yet produced less than one-third as many deep breakthroughs ≤ -0.5% (7.0% vs. 22.1%), "
                "leaving Seeds 202 and 505 trapped in the linear score = -r basin (-0.045% and -0.007%). "
                "Second, schema overhead under the 80-word cap: mandatory field labels consumed ~10 words, "
                "increasing token cost to 1,625 tok/cand (-5.3% candidates vs. B) and causing 20.4% of C's "
                "cards (316/1,546) to hit the 80-word truncation limit vs. 6.6% (108/1,633) in B. "
                "Third, qualitative case inspection contrasts B-Seed-101 (which replaced linear -r with a "
                "bounded exact-closure peak, Gaussian dead-zone sliver penalty around r=13, flexible-headroom "
                "bonus for r>55, and mild -0.12*r/100 tiebreak) against C-Seed-202 (which kept unscaled "
                "score = -r and stacked tiny ±0.5 bumps that rarely altered bin rankings).",
                False, False,
            ),
        ]
    )

    doc.add_table(
        headers=["Arm", "Parent similarity", "Beat BF", "≥0.5% fewer bins", "Truncated"],
        rows=[
            ["A", "0.409", "41.9%", "9.6%", "-"],
            ["B", "0.340", "42.3%", "22.1%", "6.6%"],
            ["C", "0.426", "52.6%", "7.0%", "20.4%"],
        ],
        col_widths_twips=[700, 2310, 1420, 2560, 2000],
        caption="Table 5. Search diagnostics for the 4,824 valid candidates.",
    )

    doc.add_paragraph(
        [
            ("Card-code consistency audit and limitations. ", True, False),
            (
                "The audit covered 30 stratified strategy-code pairs, 15 each from B and C. In B, 11 pairs "
                "were fully aligned, 4 were partially aligned, and none were misaligned. Some partial cases "
                "claimed to drop fixed bands that remained in the code. In C, 10 pairs were fully aligned, "
                "3 were partially aligned, and 2 were misaligned. The latter included a sign inversion "
                "(claiming a quadratic mid-residual penalty while coding +0.02*r^2) and a clipping bug "
                "(claiming ratio**0.6 multi-copy scaling while np.minimum(ratio**0.6, 1.0) collapsed to "
                "constant 1.0 for rem ≥ item). Limitations include testing one LLM family (DeepSeek-V4.1-Flash), "
                "one 80-word cap, five seeds per arm, and evolving heuristics on unnormalized C = 100 inputs "
                "(so several finalists embed absolute residual constants, though they still generalize to "
                "C = 150). Testing whether relaxing the Change-from-parent field, raising the word cap, or "
                "normalizing inputs by capacity recovers Arm C's exploration remains promising future work. "
                "Overall, our five-seed study indicates that concise, free-form strategy descriptions "
                "provide the best point estimate and a stronger cost-quality frontier than rigid 3-field "
                "cards under a fixed token budget by improving code validity while preserving exploration "
                "freedom; the B − A difference is not resolved at the seed level, making a larger-seed "
                "replication the natural next step.",
                False, False,
            ),
        ]
    )

    doc.add_paragraph(
        [
            ("Reproducibility and public artifacts. ", True, False),
            (
                "The submitted repository contains all source modules, unit tests (pytest -v), frozen benchmark splits, "
                "complete JSONL search logs for all 15 main runs (retaining every generated strategy text, "
                "code candidate, repair event, and token accounting record), all 15 frozen finalists, and the "
                "30-sample manual consistency audit. Every table, confidence interval, and figure in this "
                "report can be reproduced offline at zero API cost via scripts/prepare_data.py, "
                "scripts/evaluate_finalists.py, and scripts/make_figures.py.",
                False, False,
            ),
        ]
    )

    # Dedicated final page: References (explicitly excluded from the 4-6 page limit)
    doc.add_page_break()
    doc.add_heading("References")
    refs = [
        "[1] Beasley, J. E. (1990). OR-Library: Distributing test problems by electronic mail. Journal of the Operational Research Society, 41(11), 1069-1072.",
        "[2] Coffman, E. G., Csirik, J., Galambos, G., Martello, S., & Vigo, D. (2013). Bin packing approximation algorithms: Survey and classification. In Handbook of Combinatorial Optimization (pp. 455-531). Springer.",
        "[3] DeepSeek-AI. (2026). DeepSeek-V4.1-Flash API Documentation (deepseek-flash). https://api.deepseek.com.",
        "[4] Falkenauer, E. (1996). A hybrid grouping genetic algorithm for bin packing. Journal of Heuristics, 2(1), 5-30.",
        "[5] Liu, F., Tong, X., Yuan, M., Lin, X., Luo, F., Wang, Z., Lu, Z., & Zhang, Q. (2024). Evolution of Heuristics: Towards efficient automatic algorithm design using large language models. In Proceedings of the 41st International Conference on Machine Learning (ICML 2024).",
        "[6] Romera-Paredes, B., Barekatain, M., Novikov, A., Balog, M., Kumar, M. P., Dupont, E., Ruiz, F. J. R., Ellenberg, J. S., Wang, P., Fawzi, O., Kohli, P., & Fawzi, A. (2024). Mathematical discoveries from program search with large language models. Nature, 625(7995), 468-475.",
    ]
    for r in refs:
        doc.add_paragraph([(r, False, False)], space_after=80, size_half_pt=24, align="left", hanging_indent=360)

    docx_path = REPORT_DIR / "final_report.docx"
    doc.save(docx_path)
    return docx_path


def build_report() -> Tuple[Path, Path]:
    """Generate the editable report and convert it to the submission PDF."""
    docx_path = build_docx()
    pdf_path = REPORT_DIR / "final_report.pdf"
    if not SOFFICE_EXE.exists():
        raise FileNotFoundError(f"LibreOffice not found at {SOFFICE_EXE}")

    lo_profile = Path(tempfile.mkdtemp(prefix=".lo_prof_", dir=REPORT_DIR))
    lo_profile_uri = lo_profile.as_uri()
    tmp_out_dir = Path(tempfile.mkdtemp(prefix="_build_tmp_", dir=REPORT_DIR))
    try:
        subprocess.run(
            [
                str(SOFFICE_EXE),
                f"-env:UserInstallation={lo_profile_uri}",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(tmp_out_dir),
                str(docx_path),
            ],
            check=True,
        )
        shutil.copyfile(tmp_out_dir / "final_report.pdf", pdf_path)
    finally:
        shutil.rmtree(tmp_out_dir, ignore_errors=True)
        shutil.rmtree(lo_profile, ignore_errors=True)

    print(f"Generated {pdf_path}")
    return docx_path, pdf_path


if __name__ == "__main__":
    build_report()
