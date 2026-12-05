"""
Find the displayed (centred) equations of a paper in arXiv HTML.

Background: how LaTeXML marks equations
---------------------------------------
arXiv HTML is produced by LaTeXML. Every displayed math environment
becomes a table:

* ``<table class="ltx_equation">``: one equation
  (``equation``, ``\\[..\\]``, ``$$..$$``).
* ``<table class="ltx_equationgroup">``: a multi-line block
  (``align``, ``eqnarray``, ``gather``, ``subequations``, ...). Inside,
  LaTeXML groups the lines of each logical equation, either in a
  ``<tbody id="S2.E3">`` or as numbered rows ``<tr id="S3.E7.1">``.

Inline formulas are never inside such a table, so they are ignored
automatically, exactly as the task demands.

What counts as ONE equation? (design decision)
----------------------------------------------
We follow LaTeXML's logical grouping and repair it with four merge rules,
because LaTeXML treats every line of an ``align`` block as a separate
equation, even if the line only continues the previous one:

M1. a line that starts with a relation (``=``, ``\\leq``, ...) continues
    the previous line,
M2. a line that starts with a binary operator (``+``, ``-``, ``\\times``)
    and contains no relation of its own continues the previous line,
M3. a line that follows a line ending with an operator continues it,
M4. inside a block that is itself one numbered equation, a line without
    its own number belongs to the previous line; a line that consists
    only of dots (``\\vdots``) always does.

The LaTeX of each equation is read from the ``alttext`` attribute of the
``<math>`` elements, which holds the authors' original LaTeX.
"""

import re
from dataclasses import dataclass, field

from bs4 import NavigableString, Tag

from mathds import latex_utils
from mathds.audit import AuditTrail

#: CSS classes of LaTeXML display-equation tables.
EQUATION_TABLE_CLASSES = ("ltx_equation", "ltx_equationgroup")

#: A block id that denotes one logical equation (``S3.E7``, ``A1.Ex2``),
#: in contrast to a pure layout group (``S3.EGx7``).
_EQUATION_ID = re.compile(r"\.Ex?\d+$")

#: A printed equation number: one short word in parentheses, "(7a)",
#: "(A.3)", "(*)". Authors also use the number column for remarks on a
#: proof step, "(using Lemma 8)"; such a tag is a side note, not a number.
_NUMBER_TAG = re.compile(r"\(?[^\s()]{1,10}\)?")

#: LaTeX line separator used when an equation has several lines.
LINE_SEPARATOR = " \\\\ "


@dataclass
class EquationUnit:
    """
    One logical displayed equation of a paper.

    Attributes
    ----------
    table : bs4.Tag
        The LaTeXML table that contains the equation.
    rows : list of bs4.Tag
        The table rows (lines) that belong to this equation.
    environment : str
        Kind of block: ``"equation"``, ``"align"``, ``"eqnarray"`` or
        ``"group"``.
    html_ids : list of str
        HTML ids of the equation (used to find references to it).
    block_id : str
        HTML id of the surrounding table.
    numbers : list of str
        Printed equation numbers, e.g. ``["(7a)"]``; empty if unnumbered.
    notes : list of str
        Remarks that the authors printed in the number column, e.g.
        ``["using Lemma 8"]``.
    line_latex : list of str
        Raw LaTeX of each line.
    raw_latex : str
        Raw LaTeX of the whole equation (lines joined).
    latex : str
        Cleaned LaTeX (the value stored in the dataset).
    audit : AuditTrail
        Record of how the equation was found and processed.
    """

    table: Tag
    rows: list
    environment: str
    html_ids: list = field(default_factory=list)
    block_id: str = ""
    numbers: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    line_latex: list = field(default_factory=list)
    raw_latex: str = ""
    latex: str = ""
    audit: AuditTrail = field(default_factory=AuditTrail)


def is_equation_table(tag):
    """
    Check whether an HTML element is a LaTeXML display-equation table.

    Parameters
    ----------
    tag : bs4.Tag
        Any HTML element.

    Returns
    -------
    bool
        True for ``<table class="ltx_equation ...">`` and
        ``<table class="ltx_equationgroup ...">``.
    """
    if not isinstance(tag, Tag) or tag.name != "table":
        return False
    classes = tag.get("class", [])
    return any(cls in classes for cls in EQUATION_TABLE_CLASSES)


def block_environment(table):
    """
    Name the kind of display block from the table's CSS classes.

    Parameters
    ----------
    table : bs4.Tag
        A LaTeXML equation table.

    Returns
    -------
    str
        ``"equation"``, ``"align"``, ``"eqnarray"`` or ``"group"``.
    """
    classes = table.get("class", [])
    if "ltx_equationgroup" not in classes:
        return "equation"
    if "ltx_eqn_align" in classes:
        return "align"
    if "ltx_eqn_eqnarray" in classes:
        return "eqnarray"
    return "group"


def extract_latex(row):
    """
    Read the LaTeX of one table row (one line of an equation).

    Every ``<math>`` element contributes its ``alttext`` (the original
    LaTeX). Plain text between formulas (e.g. "subject to:") is kept as
    ``\\text{...}``. The cell with the equation number is skipped.

    Parameters
    ----------
    row : bs4.Tag
        A ``<tr>`` of an equation table (or the table itself).

    Returns
    -------
    latex : str
        LaTeX of the line; cells are joined with a single space.
    n_cells : int
        Number of ``<math>`` elements that were read.
    """
    parts = []
    n_cells = 0

    def walk(node):
        """Collect LaTeX pieces of ``node`` in document order."""
        nonlocal n_cells
        for child in node.children:
            if isinstance(child, NavigableString):
                text = " ".join(str(child).split())
                if text:
                    parts.append("\\text{" + text + "}")
            elif child.name == "math":
                # alttext = LaTeX source of this formula
                parts.append(child.get("alttext", "").strip())
                n_cells += 1
            elif "ltx_eqn_eqno" in child.get("class", []):
                continue  # equation number "(3)" is not part of the math
            elif "ltx_tag" in child.get("class", []):
                continue
            else:
                walk(child)

    walk(row)
    return " ".join(part for part in parts if part), n_cells


def row_number(row):
    """
    Read the printed equation number (or side note) of a row.

    Parameters
    ----------
    row : bs4.Tag
        A ``<tr>`` of an equation table.

    Returns
    -------
    number : str or None
        The number as printed, e.g. ``"(7a)"``, or None.
    note : str or None
        Text of the tag if it is a remark instead of a number, e.g.
        ``"using Lemma 8"``; formulas are given as ``$LaTeX$``.
    """
    tag = row.find(class_="ltx_tag_equation")
    if tag is None:
        return None, None
    text = tag.get_text(strip=True)
    if _NUMBER_TAG.fullmatch(text):
        return text, None
    # a remark: keep the words, show formulas by their LaTeX source
    pieces = []

    def walk(node):
        """Collect the text of ``node`` in document order."""
        for child in node.children:
            if isinstance(child, NavigableString):
                pieces.append(str(child))
            elif child.name == "math":
                pieces.append(" $" + child.get("alttext", "").strip() + "$ ")
            else:
                walk(child)

    walk(tag)
    note = " ".join("".join(pieces).split()).strip()
    if note.startswith("(") and note.endswith(")"):
        note = note[1:-1].strip()
    return None, note or None


def split_block_into_lines(table):
    """
    Split a display block into LaTeXML's logical equations.

    Rows inside the same ``<tbody id=...>`` belong to one logical
    equation. Rows without such a ``<tbody>`` start as separate units and
    are merged later by :func:`merge_continuation_lines` if necessary.

    Parameters
    ----------
    table : bs4.Tag
        A LaTeXML equation table.

    Returns
    -------
    list of EquationUnit
        Preliminary units in document order (LaTeX not yet cleaned).
    """
    environment = block_environment(table)
    block_id = table.get("id", "")
    rows = table.find_all("tr", class_="ltx_equation") or [table]

    units = []
    previous_body = None
    for row in rows:
        body = row.find_parent("tbody")
        body_id = body.get("id") if body is not None else None
        latex, _ = extract_latex(row)
        number, note = row_number(row)
        same_equation = (body_id is not None and body is previous_body
                         and units)
        if same_equation:
            # further line of the same <tbody id=...> equation
            unit = units[-1]
            unit.rows.append(row)
            unit.line_latex.append(latex)
        else:
            unit = EquationUnit(table=table, rows=[row],
                                environment=environment, block_id=block_id,
                                line_latex=[latex])
            # ids that a reference like "Eq. (3)" can point to
            for html_id in (body_id, row.get("id"),
                            block_id if environment == "equation" else None):
                if html_id and html_id not in unit.html_ids:
                    unit.html_ids.append(html_id)
            units.append(unit)
        if number and number not in unit.numbers:
            unit.numbers.append(number)
        if note and note not in unit.notes:
            unit.notes.append(note)
        previous_body = body if body_id is not None else None
    return units


def merge_continuation_lines(units):
    """
    Join lines that only continue the previous equation (rules M1-M4).

    Parameters
    ----------
    units : list of EquationUnit
        Preliminary units of ONE display block, in document order.

    Returns
    -------
    list of EquationUnit
        Final logical equations of the block. Merges are written to the
        audit trail of the equation that absorbed the line.
    """
    if not units:
        return []
    # M4 applies if the whole block is itself one (numbered) equation.
    block_is_equation = bool(_EQUATION_ID.search(units[0].block_id)) \
        and units[0].environment != "equation"

    merged = []
    for unit in units:
        first_line = unit.line_latex[0]
        reason = None
        if merged:
            kind, operator = latex_utils.leading_operator(first_line)
            previous_end = latex_utils.trailing_operator(
                merged[-1].line_latex[-1])
            if latex_utils.is_filler(first_line):
                reason = "M4: line contains only dots/spacing"
            elif kind == "relation":
                reason = f"M1: line starts with relation '{operator}'"
            elif kind == "binary" and not latex_utils.has_relation(first_line):
                reason = (f"M2: line starts with operator '{operator}' "
                          "and has no relation of its own")
            elif previous_end:
                reason = f"M3: previous line ends with '{previous_end}'"
            elif block_is_equation and not unit.numbers:
                reason = "M4: unnumbered line inside one numbered block"
        if reason is None:
            merged.append(unit)
            continue
        target = merged[-1]
        target.rows.extend(unit.rows)
        target.line_latex.extend(unit.line_latex)
        target.html_ids.extend(i for i in unit.html_ids
                               if i not in target.html_ids)
        target.numbers.extend(n for n in unit.numbers
                              if n not in target.numbers)
        target.notes.extend(n for n in unit.notes if n not in target.notes)
        line_id = unit.html_ids[0] if unit.html_ids else "?"
        target.audit.add(merge_continuation_lines,
                         f"joined line <{line_id}> to previous line; {reason}")
    return merged


def find_display_equations(soup):
    """
    Find all logical displayed equations of a paper, in reading order.

    Parameters
    ----------
    soup : bs4.BeautifulSoup
        Parsed arXiv HTML page of the paper.

    Returns
    -------
    equations : list of EquationUnit
        All displayed equations with raw and cleaned LaTeX and an audit
        trail (not yet limited to 25).
    n_dropped : int
        Number of units dropped because they contain no math content
        (e.g. a lonely ``\\vdots`` line).
    """
    equations = []
    n_dropped = 0
    tables = [t for t in soup.find_all("table") if is_equation_table(t)]
    for index, table in enumerate(tables, start=1):
        preliminary = split_block_into_lines(table)
        for unit in merge_continuation_lines(preliminary):
            unit.raw_latex = LINE_SEPARATOR.join(unit.line_latex)
            unit.latex, notes = latex_utils.clean_latex(unit.raw_latex)
            if not unit.latex or latex_utils.is_filler(unit.latex):
                n_dropped += 1
                continue

            # --- audit trail, in pipeline order -------------------------
            trail = AuditTrail()
            n_math = sum(len(row.find_all("math")) for row in unit.rows)
            trail.add(find_display_equations,
                      f"display block {index}/{len(tables)} "
                      f"<table#{unit.block_id}> ({unit.environment}): "
                      f"equation <{unit.html_ids[0] if unit.html_ids else '?'}>"
                      f", {len(unit.rows)} line(s), printed number "
                      f"{', '.join(unit.numbers) or 'none'}"
                      + (f", {len(unit.notes)} side note(s)"
                         if unit.notes else ""))
            trail.extend(unit.audit)  # merge notes, if any
            trail.add(extract_latex,
                      f"read alttext of {n_math} <math> element(s) -> "
                      f"'{unit.raw_latex[:110]}'")
            trail.add(latex_utils.clean_latex,
                      "; ".join(notes) if notes else "nothing to remove")
            unit.audit = trail
            equations.append(unit)
    return equations, n_dropped
