"""
Find the text that belongs to a displayed equation.

Three kinds of text are collected for every equation:

``before``
    The paragraph text in front of the equation. Its last sentence is the
    lead-in ("The Hamiltonian is given by").
``after``
    The paragraph text behind the equation. It often continues the
    sentence ("where $m$ is the mass ...").
``mentions``
    Sentences anywhere in the paper that refer to the equation
    ("Inserting Eq. (3) into ..."). LaTeXML turns every ``\\ref`` into a
    link to the HTML id of the equation, so these are found exactly, by
    following links, without any guessing.

LaTeXML keeps a displayed equation inside the paragraph it belongs to:
``<div class="ltx_para"> <p>text</p> <table>equation</table> <p>text</p>
</div>``. Text in the same ``ltx_para`` was written without a paragraph
break in the LaTeX source, which is a strong hint that it explains the
equation.
"""

from dataclasses import dataclass, field

from bs4 import Tag

from mathds.equation_finder import is_equation_table
from mathds.html_text import RenderedText, render_text

#: Section-like containers of LaTeXML, innermost is searched first.
#: Source label of a lead-in that is the statement in front of a proof.
PROOF_SOURCE = "statement before the proof"

_SECTION_CLASSES = ("ltx_subsubsection", "ltx_subsection", "ltx_section",
                    "ltx_appendix", "ltx_chapter", "ltx_paragraph")


@dataclass
class EquationContext:
    """
    Text around one displayed equation.

    Attributes
    ----------
    section : str or None
        Title of the innermost section that contains the equation.
    before : RenderedText or None
        Text in front of the equation.
    before_source : str
        Where ``before`` was found (for the audit trail).
    position : int
        Index of the equation among the equations that share ``before``.
    shared : int
        Number of equations that share ``before`` (1 if it is alone).
    after : RenderedText or None
        Text behind the equation.
    after_source : str
        Where ``after`` was found (for the audit trail).
    mentions : list of RenderedText
        Paragraphs elsewhere in the paper that link to the equation.
    """

    section: str = None
    before: RenderedText = None
    before_source: str = ""
    position: int = 0
    shared: int = 1
    after: RenderedText = None
    after_source: str = ""
    mentions: list = field(default_factory=list)


def _is_text_block(node):
    """Return True for a paragraph element that carries running text."""
    return (isinstance(node, Tag) and node.name == "p"
            and node.get_text(strip=True) != "")


def find_section_title(table):
    """
    Find the title of the section that contains an equation.

    Parameters
    ----------
    table : bs4.Tag
        The equation table.

    Returns
    -------
    str or None
        Title text such as ``"2 Model"``, or None (e.g. no sections).
    """
    section = table.find_parent("section", class_=_SECTION_CLASSES)
    if section is None:
        return None
    for name in ("h2", "h3", "h4", "h5", "h6", "h1"):
        heading = section.find(name, class_="ltx_title", recursive=False)
        if heading is not None:
            # render_text skips the section number and keeps formulas of
            # the title as LaTeX ("$3+1$ spacetime")
            title = render_text(heading).restore()
            return title or None
    return None


def find_text_before(table):
    """
    Find the text block in front of an equation.

    Search order: (1) the nearest paragraph text before the equation in
    the same LaTeXML paragraph (other equations in between are skipped),
    (2) the last text block of the previous paragraph, (3) if the
    equation is the first thing of a proof: the last text block of the
    statement (theorem, lemma) that is proved.

    Parameters
    ----------
    table : bs4.Tag
        The equation table.

    Returns
    -------
    element : bs4.Tag or None
        The ``<p>`` element, or None if nothing was found.
    source : str
        Short description of where the text was found.
    """
    skipped = 0
    node = table.previous_sibling
    while node is not None:
        if is_equation_table(node):
            skipped += 1
        elif _is_text_block(node):
            note = f", {skipped} equation(s) in between" if skipped else ""
            return node, "same paragraph" + note
        node = node.previous_sibling

    # no text in this paragraph: look at the previous paragraph
    previous = table.parent.find_previous_sibling()
    if isinstance(previous, Tag) and "ltx_para" in previous.get("class", []):
        blocks = [c for c in previous.children if _is_text_block(c)]
        if blocks:
            return blocks[-1], "previous paragraph"

    # a proof that starts directly with an equation: the proved statement
    # in front of the proof is the only text that explains it
    proof = table.parent.parent
    if isinstance(proof, Tag) and "ltx_proof" in proof.get("class", []) \
            and table.parent.find_previous_sibling(class_="ltx_para") is None:
        statement = proof.find_previous_sibling()
        if isinstance(statement, Tag) and "ltx_theorem" in statement.get(
                "class", []):
            blocks = [p for p in statement.find_all("p")
                      if _is_text_block(p)]
            if blocks:
                return blocks[-1], PROOF_SOURCE
    return None, "no text found"


def find_text_after(table):
    """
    Find the text block behind an equation.

    Search order: (1) the nearest paragraph text after the equation in the
    same LaTeXML paragraph (other equations in between are skipped),
    (2) the first text block of the next paragraph.

    Parameters
    ----------
    table : bs4.Tag
        The equation table.

    Returns
    -------
    element : bs4.Tag or None
        The ``<p>`` element, or None if nothing was found.
    source : str
        Short description of where the text was found.
    """
    skipped = 0
    node = table.next_sibling
    while node is not None:
        if is_equation_table(node):
            skipped += 1
        elif _is_text_block(node):
            note = f", {skipped} equation(s) in between" if skipped else ""
            return node, "same paragraph" + note
        node = node.next_sibling

    following = table.parent.find_next_sibling()
    if isinstance(following, Tag) and "ltx_para" in following.get("class", []):
        for child in following.children:
            if is_equation_table(child):
                break  # next paragraph starts with another equation
            if _is_text_block(child):
                return child, "next paragraph"
    return None, "no text found"


def number_shared_lead_ins(contexts):
    """
    Count the equations that share one lead-in text.

    "The scalar $K_0$ and the vector $K$ can be written as [EQ1] [EQ2]":
    both equations have the same text in front of them. Each context
    gets its index in such a group (``position``) and the size of the
    group (``shared``).

    Parameters
    ----------
    contexts : list of EquationContext
        Contexts of the equations of one paper, in reading order. They
        are changed in place.
    """
    group = []
    for context in contexts + [None]:
        if (context is not None and group and context.before is not None
                and context.before is group[-1].before):
            group.append(context)
            continue
        for index, member in enumerate(group):
            member.position, member.shared = index, len(group)
        group = [context] if context is not None else []


def build_reference_index(soup):
    """
    Map HTML ids to the paragraphs that link to them.

    Parameters
    ----------
    soup : bs4.BeautifulSoup
        Parsed paper.

    Returns
    -------
    dict
        Target id -> list of ``<p>`` elements (reading order, no
        duplicates) that contain a cross reference to this id.
    """
    index = {}
    for link in soup.find_all("a", class_="ltx_ref"):
        href = link.get("href", "")
        if not href.startswith("#"):
            continue
        paragraph = link.find_parent("p")
        if paragraph is None:
            continue
        blocks = index.setdefault(href[1:], [])
        if not any(paragraph is block for block in blocks):
            blocks.append(paragraph)
    return index


class ContextFinder:
    """
    Collect the context of equations of one paper.

    Rendering a paragraph is cached, because neighbouring equations often
    share the same paragraph.

    Parameters
    ----------
    soup : bs4.BeautifulSoup
        Parsed paper.
    """

    def __init__(self, soup):
        """Index all cross references of the paper (see the class docstring)."""
        self.reference_index = build_reference_index(soup)
        self._rendered = {}  # id(element) -> RenderedText

    def render(self, element):
        """
        Render a paragraph element (cached).

        Parameters
        ----------
        element : bs4.Tag
            A ``<p>`` element.

        Returns
        -------
        RenderedText
            Text with protected formulas and reference offsets.
        """
        key = id(element)
        if key not in self._rendered:
            self._rendered[key] = render_text(element)
        return self._rendered[key]

    def find_context(self, unit):
        """
        Collect section title, neighbouring text and mentions.

        Parameters
        ----------
        unit : EquationUnit
            The equation.

        Returns
        -------
        EquationContext
            All text that belongs to the equation.
        """
        context = EquationContext(section=find_section_title(unit.table))
        before, context.before_source = find_text_before(unit.table)
        after, context.after_source = find_text_after(unit.table)
        if before is not None:
            context.before = self.render(before)
        if after is not None:
            context.after = self.render(after)

        # paragraphs that link to this equation (or to its whole block)
        seen = set()
        for target in unit.html_ids + [unit.block_id]:
            for paragraph in self.reference_index.get(target, []):
                if id(paragraph) not in seen:
                    seen.add(id(paragraph))
                    context.mentions.append(self.render(paragraph))
        return context
