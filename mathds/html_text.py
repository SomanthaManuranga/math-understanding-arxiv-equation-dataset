"""
Turn LaTeXML HTML into plain text that keeps the mathematics.

A paragraph such as ``where <math alttext="a">..</math> is a constant``
must become ``where $a$ is a constant``: the inline formulas are needed
later to connect symbols with their meaning.

Inline formulas are first replaced by neutral placeholder words
(``MATHITEM0``, ``MATHITEM1``, ...). This protects them from the sentence
splitter and the tagger (dots, commas and brackets inside LaTeX would
confuse both). The placeholders are replaced by ``$latex$`` again when a
text is written to the dataset.
"""

import re
from dataclasses import dataclass, field

from bs4 import NavigableString

#: Prefix of the placeholder words that stand for inline formulas.
MATH_PLACEHOLDER = "MATHITEM"

_PLACEHOLDER = re.compile(MATH_PLACEHOLDER + r"(\d+)")
_WHITESPACE = re.compile(r"\s+")
_DISPLAYSTYLE = re.compile(r"\\displaystyle\s*")

#: Elements whose content is not part of the running text.
_SKIPPED_TAGS = {"script", "style", "annotation", "annotation-xml",
                 "button", "svg", "img", "table", "figure"}

#: CSS classes whose content is not part of the running text
#: (footnotes, equation numbers, error markers of the converter).
_SKIPPED_CLASSES = {"ltx_note", "ltx_tag", "ltx_ERROR", "ltx_role_footnote"}


@dataclass
class RenderedText:
    """
    Plain text of an HTML element with protected formulas.

    Attributes
    ----------
    text : str
        Text in which every inline formula is a placeholder word.
    maths : list of str
        LaTeX of the formulas; ``maths[i]`` belongs to ``MATHITEM<i>``.
    nodes : list of bs4.Tag
        The ``<math>`` elements of the formulas (same order as ``maths``).
        Their MathML is used to find out which symbol a formula shows.
    refs : list of tuple
        Cross references inside the text as ``(start, end, target_id)``,
        with character offsets into ``text``. ``target_id`` is the HTML id
        the link points to (e.g. the id of an equation).
    """

    text: str = ""
    maths: list = field(default_factory=list)
    nodes: list = field(default_factory=list)
    refs: list = field(default_factory=list)

    def restore(self, text=None):
        """
        Replace the placeholders by ``$latex$``.

        Parameters
        ----------
        text : str, optional
            A piece of ``self.text`` (e.g. one sentence). By default the
            whole text.

        Returns
        -------
        str
            Text with the original inline formulas.
        """
        text = self.text if text is None else text
        return _PLACEHOLDER.sub(
            lambda m: "$" + self.maths[int(m.group(1))] + "$", text).strip()


class _TextBuilder:
    """Collect text pieces and normalise whitespace while keeping offsets."""

    def __init__(self):
        """Start with an empty text."""
        self.parts = []
        self.length = 0

    def add(self, piece):
        """
        Append a piece of text; whitespace runs become one space.

        Parameters
        ----------
        piece : str
            Text to append.
        """
        piece = _WHITESPACE.sub(" ", piece)
        # no space at the very start and no double spaces at the joins
        if self.length == 0 or self.parts[-1].endswith(" "):
            piece = piece.lstrip(" ")
        if piece:
            self.parts.append(piece)
            self.length += len(piece)


def render_text(element):
    """
    Render an HTML element as plain text with protected formulas.

    Parameters
    ----------
    element : bs4.Tag
        Any element of a LaTeXML page (paragraph, heading, caption).

    Returns
    -------
    RenderedText
        Text, the list of formulas and the cross references.
    """
    builder = _TextBuilder()
    rendered = RenderedText()

    def walk(node):
        """Append the text of ``node`` to the builder (depth first)."""
        for child in node.children:
            if isinstance(child, NavigableString):
                builder.add(str(child))
                continue
            classes = set(child.get("class", []))
            if child.name == "math":
                latex = _DISPLAYSTYLE.sub("", child.get("alttext", ""))
                latex = _WHITESPACE.sub(" ", latex).strip()
                if latex:
                    # spaces around the placeholder keep it a single word
                    builder.add(f" {MATH_PLACEHOLDER}{len(rendered.maths)} ")
                    rendered.maths.append(latex)
                    rendered.nodes.append(child)
            elif child.name in _SKIPPED_TAGS or classes & _SKIPPED_CLASSES:
                continue
            elif child.name == "br":
                builder.add(" ")
            elif (child.name == "a" and "ltx_ref" in classes
                  and child.get("href", "").startswith("#")):
                start = builder.length
                walk(child)
                rendered.refs.append(
                    (start, builder.length, child["href"][1:]))
            else:
                walk(child)

    walk(element)
    text = "".join(builder.parts)
    # "word MATHITEM3 ," -> "word MATHITEM3,"  (cosmetic, offsets of refs
    # are corrected for the removed characters)
    rendered.text, rendered.refs = _tidy_punctuation(text, rendered.refs)
    return rendered


def _tidy_punctuation(text, refs):
    """
    Remove the space before punctuation marks and shift the ref offsets.

    Parameters
    ----------
    text : str
        Rendered text.
    refs : list of tuple
        ``(start, end, target_id)`` offsets into ``text``.

    Returns
    -------
    text : str
        Tidied text.
    refs : list of tuple
        Offsets valid for the tidied text.
    """
    removed = []  # positions of deleted characters
    out = []
    for position, char in enumerate(text):
        nxt = text[position + 1] if position + 1 < len(text) else ""
        if char == " " and nxt in ",.;:)":
            removed.append(position)
            continue
        out.append(char)

    def shift(offset):
        """Map an old offset to the new text."""
        return offset - sum(1 for r in removed if r < offset)

    new_refs = [(shift(s), shift(e), target) for s, e, target in refs]
    return "".join(out).rstrip(), new_refs
