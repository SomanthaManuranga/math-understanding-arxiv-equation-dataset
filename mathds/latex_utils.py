"""
Small, rule-based helpers for LaTeX strings of equations.

All functions work on plain strings with regular expressions. No model
and no LLM is involved, so every decision can be explained in the audit
trail.
"""

import re

# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

# LaTeXML puts \displaystyle in front of every cell of an align/eqnarray
# block. It only controls the rendering size and carries no meaning.
_DISPLAYSTYLE = re.compile(r"\\displaystyle\s*")

# Explicit spacing with a dimension, e.g. \mspace{0.5mu}, \hskip 30.0pt,
# \hspace{1cm}, \kern-1pt. Pure layout, no meaning.
_DIMENSION = r"-?\s*[\d.]+\s*(?:pt|mu|em|ex|cm|mm|in|pc|sp)"
_SPACING = re.compile(
    r"\\(?:mspace|hspace\*?|vspace\*?)\s*\{[^{}]*\}"
    r"|\\(?:hskip|kern|mkern|vskip)\s*" + _DIMENSION)

# Spacing commands: \, \; \: \! \quad \qquad and the control space "\ ".
# The control space at the very end has lost its blank (surrounding
# whitespace is stripped), so a single backslash before the end counts as
# well. The look-behind keeps the line break "\\" intact.
_SPACE_COMMAND = (r"(?<!\\)\\(?:[,;:!]|qquad(?![A-Za-z])|quad(?![A-Za-z])"
                  r"|(?=\s|$))")

# Layout tokens that may surround the real content at the start / end.
_EDGE_LAYOUT = r"(?:" + _SPACE_COMMAND + r"|~|\s|&|\{\})"

# Sentence punctuation at the very end of a displayed equation
# ("... = 0," / "... = 0."). It belongs to the sentence, not to the math.
# The comma of the thin space "\," is not punctuation (look-behind).
_TRAILING_PUNCT = re.compile(r"(?:" + _EDGE_LAYOUT + r")*(?<!\\)([,.;:])(?:"
                             + _EDGE_LAYOUT + r")*$")

# Spacing that is left at the very end of the equation ("x=0\,").
_TRAILING_SPACE = re.compile(r"(?:" + _SPACE_COMMAND + r"|~|\s)+$")

# Relation symbols: a line that STARTS with one of them cannot be a new
# equation, it continues the previous line.
RELATIONS = (
    r"=", r":=", r"<", r">", r"\leq", r"\geq", r"\le", r"\ge", r"\leqslant",
    r"\geqslant", r"\neq", r"\ne", r"\approx", r"\simeq", r"\sim", r"\cong",
    r"\equiv", r"\propto", r"\ll", r"\gg", r"\lesssim", r"\gtrsim",
    r"\to", r"\rightarrow", r"\longrightarrow", r"\mapsto", r"\Rightarrow",
    r"\Longrightarrow", r"\Leftrightarrow", r"\implies", r"\iff",
    r"\in", r"\subset", r"\subseteq", r"\coloneqq", r"\triangleq",
)

# Binary operators: a line that starts with one of them is normally a
# continuation as well ("... \\ + c x^2").
BINARY_OPERATORS = (
    r"+", r"-", r"\pm", r"\mp", r"\times", r"\cdot", r"\otimes", r"\oplus",
    r"\cup", r"\cap", r"\wedge", r"\vee", r"\circ", r"\ast", r"*", r"/",
)

# Commands that only draw dots; a line that contains nothing else is a
# filler line ("\vdots") and not an equation of its own.
_FILLER = re.compile(r"\\(?:vdots|cdots|ldots|dots|ddots|dotsc|dotsb)"
                     r"|\\(?:quad|qquad|,|;|:|!| )|[\s.,;:&{}~]")


def _token_alternation(tokens):
    """
    Build a regex alternation for LaTeX tokens, longest token first.

    Command tokens such as ``\\le`` get a negative look-ahead for letters,
    so that ``\\le`` does not match the beginning of ``\\left``.

    Parameters
    ----------
    tokens : iterable of str
        Symbols (``"="``) or commands (``"\\\\leq"``).

    Returns
    -------
    str
        Regular expression source.
    """
    parts = []
    for token in sorted(tokens, key=len, reverse=True):
        escaped = re.escape(token)
        if token.startswith("\\"):
            escaped += r"(?![A-Za-z])"
        parts.append(escaped)
    return "(?:" + "|".join(parts) + ")"


_REL = _token_alternation(RELATIONS)
_BIN = _token_alternation(BINARY_OPERATORS)
# "<" and ">" are NOT accepted as leading relations: a line that starts
# with "<" is more often a bra/expectation value ("<x> = ...") than a
# continuation, so we prefer not to merge in this ambiguous case.
# Logical connectives are excluded as well: "\implies x = 3" is a new,
# derived statement with its own relation (and often its own number).
_NOT_LEADING = ("<", ">", r"\Rightarrow", r"\Longrightarrow",
                r"\Leftrightarrow", r"\implies", r"\iff")
_LEAD_REL = _token_alternation(t for t in RELATIONS if t not in _NOT_LEADING)
# A continuation line may also start with the invisible bracket
# "\\left." that closes a bracket opened on the previous line
# ("\\left\\{ a \\right. \\\\ \\left. + b \\right\\}").
_LEAD_LAYOUT = r"(?:" + _EDGE_LAYOUT + r"|\\left\s*\.)"
_LEADING_REL = re.compile(r"^" + _LEAD_LAYOUT + r"*(" + _LEAD_REL + r")")
_LEADING_BIN = re.compile(r"^" + _LEAD_LAYOUT + r"*(" + _BIN + r")")
_TRAILING_OP = re.compile(r"(" + _REL + r"|" + _BIN + r")"
                          + _EDGE_LAYOUT + r"*$")
_ANY_REL = re.compile(_REL)


def clean_latex(latex):
    """
    Remove layout-only parts from the LaTeX of a displayed equation.

    Steps: (1) drop ``\\displaystyle``, (2) drop spacing commands with an
    explicit dimension, (3) collapse whitespace, (4) strip sentence
    punctuation and spacing commands at the end of the equation.
    ``\\right.`` and ``\\left.`` (invisible delimiters) and ``...`` are
    never touched.

    Parameters
    ----------
    latex : str
        Raw LaTeX as stored by LaTeXML in the ``alttext`` attribute.

    Returns
    -------
    cleaned : str
        Cleaned LaTeX.
    notes : list of str
        Short descriptions of what was removed (for the audit trail).
    """
    notes = []
    latex, n_display = _DISPLAYSTYLE.subn("", latex)
    if n_display:
        notes.append(f"removed {n_display}x \\displaystyle")
    latex, n_space = _SPACING.subn(" ", latex)
    if n_space:
        notes.append(f"removed {n_space}x fixed-size spacing")
    latex = " ".join(latex.split())

    # Strip trailing punctuation, possibly several ("x=0\,,").
    while True:
        match = _TRAILING_PUNCT.search(latex)
        if not match:
            break
        head = latex[:match.start()]
        # "\right." / "\left." are delimiters, ".." is an ellipsis.
        if match.group(1) == "." and (
                head.endswith(("\\right", "\\left", "."))):
            break
        notes.append(f"stripped trailing '{match.group(1)}'")
        latex = head.rstrip()
    # spacing at the very end ("x=0\,", "x=0\ ") has no meaning either
    latex, n_tail = _TRAILING_SPACE.subn("", latex.strip())
    if n_tail and latex:
        notes.append("removed spacing at the end")
    return latex.strip(), notes


def leading_operator(latex):
    """
    Return the relation or binary operator a LaTeX line starts with.

    Parameters
    ----------
    latex : str
        LaTeX of one line of a multi-line block (cleaned or raw).

    Returns
    -------
    kind : str or None
        ``"relation"``, ``"binary"`` or None if the line starts with
        something else.
    operator : str or None
        The matched operator, e.g. ``"="`` or ``"\\\\times"``.
    """
    latex = _DISPLAYSTYLE.sub("", latex)
    match = _LEADING_REL.match(latex)
    if match:
        return "relation", match.group(1)
    match = _LEADING_BIN.match(latex)
    if match:
        return "binary", match.group(1)
    return None, None


def trailing_operator(latex):
    """
    Return the relation or binary operator a LaTeX line ends with.

    Parameters
    ----------
    latex : str
        LaTeX of one line.

    Returns
    -------
    str or None
        The operator at the end of the line (``"x ="`` -> ``"="``), or None.
    """
    match = _TRAILING_OP.search(_DISPLAYSTYLE.sub("", latex))
    return match.group(1) if match else None


def has_relation(latex):
    """
    Check whether a LaTeX string contains any relation symbol.

    Used to tell a continuation line (``"- \\\\frac{1}{2} x"``) from a new
    equation that merely starts with a sign (``"-\\\\Delta u = f"``).

    Parameters
    ----------
    latex : str
        LaTeX of one line.

    Returns
    -------
    bool
        True if a relation such as ``=``, ``\\\\leq`` or ``\\\\to`` occurs.
    """
    return bool(_ANY_REL.search(latex))


def is_filler(latex):
    """
    Check whether a LaTeX line contains only dots, spacing or punctuation.

    Parameters
    ----------
    latex : str
        LaTeX of one line, e.g. ``"\\\\vdots"``.

    Returns
    -------
    bool
        True if nothing meaningful remains after removing filler tokens.
    """
    rest = _SPACING.sub("", _DISPLAYSTYLE.sub("", latex))
    return _FILLER.sub("", rest) == ""
