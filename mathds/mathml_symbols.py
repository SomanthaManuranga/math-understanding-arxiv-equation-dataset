r"""
Find mathematical symbols in the MathML of a formula.

Why MathML and not the LaTeX string
-----------------------------------
The arXiv HTML pages (LaTeXML) contain every formula twice: as LaTeX
(``alttext``) and as Presentation MathML. In the MathML the converter has
already decided what each piece of the formula is:

* ``<mi>``  identifier  (``H``, ``\beta``, ``om``)       -> symbol candidate
* ``<mo>``  operator    (``+``, ``=``, ``\sum``, ``(``)  -> omitted
* ``<mn>``  number      (``2``, ``0.5``)                 -> omitted
* ``<msub>``, ``<msup>``, ``<mover>`` ... show how pieces are combined.

So "elementary operators shall be omitted" (task description) is solved
by the structure of the document and not by a hand-written list of
operators, and ``{\cal H}`` and ``\mathcal{H}`` give the same symbol
because both are the same MathML character.

Compound symbols
----------------
A symbol is the *largest* unit that belongs together:

* subscripts are part of the symbol:        ``H_{\mathrm{om}}``, ``x_{i}``
* accents are part of the symbol:           ``\tilde{H}``, ``\hat{a}``
* superscripts are part of the symbol only if they are markers
  (dagger, star, prime, ``(n)``, ``+``/``-``, ``T``): ``a^{\dagger}``.
  Every other superscript is a power: ``x^{2}`` is the symbol ``x``.

For every compound symbol the *base* (symbol without sub/superscripts)
is reported as well, because papers often explain only the base
("the Hamiltonian $H$") and use it with different indices.
"""

import re
import unicodedata
from dataclasses import dataclass

from bs4 import Tag

#: Names of standard functions. LaTeXML writes them as identifiers
#: (``<mi>sin</mi>``), but they are elementary operators in the sense of
#: the task. The list is LaTeX's set of "log-like" functions plus common
#: extensions of the amsmath world.
FUNCTION_NAMES = {
    "arccos", "arcsin", "arctan", "arg", "cos", "cosh", "cot", "coth",
    "csc", "deg", "det", "dim", "exp", "gcd", "hom", "inf", "ker", "lg",
    "lim", "liminf", "limsup", "ln", "log", "max", "min", "Pr", "sec",
    "sin", "sinh", "sup", "tan", "tanh", "Tr", "tr", "Re", "Im", "sgn",
    "sign", "diag", "rank", "span", "erf", "erfc", "argmin", "argmax",
    "mod", "Var", "Cov", "var", "cov", "vec", "supp", "card", "const",
    "int", "sech", "csch", "arcsinh", "arccosh", "arctanh", "sinc",
}

#: Plain words that authors type inside formulas ("x if y", "a and b").
TEXT_WORDS = {
    "if", "and", "or", "for", "otherwise", "with", "in", "where", "when",
    "else", "then", "on", "at", "all", "is", "as", "to", "of", "the",
    "not", "any", "each", "every", "such", "that", "by", "st", "iff",
}

#: Letter-like characters that are operators: real part, imaginary part.
_OPERATOR_LETTERS = {"\u211c", "\u2111"}

#: Invisible operators of MathML (function application, invisible times).
INVISIBLE = {"\u2061", "\u2062", "\u2063", "\u2064", "\u200b", ""}

#: Accent characters above a symbol -> LaTeX accent command.
ACCENTS = {
    "~": "tilde", "\u02dc": "tilde", "\u223c": "tilde",
    "^": "hat", "\u02c6": "hat", "\u0302": "hat",
    "\u00af": "bar", "\u203e": "bar", "\u02c9": "bar", "-": "bar",
    "\u2192": "vec", "\u20d7": "vec", "\u21c0": "vec",
    "\u02d9": "dot", "\u00a8": "ddot", "\u02d8": "breve",
    "\u02c7": "check", "\u00b4": "acute", "`": "grave",
}

#: Operators that may stand in a sub- or superscript -> LaTeX.
_OPERATOR_LATEX = {
    "\u2020": r"\dagger", "\u2021": r"\ddagger", "\u2217": "*", "*": "*",
    "\u22c6": r"\star", "\u2032": r"\prime", "\u2033": r"\prime\prime",
    "\u2034": r"\prime\prime\prime", "\u2212": "-", "\u00b1": r"\pm",
    "\u2213": r"\mp", "\u22a4": r"\top", "\u22a5": r"\perp",
    "\u2225": r"\parallel", "\u2191": r"\uparrow", "\u2193": r"\downarrow",
    "\u2192": r"\rightarrow", "\u2190": r"\leftarrow", "\u221e": r"\infty",
    "\u2218": r"\circ", "\u22c5": r"\cdot", "\u00d7": r"\times",
    "\u27e8": r"\langle", "\u27e9": r"\rangle", "\u2260": r"\neq",
    "\u2264": r"\leq", "\u2265": r"\geq", "\u2208": r"\in",
    "\u2297": r"\otimes", "\u2295": r"\oplus", "\u2026": r"\ldots",
    "\u22ef": r"\cdots", "\u2205": r"\emptyset", "\u2113": r"\ell",
}

#: Superscripts that mark a variant of a symbol instead of a power.
_MARKER_OPERATORS = {
    "\u2020", "\u2021", "\u2217", "*", "\u22c6", "\u2032", "\u2033",
    "\u2034", "\u2212", "-", "+", "\u00b1", "\u2213", "\u22a4", "\u22a5",
    "\u2225", "\u2191", "\u2193",
}

#: Relations that introduce a definition: "x = ...", "x := ...".
DEFINING_RELATIONS = {"=", ":=", "\u2261", "\u225c", "\u2254", "\u225d",
                      "\u2208"}

#: Punctuation that may close a formula inside a sentence.
_PUNCTUATION = {",", ".", ";", ":"}

#: Elements that only wrap their content.
_WRAPPERS = {"semantics", "mrow", "mstyle", "mpadded", "math"}

#: Elements that are never part of the visible formula.
_IGNORED = {"annotation", "annotation-xml", "mphantom", "mspace"}

#: Unicode letters with an irregular name -> LaTeX.
_SPECIAL_LETTERS = {
    "\u210f": r"\hbar", "\u2113": r"\ell", "\u0131": r"\imath",
    "\u0237": r"\jmath", "\u03d5": r"\phi", "\u03c6": r"\varphi",
    "\u03f5": r"\epsilon", "\u03b5": r"\varepsilon",
    "\u03d1": r"\vartheta", "\u03d6": r"\varpi", "\u03f1": r"\varrho",
    "\u03c2": r"\varsigma", "\u03f0": r"\varkappa", "\u210e": "h",
    "\u2135": r"\aleph", "\u2118": r"\wp",
}

#: Font styles in Unicode character names -> LaTeX command. Order matters
#: (longest name first).
_STYLES = (
    ("SANS-SERIF BOLD ITALIC", r"\mathsf"), ("SANS-SERIF BOLD", r"\mathsf"),
    ("SANS-SERIF ITALIC", r"\mathsf"), ("SANS-SERIF", r"\mathsf"),
    ("BOLD ITALIC", r"\boldsymbol"), ("BOLD SCRIPT", r"\mathcal"),
    ("BOLD FRAKTUR", r"\mathfrak"), ("DOUBLE-STRUCK ITALIC", r"\mathbb"),
    ("DOUBLE-STRUCK", r"\mathbb"), ("BLACK-LETTER", r"\mathfrak"),
    ("BOLD", r"\mathbf"), ("ITALIC", None), ("SCRIPT", r"\mathcal"),
    ("FRAKTUR", r"\mathfrak"), ("MONOSPACE", r"\mathtt"),
)

#: Styles given by the ``mathvariant`` attribute -> LaTeX command.
_VARIANTS = {
    "normal": r"\mathrm", "bold": r"\mathbf", "bold-italic": r"\boldsymbol",
    "script": r"\mathcal", "bold-script": r"\mathcal",
    "double-struck": r"\mathbb", "fraktur": r"\mathfrak",
    "bold-fraktur": r"\mathfrak", "sans-serif": r"\mathsf",
    "bold-sans-serif": r"\mathsf", "monospace": r"\mathtt",
}

#: Capital Greek letters that look like Latin letters (no LaTeX command).
_LATIN_LOOKING = {
    "ALPHA": "A", "BETA": "B", "EPSILON": "E", "ZETA": "Z", "ETA": "H",
    "IOTA": "I", "KAPPA": "K", "MU": "M", "NU": "N", "OMICRON": "O",
    "RHO": "P", "TAU": "T", "CHI": "X",
}

#: Greek letter names in Unicode -> LaTeX command name, where they differ.
_GREEK_RENAMED = {"lamda": "lambda", "epsilon": "varepsilon",
                  "phi": "varphi", "omicron": "o", "varsigma": "varsigma"}

#: Symbol-variants of Greek letters in the mathematical alphabets.
_GREEK_SYMBOL_FORMS = {
    "EPSILON SYMBOL": r"\epsilon", "PHI SYMBOL": r"\phi",
    "THETA SYMBOL": r"\vartheta", "PI SYMBOL": r"\varpi",
    "RHO SYMBOL": r"\varrho", "KAPPA SYMBOL": r"\varkappa",
}


@dataclass(frozen=True)
class Symbol:
    r"""
    One symbol found in a formula.

    Attributes
    ----------
    name : str
        Canonical LaTeX of the complete symbol, e.g. ``H_{\mathrm{om}}``.
    base : str
        The symbol without sub- and superscripts, e.g. ``H``. Equal to
        ``name`` for simple symbols.
    role : str
        ``"main"`` for a symbol of the formula itself, ``"index"`` for a
        symbol that only appears inside a subscript.
    """

    name: str
    base: str
    role: str = "main"


# ---------------------------------------------------------------------------
# MathML -> LaTeX for small pieces (symbols and their scripts)
# ---------------------------------------------------------------------------

def letter_to_latex(char):
    r"""
    Translate one Unicode letter into LaTeX.

    The translation uses the official Unicode character name, e.g.
    ``GREEK SMALL LETTER BETA`` -> ``\beta`` and ``MATHEMATICAL SCRIPT
    CAPITAL H`` -> ``\mathcal{H}``. This covers all Greek letters and all
    mathematical alphabets without a hand-written table per letter.

    Parameters
    ----------
    char : str
        A single character.

    Returns
    -------
    str
        LaTeX for the character; the character itself if no rule applies.
    """
    if char.isascii():
        return char
    if char in _SPECIAL_LETTERS:
        return _SPECIAL_LETTERS[char]
    if char in _OPERATOR_LATEX:
        return _OPERATOR_LATEX[char]
    name = unicodedata.name(char, "").replace("FINAL SIGMA", "VARSIGMA")
    for word in ("MATHEMATICAL ", "GREEK ", "LETTER "):
        name = name.replace(word, "")
    style = None
    for prefix, command in _STYLES:
        if name.startswith(prefix + " "):
            style, name = command, name[len(prefix) + 1:]
            break

    parts = name.split()
    if name in _GREEK_SYMBOL_FORMS:
        body = _GREEK_SYMBOL_FORMS[name]
    elif len(parts) == 2 and parts[0] in ("CAPITAL", "SMALL"):
        case, letter = parts
        if len(letter) == 1:                      # Latin letter in a font
            body = letter if case == "CAPITAL" else letter.lower()
        elif case == "CAPITAL" and letter in _LATIN_LOOKING:
            body = _LATIN_LOOKING[letter]
        elif letter.isalpha():                    # Greek letter
            greek = letter.lower()
            if case == "CAPITAL":
                body = "\\" + greek.capitalize()
            else:
                # \\epsilon / \\phi have their own characters in Unicode
                body = "\\" + _GREEK_RENAMED.get(greek, greek)
        else:
            return char
    else:
        return char
    if style is None:
        return body
    if style == r"\mathbf" and body.startswith("\\"):
        style = r"\boldsymbol"                    # bold Greek letters
    return f"{style}{{{body}}}"


_CONTROL_WORD_END = re.compile(r"\\[A-Za-z]+$")


def _concat(parts):
    r"""
    Join LaTeX pieces without gluing a command to a following letter.

    ``\ldots`` followed by ``x`` must become ``\ldots x``, because
    ``\ldotsx`` would be a different (unknown) command.

    Parameters
    ----------
    parts : iterable of str
        LaTeX pieces in order.

    Returns
    -------
    str
        The joined LaTeX.
    """
    out = ""
    for part in parts:
        if out and part and part[0].isalpha() and _CONTROL_WORD_END.search(out):
            out += " "
        out += part
    return out


def identifier_to_latex(node):
    r"""
    Translate an ``<mi>`` element into LaTeX.

    Parameters
    ----------
    node : bs4.Tag
        An ``<mi>`` element.

    Returns
    -------
    str
        LaTeX, e.g. ``\omega``, ``\mathrm{om}`` (upright multi-letter
        label) or ``\mathbf{x}``.
    """
    text = node.get_text().strip()
    variant = node.get("mathvariant", "")
    if len(text) > 1 and text.isascii():
        # several letters in one <mi> are printed upright: a text label
        command = _VARIANTS.get(variant, r"\mathrm")
        return f"{command}{{{text}}}"
    body = _concat(letter_to_latex(char) for char in text)
    if len(text) == 1 and text.isascii() and variant in _VARIANTS:
        return f"{_VARIANTS[variant]}{{{body}}}"
    return body


def _children(node):
    """Return the element children of ``node`` that are visible math."""
    return [child for child in node.children
            if isinstance(child, Tag) and child.name not in _IGNORED]


def to_latex(node):
    r"""
    Translate a small MathML subtree (a symbol or a script) into LaTeX.

    The function is only used for symbols and their sub/superscripts,
    not for whole equations (their LaTeX comes from ``alttext``).

    Parameters
    ----------
    node : bs4.Tag
        MathML element.

    Returns
    -------
    str
        LaTeX without spaces.
    """
    name = node.name
    kids = _children(node)
    if name == "mi":
        return identifier_to_latex(node)
    if name == "mn":
        return node.get_text().strip()
    if name == "mo":
        text = node.get_text().strip()
        if text in INVISIBLE:
            return ""
        return _OPERATOR_LATEX.get(text, text)
    if name == "mtext":
        return "\\text{" + " ".join(node.get_text().split()) + "}"
    if name == "msub" and len(kids) == 2:
        return f"{to_latex(kids[0])}_{{{to_latex(kids[1])}}}"
    if name == "msup" and len(kids) == 2:
        return f"{to_latex(kids[0])}^{{{to_latex(kids[1])}}}"
    if name == "msubsup" and len(kids) == 3:
        return (f"{to_latex(kids[0])}_{{{to_latex(kids[1])}}}"
                f"^{{{to_latex(kids[2])}}}")
    if name == "mover" and len(kids) == 2 and _accent_command(kids[1]):
        return f"\\{_accent_command(kids[1])}{{{to_latex(kids[0])}}}"
    if name == "mfrac" and len(kids) == 2:
        return f"\\frac{{{to_latex(kids[0])}}}{{{to_latex(kids[1])}}}"
    if name == "msqrt":
        return "\\sqrt{" + _concat(to_latex(k) for k in kids) + "}"
    return _concat(to_latex(kid) for kid in kids)


# ---------------------------------------------------------------------------
# What is a symbol?
# ---------------------------------------------------------------------------

def _unwrap(node):
    """
    Remove wrapper elements that contain exactly one element.

    Parameters
    ----------
    node : bs4.Tag
        MathML element.

    Returns
    -------
    bs4.Tag
        The innermost element that is not a one-child wrapper.
    """
    while node.name in _WRAPPERS:
        kids = _children(node)
        if len(kids) != 1:
            break
        node = kids[0]
    return node


def _accent_command(node):
    """Return the LaTeX accent name for an accent ``<mo>``, else None."""
    node = _unwrap(node)
    if node.name != "mo":
        return None
    return ACCENTS.get(node.get_text().strip())


def is_identifier(node):
    """
    Check whether an ``<mi>`` element is a real symbol.

    Function names ("sin"), plain words ("if") and non-letters (the
    infinity sign) are no symbols.

    Parameters
    ----------
    node : bs4.Tag
        MathML element.

    Returns
    -------
    bool
        True for an identifier with a possible non-trivial meaning.
    """
    if node.name != "mi":
        return False
    text = node.get_text().strip()
    if not text or text in FUNCTION_NAMES or text.lower() in TEXT_WORDS:
        return False
    if text in _OPERATOR_LETTERS:
        return False
    # Unicode category "L*" = letter. Excludes e.g. the infinity sign.
    return unicodedata.category(text[0]).startswith("L")


def is_marker(node):
    r"""
    Check whether a superscript marks a variant instead of a power.

    Markers are: dagger, star, prime, plus/minus, arrows, the transpose
    ``T``, an upright text label and a label in brackets like ``(n)``.

    Parameters
    ----------
    node : bs4.Tag
        The superscript element.

    Returns
    -------
    bool
        True if the superscript belongs to the name of the symbol.
    """
    node = _unwrap(node)
    if node.name == "mo":
        return node.get_text().strip() in _MARKER_OPERATORS
    if node.name == "mi":
        text = node.get_text().strip()
        return text == "T" or (len(text) > 1 and text.isascii())
    if node.name == "mrow":
        kids = _children(node)
        texts = [k.get_text().strip() for k in kids]
        # "(n)" - a bracketed label
        if len(kids) >= 3 and texts[0] == "(" and texts[-1] == ")":
            return True
        # several markers in a row, e.g. two primes
        return bool(kids) and all(
            k.name == "mo" and t in _MARKER_OPERATORS | INVISIBLE
            for k, t in zip(kids, texts))
    return False


def base_latex(node):
    r"""
    Return the LaTeX of a symbol base: a letter, possibly with an accent.

    Parameters
    ----------
    node : bs4.Tag
        MathML element.

    Returns
    -------
    str or None
        E.g. ``H`` or ``\tilde{H}``; None if the element is no base.
    """
    node = _unwrap(node)
    if is_identifier(node):
        return identifier_to_latex(node)
    if node.name == "mover":
        kids = _children(node)
        if len(kids) == 2 and _accent_command(kids[1]):
            inner = base_latex(kids[0])
            if inner is not None:
                return f"\\{_accent_command(kids[1])}{{{inner}}}"
    return None


def symbol_parts(node):
    r"""
    Analyse an element as a (possibly compound) symbol.

    Parameters
    ----------
    node : bs4.Tag
        MathML element.

    Returns
    -------
    tuple or None
        ``(name, base, scripts)``: the canonical LaTeX of the full
        symbol, of its base, and the list of script elements that should
        be searched for further symbols (subscripts and powers). None if
        the element is not a symbol.
    """
    node = _unwrap(node)
    base = base_latex(node)
    if base is not None:
        return base, base, []
    kids = _children(node)
    if node.name == "msub" and len(kids) == 2:
        inner = symbol_parts(kids[0])
        if inner is None:
            return None
        name, base, scripts = inner
        return f"{name}_{{{to_latex(kids[1])}}}", base, scripts + [kids[1]]
    if node.name == "msup" and len(kids) == 2 and is_marker(kids[1]):
        inner = symbol_parts(kids[0])
        if inner is None:
            return None
        name, base, scripts = inner
        return f"{name}^{{{to_latex(kids[1])}}}", base, scripts
    if node.name == "msubsup" and len(kids) == 3:
        inner = symbol_parts(kids[0])
        if inner is None:
            return None
        name, base, scripts = inner
        name = f"{name}_{{{to_latex(kids[1])}}}"
        scripts = scripts + [kids[1]]
        if is_marker(kids[2]):
            name += f"^{{{to_latex(kids[2])}}}"
        else:
            scripts.append(kids[2])    # a power: search it for symbols
        return name, base, scripts
    return None


def find_symbols(math):
    r"""
    Find all symbols of one formula.

    Parameters
    ----------
    math : bs4.Tag
        A ``<math>`` element (or any MathML element).

    Returns
    -------
    list of Symbol
        Symbols in reading order, without duplicates. For
        ``H_{\mathrm{om}}=\hbar\omega a^{\dagger}a`` the result is
        ``H_{\mathrm{om}}`` (base ``H``), ``\hbar``, ``\omega``,
        ``a^{\dagger}`` (base ``a``) and ``a``.
    """
    found = {}

    def visit(node, in_script):
        """Collect the symbols below ``node`` (depth first)."""
        if not isinstance(node, Tag) or node.name in _IGNORED:
            return
        parts = symbol_parts(node) if node.name != "math" else None
        if parts is not None:
            name, base, scripts = parts
            # A multi-letter label inside a subscript ("om" in H_om) is
            # part of the compound symbol, not a symbol of its own.
            label = in_script and name.startswith("\\mathrm{")
            if not label:
                role = "index" if in_script else "main"
                found.setdefault(name, Symbol(name, base, role))
            for script in scripts:
                visit(script, True)
            return
        if node.name in ("mi", "mo", "mn", "mtext"):
            return
        kids = _children(node)
        if node.name in ("msub", "msup", "msubsup") and kids:
            # scripts of a larger expression, e.g. the label "mec" of a
            # ket: the base is searched normally, the scripts as scripts
            visit(kids[0], in_script)
            for script in kids[1:]:
                visit(script, in_script or not is_marker(script))
            return
        for child in kids:
            visit(child, in_script)

    visit(math, False)
    return list(found.values())


# ---------------------------------------------------------------------------
# The symbol a short formula "is about" (for formulas inside sentences)
# ---------------------------------------------------------------------------

def _operator_text(node):
    """Return the text of an ``<mo>`` (wrappers removed), else None."""
    node = _unwrap(node)
    return node.get_text().strip() if node.name == "mo" else None


def _strip_punctuation(node):
    """
    Remove sentence punctuation at the end of a formula.

    Parameters
    ----------
    node : bs4.Tag
        MathML element.

    Returns
    -------
    bs4.Tag
        The formula without the trailing comma or full stop.
    """
    node = _unwrap(node)
    while node.name == "mrow":
        kids = _children(node)
        if len(kids) == 2 and _operator_text(kids[1]) in _PUNCTUATION:
            node = _unwrap(kids[0])
        else:
            break
    return node


def _single_symbol(node):
    r"""
    Read an element as one symbol, a function call or a ket.

    Parameters
    ----------
    node : bs4.Tag
        MathML element.

    Returns
    -------
    tuple or None
        ``(Symbol, form)`` with form ``"symbol"`` (``H``), ``"function"``
        (``f(x)``) or ``"ket"`` (``|\psi\rangle``); None otherwise.
    """
    node = _unwrap(node)
    parts = symbol_parts(node)
    if parts is not None:
        return Symbol(parts[0], parts[1]), "symbol"
    if node.name != "mrow":
        return None
    kids = [k for k in _children(node)
            if _operator_text(k) not in INVISIBLE or _operator_text(k) is None]
    texts = [_operator_text(k) for k in kids]
    # f(x): symbol followed by one bracketed argument list
    if len(kids) == 2:
        head = symbol_parts(kids[0])
        argument = _unwrap(kids[1])
        inner = _children(argument) if argument.name == "mrow" else []
        if (head is not None and len(inner) >= 2
                and _operator_text(inner[0]) == "("
                and _operator_text(inner[-1]) == ")"):
            # "\\rho(t=0)" or "f(0)" is the symbol at one special value:
            # words around it describe that value, not the symbol
            special = any(
                element.name == "mn"
                or (element.name == "mo" and element.get_text().strip()
                    in DEFINING_RELATIONS)
                for element in argument.find_all(["mn", "mo"]))
            if not special:
                return Symbol(head[0], head[1]), "function"
    # |psi> or <psi|
    if len(kids) == 3 and (
            (texts[0] == "|" and texts[2] == "\u27e9")
            or (texts[0] == "\u27e8" and texts[2] == "|")):
        inner = _single_symbol(kids[1])
        if inner is not None:
            return inner[0], "ket"
    return None


def leading_symbol(math):
    r"""
    Find the one symbol that a short formula stands for.

    Formulas inside a sentence are often just a symbol ("the mass $m$")
    or a symbol with its definition ("the detuning $d=2\delta/\kappa$").
    In both cases the surrounding words describe this one symbol.

    Parameters
    ----------
    math : bs4.Tag
        A ``<math>`` element.

    Returns
    -------
    symbol : Symbol or None
        The symbol, or None if the formula is a larger expression.
    form : str
        ``"symbol"``, ``"function"``, ``"ket"`` or ``"definition"``
        (symbol on the left of ``=``); ``""`` if there is no symbol.
    """
    node = _strip_punctuation(math)
    single = _single_symbol(node)
    if single is not None:
        return single
    if node.name != "mrow":
        return None, ""
    kids = _children(node)
    # "lhs = rhs": the first relation at the top level splits the formula
    for position, kid in enumerate(kids):
        if _operator_text(kid) in DEFINING_RELATIONS and position > 0:
            left = kids[:position]
            leaves = [leaf for kid in kids[position + 1:]
                      for leaf in ([kid] + kid.find_all(True))
                      if leaf.name in ("mi", "mn", "mtext")]
            only_numbers = bool(leaves) and all(
                leaf.name == "mn" for leaf in leaves)
            if len(left) == 1 and not only_numbers:
                single = _single_symbol(left[0])
                if single is not None:
                    return single[0], "definition"
            break
    return None, ""
