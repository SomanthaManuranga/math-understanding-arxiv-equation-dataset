r"""
Structure of a LaTeX formula as a bag of symbol-pair features.

Two formulas can only be compared if their two-dimensional structure is
known: ``x^{2}`` and ``x_{2}`` contain the same characters but mean
different things. This module follows the idea of the Tangent formula
search engine (symbol layout trees and symbol pairs; Zanibbi et al.,
SIGIR 2016):

1. :func:`tokenize_latex` splits the LaTeX string into tokens, removes
   layout commands and maps synonyms to one spelling (``\le`` -> ``\leq``).
2. :func:`parse_formula` builds a *symbol layout tree*. Every node is one
   symbol; the labelled edges say where the next symbol is printed:

   ====  =====================================================
   edge  position of the child
   ====  =====================================================
   n     next symbol on the same line
   a     above (superscript)
   b     below (subscript)
   o     over (numerator of a fraction)
   u     under (denominator of a fraction)
   w     within (argument of a root or an accent)
   ====  =====================================================

3. :func:`formula_features` lists the symbols and all pairs of symbols
   that are connected by a path of at most :data:`WINDOW` edges. Every
   pair exists in two versions: *exact* (``E``: the symbols as printed)
   and *unified* (``U``: every variable replaced by ``V``, every number
   by ``N``). The unified version makes ``a^{2}+b^{2}`` and
   ``x^{2}+y^{2}`` similar although no letter is shared.

LaTeXML writes LaTeX in a regular form (``x_{k}``, ``\frac{a}{b}``), so
a small hand-written parser is sufficient. Unknown commands become
ordinary symbols; the parser never fails on unexpected input.
"""

import re
from collections import Counter

#: Maximum number of edges between the two symbols of a pair.
WINDOW = 2

_TOKEN = re.compile(r"\\[A-Za-z]+|\\.|\d+(?:\.\d+)?|\S")


def _commands(names):
    """Turn "frac sqrt" into the set {"\\frac", "\\sqrt"}."""
    return {"\\" + name for name in names.split()}


#: Commands that only change spacing, size or style of the printout.
LAYOUT = _commands(
    "left right displaystyle textstyle scriptstyle scriptscriptstyle "
    "limits nolimits ignorespaces big Big bigg Bigg bigl bigr Bigl Bigr "
    "biggl biggr Biggl Biggr quad qquad hfil hfill small boldmath rm cal "
    "bf it sf tt lx nonumber notag") | {
        "\\,", "\\;", "\\:", "\\!", "\\ ", "\\>", "~"}

#: Commands whose argument is dropped together with the command.
DROPPED_WITH_ARGUMENT = _commands("hphantom phantom vphantom ref label "
                                  "tag hspace vspace")

#: Different spellings of the same symbol.
SYNONYMS = {
    "\\le": "\\leq", "\\leqslant": "\\leq", "\\ge": "\\geq",
    "\\geqslant": "\\geq", "\\ne": "\\neq", "\\to": "\\rightarrow",
    "\\longrightarrow": "\\rightarrow", "\\dfrac": "\\frac",
    "\\tfrac": "\\frac", "\\cfrac": "\\frac", "\\lvert": "|",
    "\\rvert": "|", "\\mid": "|", "\\vert": "|", "\\ast": "*",
    "\\dots": "\\ldots", "\\cdots": "\\ldots", "\\dotsc": "\\ldots",
    "\\dotsb": "\\ldots", "\\coloneqq": ":=", "\\triangleq": ":=",
    "\\lVert": "\\|", "\\rVert": "\\|", "\\Vert": "\\|",
    "\\widehat": "\\hat", "\\widetilde": "\\tilde", "\\bar": "\\overline",
    "\\boldsymbol": "\\bm", "\\mathbf": "\\bm", "\\mathbbm": "\\mathbb",
    "\\mathds": "\\mathbb", "\\cr": "\\\\",
    "\\textrm": "\\text", "\\mbox": "\\text", "\\operatorname": "\\text",
    "\\mathop": "\\text", "\\textbf": "\\text", "\\textit": "\\text",
}

#: Fractions and similar two-argument commands: symbol of the node.
TWO_ARGUMENTS = {"\\frac": "\\frac", "\\binom": "\\binom",
                 "\\stackrel": "\\stackrel"}

#: Infix forms "{a \over b}".
INFIX = {"\\over": "\\frac", "\\choose": "\\binom"}

#: Font commands: "\mathcal{H}" is one symbol.
FONTS = _commands("bm mathrm mathcal mathbb mathfrak mathsf mathit "
                  "mathscr mathtt")

#: Accents: "\hat{a}" is one symbol.
ACCENTS = _commands("hat tilde overline vec dot ddot breve check acute "
                    "grave underline overrightarrow overleftarrow")

#: Commands that hold words, not mathematics.
TEXT = {"\\text"}

#: Commands that draw something around a formula; the formula is read
#: as if the command was not there.
TRANSPARENT = _commands("underbrace overbrace boxed")

#: Token that ends a row of a matrix or a line of a multi-line equation.
#: The alignment mark "&" is skipped: the cells of a row and the two
#: halves of an aligned line stay on one line.
LINE_BREAK = "\\\\"

#: Greek letters (variables for the unified features).
GREEK = _commands(
    "alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta "
    "iota kappa lambda mu nu xi pi varpi rho varrho sigma varsigma tau "
    "upsilon phi varphi chi psi omega Gamma Delta Theta Lambda Xi Pi "
    "Sigma Upsilon Phi Psi Omega ell hbar wp")

_NUMBER = re.compile(r"\d+(?:\.\d+)?")


class Node:
    """
    One symbol of a symbol layout tree.

    Parameters
    ----------
    symbol : str
        The symbol, e.g. ``"x"``, ``"\\frac"`` or ``"\\hat:a"``.

    Attributes
    ----------
    symbol : str
        The symbol.
    children : dict
        Edge label (``"n"``, ``"a"``, ``"b"``, ``"o"``, ``"u"``, ``"w"``)
        -> child node.
    """

    def __init__(self, symbol):
        """Create a node without children (see the class docstring)."""
        self.symbol = symbol
        self.children = {}


def tokenize_latex(latex):
    r"""
    Split LaTeX into normalised tokens.

    Parameters
    ----------
    latex : str
        LaTeX of one equation.

    Returns
    -------
    list of str
        Commands (``"\\frac"``), single characters, numbers and braces.
        Layout commands are removed, synonyms are mapped to one spelling
        and the invisible delimiters ``\left.`` / ``\right.`` are dropped.
    """
    tokens = []
    raw = _TOKEN.findall(latex)
    position = 0
    while position < len(raw):
        token = raw[position]
        position += 1
        if token in ("\\left", "\\right") and position < len(raw) \
                and raw[position] == ".":
            position += 1          # invisible delimiter
            continue
        if token in LAYOUT:
            continue
        tokens.append(SYNONYMS.get(token, token))
    return tokens


def _link(nodes):
    """
    Connect the nodes of one line by ``n`` (next) edges.

    Parameters
    ----------
    nodes : list of Node
        Symbols in reading order.

    Returns
    -------
    Node or None
        The first node, or None for an empty list.
    """
    for left, right in zip(nodes, nodes[1:]):
        left.children["n"] = right
    return nodes[0] if nodes else None


def _group_end(tokens, start):
    """
    Find the brace that closes the group opened at ``start``.

    Parameters
    ----------
    tokens : list of str
        Token list; ``tokens[start]`` is ``"{"``.
    start : int
        Index of the opening brace.

    Returns
    -------
    int
        Index of the matching ``"}"`` (the last index if it is missing).
    """
    depth = 0
    for index in range(start, len(tokens)):
        if tokens[index] == "{":
            depth += 1
        elif tokens[index] == "}":
            depth -= 1
            if depth == 0:
                return index
    return len(tokens) - 1


def _argument(tokens, position):
    """
    Read the argument of a command: a group or a single token.

    Parameters
    ----------
    tokens : list of str
        Token list.
    position : int
        Index where the argument starts.

    Returns
    -------
    inner : list of str
        Tokens of the argument without the outer braces.
    after : int
        Index of the first token behind the argument.
    """
    if position >= len(tokens):
        return [], position
    if tokens[position] == "{":
        end = _group_end(tokens, position)
        return tokens[position + 1:end], end + 1
    return [tokens[position]], position + 1


def _parse_run(tokens):
    """
    Parse a token list into lines of nodes.

    Parameters
    ----------
    tokens : list of str
        Normalised tokens of a formula or of one group.

    Returns
    -------
    list of list of Node
        One list for every line or matrix row (split at ``\\\\``); the
        nodes of a list are not yet linked.
    """
    chains = [[]]
    infix = None           # (symbol, numerator nodes) of "{a \over b}"
    position = 0
    while position < len(tokens):
        token = tokens[position]
        position += 1
        current = chains[-1]

        if token == LINE_BREAK:
            chains.append([])
        elif token == "&":
            continue
        elif token in TRANSPARENT:
            inner, position = _argument(tokens, position)
            parts = _parse_run(inner)
            current.extend(parts[0])
            chains.extend(parts[1:])
        elif token == "{":
            # a group on the line: its symbols continue the line
            end = _group_end(tokens, position - 1)
            inner = _parse_run(tokens[position:end])
            position = end + 1
            current.extend(inner[0])
            chains.extend(inner[1:])
        elif token == "}":
            continue                       # unbalanced brace: ignore
        elif token in ("_", "^"):
            inner, position = _argument(tokens, position)
            head = _link([n for chain in _parse_run(inner) for n in chain])
            if head is None:
                continue
            if not current:
                current.append(Node("{}"))  # script without a base
            edge = "b" if token == "_" else "a"
            base = current[-1]
            if edge in base.children:       # second script: extend it
                last = base.children[edge]
                while "n" in last.children:
                    last = last.children["n"]
                last.children["n"] = head
            else:
                base.children[edge] = head
        elif token in INFIX:
            infix = (INFIX[token], list(current))
            current.clear()
        elif token in TWO_ARGUMENTS:
            first, position = _argument(tokens, position)
            second, position = _argument(tokens, position)
            node = Node(TWO_ARGUMENTS[token])
            for edge, part in (("o", first), ("u", second)):
                head = _link([n for chain in _parse_run(part)
                              for n in chain])
                if head is not None:
                    node.children[edge] = head
            current.append(node)
        elif token == "\\sqrt":
            node = Node(token)
            if position < len(tokens) and tokens[position] == "[":
                # optional index of the root: \sqrt[3]{x}
                close = position
                while close < len(tokens) and tokens[close] != "]":
                    close += 1
                head = _link([n for chain in _parse_run(
                    tokens[position + 1:close]) for n in chain])
                if head is not None:
                    node.children["a"] = head
                position = close + 1
            inner, position = _argument(tokens, position)
            head = _link([n for chain in _parse_run(inner) for n in chain])
            if head is not None:
                node.children["w"] = head
            current.append(node)
        elif token in FONTS or token in ACCENTS:
            inner, position = _argument(tokens, position)
            nodes = [n for chain in _parse_run(inner) for n in chain]
            plain = all(not n.children for n in nodes)
            if token in FONTS and nodes and plain:
                # "\mathrm{eff}" / "\mathcal{H}": one symbol
                current.append(Node(token + ":" + "".join(
                    n.symbol for n in nodes)))
            elif token in ACCENTS and len(nodes) == 1:
                nodes[0].symbol = token + ":" + nodes[0].symbol
                current.append(nodes[0])
            elif token in ACCENTS and nodes:
                node = Node(token)
                node.children["w"] = _link(nodes)
                current.append(node)
            else:
                current.extend(nodes)       # font of a larger expression
        elif token in TEXT:
            inner, position = _argument(tokens, position)
            words = "".join(t for t in inner if t.isalnum()).lower()
            if words:
                current.append(Node("text:" + words))
        elif token in DROPPED_WITH_ARGUMENT:
            _, position = _argument(tokens, position)
        elif token in ("\\begin", "\\end"):
            name, position = _argument(tokens, position)
            if token == "\\begin" and "".join(name).startswith("array"):
                # column description: \begin{array}[c]{cc}
                if position < len(tokens) and tokens[position] == "[":
                    while position < len(tokens) and tokens[position] != "]":
                        position += 1
                    position += 1
                _, position = _argument(tokens, position)
        else:
            current.append(Node(token))

    if infix is not None:
        symbol, numerator = infix
        node = Node(symbol)
        denominator = chains[-1]
        for edge, part in (("o", numerator), ("u", list(denominator))):
            head = _link(part)
            if head is not None:
                node.children[edge] = head
        denominator.clear()
        denominator.append(node)
    return chains


def parse_formula(latex):
    r"""
    Build the symbol layout trees of a formula.

    Parameters
    ----------
    latex : str
        LaTeX of one equation.

    Returns
    -------
    list of Node
        First node of every line or matrix row. The other symbols are
        reached through the ``children`` of the nodes.
    """
    chains = _parse_run(tokenize_latex(latex))
    return [_link(chain) for chain in chains if chain]


def symbol_class(symbol):
    r"""
    Return the class of a symbol for the unified features.

    Parameters
    ----------
    symbol : str
        Symbol of a tree node.

    Returns
    -------
    str
        ``"V"`` for a variable (Latin or Greek letter, also with a font
        or an accent), ``"N"`` for a number, ``"T"`` for words; every
        other symbol (operators, brackets, function names) stands for
        itself.
    """
    if _NUMBER.fullmatch(symbol):
        return "N"
    if symbol.startswith("text:"):
        return "T"
    core = symbol
    while ":" in core and core.split(":", 1)[0] in FONTS | ACCENTS:
        core = core.split(":", 1)[1]
    if core in GREEK or (len(core) == 1 and core.isalpha()):
        return "V"
    if core != symbol and core.isalnum():
        return "T"                     # "\mathrm:eff": a label
    return symbol


def _all_nodes(roots):
    """
    List all nodes of a forest.

    Parameters
    ----------
    roots : list of Node
        First nodes of the lines.

    Returns
    -------
    list of Node
        Every node, each one once.
    """
    nodes, stack = [], list(roots)
    while stack:
        node = stack.pop()
        nodes.append(node)
        stack.extend(node.children.values())
    return nodes


def formula_features(latex):
    r"""
    Describe a formula by its symbols and symbol pairs.

    Parameters
    ----------
    latex : str
        LaTeX of one equation.

    Returns
    -------
    collections.Counter
        Feature -> number of occurrences. Features are strings:
        ``"E|x"`` (symbol), ``"E|x|a|2"`` (exact pair: 2 is printed
        above x) and ``"U|V|a|N"`` (the same pair, unified).
    """
    features = Counter()
    for node in _all_nodes(parse_formula(latex)):
        features["E|" + node.symbol] += 1
        # all descendants within WINDOW edges, with the path to them
        frontier = [(node, "")]
        for _ in range(WINDOW):
            reached = []
            for parent, path in frontier:
                for edge, child in parent.children.items():
                    reached.append((child, path + edge))
            for child, path in reached:
                features[f"E|{node.symbol}|{path}|{child.symbol}"] += 1
                unified = (symbol_class(node.symbol),
                           symbol_class(child.symbol))
                if unified != (node.symbol, child.symbol):
                    features[f"U|{unified[0]}|{path}|{unified[1]}"] += 1
            frontier = reached
    return features
