r"""
Build the symbol part of the dataset.

Steps for every paper
---------------------
1. :func:`find_equation_symbols` reads the symbols of all kept displayed
   equations from their MathML (:mod:`mathds.mathml_symbols`).
2. :func:`extract_symbol_meanings` (:mod:`mathds.symbol_meaning`) searches
   the whole running text of the paper for sentences that explain a
   symbol; :func:`name_as_meaning` adds the names of displayed equations
   that define a symbol ("the Hamiltonian is given by [H = ...]").
3. :func:`rank_meanings` selects one meaning per symbol and paper.

:func:`build_symbol_entries` then merges all papers. The same symbol often
has different meanings in different papers ($\beta$ is an inverse
temperature here and a coupling ratio there), so the entry of a symbol
keeps one meaning per paper and lists every paper in which the symbol
occurs.

Structure of one entry
----------------------
``"<symbol in LaTeX>": {``
    ``"base"``       the symbol without sub- and superscripts,
    ``"meaning"``    the meaning that most papers agree on,
    ``"meanings"``   list of ``{paper, meaning, confidence, pattern,
    evidence, equations}``, one item per paper with an explanation,
    ``"papers"``     all papers whose equations contain the symbol,
    ``"equations"``  ids of all equations that contain the symbol,
    ``"audit-trail"``
``}``

Only symbols with at least one extracted meaning are stored: the task
asks for symbols "with a non-trivial meaning", and a symbol whose meaning
no paper explains (a summation index, Euler's number) has none that could
be shown.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field

from mathds import nlp
from mathds.audit import AuditTrail
from mathds.equation_text import EQUATION_TYPE_NOUNS, LEADING_FILLERS
from mathds.mathml_symbols import find_symbols, leading_symbol
from mathds.symbol_meaning import (WEIGHTS, MeaningCandidate,
                                   extract_symbol_meanings, rank_meanings)

#: Classes of table cells that hold the equation number, not mathematics.
_NUMBER_CLASSES = {"ltx_eqn_eqno", "ltx_tag"}

#: Relations at the start of the second cell of an aligned equation
#: ("H" | "= ..."): the first cell is then the defined symbol.
_DEFINING_PREFIXES = ("=", ":=", r"\equiv", r"\triangleq", r"\coloneqq",
                      r"\approx")

#: Maximum number of equation ids written into one audit message.
_MAX_IDS_IN_AUDIT = 4


@dataclass
class PaperSymbols:
    """
    Symbols of one paper.

    Attributes
    ----------
    arxiv_id : str
        arXiv identifier of the paper.
    occurrences : dict
        Symbol name -> list of equation ids that contain the symbol.
    bases : dict
        Symbol name -> its base (equal to the name for simple symbols).
    compounds : dict
        Base name -> compound symbols through which it occurs.
    meanings : dict
        Symbol name -> RankedMeaning, for symbols with an explanation.
    n_sentences : int
        Number of sentences that were searched for explanations.
    """

    arxiv_id: str
    occurrences: dict = field(default_factory=dict)
    bases: dict = field(default_factory=dict)
    compounds: dict = field(default_factory=dict)
    meanings: dict = field(default_factory=dict)
    n_sentences: int = 0


def equation_maths(unit):
    """
    Return the ``<math>`` elements of a displayed equation.

    Parameters
    ----------
    unit : EquationUnit
        One displayed equation.

    Returns
    -------
    list of bs4.Tag
        Formula elements of all lines, without equation-number cells.
    """
    maths = []
    for row in unit.rows:
        for math in row.find_all("math"):
            inside_number = any(
                _NUMBER_CLASSES & set(parent.get("class", []))
                for parent in math.parents if parent is not row
                and parent.name in ("td", "span"))
            if not inside_number:
                maths.append(math)
    return maths


def find_equation_symbols(units):
    r"""
    Collect the symbols of all kept equations of one paper.

    Every compound symbol is registered twice: under its full name
    (``H_{\mathrm{om}}``) and under its base (``H``). The paper text may
    explain either of them.

    Parameters
    ----------
    units : dict
        Equation id -> EquationUnit.

    Returns
    -------
    occurrences : dict
        Symbol name -> list of equation ids (reading order).
    bases : dict
        Symbol name -> base of the symbol.
    compounds : dict
        Base name -> sorted list of compound symbols that contain it.
    """
    occurrences = defaultdict(list)
    bases = {}
    compounds = defaultdict(set)
    for equation_id, unit in units.items():
        for math in equation_maths(unit):
            for symbol in find_symbols(math):
                for name in dict.fromkeys((symbol.name, symbol.base)):
                    if equation_id not in occurrences[name]:
                        occurrences[name].append(equation_id)
                bases[symbol.name] = symbol.base
                bases.setdefault(symbol.base, symbol.base)
                if symbol.base != symbol.name:
                    compounds[symbol.base].add(symbol.name)
    return (dict(occurrences), bases,
            {base: sorted(names) for base, names in compounds.items()})


def defined_symbol(unit):
    """
    Find the symbol that a displayed equation defines (its left side).

    Parameters
    ----------
    unit : EquationUnit
        One displayed equation.

    Returns
    -------
    Symbol or None
        The single symbol on the left of the first relation, or None if
        the left side is a larger expression.
    """
    maths = equation_maths(unit)
    if not maths:
        return None
    symbol, form = leading_symbol(maths[0])
    if symbol is None:
        return None
    if form == "definition":
        return symbol
    # aligned equations: first cell "H", second cell "= ..."
    if len(maths) > 1:
        second = maths[1].get("alttext", "").replace("\\displaystyle", "")
        if second.strip().startswith(_DEFINING_PREFIXES):
            return symbol
    return None


def name_as_meaning(units, entries, first_order=0):
    """
    Use the name of a displayed equation as meaning of its left side.

    "The effective spin Hamiltonian can be written as [H = ...]": the
    name found for the equation also explains the symbol it defines.

    Parameters
    ----------
    units : dict
        Equation id -> EquationUnit.
    entries : dict
        Equation id -> dataset entry (with ``"name"``).
    first_order : int, optional
        Running number for the candidates (they come after the text).

    Returns
    -------
    list of MeaningCandidate
        One candidate for every named equation that defines a symbol.
    """
    candidates = []
    for offset, (equation_id, unit) in enumerate(units.items()):
        name = entries[equation_id]["name"]
        if not name:
            continue
        symbol = defined_symbol(unit)
        if symbol is None:
            continue
        # same lemma key as for meanings from the text
        words = [token for token in nlp.parse(name)
                 if token.is_alpha and token.pos_ != "DET"
                 and token.lower_ not in LEADING_FILLERS]
        key = " ".join(token.lemma_.lower() for token in words)
        # "master equation", "boundary conditions": such a name describes
        # the whole equation, not the symbol on its left side. The same
        # holds if the left side is a time derivative.
        lemmas = {token.lemma_.lower() for token in words} \
            | {token.lower_ for token in words}
        if lemmas & EQUATION_TYPE_NOUNS or symbol.base.startswith(
                ("\\dot{", "\\ddot{")):
            continue
        candidates.append(MeaningCandidate(
            symbol=symbol.name, meaning=name, key=key,
            pattern="equation name", weight=WEIGHTS["equation name"],
            sentence=f"equation {equation_id} is named '{name}'",
            order=first_order + offset))
    return candidates


def extract_paper_symbols(arxiv_id, soup, units, entries, finder):
    """
    Find the symbols of one paper and their meanings.

    Parameters
    ----------
    arxiv_id : str
        arXiv identifier of the paper.
    soup : bs4.BeautifulSoup
        Parsed paper.
    units : dict
        Equation id -> EquationUnit of the kept equations.
    entries : dict
        Equation id -> dataset entry of these equations.
    finder : ContextFinder
        Gives cached plain-text versions of the paragraphs.

    Returns
    -------
    PaperSymbols
        Symbols, where they occur and what they mean.
    """
    result = PaperSymbols(arxiv_id)
    result.occurrences, result.bases, result.compounds = \
        find_equation_symbols(units)

    # search the whole running text: a symbol is usually explained once,
    # often far away from the equations that use it
    candidates = []
    for paragraph in soup.find_all("p", class_="ltx_p"):
        found, n_sentences = extract_symbol_meanings(
            finder.render(paragraph), first_order=result.n_sentences)
        candidates.extend(found)
        result.n_sentences += n_sentences
    candidates.extend(name_as_meaning(units, entries,
                                      first_order=result.n_sentences))

    # only symbols that occur in the kept equations are of interest
    ranked = rank_meanings(
        [c for c in candidates if c.symbol in result.occurrences])
    result.meanings = ranked
    return result


def _id_list(ids):
    """Format equation ids for an audit message (shortened)."""
    shown = ", ".join(ids[:_MAX_IDS_IN_AUDIT])
    extra = len(ids) - _MAX_IDS_IN_AUDIT
    return shown + (f" (+{extra} more)" if extra > 0 else "")


def build_symbol_entries(papers):
    """
    Merge the symbols of all papers into the symbol part of the dataset.

    Parameters
    ----------
    papers : list of PaperSymbols
        Result of :func:`extract_paper_symbols` for every paper.

    Returns
    -------
    entries : dict
        Symbol name -> entry (see the module docstring), sorted by name.
    stats : dict
        Counts for the run summary.
    """
    names_with_meaning = sorted({name for paper in papers
                                 for name in paper.meanings})
    all_names = {name for paper in papers for name in paper.occurrences}
    entries = {}
    n_pairs = n_explained = 0
    for paper in papers:
        n_pairs += len(paper.occurrences)
        n_explained += len(paper.meanings)

    for name in names_with_meaning:
        trail = AuditTrail()
        meanings, all_papers, all_equations = [], [], []
        base = name
        for paper in papers:
            if name not in paper.occurrences:
                continue
            ids = paper.occurrences[name]
            base = paper.bases.get(name, name)
            all_papers.append(paper.arxiv_id)
            all_equations.extend(ids)
            part_of = paper.compounds.get(name, [])
            note = (f"; also as base of {', '.join(part_of[:3])}"
                    if part_of else "")
            trail.add(find_equation_symbols,
                      f"{paper.arxiv_id}: found in {len(ids)} equation(s): "
                      f"{_id_list(ids)}{note}")

            ranked = paper.meanings.get(name)
            if ranked is None:
                trail.add(extract_symbol_meanings,
                          f"{paper.arxiv_id}: no sentence explains the "
                          f"symbol ({paper.n_sentences} sentences searched)")
                continue
            best = ranked.best
            method = (name_as_meaning if best.pattern == "equation name"
                      else extract_symbol_meanings)
            trail.add(method,
                      f"{paper.arxiv_id}: '{best.sentence[:110]}' "
                      f"--[{best.pattern}]--> {name}: {best.meaning}")
            others = (f"; rejected: {'; '.join(ranked.others)}"
                      if ranked.others else "")
            trail.add(rank_meanings,
                      f"{paper.arxiv_id}: '{best.meaning}' score "
                      f"{ranked.score} ({ranked.support} of "
                      f"{ranked.n_candidates} candidate(s)){others}")
            meanings.append({
                "paper": paper.arxiv_id,
                "meaning": best.meaning,
                "confidence": ranked.score,
                "pattern": best.pattern,
                "evidence": best.sentence,
                "equations": list(ids),
                "_key": best.key,
            })

        # overall meaning: the one most papers agree on, then the most
        # confident one, then the first in paper order
        votes = Counter(item["_key"] for item in meanings)
        overall = max(meanings, key=lambda item: (votes[item["_key"]],
                                                  item["confidence"]))
        for item in meanings:
            del item["_key"]
        entries[name] = {
            "base": base,
            "meaning": overall["meaning"],
            "meanings": meanings,
            "papers": all_papers,
            "equations": all_equations,
            "audit-trail": trail.to_dict(),
        }

    stats = {
        "symbols_found": len(all_names),
        "symbols_with_meaning": len(entries),
        "paper_symbol_pairs": n_pairs,
        "pairs_with_meaning": n_explained,
    }
    return entries, stats
