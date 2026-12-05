"""
Extract the name and the explanation ("info") of a displayed equation.

Everything here is rule based: regular expressions plus the grammatical
analysis (part of speech, dependency tree) of spaCy. No text is generated;
every output string is copied from the paper.

Name
----
Three extractors are tried in this order (most reliable first):

1. :func:`extract_name_from_naming_phrase` - explicit naming such as
   "..., known as the Lindblad equation" or "which is called ...".
2. :func:`extract_name_from_lead_in` - the grammar of the sentence that
   leads into the equation. The equation is appended to the lead-in as a
   placeholder word, then the dependency tree tells which noun phrase the
   equation stands for:

   * "The **Hamiltonian** is given by [EQ]"      -> subject of the verb
   * "we define the **extended Hamiltonian** as [EQ]" -> object of the verb
   * "we obtain the **effective Hamiltonian** [EQ]"   -> noun phrase
     directly in front of the equation
3. :func:`extract_name_from_mention` - a noun phrase in apposition to a
   reference to the equation elsewhere in the paper
   ("the **dual problem** (15)").

A candidate is rejected if it is too generic ("the following form"), a
pronoun, or only a symbol. If no extractor succeeds the name is ``None``:
the task says "extract a name, if possible", and a wrong name is worse
than no name.

Info
----
:func:`compose_info` joins, in reading order, (a) the section title,
(b) the lead-in sentence, (c) the follow-up sentence(s) after the equation
("where ..."), and (d) sentences elsewhere that reference the equation.
"""

import re

from mathds import nlp
from mathds.audit import AuditTrail
from mathds.context import PROOF_SOURCE, find_text_after, find_text_before
from mathds.html_text import MATH_PLACEHOLDER

#: Placeholder word that stands for the displayed equation in the lead-in.
EQUATION_PLACEHOLDER = "EQUATIONITEM"

#: Marker for the position of the equation inside the info text.
EQUATION_MARK = "[EQUATION]"

# ---------------------------------------------------------------------------
# Word lists (all lower case)
# ---------------------------------------------------------------------------

#: Nouns that say nothing about the content of an equation. A name whose
#: content words are all generic is rejected.
GENERIC_NOUNS = {
    "equation", "expression", "relation", "formula", "form", "result",
    "condition", "case", "inequality", "definition", "identity", "term",
    "quantity", "value", "way", "one", "follow", "following", "eq", "eqs",
    "fact", "that", "this", "these", "those", "which", "what", "set",
    "example", "manner", "sense", "order", "hand", "side", "ref", "refs",
    "fig", "figure", "table", "section", "sec", "appendix", "paper", "work",
    "limit", "rule", "notation", "choice", "step", "line", "end", "number",
    "simplicity", "convenience", "completeness", "generality", "addition",
    "particular", "turn", "respect", "account", "detail", "material",
    "statement",
}

#: Adjectives that do not make a generic noun informative
#: ("central result", "natural way", "following form").
FILLER_ADJECTIVES = {
    "central", "main", "final", "simple", "general", "explicit", "new",
    "important", "key", "first", "second", "third", "last", "same",
    "similar", "basic", "usual", "standard", "well-known", "natural",
    "obvious", "full", "above", "following", "previous", "next", "useful",
    "famous", "celebrated", "simplest", "compact", "closed", "exact",
    "equivalent", "alternative", "different", "certain", "given", "whole",
    "corresponding", "respective", "resulting", "present", "current",
    "supplementary", "additional", "other", "several", "various",
    "latter", "former", "trivial", "nontrivial", "non-trivial",
}

#: Nouns that are too vague when they stand completely alone
#: ("state", "function"), but fine with a modifier ("dark state").
WEAK_ALONE = {
    "state", "function", "operator", "solution", "matrix", "system",
    "model", "problem", "parameter", "variable", "vector", "constant",
    "coefficient", "element", "component", "property", "constraint",
    "bound", "sum", "product", "integral", "series", "basis", "map",
    "transformation", "action", "energy", "rate", "probability", "time",
    "point", "space", "subspace", "motion", "parallel", "specie", "species",
    "pulse", "field", "factor", "level", "mode", "process", "method",
    "mapping", "fraction", "dimension", "tuple", "triplet", "pair",
    "dynamics", "dynamic", "evolution", "behavior", "behaviour",
}

#: Words that show that a "phrase" is really a command or a citation
#: ("Define [EQ]", "Wood et al. [EQ]").
NOT_A_NAME = {
    "define", "let", "consider", "denote", "suppose", "assume", "note",
    "recall", "write", "put", "introduce", "et", "al", "al.", "see", "cf",
    # verbs in -ing at the start of a sentence ("Combining ... gives")
    "combining", "using", "substituting", "inserting", "applying",
    "taking", "setting", "introducing", "defining", "denoting",
    "assuming", "noting", "considering", "rewriting", "solving",
    "expanding", "integrating", "comparing", "neglecting", "writing",
    "choosing", "letting", "recalling", "plugging",
}

#: Head nouns that are typical for the NAME of an equation. A phrase such
#: as "the McKean-Vlasov equation" directly in front of the equation is
#: preferred over the grammatical subject of the sentence.
EQUATION_TYPE_NOUNS = {
    "equation", "formula", "law", "theorem", "inequality", "identity",
    "relation", "rule", "principle", "condition", "ansatz",
    "transformation", "transform", "decomposition", "expansion",
    "representation", "criterion", "bound", "lemma", "conjecture",
    "distribution", "approximation", "constraint", "definition",
}

#: Verb forms that the tagger sometimes labels as nouns at the end of an
#: incomplete sentence ("... the state $\psi$ satisfies [EQ]").
VERB_FORMS = {
    "satisfies", "satisfy", "implies", "reads", "yields", "gives",
    "becomes", "holds", "follows", "obtains", "equals", "takes", "has",
    "is", "are", "denotes", "means", "leads", "shows", "writes",
}

#: Leading words that are removed from a name.
LEADING_FILLERS = {
    "the", "a", "an", "this", "that", "these", "those", "its", "their",
    "our", "following", "corresponding", "above", "resulting", "respective",
    "same", "so-called", "new", "usual", "such", "another", "other", "some",
    "any", "each", "every", "all", "both", "two", "three", "several",
    "well-known", "explicit", "general", "simple", "also", "only",
    "i.e.", "e.g.", "namely", "i.e", "e.g", "then", "thus", "hence",
    "given", "certain", "arbitrary", "single",
}

#: Verbs after which the equation IS the subject ("X reads [EQ]").
EQUATING_VERBS = {"be", "read", "become", "equal", "remain"}

#: Passive / prepositional verbs that define the subject by the equation
#: ("X is given by [EQ]", "X reduces to [EQ]", "X evolves as [EQ]").
DEFINING_VERBS = {
    "give", "define", "express", "write", "describe", "represent",
    "determine", "obtain", "compute", "calculate", "denote", "approximate",
    "estimate", "model", "take", "govern", "characterize", "characterise",
    "reduce", "simplify", "evolve", "transform", "rewrite", "cast",
    "specify", "construct", "parametrize", "parameterize", "decompose",
    "expand", "factorize", "relate", "find", "set", "choose", "introduce",
}

#: Verbs whose subject is a different thing than the equation: in "the
#: motion is described by the total Hamiltonian [EQ]" the equation is the
#: Hamiltonian, not the motion. (After "is given by the sum [EQ]" the
#: equation still shows the subject.)
LABEL_VERBS = {"govern", "describe", "characterize", "characterise",
               "model", "determine", "generate", "drive", "control"}

#: Prepositions after which a noun phrase in front of the equation still
#: names the equation ("given by the coherent state [EQ]").
NAMING_PREPOSITIONS = {"by", "as", "with"}

#: Dependency labels that belong to the core of a noun phrase.
_NP_INTERNAL = {"det", "amod", "compound", "nummod", "poss", "nmod",
                "advmod", "npadvmod", "quantmod", "case", "punct"}

#: Dependency labels that are cut off when a noun phrase is extracted
#: (relative clauses, appositions, coordinated phrases ...).
_NP_EXCLUDED = {"relcl", "acl", "advcl", "appos", "conj", "cc", "parataxis",
                "dep", "meta", "mark", "ccomp", "xcomp"}

#: Verbs with a fixed preposition that present their result:
#: "this leads to the approximate Hamiltonian [EQ]".
RESULT_VERBS = {
    "lead": {"to"}, "result": {"in"}, "reduce": {"to"}, "arrive": {"at"},
    "equal": {"to"}, "correspond": {"to"},
    "simplify": {"to"}, "amount": {"to"}, "translate": {"into"},
    "transform": {"into", "to"}, "turn": {"into"},
}

#: Nouns of physics and mathematics that the tagger often labels as
#: adjectives ("the approximate Hamiltonian").
NOUN_LIKE = {
    "hamiltonian", "hamiltonians", "lagrangian", "lagrangians", "jacobian",
    "hessian", "laplacian", "liouvillian", "lindbladian", "propagator",
}

#: Empty head nouns in front of "of": "the form of a spin model" is
#: named "spin model".
EMPTY_HEADS = {"form", "set", "kind", "type", "sort"}

#: Nouns that relate an equation to something else instead of naming it
#: ("[EQ] which is a consequence of ..."). Used for names that are read
#: from the sentence after the equation.
RELATION_NOUNS = {
    "consequence", "generalization", "generalisation", "extension",
    "analog", "analogue", "version", "counterpart", "variant", "example",
    "instance", "case", "manifestation", "reason", "origin", "basis",
    "starting", "point", "feature", "essence", "content", "purpose",
    "goal", "aim", "idea", "question", "problem", "key", "part", "kind",
    "type", "sort", "special", "essential", "necessary", "sufficient",
    "requirement", "assumption", "approximation", "simplification",
    "restatement", "reformulation", "expression", "sum", "product",
    "difference", "ratio", "combination", "superposition", "function",
    "solution", "definition", "property", "signature", "hallmark",
    "ingredient", "focus", "subject", "topic", "object", "aspect",
}

#: Maximum number of words of a name.
MAX_NAME_WORDS = 10

#: Maximum characters kept from one context sentence.
MAX_SENTENCE_CHARS = 420

#: Maximum number of referencing sentences kept in the info.
MAX_MENTIONS = 3

# ---------------------------------------------------------------------------
# Regular expressions
# ---------------------------------------------------------------------------

# citations "[12, 13]" / "[Lin, Liu, and Li2014]" and parentheses
# "(see Fig. 2)", "(6)" interrupt the grammar of the lead-in
_CITATION = re.compile(r"\[[^\[\]]{0,80}\]")
_PARENTHESIS = re.compile(r"\([^()]{0,80}\)")
_TRAILING_JUNK = re.compile(r"[\s:,;.\u2014\-]+$")
# tail phrases that carry no content: "... has the following form"
# The verb may be wrapped: "is assumed to take the form", "can take the
# form".
_EMPTY_TAIL = re.compile(
    r"(?:,?\s*(?:as follows|in the following (?:form|way|manner)|"
    r"(?:(?:is|are|was|were|can be|may be)\s+[a-z]+(?:ed|wn|en)\s+to\s+|"
    r"(?:can|may|must|will|should|could|would|might)\s+)?"
    r"(?:of|in|has|have|takes?|with) the (?:following |general |simple )?"
    r"(?:form|type|structure|expression)|the following))\s*$",
    re.IGNORECASE)
# "..., i.e.," / "..., namely" at the end: the equation restates the words
# in front of it, so the words are analysed without this link
_RESTATEMENT_TAIL = re.compile(
    r",?\s*(?:i\.\s?e\.?|namely|viz\.?|,\s*that is)\s*$", re.IGNORECASE)
# "... the suppression factor $F$, given by" at the end of the lead-in
# (a participle directly after a noun phrase, without "is/are")
_PARTICIPLE_TAIL = re.compile(
    r"(?:\s+" + MATH_PLACEHOLDER + r"\d+)?\s*,?\s+"
    r"(?P<verb>given|defined|expressed|described|written|denoted)\s+"
    r"(?P<prep>by|as)$")
_ALPHA_WORD = re.compile(r"[A-Za-z]{2,}")
_MATH_WORD = re.compile(MATH_PLACEHOLDER + r"\d+")

# "... known as the Lindblad equation" at the END of the lead-in
_NAMING_AT_END = re.compile(
    r"\b(?:called|known as|referred to as|termed|named|dubbed)\s+"
    r"(?P<np>[^,;:()]{3,80}?)\s*[:,]?\s*$")

# "which is called the X" / "This is known as the X" at the START of the
# sentence after the equation (the subject is the equation itself)
_NAMING_AT_START = re.compile(
    r"^(?:which|this|it|that|this (?:equation|relation|expression|result|"
    r"formula|identity|inequality))\s+(?:is|are)\s+(?:usually |often |also |"
    r"commonly |sometimes )?(?:called|known as|referred to as|termed|named|"
    r"the well-known|the so-called|the celebrated|the famous|the standard)"
    r"\s+(?P<np>[^,;:()]{3,80}?)\s*(?:[,;:.(]|$)", re.IGNORECASE)

# "we call [EQ] the X": a naming verb at the END of the lead-in ...
_NAMING_VERB_AT_END = re.compile(
    r"\b(?P<verb>calls?|called|terms?|termed|names?|named|dub|dubbed|"
    r"refer to|refers to|referred to|denotes?|denoted|defines?|defined|"
    r"regards?|regarded|identif(?:y|ies|ied)|interprets?|interpreted)\s*$")
# ... and the name at the START of the text after the equation. After
# "call" the name follows directly, after the other verbs it needs "as".
_NAME_AT_START = re.compile(r"^(?P<link>as\s+|to be\s+)?(?=(?:the|a|an)\s)",
                            re.IGNORECASE)
_DIRECT_NAMING = re.compile(r"call|term|name|dub")

# "[EQ] which is the posterior probability that ...": the sentence after
# the equation says what the equation is
_COPULA_AT_START = re.compile(
    r"^(?:which|this|that|it)\s+(?:is|are|represents?|defines?|denotes?|"
    r"describes?|gives?|expresses)\s+(?:just |simply |exactly |precisely |"
    r"nothing but |nothing else than |known as |called )?"
    r"(?=(?:the|a|an)\s)", re.IGNORECASE)

# words between a noun phrase and a reference: "..., Eq. (13)"
_BEFORE_REFERENCE = re.compile(
    r"(?:\s*" + MATH_PLACEHOLDER + r"\d+)*\s*,?\s*"
    r"(?:(?:given|defined|shown|written|presented|introduced)\s+"
    r"(?:by|in)\s+)?\(?\s*"
    r"(?:Eqs?\.|Eqns?\.|[Ee]quations?|[Ee]xpressions?|[Ff]ormulas?|"
    r"[Rr]elations?)?\s*\(?\s*$")
_REFERENCE_WORD = re.compile(r"[Ee]qn?s?\.|quation|xpression|ormula|elation")
_PARTICIPLE = re.compile(r"given|defined|shown|written|presented|introduced")

# start of a sentence that continues / explains the equation
_CONTINUATION = re.compile(
    r"^(?:where|with|here|in which|for which|such that|and|or|for|if|when|"
    r"whenever|while|whose|which|being|denotes?|denoting|respectively|"
    r"note|notice|in (?:the )?(?:above|this|eq)|the first|the second|the "
    r"last|the term|the (?:above|latter|former)|this|these|it|as|so that|"
    r"so|thus|hence|then|i\.e\.|that is|namely)\b", re.IGNORECASE)

# LaTeX tokens that are formatting, not symbols
_LATEX_TOKEN = re.compile(r"\\[A-Za-z]+|[A-Za-z]")
_FORMAT_COMMANDS = {
    "\\left", "\\right", "\\frac", "\\mathrm", "\\mathbf", "\\mathcal",
    "\\mathbb", "\\text", "\\textrm", "\\rm", "\\bf", "\\cal", "\\big",
    "\\Big", "\\bigl", "\\bigr", "\\Bigl", "\\Bigr", "\\quad", "\\qquad",
    "\\begin", "\\end", "\\sqrt", "\\sum", "\\int", "\\prod", "\\cdot",
    "\\times", "\\hat", "\\bar", "\\tilde", "\\vec", "\\boldsymbol", "\\bm",
    "\\prime", "\\dagger", "\\langle", "\\rangle", "\\partial", "\\infty",
    "\\ldots", "\\cdots", "\\dots", "\\in", "\\to", "\\leq", "\\geq",
    "\\displaystyle", "\\operatorname", "\\mbox", "\\array",
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def clip(text, limit=MAX_SENTENCE_CHARS, keep="start"):
    """
    Shorten a sentence to a maximum length at a word boundary.

    Parameters
    ----------
    text : str
        Sentence.
    limit : int, optional
        Maximum number of characters.
    keep : {"start", "end"}, optional
        Which part is kept. The lead-in keeps its end (closest to the
        equation), all other sentences keep their start.

    Returns
    -------
    str
        The sentence, with ``...`` at the cut position if it was cut.
    """
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    if keep == "end":
        return "... " + text[-limit:].split(" ", 1)[-1]
    return text[:limit].rsplit(" ", 1)[0] + " ..."


def symbol_tokens(latex):
    """
    Return the set of symbol tokens of a LaTeX string.

    Parameters
    ----------
    latex : str
        LaTeX source.

    Returns
    -------
    set of str
        Letters and commands (``m``, ``\\alpha``) without pure formatting
        commands such as ``\\frac`` or ``\\left``.
    """
    return {token for token in _LATEX_TOKEN.findall(latex)
            if token not in _FORMAT_COMMANDS}


def shared_symbols(sentence, maths, equation_latex):
    """
    Find symbols that occur both in a sentence and in the equation.

    Parameters
    ----------
    sentence : str
        Sentence with formula placeholders.
    maths : list of str
        LaTeX of the placeholders of the paragraph.
    equation_latex : str
        LaTeX of the displayed equation.

    Returns
    -------
    set of str
        Symbol tokens shared by the inline formulas of the sentence and
        the equation.
    """
    equation_symbols = symbol_tokens(equation_latex)
    found = set()
    for match in _MATH_WORD.finditer(sentence):
        index = int(match.group(0)[len(MATH_PLACEHOLDER):])
        found |= symbol_tokens(maths[index]) & equation_symbols
    return found


def lead_in_sentence(before):
    """
    Return the sentence that leads into the equation.

    This is the last sentence of the text in front of the equation. If it
    contains fewer than two real words (e.g. only a citation "[18, 20]"),
    the sentence before it is added.

    Parameters
    ----------
    before : RenderedText or None
        Text in front of the equation.

    Returns
    -------
    str
        Lead-in with formula placeholders ("" if there is no text).
    """
    if before is None or not before.text:
        return ""
    sentences = [s for _, _, s in nlp.split_sentences(before.text)]
    if not sentences:
        return ""
    lead = sentences[-1]
    real_words = _ALPHA_WORD.findall(_MATH_WORD.sub(" ", lead))
    if len(real_words) < 2 and len(sentences) > 1:
        lead = sentences[-2] + " " + lead
    return lead


def prepare_lead_in(lead):
    """
    Remove parts of the lead-in that disturb the grammatical analysis.

    Citations, parentheses, empty tail phrases ("has the following
    form") and restatement links ("i.e.", "namely") at the end are
    removed; trailing punctuation is stripped.

    Parameters
    ----------
    lead : str
        Lead-in sentence (placeholders).

    Returns
    -------
    str
        Simplified lead-in.
    """
    core = _PARENTHESIS.sub(" ", _CITATION.sub(" ", lead))
    core = _TRAILING_JUNK.sub("", " ".join(core.split()))
    core = _TRAILING_JUNK.sub("", _RESTATEMENT_TAIL.sub("", core))
    core = _TRAILING_JUNK.sub("", _EMPTY_TAIL.sub("", core))
    return core


# ---------------------------------------------------------------------------
# Name: validation and noun-phrase helpers
# ---------------------------------------------------------------------------

#: Reference words that may be left at the end of a phrase after the
#: number was removed ("the regularizer in Eq. (3)" -> "the regularizer").
_REFERENCE_WORDS = {"eq", "eqs", "eqn", "eqns", "fig", "figs", "ref", "refs",
                    "sec", "sect"}


def _word_forms(token):
    """Return lower-case forms of a token (lemma, text, crude singular)."""
    return {token.lemma_.lower(), token.lower_, token.lower_.rstrip("s")}


def validate_name(tokens, allow_weak=False):
    """
    Clean a candidate noun phrase and decide whether it is a usable name.

    Parameters
    ----------
    tokens : list of spacy.tokens.Token
        Tokens of the candidate, in sentence order.
    allow_weak : bool, optional
        Accept a single vague noun such as "energy" or "time". This is
        wrong for the name of an equation, but right for the meaning of a
        symbol ("$t$ is the time").

    Returns
    -------
    name : str or None
        Cleaned name with formula placeholders, or None if rejected.
    reason : str
        Why the candidate was rejected ("" if accepted).
    """
    tokens = [t for t in tokens if t.text != EQUATION_PLACEHOLDER]
    determined = bool(tokens) and tokens[0].pos_ == "DET"
    # strip fillers at the start, symbols / punctuation at both ends
    while tokens and (tokens[0].lower_ in LEADING_FILLERS or tokens[0].is_punct
                      or tokens[0].pos_ in ("DET", "ADP", "CCONJ", "SCONJ")
                      or _MATH_WORD.fullmatch(tokens[0].text)):
        tokens = tokens[1:]
    while tokens and (tokens[-1].is_punct or tokens[-1].like_num
                      or tokens[-1].lower_.rstrip(".") in _REFERENCE_WORDS
                      or tokens[-1].pos_ in ("DET", "ADP", "CCONJ", "SCONJ")
                      or _MATH_WORD.fullmatch(tokens[-1].text)):
        tokens = tokens[:-1]
    # "the form of a nonlocal spin model" -> "nonlocal spin model"
    while (len(tokens) > 2 and tokens[1].lower_ == "of"
           and _word_forms(tokens[0]) & EMPTY_HEADS):
        tokens = tokens[2:]
        while tokens and tokens[0].pos_ == "DET":
            tokens = tokens[1:]
    if not tokens:
        return None, "empty after removing symbols and fillers"

    text = "".join(t.text_with_ws for t in tokens).strip()
    words = [t for t in tokens if t.is_alpha
             and not _MATH_WORD.fullmatch(t.text)]
    # "the covariant derivative $D$": the tagger calls the last word an
    # adjective, but the last word of a phrase with a determiner is its
    # head, i.e. it is used as a noun.
    nominal = (determined and bool(words) and words[-1].pos_ == "ADJ"
               and len(words[-1].text) > 3
               and words[-1].lower_ not in FILLER_ADJECTIVES)
    if not nominal and not any(
            t.pos_ in ("NOUN", "PROPN") or t.lower_ in NOUN_LIKE
            for t in words):
        return None, f"'{text}' contains no noun"
    if len(words) > MAX_NAME_WORDS:
        return None, f"'{text[:40]}...' is longer than {MAX_NAME_WORDS} words"
    if any(t.tag_ in ("VBZ", "VBP", "VBD", "MD") for t in tokens):
        return None, f"'{text}' contains a finite verb (not a noun phrase)"
    if any(t.pos_ == "PRON" for t in tokens):
        return None, f"'{text}' contains a pronoun"
    if any(t.lower_ in VERB_FORMS for t in tokens):
        return None, f"'{text}' contains a verb form"
    if "," in text or ";" in text:
        return None, f"'{text[:40]}' is a list or clause, not one phrase"
    if any(t.lower_ in NOT_A_NAME for t in tokens):
        return None, f"'{text}' is a command or citation, not a name"

    # A name needs at least one word that carries content. Generic nouns
    # ("form"), filler adjectives ("following") and bare equation-type
    # nouns ("equation") do not count: "master equation" is accepted
    # because of "master", "single equation" is rejected.
    content = [t for t in words if t.pos_ in ("NOUN", "PROPN", "ADJ", "VERB")]
    useful = [t for t in content
              if not _word_forms(t) & (GENERIC_NOUNS | FILLER_ADJECTIVES
                                       | EQUATION_TYPE_NOUNS)]
    if not useful:
        return None, f"'{text}' is too generic"
    if not allow_weak and len(useful) == 1 and len(content) == 1 \
            and _word_forms(useful[0]) & WEAK_ALONE:
        return None, f"'{text}' is too vague without a modifier"
    return text.lstrip("-\u2013 "), ""


def noun_phrase_tokens(head):
    """
    Collect the tokens of the noun phrase around a head noun.

    Relative clauses, appositions and coordinated phrases are cut off,
    prepositional attachments ("of the system") are kept.

    Parameters
    ----------
    head : spacy.tokens.Token
        Head noun of the phrase.

    Returns
    -------
    list of spacy.tokens.Token
        Tokens of the phrase in sentence order.
    """
    tokens = []

    def collect(token):
        """Add ``token`` and its allowed descendants."""
        tokens.append(token)
        for child in token.children:
            if child.dep_ in _NP_EXCLUDED:
                continue
            if child.text == EQUATION_PLACEHOLDER:
                continue
            collect(child)

    collect(head)
    return sorted(tokens, key=lambda t: t.i)


def phrase_in_front_of(token):
    """
    Return the noun-phrase tokens directly in front of a placeholder.

    The parser attaches the words of a noun phrase that directly precedes
    a placeholder to the placeholder itself ("a controlled phase gate
    [EQ]" -> "gate" is a compound of "[EQ]"). These left children form the
    candidate phrase.

    Parameters
    ----------
    token : spacy.tokens.Token
        The equation placeholder or a formula placeholder.

    Returns
    -------
    list of spacy.tokens.Token
        Contiguous tokens in front of ``token`` (possibly empty).
    """
    inner = [c for c in token.lefts if c.dep_ in _NP_INTERNAL]
    if not inner:
        return []
    start = min(c.left_edge.i for c in inner)
    return list(token.doc[start:token.i])


def phrase_of(token):
    """
    Return the noun phrase of a subject or object token.

    If the token is a formula placeholder ("the Hamiltonian $H_0$ is
    given by"), the words in front of the symbol are used instead.

    Parameters
    ----------
    token : spacy.tokens.Token
        Subject or object of the governing verb.

    Returns
    -------
    list of spacy.tokens.Token
        Tokens of the candidate phrase.
    """
    if not _MATH_WORD.fullmatch(token.text):
        return noun_phrase_tokens(token)
    front = phrase_in_front_of(token)
    if front or token.i == 0:
        return front
    # "the energy of the system $S$ is given by": the parser sometimes
    # makes the bare symbol the subject and leaves the words in front of
    # it outside. Then the noun directly before the symbol is used and
    # followed upwards through "of" ("system" -> "energy of the system").
    noun = token.doc[token.i - 1]
    if noun.pos_ not in ("NOUN", "PROPN") or _MATH_WORD.fullmatch(noun.text):
        return []
    while (noun.dep_ == "pobj" and noun.head.lower_ == "of"
           and noun.head.head.pos_ in ("NOUN", "PROPN")
           and noun.head.head.i < noun.i):
        noun = noun.head.head
    return list(token.doc[noun.left_edge.i:token.i])


def is_equation_type_phrase(tokens):
    """
    Check whether a phrase looks like the proper name of an equation.

    Parameters
    ----------
    tokens : list of spacy.tokens.Token
        Candidate phrase.

    Returns
    -------
    bool
        True if the last noun is an equation-type noun ("equation",
        "inequality", "transformation", ...) and has a modifier.
    """
    words = [t for t in tokens if t.is_alpha
             and not _MATH_WORD.fullmatch(t.text)
             and t.lower_ not in LEADING_FILLERS]
    nouns = [t for t in words if t.pos_ in ("NOUN", "PROPN")]
    if len(words) < 2 or not nouns:
        return False
    return bool(_word_forms(nouns[-1]) & EQUATION_TYPE_NOUNS)


# ---------------------------------------------------------------------------
# Name: the three extractors
# ---------------------------------------------------------------------------

def extract_name_from_naming_phrase(lead, follow):
    """
    Find an explicit naming phrase next to the equation.

    Parameters
    ----------
    lead : str
        Lead-in sentence (placeholders).
    follow : str
        First sentence after the equation (placeholders, may be "").

    Returns
    -------
    name : str or None
        The name, or None.
    evidence : str
        Short description for the audit trail ("" if nothing matched).
    """
    for text, pattern, where in (
            (prepare_lead_in(lead), _NAMING_AT_END, "lead-in"),
            (follow, _NAMING_AT_START, "sentence after equation")):
        match = pattern.search(text) if text else None
        if not match:
            continue
        name, reason = validate_name(list(nlp.parse(match.group("np"))))
        if name:
            return name, f"{where} '... {clip(match.group(0), 90)}' -> '{name}'"
        return None, f"{where} naming phrase rejected: {reason}"

    # "we call [EQ] the X" / "we refer to [EQ] as the X": the verb ends the
    # lead-in and the name starts the text after the equation
    verb = _NAMING_VERB_AT_END.search(prepare_lead_in(lead)) if lead else None
    start = _NAME_AT_START.match(follow) if follow and verb else None
    if start and (start.group("link")
                  or _DIRECT_NAMING.match(verb.group("verb"))):
        tokens = leading_noun_phrase(follow[start.end():])
        name, reason = validate_name(tokens)
        if name:
            return name, (f"'{verb.group('verb')} [EQ] "
                          f"{clip(follow, 60)}' -> '{name}'")
        if tokens:
            return None, f"name after the equation rejected: {reason}"
    return None, ""


def leading_noun_phrase(text):
    """
    Return the noun phrase at the very start of a text.

    Parameters
    ----------
    text : str
        Text that should begin with a noun phrase ("the tangle of the
        state ...").

    Returns
    -------
    list of spacy.tokens.Token
        Tokens of the first noun chunk, with one "of ..." attachment;
        empty if the text does not start with a noun phrase.
    """
    doc = nlp.parse(text)
    chunks = list(doc.noun_chunks)
    if not chunks or chunks[0].start != 0:
        return []
    end = chunks[0].end
    if (len(chunks) > 1 and end < len(doc) and doc[end].lower_ == "of"
            and chunks[1].start == end + 1):
        end = chunks[1].end
    return list(doc[:end])


def extract_name_from_follow_up(follow):
    """
    Read the name from the sentence after the equation.

    "[EQ] which is the posterior probability that ...": a relative clause
    with "is" (or "defines", "represents" ...) says what the equation is.
    Phrases that only relate the equation to something else ("which is a
    consequence of ...") are not names.

    Parameters
    ----------
    follow : str
        First sentence after the equation (placeholders, may be "").

    Returns
    -------
    name : str or None
        The name, or None.
    evidence : str
        Short description for the audit trail ("" if nothing matched).
    """
    match = _COPULA_AT_START.match(follow) if follow else None
    if not match:
        return None, ""
    tokens = leading_noun_phrase(follow[match.end():])
    if not tokens:
        return None, ""
    forms = set().union(*(_word_forms(t) for t in tokens if t.is_alpha))
    if forms & RELATION_NOUNS:
        return None, ("sentence after equation relates the equation to "
                      "something else, no name")
    name, reason = validate_name(tokens)
    if name:
        return name, (f"sentence after equation '{clip(follow, 70)}' "
                      f"-> '{name}'")
    return None, f"phrase after the equation rejected: {reason}"


def _role_allowed(token, strict=False):
    """
    Check whether the grammatical role of a noun allows it to be a name.

    A noun phrase names the equation if it is the object, attribute or
    subject of the sentence, or follows a naming preposition ("by the
    state [EQ]") or a result verb ("leads to the state [EQ]"). A phrase
    in another prepositional role ("for all values of interest [EQ]") is
    only part of the surrounding description.

    Parameters
    ----------
    token : spacy.tokens.Token
        Head of the noun phrase (or the equation placeholder that the
        parser made the head of the phrase).
    strict : bool, optional
        If True, only roles that a verb assigns are accepted (object,
        attribute, result verb or naming preposition), not the loose
        roles "root", "apposition", "subject" and "conjunct".

    Returns
    -------
    bool
        True if the role is accepted.
    """
    if token.dep_ in ("dobj", "attr", "oprd"):
        return True
    if token.dep_ in ("ROOT", "appos", "nsubj", "nsubjpass", "conj"):
        return not strict
    if token.dep_ != "pobj":
        return False
    preposition = token.head
    if preposition.lower_ in NAMING_PREPOSITIONS:
        return True
    verb = preposition.head
    return preposition.lower_ in RESULT_VERBS.get(verb.lemma_.lower(), ())


def extract_name_from_lead_in(lead, position=0, shared=1):
    """
    Derive the name from the grammar of the lead-in sentence.

    The equation is appended as the placeholder word ``EQUATIONITEM``;
    spaCy's dependency tree then shows which noun phrase the equation
    stands for. Candidates, in order of preference:

    0. a phrase directly before the equation that ends with an
       equation-type noun ("... as the McKean-Vlasov equation [EQ]"),
    1. the object of a defining verb ("define X as [EQ]"),
    2. the subject of an equating or defining verb ("X is given by [EQ]"),
    3. the noun phrase directly before the equation, if its grammatical
       role allows it ("we obtain the normalized state [EQ]"),
    4. the noun that this phrase belongs to through "of"
       ("the frequency of species $i$ [EQ]" -> "frequency of species"),
    5. the noun phrase directly before a participle at the end
       ("the suppression factor, given by [EQ]"),
    6. the subject of a passive defining verb if the lead-in ends with a
       colon ("the tangle is defined in terms of ...: [EQ]").

    If a usable noun phrase stands between "described by" (or a similar
    verb) and the equation ("X is described by the total Hamiltonian
    [EQ]"), that phrase is the label and the subject (rule 2) is not
    used. If several equations share the lead-in and the subject is a
    list of the same length ("the scalar $K_0$ and the vector $K$ can be
    written as [EQ1] [EQ2]"), every equation gets its own list item.

    Parameters
    ----------
    lead : str
        Lead-in sentence (placeholders).
    position : int, optional
        Index of the equation among the equations that share the lead-in.
    shared : int, optional
        Number of equations that share the lead-in.

    Returns
    -------
    name : str or None
        The name, or None.
    evidence : str
        Short description of the rule that fired or failed.
    """
    core = prepare_lead_in(lead)
    if not _ALPHA_WORD.search(_MATH_WORD.sub(" ", core)):
        return None, "lead-in contains no words"
    doc = nlp.parse(core + " " + EQUATION_PLACEHOLDER + ".")
    equation = next((t for t in doc if t.text == EQUATION_PLACEHOLDER), None)
    if equation is None:
        return None, "placeholder lost by tokenizer"

    # A comma between text and equation ("In the cavity setup, [EQ]")
    # often means that the last noun phrase is not a label of the
    # equation. Rules 3 and 4 then need a role that a verb assigns.
    # The same holds after "i.e." / "namely", which restate a whole clause.
    # Then only the phrase directly in front of the link is used (rule 3).
    without_brackets = _PARENTHESIS.sub(" ", _CITATION.sub(" ", lead))
    restated = bool(_RESTATEMENT_TAIL.search(
        _TRAILING_JUNK.sub("", without_brackets)))
    after_comma = without_brackets.rstrip().endswith(",") or restated

    preferred, normal = [], []  # lists of (tokens, rule description)
    head = equation.head
    front = phrase_in_front_of(equation)

    # governing verb: "V [EQ]" or "V by/as/to [EQ]"
    verb = None
    if head.pos_ in ("VERB", "AUX") and head.i != equation.i:
        verb = head
    elif head.pos_ == "ADP" and head.head.pos_ in ("VERB", "AUX"):
        verb = head.head
    elif head.pos_ == "ADP" and head.lower_ in ("as", "by"):
        # "X can be cast in the Hamiltonian formalism as [EQ]": the parser
        # attached "as" to the noun "formalism"; go up to the verb
        node = head.head
        while (node.pos_ in ("NOUN", "PROPN") and node.dep_ == "pobj"
               and node.head.pos_ == "ADP"):
            node = node.head.head
        if node.pos_ in ("VERB", "AUX"):
            verb = node
    via_preposition = head.pos_ == "ADP"

    if verb is not None:
        lemma = verb.lemma_.lower()
        passive = any(c.dep_ in ("auxpass", "nsubjpass")
                      for c in verb.children)
        # Rule 1: "define X as [EQ]" -> object X. Only "as" and "by" link
        # the object to the equation ("initialize the system into the
        # state [EQ]" does not), and only if no other noun phrase stands
        # between them.
        blocked = front and (validate_name(front)[0] is not None or any(
            _MATH_WORD.fullmatch(t.text) for t in front))
        if via_preposition and head.lower_ in ("as", "by") and not blocked:
            for obj in verb.children:
                if obj.dep_ == "dobj" and obj.i != equation.i:
                    normal.append((phrase_of(obj),
                                   f"object of '{verb.text}'"))
        # Rule 2: "X is given by [EQ]" / "X reads [EQ]" -> subject X.
        # Not if a usable phrase stands between the preposition and the
        # equation: "... are described by the total Hamiltonian [EQ]".
        labelled = bool(via_preposition and head.lower_ == "by" and front
                        and lemma in LABEL_VERBS
                        and validate_name(front)[0] is not None)
        if not labelled and (lemma in EQUATING_VERBS or (
                (passive or via_preposition) and lemma in DEFINING_VERBS)):
            for subject in verb.children:
                if subject.dep_ not in ("nsubj", "nsubjpass"):
                    continue
                # "A and B are given by [EQ1] [EQ2]": one item for each
                # equation; the first item is the fallback
                members = sorted([subject, *subject.conjuncts],
                                 key=lambda token: token.i)
                if (shared > 1 and len(members) == shared
                        and members[position] is not subject):
                    normal.append((phrase_of(members[position]),
                                   f"subject {position + 1} of {shared} of "
                                   f"'{verb.text}'"))
                normal.append((phrase_of(subject),
                               f"subject of '{verb.text}'"))

    # Rule 1b: "output the session key as [EQ]": the parser attached
    # "as" to the object noun instead of the verb.
    if (head.pos_ == "ADP" and head.lower_ in ("as", "by") and not front
            and head.head.pos_ in ("NOUN", "PROPN")
            and head.head.dep_ == "dobj"):
        normal.append((noun_phrase_tokens(head.head),
                       f"object of '{head.head.head.text}'"))

    # Rule 3: noun phrase directly in front of the equation. The parser
    # makes it part of the placeholder, so the role of the placeholder
    # tells the role of the phrase.
    if front:
        role = equation.dep_
        allowed = _role_allowed(equation, strict=after_comma)
        if is_equation_type_phrase(front):
            preferred.append((front, "equation-type phrase before equation"))
        elif allowed:
            normal.append((front, "noun phrase directly before equation"))
        # Rule 4: "... the frequency of species $i$ [EQ]" -> climb "of"
        node, top_noun = equation, None
        while (node.dep_ == "pobj" and node.head.lower_ == "of"
               and node.head.head.pos_ in ("NOUN", "PROPN")):
            node = node.head.head
            top_noun = node
        if top_noun is not None and not restated and _role_allowed(
                top_noun, strict=after_comma):
            normal.append((list(doc[top_noun.left_edge.i:equation.i]),
                           "noun phrase that the equation completes"))

    # Rule 5: "... the suppression factor, given by [EQ]". The dependency
    # tree attaches such participles to the wrong noun too often, so this
    # rule uses word order instead: the noun phrase that ends directly in
    # front of the participle.
    match = _PARTICIPLE_TAIL.search(core)
    if match:
        for chunk in nlp.parse(core).noun_chunks:
            if chunk.end_char in (match.start(), match.start() - 1):
                # "the spin Hamiltonian given by": the parser may cut the
                # phrase in two; nouns and adjectives directly in front
                # of the chunk belong to it
                words = chunk.doc
                first = chunk.start
                while first > 0 and words[first - 1].pos_ in (
                        "NOUN", "PROPN", "ADJ") and not _MATH_WORD.fullmatch(
                        words[first - 1].text):
                    first -= 1
                if first > 0 and words[first - 1].pos_ == "DET":
                    first -= 1
                normal.append((list(words[first:chunk.end]),
                               "noun phrase directly before "
                               f"'{match.group('verb')} "
                               f"{match.group('prep')}'"))

    # Rule 6: "the tangle is defined in terms of the convex roof
    # extension: [EQ]". After a colon the equation carries out what the
    # sentence announced, so the subject of the defining verb names it.
    # Only if no further clause follows the verb.
    root = equation.sent.root
    last_verb = not any(t.pos_ in ("VERB", "AUX") and t.i != equation.i
                        for t in doc[root.i + 1:])
    if (without_brackets.rstrip().endswith(":") and root is not verb
            and last_verb
            and root.lemma_.lower() in ("define", "give", "write", "express")
            and any(c.dep_ == "auxpass" for c in root.children)):
        for subject in root.children:
            if subject.dep_ == "nsubjpass":
                normal.append((phrase_of(subject),
                               f"subject of '{root.text}' before the colon"))

    reasons = []
    for tokens, rule in preferred + normal:
        name, reason = validate_name(tokens)
        if name:
            return name, f"{rule} -> '{name}'"
        reasons.append(f"{rule}: {reason}")
    if reasons:
        return None, "candidates rejected (" + "; ".join(reasons[:2]) + ")"
    return None, "lead-in has no noun phrase that stands for the equation"


def extract_name_from_mention(mention_sentences):
    """
    Find a noun phrase that is in apposition to a reference.

    Only three safe patterns are accepted, where the reference clearly
    restates the noun phrase:

    * "the dual problem (15)"                  - number directly after it,
    * "the bracket given in Eq. (16)"          - given/defined in/by,
    * "the wave function, Eq. (13), ..."       - enclosed by commas.

    Parameters
    ----------
    mention_sentences : list of tuple
        ``(sentence, start, end)``: sentence with placeholders and the
        character offsets of the reference inside the sentence.

    Returns
    -------
    name : str or None
        The name, or None.
    evidence : str
        Short description for the audit trail ("" if nothing matched).
    """
    for sentence, start, end in mention_sentences:
        prefix = sentence[:start]
        match = _BEFORE_REFERENCE.search(prefix)
        if not match:
            continue
        bridge = match.group(0)
        if _PARTICIPLE.search(bridge):
            pattern = "phrase + 'given/defined in' + reference"
        elif "," in bridge:
            # an apposition needs a closing comma after the reference
            if not re.match(r"\s*\)?\s*,", sentence[end:]):
                continue
            pattern = "phrase, reference, (apposition)"
        elif not _REFERENCE_WORD.search(bridge):
            pattern = "phrase directly followed by (number)"
        else:
            continue
        phrase_end = match.start()  # the noun phrase must end exactly here
        for chunk in nlp.parse(sentence).noun_chunks:
            if chunk.end_char not in (phrase_end, phrase_end - 1):
                continue
            name, _ = validate_name(list(chunk))
            if name:
                shown = clip(prefix[-60:] + sentence[start:end + 2], 90)
                return name, f"{pattern}: '{shown}' -> '{name}'"
    return None, ""


# ---------------------------------------------------------------------------
# Info: follow-up and mentions
# ---------------------------------------------------------------------------

def select_follow_up(after, after_source, equation_latex):
    """
    Choose the sentences after the equation that explain it.

    A sentence is kept if it continues the equation sentence (starts in
    lower case or with a word such as "where", "here", "with") or if it
    uses a symbol of the equation. At most two sentences are kept, and
    the second one only if the first one was kept.

    Parameters
    ----------
    after : RenderedText or None
        Text behind the equation.
    after_source : str
        Where the text was found ("same paragraph", "next paragraph").
    equation_latex : str
        LaTeX of the equation.

    Returns
    -------
    sentences : list of str
        Kept sentences (placeholders).
    evidence : str
        Short description for the audit trail.
    """
    if after is None or not after.text:
        return [], "no text after the equation"
    sentences = [s for _, _, s in nlp.split_sentences(after.text)][:2]
    same_paragraph = after_source.startswith("same paragraph")
    kept, notes = [], []
    for position, sentence in enumerate(sentences):
        continuation = bool(_CONTINUATION.match(sentence)) \
            or sentence[:1].islower()
        symbols = shared_symbols(sentence, after.maths, equation_latex)
        if position == 0:
            keep = (continuation and same_paragraph) or bool(symbols)
        else:
            keep = bool(kept) and bool(symbols)
        if not keep:
            break
        kept.append(sentence)
        why = "continues the sentence" if continuation else ""
        if symbols:
            shown = ", ".join(sorted(symbols)[:4])
            why += ("; " if why else "") + f"shares symbols {shown}"
        notes.append(f"sentence {position + 1}: {why}")
    if not kept:
        return [], (f"{after_source}: first sentence neither continues the "
                    "equation sentence nor shares a symbol -> not used")
    return kept, f"{after_source}: kept " + " | ".join(notes)


def find_mention_sentences(mentions, targets):
    """
    Find the sentences that contain a reference to the equation.

    Parameters
    ----------
    mentions : list of RenderedText
        Paragraphs that link to the equation.
    targets : set of str
        HTML ids of the equation and of its block.

    Returns
    -------
    list of tuple
        ``(rendered, sentence, start, end)``: the paragraph, the sentence
        with placeholders and the offsets of the reference inside it.
    """
    found = []
    seen = set()
    for rendered in mentions:
        sentences = nlp.split_sentences(rendered.text)
        for start, end, target in rendered.refs:
            if target not in targets:
                continue
            for s_start, s_end, sentence in sentences:
                if s_start <= start < s_end and sentence not in seen:
                    seen.add(sentence)
                    # the sentence text was stripped of leading whitespace
                    shift = max(
                        rendered.text[s_start:s_end].find(sentence[:10]), 0)
                    offset = max(start - s_start - shift, 0)
                    found.append((rendered, sentence, offset,
                                  offset + (end - start)))
                    break
    return found


def compose_info(unit, context, lead, follow_sentences, mention_sentences):
    """
    Build the info text of an equation from the extracted pieces.

    Parameters
    ----------
    unit : EquationUnit
        The equation.
    context : EquationContext
        Text around the equation.
    lead : str
        Lead-in sentence (placeholders).
    follow_sentences : list of str
        Kept sentences after the equation (placeholders).
    mention_sentences : list of tuple
        Output of :func:`find_mention_sentences`.

    Returns
    -------
    str
        Info text: section, the sentence around the equation with the
        marker ``[EQUATION]`` at the position of the equation, and the
        sentences that reference the equation.
    """
    parts = []
    label = "Equation " + ", ".join(unit.numbers) if unit.numbers \
        else "Unnumbered equation"
    if context.section:
        label += f" in section '{context.section}'"
    parts.append(label + ".")
    if unit.notes:
        parts.append("Remark printed beside the equation: "
                     + "; ".join(unit.notes) + ".")

    around = []
    if lead and context.before_source == PROOF_SOURCE:
        # the equation opens a proof; the lead-in is the proved statement
        around.append("Proof of the statement '"
                      + clip(context.before.restore(lead), keep="end")
                      + " ...':")
    elif lead:
        around.append(clip(context.before.restore(lead), keep="end"))
    around.append(EQUATION_MARK)
    for sentence in follow_sentences:
        around.append(clip(context.after.restore(sentence)))
    if len(around) > 1:
        parts.append("Context: " + " ".join(around))

    used = {lead, *follow_sentences}
    mentions = [clip(rendered.restore(sentence), 300)
                for rendered, sentence, _, _ in mention_sentences
                if sentence not in used][:MAX_MENTIONS]
    if mentions:
        parts.append("Referenced in the paper: " + " ".join(
            f"({i}) {m}" for i, m in enumerate(mentions, 1)))
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def describe_equation(unit, context):
    """
    Extract name and info of one equation.

    Parameters
    ----------
    unit : EquationUnit
        The equation.
    context : EquationContext
        Text around the equation (from :class:`ContextFinder`).

    Returns
    -------
    name : str or None
        Name of the equation, or None if the paper gives none.
    info : str
        Explanation text copied from the paper.
    trail : AuditTrail
        Record of all extraction steps.
    """
    trail = AuditTrail()
    lead = lead_in_sentence(context.before)
    shown_lead = clip(context.before.restore(lead), 110, keep="end") \
        if lead else ""
    trail.add(find_text_before,
              f"{context.before_source}: lead-in '{shown_lead}'"
              if lead else context.before_source)

    follow, follow_note = select_follow_up(
        context.after, context.after_source, unit.latex)
    if follow:
        shown = clip(context.after.restore(follow[0]), 110)
        trail.add(find_text_after, f"{context.after_source}: '{shown}'")
    else:
        trail.add(find_text_after, context.after_source)
    trail.add(select_follow_up, follow_note)

    targets = set(unit.html_ids) | {unit.block_id}
    mentions = find_mention_sentences(context.mentions, targets)
    trail.add(find_mention_sentences,
              f"{len(mentions)} sentence(s) link to "
              f"<{unit.html_ids[0] if unit.html_ids else unit.block_id}>"
              + (f", e.g. '{clip(mentions[0][0].restore(mentions[0][1]), 90)}'"
                 if mentions else ""))

    # --- name: the first extractor that delivers a valid name wins --------
    name, source = None, None
    candidate, evidence = extract_name_from_naming_phrase(
        lead, follow[0] if follow else "")
    if evidence:
        trail.add(extract_name_from_naming_phrase, evidence)
    if candidate:
        # the phrase comes from the lead-in or from the follow-up text
        name = candidate
        source = context.before if lead and candidate in lead \
            else context.after
    if name is None and lead and context.before_source != PROOF_SOURCE:
        name, evidence = extract_name_from_lead_in(
            lead, context.position, context.shared)
        trail.add(extract_name_from_lead_in, evidence)
        source = context.before
    if name is None and follow:
        name, evidence = extract_name_from_follow_up(follow[0])
        if evidence:
            trail.add(extract_name_from_follow_up, evidence)
        source = context.after
    if name is None and mentions:
        name, evidence = extract_name_from_mention(
            [(sentence, start, end) for _, sentence, start, end in mentions])
        if evidence:
            trail.add(extract_name_from_mention, evidence)
        if name:
            source = next((rendered for rendered, sentence, _, _ in mentions
                           if name in sentence), None)
    if name is not None:
        # formulas inside the name: put the LaTeX back (or drop them)
        if _MATH_WORD.search(name):
            name = source.restore(name) if source is not None \
                else _MATH_WORD.sub("", name)
        name = " ".join(name.split())

    info = compose_info(unit, context, lead, follow, mentions)
    trail.add(compose_info,
              f"{len(info)} characters: section "
              f"{'yes' if context.section else 'no'}, lead-in "
              f"{'yes' if lead else 'no'}, {len(follow)} follow-up, "
              f"{min(len(mentions), MAX_MENTIONS)} reference sentence(s)")
    return name, info, trail
