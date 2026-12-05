r"""
Find the meaning of symbols in the running text of a paper.

Idea
----
Authors explain a symbol in the sentence where they introduce it, and
they use only a handful of sentence patterns for that. The extraction
follows the "Mathematical Language Processing" approach (Pagel and
Schubotz, 2014; Schubotz et al., 2016): the candidates for the meaning of
an identifier are the noun phrases of the same sentence, and they are
ranked by the pattern that links them to the identifier and by how often
the same meaning is given.

Patterns (``[S]`` is an inline formula that shows one symbol, ``NP`` a
noun phrase found with part-of-speech tags):

=====================  ===========================================  ======
pattern                example                                      weight
=====================  ===========================================  ======
copula                 "where [S] is the NP"                        1.0
defining verb          "[S] denotes the NP"                         1.0
naming verb            "the NP is denoted by [S]"                   1.0
apposition             "the NP [S]"                                 0.8
apposition (formula)   "the NP [S = ...]"                           0.7
trailing apposition    "with [S] the NP"                            0.7
equation name          the left side of a named displayed equation  0.75
=====================  ===========================================  ======

No language model is prompted: spaCy only provides sentence borders,
part-of-speech tags and lemmas, the rules below do the extraction.
"""

import re
from collections import defaultdict
from dataclasses import dataclass, field

from mathds import nlp
from mathds.equation_text import (GENERIC_NOUNS, LEADING_FILLERS, NOUN_LIKE,
                                  WEAK_ALONE, clip, validate_name)
from mathds.html_text import MATH_PLACEHOLDER
from mathds.mathml_symbols import leading_symbol

#: Forms of "to be" that link a symbol with its meaning.
COPULAS = {"is", "are", "was", "were", "be", "being"}

#: Participles between "is" and the meaning: "is called the NP".
PARTICIPLES_AFTER_BE = {"defined", "called", "termed", "named", "known",
                        "referred", "denoted", "taken", "chosen"}

#: Verbs with the symbol as subject: lemma -> (preposition, weight).
DEFINING_VERBS = {
    "denote": (None, 1.0), "represent": (None, 1.0), "label": (None, 1.0),
    "indicate": (None, 1.0), "signify": (None, 1.0),
    "designate": (None, 1.0), "stand": ("for", 1.0), "refer": ("to", 1.0),
    "correspond": ("to", 0.8), "describe": (None, 0.8),
}

#: Participles in front of the symbol: "the NP, denoted by [S]".
NAMING_PARTICIPLES = {
    "denoted", "represented", "given", "labeled", "labelled", "defined",
    "described", "called", "termed", "named", "indicated", "abbreviated",
    "written", "expressed", "characterized", "characterised",
    "parametrized", "parameterized", "designated",
}

#: Participles that may stand directly in front of a symbol, without
#: "by" or "as": "the detuning, denoted $\Delta$".
_DIRECT_PARTICIPLES = {"denoted", "called", "termed", "named", "labeled",
                       "labelled"}

#: Active verbs: "we denote the NP by [S]".
NAMING_VERBS = {"denote", "call", "define", "write", "label", "name",
                "abbreviate", "express", "represent", "designate",
                "introduce"}

#: Words that link a noun phrase and its symbol after a naming verb.
_LINKS = {"by", "as", "with"}

#: Head nouns that describe a statement and not a symbol. "the regime
#: $g=\nu$" does not explain the symbol $g$.
STATEMENT_NOUNS = GENERIC_NOUNS | {
    "regime", "constraint", "assumption", "requirement", "approximation",
    "ansatz", "substitution", "replacement", "property", "resonance",
    "interaction", "situation", "scenario", "setting", "configuration",
    "instance", "range", "interval", "threshold", "boundary",
}

#: Pattern weights (see the module docstring).
WEIGHTS = {
    "copula": 1.0, "naming verb": 1.0, "apposition": 0.8,
    "apposition (formula)": 0.7, "trailing apposition": 0.7,
    "equation name": 0.75,
}

#: Factor for lists with "respectively": the noun phrase belongs to all
#: listed symbols together, so it is less precise for each of them.
RESPECTIVELY_FACTOR = 0.6

#: Factor for a meaning that is one vague noun ("parameter", "state").
#: It is kept, but a richer meaning from another sentence should win.
VAGUE_FACTOR = 0.75

#: Vague single nouns in addition to the list used for equation names.
_VAGUE_NOUNS = WEAK_ALONE | {"index", "integer", "number", "set", "term",
                             "quantity", "value", "scalar", "symbol"}

#: Bonus for every further sentence that gives the same meaning.
REPEAT_BONUS = 0.05

#: Maximum length of the evidence sentence in the dataset.
MAX_EVIDENCE_CHARS = 200

_MATH_WORD = re.compile(MATH_PLACEHOLDER + r"(\d+)")


@dataclass
class MeaningCandidate:
    """
    One possible meaning of a symbol, found in one sentence.

    Attributes
    ----------
    symbol : str
        Canonical LaTeX name of the symbol.
    meaning : str
        The noun phrase (inline formulas restored).
    key : str
        Lemmas of the noun phrase; equal keys count as the same meaning.
    pattern : str
        Name of the sentence pattern that matched.
    weight : float
        Reliability of the pattern, between 0 and 1.
    sentence : str
        The sentence in which the meaning was found (evidence).
    order : int
        Running number of the sentence in the paper.
    """

    symbol: str
    meaning: str
    key: str
    pattern: str
    weight: float
    sentence: str
    order: int


@dataclass
class RankedMeaning:
    """
    The selected meaning of a symbol in one paper.

    Attributes
    ----------
    best : MeaningCandidate
        The candidate that represents the winning meaning.
    score : float
        Confidence between 0 and 1.
    support : int
        Number of sentences that give this meaning.
    n_candidates : int
        Number of all candidates of the symbol in the paper.
    others : list of str
        Up to two other meanings that lost the ranking.
    """

    best: MeaningCandidate
    score: float
    support: int
    n_candidates: int
    others: list = field(default_factory=list)


# ---------------------------------------------------------------------------
# Noun phrases from part-of-speech tags
# ---------------------------------------------------------------------------

def _is_math(token):
    """Return True if the token is the placeholder of an inline formula."""
    return _MATH_WORD.fullmatch(token.text) is not None


def _is_noun(token):
    """Return True for a noun that can be the head of a noun phrase."""
    if _is_math(token):
        return False
    return token.pos_ in ("NOUN", "PROPN") or token.lower_ in NOUN_LIKE


def _is_modifier(token):
    """
    Return True for a word that can stand inside a noun phrase.

    Adjectives, nouns, hyphens of compound words, numbers and participles
    used as adjectives ("reduced density operator") are accepted.
    """
    if _is_math(token):
        return False
    if token.pos_ in ("ADJ", "NOUN", "PROPN", "NUM"):
        return True
    if token.text in ("-", "\u2013"):
        return True
    if token.tag_ == "POS":            # "the particle's mass"
        return True
    return token.tag_ in ("VBN", "VBG") and token.dep_ in ("amod", "compound")


def noun_phrase_left(doc, end, lower):
    """
    Collect the noun phrase that ends directly in front of a position.

    Parameters
    ----------
    doc : spacy.tokens.Doc
        Parsed paragraph.
    end : int
        Token index after the last word of the phrase.
    lower : int
        First token index of the sentence (the phrase cannot start
        before it).

    Returns
    -------
    list of spacy.tokens.Token
        Tokens "(modifier)* noun" (possibly empty). The determiner is not
        included.
    """
    last = end - 1
    if last < lower or not _is_noun(doc[last]):
        return []
    start = last
    while start - 1 >= lower and _is_modifier(doc[start - 1]):
        start -= 1
    while start < last and doc[start].tag_ == "POS":
        start += 1                     # "$X$'s mass": no owner in front
    return list(doc[start:end])


def extend_left(doc, phrase, lower):
    """
    Extend a noun phrase to the left over "... of (the)".

    For the subject of a naming verb the first noun is the head: in "the
    phase space point of the extended system is defined as [S]" the
    symbol is the point, not the system.

    Parameters
    ----------
    doc : spacy.tokens.Doc
        Parsed paragraph.
    phrase : list of spacy.tokens.Token
        Noun phrase found by :func:`noun_phrase_left` (may be empty).
    lower : int
        First token index of the sentence.

    Returns
    -------
    list of spacy.tokens.Token
        The phrase, extended by at most two "of" attachments.
    """
    for _ in range(2):
        if not phrase:
            break
        position = phrase[0].i - 1
        if position >= lower and doc[position].pos_ == "DET":
            position -= 1
        if position < lower or doc[position].lower_ != "of":
            break
        head = noun_phrase_left(doc, position, lower)
        if not head:
            break
        phrase = list(doc[head[0].i:phrase[-1].i + 1])
    return phrase


def noun_phrase_right(doc, start, upper, coordinated=False):
    """
    Collect the noun phrase that begins at a position.

    The phrase is "(determiner) (modifier)* noun", optionally followed by
    up to two "of ..." attachments ("the rate of photon loss").

    Parameters
    ----------
    doc : spacy.tokens.Doc
        Parsed paragraph.
    start : int
        Token index where the phrase should begin.
    upper : int
        Token index after the last token of the sentence.
    coordinated : bool, optional
        Also accept "noun and noun" ("annihilation and creation
        operators"). Used when several symbols are explained at once.

    Returns
    -------
    list of spacy.tokens.Token
        Tokens of the phrase (possibly empty).
    """
    first = start
    if first < upper and doc[first].pos_ == "DET":
        first += 1
    end = first
    while end < upper and _is_modifier(doc[end]):
        end += 1
    def cut_word(position):
        """True if a word goes on after ``position`` with a hyphen."""
        return (position < upper and doc[position].text in ("-", "\u2013")
                and not doc[position - 1].whitespace_)

    # a phrase must end with a noun, and not inside a compound word:
    # "block-diagonalizable" is an adjective, "block" is not its head
    while end > first and (not _is_noun(doc[end - 1]) or cut_word(end)):
        end -= 1
    if end == first:
        return []
    if coordinated and end < upper and doc[end].lower_ == "and":
        second = end + 1
        while second < upper and _is_modifier(doc[second]):
            second += 1
        while second > end + 1 and not _is_noun(doc[second - 1]):
            second -= 1
        if second > end + 1:
            end = second
    for _ in range(2):                 # "... of the mirror"
        if not (end < upper and doc[end].lower_ == "of"):
            break
        inner = end + 1
        if inner < upper and doc[inner].pos_ == "DET":
            inner += 1
        stop = inner
        while stop < upper and (_is_modifier(doc[stop])
                                or _is_math(doc[stop])):
            stop += 1
        while stop > inner and not (_is_noun(doc[stop - 1])
                                    or _is_math(doc[stop - 1])):
            stop -= 1
        if stop == inner:
            break
        end = stop
    return list(doc[first:end])


def split_items(doc, start, upper, count):
    """
    Read a list of ``count`` noun phrases: "the NP, the NP and the NP".

    Used for sentences with "respectively", where the i-th noun phrase
    explains the i-th symbol.

    Parameters
    ----------
    doc : spacy.tokens.Doc
        Parsed paragraph.
    start : int
        Token index where the list should begin.
    upper : int
        Token index after the last token of the sentence.
    count : int
        Number of noun phrases that are expected.

    Returns
    -------
    list of list or None
        The noun phrases in order, or None if the text is not a clean
        list of exactly ``count`` phrases.
    """
    items = []
    position = start
    while True:
        phrase = noun_phrase_right(doc, position, upper)
        if not phrase:
            return None
        items.append(phrase)
        position = phrase[-1].i + 1
        if len(items) == count:
            # "the creation and annihilation operators": the plural head
            # of the last phrase also belongs to the phrases before it
            head = items[-1][-1]
            if len(items[-1]) > 1 and head.tag_ in ("NNS", "NNPS"):
                for number, item in enumerate(items[:-1]):
                    simple = all(t.lower_ != "of" for t in item)
                    if simple and item[-1].tag_ not in ("NNS", "NNPS"):
                        items[number] = item + [head]
            return items
        separators = 0
        while position < upper and doc[position].lower_ in (",", "and"):
            position += 1
            separators += 1
        if not separators:
            return None


def clean_meaning(tokens, rendered, statement_check=False):
    """
    Turn noun-phrase tokens into a meaning, or reject them.

    Parameters
    ----------
    tokens : list of spacy.tokens.Token
        Candidate noun phrase.
    rendered : RenderedText
        The paragraph (needed to restore formulas inside the phrase).
    statement_check : bool, optional
        Reject phrases whose head noun describes a statement ("the
        regime", "the limit"); used when the formula is an equation.

    Returns
    -------
    meaning : str or None
        The cleaned phrase, or None if it was rejected.
    key : str
        Lemma key of the phrase ("" if rejected).
    """
    if not tokens:
        return None, ""
    name, _ = validate_name(tokens, allow_weak=True)
    if not name:
        return None, ""
    words = [t for t in tokens if t.is_alpha and not _is_math(t)
             and t.pos_ != "DET" and t.lower_ not in LEADING_FILLERS]
    if not words:
        return None, ""
    if statement_check:
        head = [t for t in tokens if _is_noun(t)][-1:]
        forms = {head[0].lemma_.lower(), head[0].lower_} if head else set()
        if forms & STATEMENT_NOUNS:
            return None, ""
    key = " ".join(t.lemma_.lower() for t in words)
    return rendered.restore(name), key


# ---------------------------------------------------------------------------
# Sentence patterns
# ---------------------------------------------------------------------------

def _symbol_groups(doc, sent):
    """
    Find the formulas of a sentence, with lists kept together.

    "$a$, $b$ and $c$ are ..." is one group of three formulas, because
    the words before and after the list describe all of them.

    Parameters
    ----------
    doc : spacy.tokens.Doc
        Parsed paragraph.
    sent : spacy.tokens.Span
        One sentence.

    Yields
    ------
    list of int
        Token indices of the formulas of one group.
    """
    position = sent.start
    while position < sent.end:
        if not _is_math(doc[position]):
            position += 1
            continue
        members = [position]
        position += 1
        while True:
            probe, separators = position, 0
            while (probe < sent.end and separators < 2
                   and doc[probe].lower_ in (",", "and", "or")):
                probe += 1
                separators += 1
            if separators and probe < sent.end and _is_math(doc[probe]):
                members.append(probe)
                position = probe + 1
            else:
                break
        yield members


def _skip(doc, position, upper, test):
    """Advance ``position`` while ``test(token)`` holds; return the index."""
    while position < upper and test(doc[position]):
        position += 1
    return position


def _skip_back(doc, position, lower, test):
    """Move ``position`` backwards while ``test(token)`` holds."""
    while position >= lower and test(doc[position]):
        position -= 1
    return position


def match_patterns(doc, sent, members, respectively=False):
    """
    Apply all sentence patterns to one group of formulas.

    Parameters
    ----------
    doc : spacy.tokens.Doc
        Parsed paragraph.
    sent : spacy.tokens.Span
        The sentence of the group.
    members : list of int
        Token indices of the formulas of the group.
    respectively : bool, optional
        The sentence contains "respectively": a list of noun phrases is
        then matched one by one with the list of formulas.

    Returns
    -------
    list of tuple
        ``(pattern, tokens, weight)`` for every pattern that matched;
        ``tokens`` is the noun phrase that describes the formulas. For a
        "respectively" list it is a list of noun phrases, one for each
        formula of the group.
    """
    first, last = members[0], members[-1]
    lower, upper = sent.start, sent.end
    matches = []

    def is_adverb(token):
        """Adverbs between verb and noun phrase are skipped."""
        return token.pos_ == "ADV" or token.lower_ in ("both", "each")

    # --- apposition: "the coupling strength [S]" --------------------------
    # Not if the formula is the first part of a compound word, as in
    # "the positive-parity [S] -band": the words then describe the band.
    prefix = last + 1 < upper and doc[last + 1].text.startswith(
        ("-", "\u2013"))
    before = noun_phrase_left(doc, first, lower)
    if before and not prefix:
        phrase = before
        # "the frequency [S] of the cavity" -> "frequency of the cavity"
        if len(members) == 1 and last + 1 < upper \
                and doc[last + 1].lower_ == "of":
            tail = noun_phrase_right(doc, last + 2, upper)
            heads = {t.lemma_.lower() for t in tail if _is_noun(t)}
            if tail and not heads & GENERIC_NOUNS:
                phrase = before + list(doc[last + 1:tail[-1].i + 1])
        matches.append(("apposition", phrase, WEIGHTS["apposition"]))

    # --- naming verb in front: "the NP is denoted by [S]" -----------------
    probe = first - 1
    linked = probe >= lower and doc[probe].lower_ in _LINKS
    if linked:
        probe -= 1
    if probe >= lower and doc[probe].lower_ in NAMING_PARTICIPLES and (
            linked or doc[probe].lower_ in _DIRECT_PARTICIPLES):
        participle = doc[probe]
        probe = _skip_back(doc, probe - 1, lower, is_adverb)
        probe = _skip_back(doc, probe, lower,
                           lambda t: t.lower_ in COPULAS)
        probe = _skip_back(doc, probe, lower, is_adverb)
        if probe >= lower and doc[probe].text == ",":
            probe -= 1
        phrase = extend_left(doc, noun_phrase_left(doc, probe + 1, lower),
                             lower)
        # "the probability of the event that ... to the BS is denoted as
        # [S]": the words next to the verb belong to a sub-clause. The
        # dependency tree knows the real subject of the verb.
        # A coordinated verb shares the subject of the first verb.
        owner = participle
        while owner.dep_ == "conj" and owner.head.pos_ in ("VERB", "AUX") \
                and not any(c.dep_ in ("nsubjpass", "nsubj")
                            for c in owner.children):
            owner = owner.head
        subject = next((c for c in owner.children
                        if c.dep_ in ("nsubjpass", "nsubj") and _is_noun(c)
                        and lower <= c.i < participle.i), None)
        if subject is not None and not (
                phrase and phrase[0].i <= subject.i <= phrase[-1].i):
            phrase = noun_phrase_left(doc, subject.i + 1, lower) or phrase
        if phrase:
            matches.append(("naming verb", phrase, WEIGHTS["naming verb"]))
    elif linked and probe >= lower and _is_noun(doc[probe]):
        # "we denote the translation rate by [S]"
        phrase = noun_phrase_left(doc, probe + 1, lower)
        verb = _skip_back(doc, phrase[0].i - 1, lower,
                          lambda t: t.pos_ == "DET")
        if verb >= lower and doc[verb].lemma_.lower() in NAMING_VERBS:
            matches.append(("naming verb", phrase, WEIGHTS["naming verb"]))

    # --- patterns behind the formulas ---------------------------------------
    # The formulas must be the subject. "the value of $x$ is the sum"
    # says nothing about $x$: a preposition in front blocks the patterns.
    left = (before[0].i if before else first) - 1
    left = _skip_back(doc, left, lower, lambda t: t.pos_ == "DET")
    blocked = left >= lower and doc[left].pos_ == "ADP"
    after = last + 1
    matched_verb = False
    if not blocked and after < upper:
        token = doc[after]
        lemma = token.lemma_.lower()
        if token.lower_ in COPULAS:
            # "[S] is (simply) (called) the NP"
            position = _skip(doc, after + 1, upper, is_adverb)
            if position < upper and \
                    doc[position].lower_ in PARTICIPLES_AFTER_BE:
                position += 1
                position = _skip(doc, position, upper,
                                 lambda t: t.lower_ in ("to", "as", "be"))
            phrase = noun_phrase_right(doc, position, upper,
                                       coordinated=len(members) > 1)
            if respectively and len(members) > 1:
                # one noun phrase for each formula, in the same order
                phrase = split_items(doc, position, upper,
                                     len(members)) or phrase
            if phrase:
                matches.append(("copula", phrase, WEIGHTS["copula"]))
                matched_verb = True
        elif lemma in DEFINING_VERBS and token.pos_ in ("VERB", "AUX"):
            # "[S] denotes the NP", "[S] stands for the NP"
            preposition, weight = DEFINING_VERBS[lemma]
            position = after + 1
            if preposition is None or (position < upper
                                       and doc[position].lower_ == preposition):
                if preposition is not None:
                    position += 1
                phrase = noun_phrase_right(doc, position, upper,
                                           coordinated=len(members) > 1)
                if phrase:
                    matches.append(("defining verb", phrase, weight))
                    matched_verb = True

    # --- trailing apposition: "with [S] the NP", "[S], the NP," -------------
    if not matched_verb and after < upper:
        position = after
        comma = doc[position].text == ","
        if comma:
            position += 1
        introduced = first - 1 >= lower and doc[first - 1].lower_ in (
            "with", "where", "and", ",")
        called = first - 1 >= lower and doc[first - 1].lemma_.lower() in (
            "call", "name", "term")
        if position < upper and doc[position].lower_ in ("the", "a", "an") \
                and (comma or introduced or called):
            phrase = noun_phrase_right(doc, position, upper)
            closing = phrase[-1].i + 1 if phrase else upper
            closed = closing >= upper or doc[closing].text in (
                ",", ".", ";", ")", "and")
            if phrase and closed:
                pattern = "naming verb" if called else "trailing apposition"
                matches.append((pattern, phrase, WEIGHTS[pattern]))
    return matches


def extract_symbol_meanings(rendered, first_order=0):
    """
    Find candidate meanings of symbols in one paragraph.

    Parameters
    ----------
    rendered : RenderedText
        Paragraph with protected inline formulas.
    first_order : int, optional
        Running number of the first sentence of the paragraph.

    Returns
    -------
    candidates : list of MeaningCandidate
        All matches of the sentence patterns.
    n_sentences : int
        Number of sentences of the paragraph (0 if it was skipped because
        it contains no formula that shows a single symbol).
    """
    # which inline formulas show exactly one symbol?
    shown = {}
    for index, node in enumerate(rendered.nodes):
        symbol, form = leading_symbol(node)
        if symbol is not None:
            shown[index] = (symbol, form)
    if not shown:
        return [], 0

    doc = nlp.parse(rendered.text)
    candidates = []
    n_sentences = 0
    for sent in doc.sents:
        order = first_order + n_sentences
        n_sentences += 1
        respectively = "respectively" in sent.text.lower()
        evidence = None
        for members in _symbol_groups(doc, sent):
            targets = []
            for position in members:
                index = int(_MATH_WORD.fullmatch(doc[position].text).group(1))
                if index in shown:
                    targets.append((position,) + shown[index])
            if not targets:
                continue
            for pattern, tokens, weight in match_patterns(
                    doc, sent, members, respectively):
                paired = isinstance(tokens[0], list)   # one phrase each
                if respectively and len(members) > 1 and not paired:
                    weight *= RESPECTIVELY_FACTOR
                shared_tokens = tokens
                # "the period [S1] and [S2] ..." : a singular noun in
                # front of a list belongs to the first formula only
                nouns = [] if paired else [t for t in tokens if _is_noun(t)]
                plural = bool(nouns) and nouns[-1].tag_ in ("NNS", "NNPS")
                for position, symbol, form in targets:
                    if pattern == "apposition" and not plural \
                            and position != members[0]:
                        continue
                    if paired:
                        tokens = shared_tokens[members.index(position)]
                    formula = form == "definition"
                    if pattern == "apposition" and formula:
                        label = "apposition (formula)"
                        weight_here = min(weight, WEIGHTS[label])
                    else:
                        label, weight_here = pattern, weight
                    meaning, key = clean_meaning(
                        tokens, rendered,
                        statement_check=formula and pattern == "apposition")
                    if meaning is None:
                        continue
                    if " " not in key and key in _VAGUE_NOUNS:
                        weight_here *= VAGUE_FACTOR
                    if evidence is None:
                        evidence = clip(rendered.restore(sent.text),
                                        MAX_EVIDENCE_CHARS)
                    candidates.append(MeaningCandidate(
                        symbol=symbol.name, meaning=meaning, key=key,
                        pattern=label, weight=round(weight_here, 2),
                        sentence=evidence, order=order))
    return candidates, n_sentences


def rank_meanings(candidates):
    """
    Select the best meaning for every symbol of one paper.

    Candidates with the same lemma key are one meaning. The score of a
    meaning is the weight of its best pattern plus a small bonus for
    every further sentence that repeats it (maximum 1.0). Ties are won
    by the meaning that appears first in the paper, because symbols are
    usually defined where they are introduced.

    Parameters
    ----------
    candidates : list of MeaningCandidate
        All candidates of one paper.

    Returns
    -------
    dict
        Symbol name -> RankedMeaning.
    """
    by_symbol = defaultdict(list)
    for candidate in candidates:
        by_symbol[candidate.symbol].append(candidate)

    ranked = {}
    for symbol, items in by_symbol.items():
        groups = defaultdict(list)
        for item in items:
            groups[item.key].append(item)

        def score(group):
            """Score of one meaning (see the docstring above)."""
            repeats = min(len(group) - 1, 4)
            best = max(item.weight for item in group)
            return round(min(1.0, best + REPEAT_BONUS * repeats), 2)

        ordered = sorted(groups.values(),
                         key=lambda g: (-score(g), min(i.order for i in g)))
        winner = ordered[0]
        best = max(winner, key=lambda item: (item.weight, -item.order))
        ranked[symbol] = RankedMeaning(
            best=best, score=score(winner), support=len(winner),
            n_candidates=len(items),
            others=[group[0].meaning for group in ordered[1:3]])
    return ranked
