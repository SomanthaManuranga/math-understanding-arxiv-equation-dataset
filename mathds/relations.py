r"""
Relation metric between the equations of the dataset (task part 3).

For every pair of equations the task asks for a number in [-1, 1]:
1 = identical meaning, 0 = no relation at all, -1 = exactly opposite
meaning. This module defines the number as

    metric = sign * relatedness

**relatedness** (0 ... 1) says how much two equations have in common. It
is the weighted mean of up to four similarities, each one read from a
different part of the dataset entry:

=========  ======  ====================================================
component  weight  compares
=========  ======  ====================================================
formula    0.40    the structure of the two LaTeX formulas (symbol
                   pairs of the symbol layout tree, see
                   :mod:`mathds.formula_tree`)
text       0.25    the words of the explanation text ("info")
symbols    0.20    the meanings of the symbols used in the equations
name       0.15    the names of the equations (only if both have one)
=========  ======  ====================================================

Every similarity is the cosine of two TF-IDF vectors (vector space
model, Salton 1975): a feature that occurs in almost every equation,
like "variable = ...", counts little, a rare one counts much. A
component that is missing for one of the equations (no name, no symbol
meaning) is left out and the other weights are scaled up. Two random
equations still share a few common features, so the typical similarity
of a random pair (the median over all pairs) is subtracted first: "no
relation" then really gives 0.

**sign** is -1 if one of the opposition rules fires, otherwise +1:

* the same two sides with a negated relation (``a = b`` / ``a \neq b``,
  ``a < b`` / ``a \geq b``) or a reversed one (``a < b`` / ``a > b``),
* the same equation with the opposite sign on one side,
* the same formula with an opposite operator (``\max`` / ``\min``),
* names that are antonyms ("upper bound" / "lower bound").

The method uses only counted features of the dataset file. No language
model is prompted and no trained vectors are used, so every value can
be traced back to the shared features that are listed in the audit
trail.

Run ``python -m mathds.relations`` to write ``relations_<exam id>.json``
with 100 representative pairs (see :func:`select_pairs`).
"""

import difflib
import json
import math
import random
import re
import sys
from collections import Counter
from functools import lru_cache

import numpy as np

from mathds import config
from mathds.audit import AuditTrail
from mathds.build_dataset import DATASET_FILE
from mathds.formula_tree import formula_features, tokenize_latex
from mathds.nlp import parse

#: Weight of every component of the relatedness. Fixed by hand (there
#: are no labelled pairs to fit them): the formula itself counts most,
#: the name least because few equations have one.
WEIGHTS = {"formula": 0.40, "text": 0.25, "symbols": 0.20, "name": 0.15}

#: Number of pairs in the relations file.
N_PAIRS = 100

#: An equation appears at most this often in the relations file.
MAX_USES = 2

#: Two sides of an equation count as "the same" from this agreement on.
#: The value was set after reading the candidate list of the dataset:
#: of 2118 pairs with a negated or reversed relation sign only one is a
#: real negation (agreement 0.71), all others are below 0.6.
SAME_SIDE = 0.7

#: Antonym names must agree at least this much in their other words.
SAME_NAME = 0.5

#: An explanation text is only compared if it has at least this many
#: different content words. With one or two words the cosine jumps
#: between 0 and 1 by chance ("where we define ..." in two papers).
MIN_TEXT_WORDS = 3

#: Decimal places of the metric in the output file.
DECIMALS = 3

#: Output file required by the task.
RELATIONS_FILE = config.OUTPUT_DIR / f"relations_{config.EXAM_ID}.json"

#: Numbers for the report (distribution of the metric, strata).
STATS_FILE = config.OUTPUT_DIR / f"relation_stats_{config.EXAM_ID}.json"

#: Bands of the metric used to choose the pairs: name, lower limit
#: (included), upper limit (excluded), number of pairs to select.
BANDS = (
    ("opposite", -1.0, 0.0, 10),
    ("no relation", 0.0, 0.05, 14),
    ("weak", 0.05, 0.15, 19),
    ("moderate", 0.15, 0.30, 19),
    ("strong", 0.30, 0.50, 19),
    ("very strong", 0.50, 1.01, 19),
)

#: Word classes that carry the content of a text.
CONTENT_POS = {"NOUN", "PROPN", "ADJ", "VERB"}

#: Labels that start the parts of an explanation text. The part before
#: the first label (equation number and section title) is not compared.
INFO_LABELS = ("Context:", "Remark printed beside the equation:",
               "Referenced in the paper:", "Proof of the statement")

_MATH = re.compile(r"\$[^$]*\$")
_INFO_NOISE = re.compile("|".join(
    re.escape(label) for label in INFO_LABELS + ("[EQUATION]",)))

#: Signs that relate the two sides of an equation.
RELATION_SIGNS = {
    "=", "\\neq", "<", ">", "\\leq", "\\geq", "\\ll", "\\gg", "\\in",
    "\\notin", "\\subset", "\\supset", "\\subseteq", "\\supseteq",
    "\\not\\subset", "\\equiv", "\\not\\equiv", "\\approx", "\\simeq",
    "\\sim", "\\propto", "\\rightarrow", "\\leftarrow", "\\mapsto", ":=",
}

#: Relation and its negation: both cannot be true together.
NEGATED = {frozenset(pair) for pair in (
    ("=", "\\neq"), ("\\equiv", "\\not\\equiv"), ("<", "\\geq"),
    (">", "\\leq"), ("\\in", "\\notin"), ("\\subset", "\\not\\subset"),
)}

#: Relation and its mirror image: the order of the sides is reversed.
MIRRORED = {frozenset(pair) for pair in (
    ("<", ">"), ("\\leq", "\\geq"), ("\\ll", "\\gg"),
    ("\\subset", "\\supset"), ("\\subseteq", "\\supseteq"),
    ("\\rightarrow", "\\leftarrow"),
)}

#: Operators with opposite meaning.
OPPOSITE_OPERATORS = {frozenset(pair) for pair in (
    ("\\max", "\\min"), ("\\sup", "\\inf"), ("\\limsup", "\\liminf"),
    ("\\uparrow", "\\downarrow"), ("\\forall", "\\exists"),
)}

_OPENING = {"{", "(", "[", "\\{", "\\begin"}
_CLOSING = {"}", ")", "]", "\\}", "\\end"}

#: Antonyms that are common in scientific writing (lemmas). The list is
#: written by hand; a word pair that is missing here is not recognised.
ANTONYMS = {frozenset(pair.split("/")) for pair in (
    "upper/lower maximum/minimum maximal/minimal max/min "
    "increase/decrease creation/annihilation raising/lowering "
    "raise/lower absorption/emission attractive/repulsive "
    "positive/negative even/odd left/right forward/backward "
    "initial/final start/end starting/final begin/end input/output "
    "incoming/outgoing encoding/decoding encode/decode sender/receiver "
    "necessary/sufficient ground/excited finite/infinite "
    "homogeneous/inhomogeneous coherent/incoherent elastic/inelastic "
    "reversible/irreversible separable/entangled pure/mixed "
    "discrete/continuous open/closed true/false success/failure "
    "gain/loss source/sink birth/death retarded/advanced inner/outer "
    "internal/external direct/inverse direct/indirect primal/dual "
    "convex/concave supremum/infimum superior/inferior fast/slow "
    "high/low strong/weak large/small long/short heating/cooling "
    "before/after past/future top/bottom up/down equality/inequality "
    "dependent/independent order/disorder variant/invariant "
    "symmetric/asymmetric regular/irregular stable/unstable "
    "constructive/destructive bright/dark best/worst").split()}

#: Prefixes that turn a word into its opposite ("antisymmetric").
NEGATING_PREFIXES = ("anti", "non", "un", "counter")

#: Words that turn a name into its opposite ("inverse Fourier transform",
#: "non-unitary": hyphens are read as spaces).
NEGATING_WORDS = {"inverse", "reverse", "reversed", "opposite", "negated",
                  "non", "anti"}


def content_tokens(text, any_class=False):
    """
    Find the content words of a text.

    Parameters
    ----------
    text : str
        English text; formulas are written as ``$LaTeX$``.
    any_class : bool, optional
        Keep words of every word class. Used for names: a name is a
        short phrase without a sentence around it, and the tagger then
        often gives a wrong word class ("upper" as adverb).

    Returns
    -------
    list of spacy.tokens.Token
        Nouns, proper nouns, adjectives and verbs. Formulas, stop words,
        numbers and words with fewer than three letters are left out.
    """
    return [token for token in parse(_MATH.sub(" ", text).strip())
            if (any_class or token.pos_ in CONTENT_POS) and token.is_alpha
            and not token.is_stop and len(token.text) > 2]


def content_words(text, any_class=False):
    """
    Reduce a text to the lemmas of its content words.

    Parameters
    ----------
    text : str
        English text; formulas are written as ``$LaTeX$``.
    any_class : bool, optional
        Keep words of every word class (see :func:`content_tokens`).

    Returns
    -------
    list of str
        Lower-case lemmas of the content words.
    """
    return [token.lemma_.lower()
            for token in content_tokens(text, any_class)]


def formula_bag(latex):
    """
    Describe a formula by its symbol-pair features.

    Parameters
    ----------
    latex : str
        LaTeX of the equation.

    Returns
    -------
    collections.Counter
        Feature -> count, see :func:`mathds.formula_tree.formula_features`.
    """
    return formula_features(latex)


def text_bag(info):
    """
    Describe an explanation text by its content words.

    Parameters
    ----------
    info : str
        The "info" text of an equation.

    Returns
    -------
    collections.Counter
        Lemma -> count. The first sentence (equation number and section
        title) and the labels of the text parts are not counted, because
        they say where the equation stands, not what it means. Empty if
        the text has fewer than :data:`MIN_TEXT_WORDS` different words.
    """
    starts = [info.find(label) for label in INFO_LABELS if label in info]
    body = info[min(starts):] if starts else ""
    bag = Counter(content_words(_INFO_NOISE.sub(" ", body)))
    return bag if len(bag) >= MIN_TEXT_WORDS else Counter()


def name_bag(name):
    """
    Describe an equation name by its content words.

    Parameters
    ----------
    name : str or None
        Name of the equation.

    Returns
    -------
    collections.Counter
        Lemma -> count; empty if the equation has no name.
    """
    if not name:
        return Counter()
    return Counter(content_words(name, any_class=True))


def symbol_bags(dataset, ids):
    """
    Describe every equation by the meanings of its symbols.

    Parameters
    ----------
    dataset : dict
        The dataset with the parts "equations" and "symbols".
    ids : list of str
        Equation ids in the order of the result.

    Returns
    -------
    list of collections.Counter
        One bag for every equation. For every symbol of the equation
        that has a meaning in the dataset the bag holds the words of the
        meaning ("word frequency": comparable between papers) and the
        symbol itself together with its paper ("symbol \\omega in
        1308.4213": the same quantity inside one paper).
    """
    bags = {equation_id: Counter() for equation_id in ids}
    for symbol, entry in dataset["symbols"].items():
        for item in entry["meanings"]:
            words = content_words(item["meaning"])
            for equation_id in item["equations"]:
                bag = bags[equation_id]
                bag[f"symbol {symbol} in {item['paper']}"] += 1
                for word in words:
                    bag["word " + word] += 1
    return [bags[equation_id] for equation_id in ids]


def tfidf_weights(bags):
    """
    Turn bags of features into TF-IDF vectors of length one.

    Parameters
    ----------
    bags : list of collections.Counter
        Feature -> count for every equation; a bag may be empty.

    Returns
    -------
    list of dict
        Feature -> weight for every equation. The weight is
        ``(1 + ln count) * (ln((1 + n) / (1 + df)) + 1)`` where ``n`` is
        the number of non-empty bags and ``df`` the number of bags with
        the feature; the vector is divided by its length.
    """
    n_bags = sum(1 for bag in bags if bag)
    frequency = Counter()
    for bag in bags:
        frequency.update(bag.keys())
    rows = []
    for bag in bags:
        row = {feature: (1.0 + math.log(count)) * (math.log(
            (1.0 + n_bags) / (1.0 + frequency[feature])) + 1.0)
            for feature, count in bag.items()}
        length = math.sqrt(sum(value * value for value in row.values()))
        rows.append({feature: value / length
                     for feature, value in row.items()})
    return rows


def cosine_matrix(rows):
    """
    Compute the cosine similarity of all pairs of vectors.

    Parameters
    ----------
    rows : list of dict
        Unit vectors as feature -> weight (see :func:`tfidf_weights`).

    Returns
    -------
    numpy.ndarray
        Symmetric matrix ``(n, n)`` with values from 0 to 1. Features of
        only one vector cannot match anything, so they get no column
        (they already made their vector longer).
    """
    frequency = Counter()
    for row in rows:
        frequency.update(row.keys())
    columns = {feature: number for number, feature in enumerate(sorted(
        feature for feature, count in frequency.items() if count > 1))}
    matrix = np.zeros((len(rows), max(1, len(columns))))
    for number, row in enumerate(rows):
        for feature, value in row.items():
            if feature in columns:
                matrix[number, columns[feature]] = value
    similarity = matrix @ matrix.T
    for number, row in enumerate(rows):
        similarity[number, number] = 1.0 if row else 0.0
    return np.clip(similarity, 0.0, 1.0)


def chance_level(similarity, available):
    """
    Find the similarity that a random pair of equations reaches.

    Parameters
    ----------
    similarity : numpy.ndarray
        Cosine matrix ``(n, n)``.
    available : numpy.ndarray
        Boolean vector: True where the equation has features.

    Returns
    -------
    float
        Median similarity of all pairs of two different equations that
        both have features (0.0 if there is no such pair).
    """
    upper = np.triu(np.outer(available, available), k=1)
    values = similarity[upper]
    return float(np.median(values)) if values.size else 0.0


class Component:
    """
    One view on all equations and the similarity it gives.

    Parameters
    ----------
    bags : list of collections.Counter
        Features of every equation (see the ``*_bag`` functions).

    Attributes
    ----------
    rows : list of dict
        TF-IDF unit vector of every equation.
    available : numpy.ndarray
        True where the equation has at least one feature.
    cosine : numpy.ndarray
        Cosine similarity of every pair.
    chance : float
        Cosine of a typical random pair (:func:`chance_level`).
    score : numpy.ndarray
        Similarity above chance, scaled to 0 ... 1:
        ``max(0, (cosine - chance) / (1 - chance))``.
    """

    def __init__(self, bags):
        """Compute vectors and similarities (see the class docstring)."""
        self.rows = tfidf_weights(bags)
        self.available = np.array([bool(row) for row in self.rows])
        self.cosine = cosine_matrix(self.rows)
        self.chance = chance_level(self.cosine, self.available)
        self.score = np.clip(
            (self.cosine - self.chance) / (1.0 - self.chance), 0.0, 1.0)

    def shared(self, first, second, limit=3):
        """
        Name the features that make two equations similar.

        Parameters
        ----------
        first, second : int
            Row numbers of the two equations.
        limit : int, optional
            Maximum number of features.

        Returns
        -------
        list of str
            Shared features, the strongest contribution to the cosine
            first.
        """
        one, two = self.rows[first], self.rows[second]
        common = sorted(set(one) & set(two),
                        key=lambda feature: (-one[feature] * two[feature],
                                             feature))
        return common[:limit]

    def describe(self, first, second):
        """
        Report the similarity of two equations in one phrase.

        Parameters
        ----------
        first, second : int
            Row numbers of the two equations.

        Returns
        -------
        str
            Cosine, chance level and resulting score.
        """
        return (f"cosine {self.cosine[first, second]:.3f} (random pair "
                f"{self.chance:.3f}) -> {self.score[first, second]:.3f}")


class RelationModel:
    """
    Everything that is needed to compare two equations of the dataset.

    Parameters
    ----------
    dataset : dict
        The dataset with the parts "equations" and "symbols".

    Attributes
    ----------
    ids : list of str
        Equation ids in dataset order.
    index : dict
        Equation id -> row number.
    equations : dict
        The "equations" part of the dataset.
    components : dict
        "formula", "text", "symbols", "name" -> :class:`Component`.
    oppositions : dict
        ``(row, row)`` -> True for every pair with opposite meaning.
    metric : numpy.ndarray
        The relation metric of every pair, shape ``(n, n)``.
    """

    def __init__(self, dataset):
        """Build all components (see the class docstring)."""
        self.equations = dataset["equations"]
        self.ids = list(self.equations)
        self.index = {equation_id: number
                      for number, equation_id in enumerate(self.ids)}
        entries = [self.equations[equation_id] for equation_id in self.ids]
        self.components = {
            "formula": Component([formula_bag(entry["equation"])
                                  for entry in entries]),
            "text": Component([text_bag(entry["info"])
                               for entry in entries]),
            "symbols": Component(symbol_bags(dataset, self.ids)),
            "name": Component([name_bag(entry["name"])
                               for entry in entries]),
        }
        self.oppositions = find_oppositions(self)
        self.metric = metric_matrix(self)

    def paper(self, row):
        """
        Return the arXiv id of the paper of an equation.

        Parameters
        ----------
        row : int
            Row number of the equation.

        Returns
        -------
        str
            arXiv id (the part of the equation id before the last "-").
        """
        return self.ids[row].rsplit("-", 1)[0]


def _pretty(feature):
    """
    Make a formula feature readable for the audit trail.

    Parameters
    ----------
    feature : str
        Feature such as ``"E|x|a|2"`` or ``"U|V|b|V"``.

    Returns
    -------
    str
        ``"x[a]2"``: symbol, path of edges in brackets, symbol. The
        letters V, N, T of the unified features stand for any variable,
        number or text.
    """
    parts = feature.split("|")[1:]
    if len(parts) == 3:
        return f"{parts[0]}[{parts[1]}]{parts[2]}"
    return "|".join(parts)


def formula_similarity(model, first, second):
    """
    Compare the structure of two formulas.

    Parameters
    ----------
    model : RelationModel
        The prepared dataset.
    first, second : int
        Row numbers of the two equations.

    Returns
    -------
    score : float
        Similarity of the symbol-pair vectors above chance (0 ... 1).
    message : str
        Short explanation for the audit trail.
    """
    component = model.components["formula"]
    shared = [_pretty(feature)
              for feature in component.shared(first, second)]
    return component.score[first, second], (
        f"symbol pairs of the formulas: {component.describe(first, second)}"
        f"; strongest shared: {', '.join(shared) or 'none'}")


def text_similarity(model, first, second):
    """
    Compare the explanation texts of two equations.

    Parameters
    ----------
    model : RelationModel
        The prepared dataset.
    first, second : int
        Row numbers of the two equations.

    Returns
    -------
    score : float or None
        Similarity of the word vectors above chance (0 ... 1); None if
        one of the texts has no content words.
    message : str
        Short explanation for the audit trail.
    """
    component = model.components["text"]
    if not (component.available[first] and component.available[second]):
        return None, ("not used: one equation has fewer than "
                      f"{MIN_TEXT_WORDS} content words of context")
    shared = component.shared(first, second, limit=4)
    return component.score[first, second], (
        f"words of the info texts: {component.describe(first, second)}"
        f"; strongest shared: {', '.join(shared) or 'none'}")


def symbol_similarity(model, first, second):
    """
    Compare the meanings of the symbols of two equations.

    Parameters
    ----------
    model : RelationModel
        The prepared dataset.
    first, second : int
        Row numbers of the two equations.

    Returns
    -------
    score : float or None
        Similarity of the symbol-meaning vectors above chance (0 ... 1);
        None if one equation has no symbol with a stored meaning.
    message : str
        Short explanation for the audit trail.
    """
    component = model.components["symbols"]
    if not (component.available[first] and component.available[second]):
        return None, "not used: one equation has no symbol with a meaning"
    shared = component.shared(first, second, limit=4)
    return component.score[first, second], (
        f"symbol meanings: {component.describe(first, second)}"
        f"; strongest shared: {', '.join(shared) or 'none'}")


def name_similarity(model, first, second):
    """
    Compare the names of two equations.

    Parameters
    ----------
    model : RelationModel
        The prepared dataset.
    first, second : int
        Row numbers of the two equations.

    Returns
    -------
    score : float or None
        Similarity of the name vectors above chance (0 ... 1); None if
        one of the equations has no name.
    message : str
        Short explanation for the audit trail.
    """
    component = model.components["name"]
    if not (component.available[first] and component.available[second]):
        return None, "not used: at least one equation has no name"
    names = [model.equations[model.ids[row]]["name"]
             for row in (first, second)]
    return component.score[first, second], (
        f"'{names[0]}' / '{names[1]}': "
        f"{component.describe(first, second)}")


@lru_cache(maxsize=None)
def formula_tokens(latex):
    """
    Split a formula into tokens (results are cached).

    Parameters
    ----------
    latex : str
        LaTeX of the equation.

    Returns
    -------
    tuple of str
        Normalised tokens, see :func:`mathds.formula_tree.tokenize_latex`.
    """
    return tuple(tokenize_latex(latex))


@lru_cache(maxsize=None)
def split_relation(latex):
    r"""
    Split an equation at its main relation sign.

    Parameters
    ----------
    latex : str
        LaTeX of the equation.

    Returns
    -------
    tuple or None
        ``(left side, sign, right side)``; the sides are tuples of
        tokens. The main sign is the first relation sign outside of all
        brackets, indices and exponents. None if there is no such sign.
    """
    tokens = formula_tokens(latex)
    depth = 0
    for position, token in enumerate(tokens):
        if token in _OPENING:
            depth += 1
        elif token in _CLOSING:
            depth = max(0, depth - 1)
        elif depth == 0 and 0 < position < len(tokens) - 1:
            sign, right = token, position + 1
            if token == "\\not" and tokens[right] in RELATION_SIGNS:
                # "\not=" is written with two tokens
                sign = {"=": "\\neq", "\\in": "\\notin"}.get(
                    tokens[right], "\\not" + tokens[right])
                right += 1
            if sign in RELATION_SIGNS:
                return tuple(tokens[:position]), sign, tuple(tokens[right:])
    return None


def sequence_agreement(first, second):
    """
    Measure how far two token sequences are the same.

    Parameters
    ----------
    first, second : tuple of str
        Tokens of two formula parts.

    Returns
    -------
    float
        Share of matching tokens, 1.0 for identical sequences
        (``difflib.SequenceMatcher.ratio``).
    """
    if first == second:
        return 1.0
    return difflib.SequenceMatcher(None, first, second,
                                   autojunk=False).ratio()


def _single_term(tokens):
    """
    Check that a formula part is one term (no sum outside brackets).

    Parameters
    ----------
    tokens : tuple of str
        Tokens of the formula part.

    Returns
    -------
    bool
        True if no "+", "-" or "\\pm" stands outside of all brackets.
    """
    depth = 0
    for token in tokens:
        if token in _OPENING:
            depth += 1
        elif token in _CLOSING:
            depth = max(0, depth - 1)
        elif depth == 0 and token in ("+", "-", "\\pm", "\\mp"):
            return False
    return bool(tokens)


def _negative_of(first, second):
    """
    Check whether one formula part is minus the other one.

    Parameters
    ----------
    first, second : tuple of str
        Tokens of two formula parts.

    Returns
    -------
    bool
        True for ``-x`` against ``x`` and for ``-(x)`` against ``x``.
    """
    longer, shorter = sorted((first, second), key=len, reverse=True)
    if not shorter or longer[0] != "-":
        return False
    rest = longer[1:]
    return (rest == shorter and _single_term(shorter)) or (
        rest == ("(",) + shorter + (")",))


def formula_opposition(latex_first, latex_second):
    r"""
    Look for an opposite statement in two formulas.

    Parameters
    ----------
    latex_first, latex_second : str
        LaTeX of the two equations.

    Returns
    -------
    strength : float
        0.0 if the formulas are not opposite; otherwise how far they
        are the same apart from the opposition (:data:`SAME_SIDE` to
        1.0).
    reason : str
        The rule that fired: negated relation, reversed relation,
        opposite sign or opposite operator. Empty if none fired.
    """
    first, second = split_relation(latex_first), split_relation(latex_second)
    if first and second:
        signs = frozenset((first[1], second[1]))
        if signs in NEGATED or signs in MIRRORED:
            same = min(sequence_agreement(first[0], second[0]),
                       sequence_agreement(first[2], second[2]))
            swapped = min(sequence_agreement(first[0], second[2]),
                          sequence_agreement(first[2], second[0]))
            # "a < b" and "b > a" say the same: not an opposition
            if same >= SAME_SIDE and (signs in NEGATED or same > swapped):
                kind = "negated" if signs in NEGATED else "reversed"
                return same, (
                    f"{kind} relation: '{first[1]}' against '{second[1]}' "
                    f"between the same sides (agreement {same:.2f})")
        if first[1] == second[1]:
            if (first[0] == second[0] and _negative_of(first[2], second[2])
                    ) or (first[2] == second[2]
                          and _negative_of(first[0], second[0])):
                return 1.0, ("opposite sign: the equations differ only by "
                             "a minus sign in front of one side")
    tokens = formula_tokens(latex_first), formula_tokens(latex_second)
    if len(tokens[0]) == len(tokens[1]):
        different = {frozenset(pair) for pair in zip(*tokens)
                     if pair[0] != pair[1]}
        if different and different <= OPPOSITE_OPERATORS:
            swap = " and ".join("/".join(sorted(pair))
                                for pair in sorted(different, key=sorted))
            return 1.0, f"opposite operator: same formula with {swap}"
    return 0.0, ""


def are_antonyms(first, second):
    """
    Decide whether two words are antonyms.

    Parameters
    ----------
    first, second : tuple of str
        The forms of two words: lemma and word as written ("low" and
        "lower"). The lemmatiser reduces "lower" to "low", which hides
        the antonym of "upper", so both forms are tried.

    Returns
    -------
    bool
        True if a pair of forms is in :data:`ANTONYMS` or one form is
        another one with a negating prefix ("symmetric" /
        "antisymmetric").
    """
    for one in first:
        for two in second:
            if frozenset((one, two)) in ANTONYMS:
                return True
            longer, shorter = sorted((one, two), key=len, reverse=True)
            if len(shorter) > 4 and any(
                    longer in (prefix + shorter, prefix + "-" + shorter)
                    for prefix in NEGATING_PREFIXES):
                return True
    return False


def name_words(name):
    """
    List the content words of a name with their written forms.

    Parameters
    ----------
    name : str
        Name of an equation.

    Returns
    -------
    dict
        Lemma -> ``(lemma, word as written)``, both in lower case.
        Hyphens are read as spaces ("non-unitary" -> "non", "unitary").
    """
    return {token.lemma_.lower(): (token.lemma_.lower(), token.lower_)
            for token in content_tokens(name.replace("-", " "),
                                        any_class=True)}


def name_opposition(name_first, name_second):
    """
    Look for antonyms in the names of two equations.

    Parameters
    ----------
    name_first, name_second : str or None
        Names of the two equations.

    Returns
    -------
    strength : float
        0.0 if the names are not opposite; otherwise the share of the
        words that agree when antonyms are counted as agreeing.
    reason : str
        The antonyms that were found. Empty if the names are not
        opposite.
    """
    if not name_first or not name_second:
        return 0.0, ""
    forms = {**name_words(name_first), **name_words(name_second)}
    first, second = set(name_words(name_first)), set(name_words(name_second))
    common = first & second
    only_first, only_second = first - second, second - first
    # "Fourier transform" / "inverse Fourier transform"
    extra = only_first | only_second
    if common and extra and extra <= NEGATING_WORDS and not (
            only_first and only_second):
        return 1.0, (f"opposite names: one name is the other one with "
                     f"'{sorted(extra)[0]}'")
    pairs = sorted((one, two) for one in only_first for two in only_second
                   if are_antonyms(forms[one], forms[two]))
    if not pairs:
        return 0.0, ""
    matched_first = {one for one, _ in pairs}
    matched_second = {two for _, two in pairs}
    n_pairs = min(len(matched_first), len(matched_second))
    rest = len(only_first - matched_first) + len(only_second - matched_second)
    strength = (len(common) + n_pairs) / (len(common) + n_pairs + rest)
    if strength < SAME_NAME:
        return 0.0, ""
    return strength, (f"opposite names: antonyms {pairs[0][0]}/{pairs[0][1]}"
                      f", other words agree to {strength:.2f}")


def find_oppositions(model):
    """
    Find all pairs of equations with opposite meaning.

    Parameters
    ----------
    model : RelationModel
        The prepared dataset (ids and equations are needed).

    Returns
    -------
    dict
        ``(row, row)`` with the smaller row first -> True.
    """
    entries = [model.equations[equation_id] for equation_id in model.ids]
    found = {}
    for first, one in enumerate(entries):
        for second in range(first + 1, len(entries)):
            two = entries[second]
            if formula_opposition(one["equation"], two["equation"])[0] \
                    or name_opposition(one["name"], two["name"])[0]:
                found[(first, second)] = True
    return found


def pair_scores(model, first, second):
    """
    Collect all parts of the metric of one pair.

    Parameters
    ----------
    model : RelationModel
        The prepared dataset.
    first, second : int
        Row numbers of the two equations.

    Returns
    -------
    scores : dict
        Component name -> similarity (0 ... 1) of the available
        components. If an opposition rule fired, its strength replaces
        the similarity of that component: apart from the opposition the
        formulas (or names) are the same.
    sign : int
        -1 if an opposition rule fired, otherwise 1.
    messages : list of tuple
        ``(function, message)`` for the audit trail.
    """
    scores, messages = {}, []
    for key, function in (("formula", formula_similarity),
                          ("text", text_similarity),
                          ("symbols", symbol_similarity),
                          ("name", name_similarity)):
        score, message = function(model, first, second)
        messages.append((function, message))
        if score is not None:
            scores[key] = float(score)
    one = model.equations[model.ids[first]]
    two = model.equations[model.ids[second]]
    sign = 1
    strength, reason = formula_opposition(one["equation"], two["equation"])
    messages.append((formula_opposition, reason or (
        "no negated or reversed relation, opposite sign or opposite "
        "operator")))
    if strength:
        scores["formula"], sign = strength, -1
    if one["name"] and two["name"]:
        strength, reason = name_opposition(one["name"], two["name"])
        messages.append((name_opposition,
                         reason or "the names are not antonyms"))
        if strength:
            scores["name"], sign = strength, -1
    return scores, sign, messages


def combine(scores, sign):
    """
    Combine the component similarities into the metric.

    Parameters
    ----------
    scores : dict
        Component name -> similarity of the available components.
    sign : int
        1, or -1 for a pair with opposite meaning.

    Returns
    -------
    float
        ``sign * sum(weight * score) / sum(weight)`` over the available
        components, a number in [-1, 1].
    """
    weight = sum(WEIGHTS[key] for key in scores)
    return sign * sum(WEIGHTS[key] * score
                      for key, score in scores.items()) / weight


def relation_metric(model, id_first, id_second):
    """
    Compute the relation metric of two equations with its audit trail.

    Parameters
    ----------
    model : RelationModel
        The prepared dataset.
    id_first, id_second : str
        Ids of the two equations.

    Returns
    -------
    metric : float
        Number in [-1, 1]: 1 identical meaning, 0 no relation, -1
        opposite meaning.
    trail : AuditTrail
        How the number was computed.
    """
    scores, sign, messages = pair_scores(
        model, model.index[id_first], model.index[id_second])
    trail = AuditTrail()
    for function, message in messages:
        trail.add(function, message)
    metric = round(combine(scores, sign), DECIMALS)
    parts = " + ".join(f"{WEIGHTS[key]:.2f}*{score:.3f}"
                       for key, score in scores.items())
    weight = sum(WEIGHTS[key] for key in scores)
    trail.add(relation_metric, (
        f"{'-' if sign < 0 else '+'}({parts}) / {weight:.2f} = {metric} "
        f"(order: {', '.join(scores)})"))
    return metric, trail


def metric_matrix(model):
    """
    Compute the relation metric of all pairs at once.

    Parameters
    ----------
    model : RelationModel
        The prepared dataset with components and oppositions.

    Returns
    -------
    numpy.ndarray
        Symmetric matrix ``(n, n)``; the same numbers as
        :func:`relation_metric`.
    """
    size = len(model.ids)
    total, weight = np.zeros((size, size)), np.zeros((size, size))
    for key, component in model.components.items():
        both = np.outer(component.available, component.available)
        total += WEIGHTS[key] * component.score * both
        weight += WEIGHTS[key] * both
    metric = total / weight
    for first, second in model.oppositions:
        value = combine(*pair_scores(model, first, second)[:2])
        metric[first, second] = metric[second, first] = value
    return np.round(metric, DECIMALS)


def band_of(value):
    """
    Return the band of a metric value.

    Parameters
    ----------
    value : float
        Relation metric.

    Returns
    -------
    int
        Position in :data:`BANDS`.
    """
    for number, (_, low, high, _) in enumerate(BANDS):
        if low <= value < high:
            return number
    return len(BANDS) - 1


def select_pairs(model):
    """
    Choose the representative pairs for the relations file.

    Almost all pairs of the dataset have no relation, so a plain random
    sample would show nearly nothing but zeros. The pairs are therefore
    drawn from strata: the bands of the metric (:data:`BANDS`), each one
    split into pairs from the same paper and pairs from different
    papers. Inside a stratum the pairs are drawn at random with the
    fixed seed of the project, so no pair is chosen by hand, and an
    equation is used at most :data:`MAX_USES` times, so the pairs cover
    many equations and papers. Opposite pairs are rare; the strongest
    ones are taken first.

    Parameters
    ----------
    model : RelationModel
        The prepared dataset with the metric of all pairs.

    Returns
    -------
    list of tuple
        ``(row, row, reason)`` sorted by equation ids; ``reason`` names
        the stratum for the audit trail.
    """
    size = len(model.ids)
    papers = [model.paper(row) for row in range(size)]
    strata = {}
    for first in range(size):
        for second in range(first + 1, size):
            key = (band_of(model.metric[first, second]),
                   papers[first] == papers[second])
            strata.setdefault(key, []).append((first, second))
    n_all = size * (size - 1) // 2

    uses, chosen = Counter(), []

    def take(key, quota):
        """Draw up to ``quota`` unused pairs from the stratum ``key``."""
        pairs = strata.get(key, [])
        band = BANDS[key[0]]
        if band[0] == "opposite":       # strongest opposition first
            pairs.sort(key=lambda pair: (model.metric[pair], pair))
        else:
            random.Random(f"{config.RANDOM_SEED}-{key}").shuffle(pairs)
        taken = 0
        while pairs and taken < quota:
            first, second = pairs.pop(0)
            if uses[first] >= MAX_USES or uses[second] >= MAX_USES:
                continue
            uses[first] += 1
            uses[second] += 1
            where = "same paper" if key[1] else "different papers"
            chosen.append((first, second, (
                f"stratum '{band[0]}' (metric {band[1]:g} to "
                f"{min(band[2], 1):g}), {where}: holds "
                f"{strata_sizes[key]} of {n_all} pairs; "
                + ("strongest opposite pairs taken first"
                   if band[0] == "opposite" else
                   f"random draw with seed {config.RANDOM_SEED}"))))
            taken += 1
        return taken

    strata_sizes = {key: len(pairs) for key, pairs in strata.items()}
    # half of every band from the same paper, half from different papers
    missing = 0
    for number, band in enumerate(BANDS):
        half = band[3] // 2
        got = take((number, True), half)
        got += take((number, False), band[3] - got)
        got += take((number, True), band[3] - got)
        missing += band[3] - got
    # bands that are too small: fill up from the strongest bands
    for number in range(len(BANDS) - 1, 0, -1):
        for same_paper in (False, True):
            if missing > 0:
                missing -= take((number, same_paper), missing)
    chosen.sort(key=lambda item: (item[0], item[1]))
    return chosen


def build_relations(model):
    """
    Build the content of the relations file.

    Parameters
    ----------
    model : RelationModel
        The prepared dataset.

    Returns
    -------
    dict
        ``"<id 1>REL<id 2>"`` -> ``{"metric": ..., "audit-trail": ...}``
        for the selected pairs.
    """
    relations = {}
    for first, second, reason in select_pairs(model):
        metric, trail = relation_metric(
            model, model.ids[first], model.ids[second])
        trail.add(select_pairs, reason)
        relations[f"{model.ids[first]}REL{model.ids[second]}"] = {
            "metric": metric, "audit-trail": trail.to_dict()}
    return relations


def relation_statistics(model, relations):
    """
    Collect the numbers about the metric that the report discusses.

    Parameters
    ----------
    model : RelationModel
        The prepared dataset.
    relations : dict
        Content of the relations file.

    Returns
    -------
    dict
        Number of pairs, pairs per band (all pairs and selected pairs),
        mean metric inside and between papers, chance level and
        coverage of every component, and how often the components
        agree (correlation).
    """
    size = len(model.ids)
    upper = np.triu(np.ones((size, size), dtype=bool), k=1)
    papers = np.array([model.paper(row) for row in range(size)])
    same = (papers[:, None] == papers[None, :]) & upper
    values = model.metric[upper]
    selected = [entry["metric"] for entry in relations.values()]
    bands = {}
    for number, (name, low, high, _) in enumerate(BANDS):
        inside = (model.metric >= low) & (model.metric < high) & upper
        bands[name] = {
            "from": low, "to": min(high, 1.0),
            "all_pairs": int(inside.sum()),
            "all_pairs_same_paper": int((inside & same).sum()),
            "selected": sum(1 for value in selected
                            if band_of(value) == number)}
    components, keys = {}, list(model.components)
    for key in keys:
        component = model.components[key]
        both = np.outer(component.available, component.available) & upper
        components[key] = {
            "weight": WEIGHTS[key],
            "equations_with_features": int(component.available.sum()),
            "pairs_available": int(both.sum()),
            "chance_level": round(component.chance, 4),
            "mean_score": round(float(component.score[both].mean()), 4),
            "mean_score_same_paper": round(
                float(component.score[both & same].mean()), 4)}
    correlations = {}
    for position, one in enumerate(keys):
        for two in keys[position + 1:]:
            both = upper & np.outer(
                model.components[one].available
                & model.components[two].available,
                model.components[one].available
                & model.components[two].available)
            correlations[f"{one}/{two}"] = round(float(np.corrcoef(
                model.components[one].score[both],
                model.components[two].score[both])[0, 1]), 3)
    equations = {equation_id for key in relations
                 for equation_id in key.split("REL")}
    return {
        "equations": size, "pairs": int(upper.sum()),
        "mean_metric": round(float(values.mean()), 4),
        "median_metric": round(float(np.median(values)), 4),
        "mean_metric_same_paper": round(
            float(model.metric[same].mean()), 4),
        "mean_metric_different_papers": round(
            float(model.metric[upper & ~same].mean()), 4),
        "opposite_pairs": len(model.oppositions),
        "bands": bands, "components": components,
        "component_correlations": correlations,
        "selected_pairs": len(relations),
        "selected_equations": len(equations),
        "selected_papers": len({equation_id.rsplit("-", 1)[0]
                                for equation_id in equations}),
    }


def main():
    """Compute the metric and write the relations and statistics files."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    with open(DATASET_FILE, encoding="utf-8") as handle:
        dataset = json.load(handle)
    model = RelationModel(dataset)
    relations = build_relations(model)
    statistics = relation_statistics(model, relations)
    for path, content in ((RELATIONS_FILE, relations),
                          (STATS_FILE, statistics)):
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(content, handle, ensure_ascii=False, indent=2)
        print("written", path)
    print(json.dumps(statistics, indent=1))


if __name__ == "__main__":
    main()
