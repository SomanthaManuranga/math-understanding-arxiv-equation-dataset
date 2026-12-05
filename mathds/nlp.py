"""
Classic NLP tools (spaCy) used for the text around equations.

Only a small statistical pipeline (``en_core_web_sm``: tokenizer, tagger,
dependency parser) is used. It is not a generative model and it is never
prompted: it only splits text into sentences and labels words with their
part of speech, which the rule-based extractors need.
"""

from functools import lru_cache

import spacy
from spacy.symbols import ORTH

#: Name of the spaCy pipeline.
SPACY_MODEL = "en_core_web_sm"

#: Abbreviations of scientific writing that end with a dot but do not end
#: a sentence. Without them "see Eq. (3)" would be split after "Eq.".
ABBREVIATIONS = (
    "Eq.", "Eqs.", "eq.", "eqs.", "Eqn.", "Eqns.", "Fig.", "Figs.", "fig.",
    "figs.", "Ref.", "Refs.", "ref.", "refs.", "Sec.", "Secs.", "sec.",
    "Sect.", "Tab.", "App.", "Thm.", "Def.", "Prop.", "Lem.", "Cor.",
    "resp.", "cf.", "viz.", "w.r.t.", "i.i.d.", "a.e.", "a.s.", "s.t.",
    "i.e.", "e.g.", "et al.", "vs.", "approx.", "const.", "Phys.", "Rev.",
)


@lru_cache(maxsize=1)
def get_nlp():
    """
    Load the spaCy pipeline once and register the abbreviations.

    Returns
    -------
    spacy.language.Language
        Pipeline with tokenizer, tagger, dependency parser and
        lemmatiser. Named entity recognition is disabled (not needed).
    """
    nlp = spacy.load(SPACY_MODEL, disable=["ner"])
    for abbreviation in ABBREVIATIONS:
        if " " not in abbreviation:  # special cases must be one token
            nlp.tokenizer.add_special_case(abbreviation,
                                           [{ORTH: abbreviation}])
    return nlp


@lru_cache(maxsize=4096)
def parse(text):
    """
    Analyse a text with spaCy (results are cached).

    Parameters
    ----------
    text : str
        Plain text, formulas replaced by placeholder words.

    Returns
    -------
    spacy.tokens.Doc
        Parsed document with sentences, POS tags and dependencies.
    """
    return get_nlp()(text)


def split_sentences(text):
    """
    Split a text into sentences.

    Parameters
    ----------
    text : str
        Plain text, formulas replaced by placeholder words.

    Returns
    -------
    list of tuple
        ``(start, end, sentence)`` with character offsets into ``text``.
    """
    sentences = []
    for sent in parse(text).sents:
        stripped = sent.text.strip()
        if stripped:
            sentences.append((sent.start_char, sent.end_char, stripped))
    return sentences
