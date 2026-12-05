<div align="center">

# Math Understanding: A Rule-Based Equation–Text Dataset from arXiv

**A fully traceable pipeline that turns 50 arXiv papers into a dataset linking every displayed equation to its
name and explanation, and every symbol to its meaning. No language model is prompted anywhere in the
pipeline: structure first (LaTeXML HTML, MathML), grammar rules second (spaCy).**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](#setup)
[![spaCy](https://img.shields.io/badge/spaCy-dependency%20rules-09A3D5?logo=spacy&logoColor=white)](#3-names-and-explanations)
[![BeautifulSoup](https://img.shields.io/badge/BeautifulSoup-LaTeXML%20HTML-4B8BBE)](#2-equations)
[![No LLM](https://img.shields.io/badge/extraction-no%20LLM-success)](#design-principle-structure-before-language)
[![License: MIT](https://img.shields.io/badge/Code-MIT-green.svg)](LICENSE)

[🗂️ Dataset](output/dataset_18.json) · [🔗 Equation relations](output/relations_18.json) · [🧪 LLM test protocol](output/test_protocol_18.json) · [⚙️ Code](mathds)

*Project Work Natural Language Processing · M.Sc. Artificial Intelligence for Industrial Applications ·
OTH Amberg-Weiden · Winter Semester 2026/27*

*Status: work in progress*

</div>

---

<p align="center"><img src="docs/banner.svg" width="100%" alt="Animated pipeline: arXiv HTML to equations, names, symbols, dataset, relations and RAG test"></p>

## TL;DR

| | |
|---|---|
| **Problem** | A language model reads a formula as a string of characters. What the formula *means* is written in the text around it, and no dataset links the two with evidence. |
| **Approach** | arXiv HTML (made by LaTeXML) already marks displayed equations, keeps the authors' LaTeX, describes it in MathML and turns every `\ref` into a link. Finding equations, splitting them into symbols and finding the sentences that refer to them become **exact look-ups**. Only naming an equation or explaining a symbol needs language processing, done with grammar rules on a spaCy parse. |
| **Dataset** | **930 equations** from **50 papers** (of 2,122 found; at most 25 per paper), **375 with a name**, **519 symbols** with **908 meanings** |
| **Traceability** | Every entry has an **audit trail**: the function that produced each piece of information and what it saw |
| **Quality on unseen papers** | about **60 %** of extracted names and **70 %** of symbol meanings fully right |
| **Extras** | A relation metric in [−1, 1] over all 431,985 equation pairs, and a manual RAG test with 9 prompts (7 right, 2 partly right) |
| **Speed** | A full build takes about one minute on a laptop CPU; two builds give byte-identical files |

## Pipeline

```mermaid
flowchart LR
    A["papers.txt<br/>65,195 arXiv ids"] --> B["selection<br/>seeded shuffle, 50 + reserve"]
    B --> C["download<br/>arxiv.org/html only<br/>robots.txt, 15 s delay"]
    C --> D["equation_finder<br/>ltx_equation tables<br/>merge align lines"]
    D --> E["equation_text<br/>name + info<br/>(spaCy rules)"]
    D --> F["symbols<br/>MathML compound symbols<br/>+ meaning patterns"]
    E --> G["dataset_18.json<br/>equations + symbols<br/>+ audit trails"]
    F --> G
    G --> H["relations<br/>metric in [-1, 1]<br/>100 sampled pairs"]
    G --> I["llm_test<br/>TF-IDF retrieval<br/>manual RAG test"]
```

## Design principle: structure before language

Prompting a language model to extract the data was not allowed, so every step had to be explainable.

| Step | How it is solved | Kind |
|---|---|---|
| Which formulas are displayed? | LaTeXML writes them as `ltx_equation` / `ltx_equationgroup` tables; inline formulas never get one | exact look-up |
| What is the LaTeX? | `alttext` attribute of the `<math>` element: the authors' original source | exact look-up |
| Which symbols does an equation have? | MathML separates identifiers (`<mi>`), operators (`<mo>`) and numbers (`<mn>`) | exact look-up |
| Which sentences talk about equation (15)? | every `\ref` is a link to the equation's HTML id | exact look-up |
| What is the equation called? What does κ mean? | dependency grammar rules on a spaCy parse | language rules |

### 1. Paper selection and download

- **Reproducible selection.** The valid ids are sorted, shuffled once with seed 180 and the first 50 are taken; the
  next 200 form a reserve list. A dropped paper is replaced by the next reserve paper, so every replacement is
  again a random pick.
- **Rule R1: HTML only.** A paper is used only if arXiv offers an HTML version. `robots.txt` forbids automatic
  access to the LaTeX source, and a PDF would need character recognition, which adds errors to the very LaTeX
  the dataset must contain. 17 papers were replaced: 12 by R1, 4 had no displayed equation, 1 could not be
  obtained.
- **Polite client.** Every URL is checked against `robots.txt`, only `/html` pages are requested, the client waits
  15 s between requests and caches each page. The log holds 67 requests.

### 2. Equations

LaTeXML treats every line of an `align` block as its own equation. Four merge rules repair this (for example, a
line that starts with `=` continues the previous line); 57 equations were joined from continuation lines.

### 3. Names and explanations

- **Info** is copied from the paper, never generated: the lead-in sentence, the sentences after the equation that
  continue it ("where …"), and every sentence in the paper that links to the equation.
- **Name** comes from three extractors, from most to least reliable: explicit naming ("known as the X"), the
  grammar of the lead-in, and a noun phrase beside a reference ("the dual problem (15)"). For the lead-in the
  equation is appended as a placeholder word and the sentence is parsed; the dependency tree tells which noun
  phrase the equation stands for. Generic candidates ("the following form") are rejected. If nothing is found
  the name is `null`, because a wrong name is worse than none.

### 4. Symbols and meanings

Symbols are read from the MathML, so elementary operators are left out by the document structure and not by a
hand-made list. A compound symbol is the largest unit that belongs together: subscripts and accents are part of
the symbol; a superscript only if it is a marker such as a dagger. Seven patterns link a symbol to a noun phrase
(copula "where κ is the cavity decay rate", defining verb, apposition, …), following the Mathematical Language
Processing approach of Pagel & Schubotz. The same letter means different things in different papers, so an entry
holds **one meaning per paper** with pattern, confidence and source sentence.

## What an entry looks like

```jsonc
// equations
"1408.6981-7": {
  "equation": "\\text{maximize:} \\langle A,X\\rangle",
  "name": "Primal problem",
  "info": "Unnumbered equation in section 'Cone programming'. Context: Primal problem [EQUATION]",
  "audit-trail": {
    "fetch_paper": ["source https://arxiv.org/html/1408.6981 (HTTP 200, allowed by robots.txt), ..."],
    "find_display_equations": ["display block 7/82 <table#S2.EGx1> (align): equation <S2.Ex1>, 1 line(s), ..."],
    "extract_name_from_lead_in": ["noun phrase directly before equation -> 'Primal problem'"]
    // ... one key per function that touched the entry
  }
}

// symbols
"A": {
  "meanings": [
    { "paper": "1308.4213", "meaning": "amplitude of oscillation", "confidence": 1.0, "pattern": "copula",
      "evidence": "... where $\\bar{x}$ is the static displacement of the resonator and $A$ is the ...",
      "equations": ["1308.4213-6", "1308.4213-8"] },
    { "paper": "1112.0649", "meaning": "party", "confidence": 0.95, "pattern": "apposition", "...": "..." }
  ]
}
```

Every audit-trail key is the name of a real function in the code; `mathds/verify.py` checks this.

## Results

### The dataset in numbers

| | |
|---|---:|
| Papers | 50 |
| Displayed equations found | 2,122 |
| Equations kept (at most 25 per paper) | 930 |
| … with a name | 375 (40 %) |
| … name from the lead-in / a reference / explicit naming | 342 / 30 / 3 |
| Symbol entries | 519 |
| Meanings (one per symbol and paper) | 908 |
| Symbols explained in more than one paper | 102 |
| Equations with at least one explained symbol | 868 |

### Quality on papers the rules were not written for

Rules look better on the papers they were written for, so the unchanged pipeline was run on unused reserve
papers. Round 1 showed weak points that were fixed; round 2 (four new papers) is the fair test, because no rule
was changed after it.

| | Round 1 | Round 2 |
|---|---:|---:|
| Equations | 79 | 55 |
| Names extracted | 23 | 24 |
| … right / imprecise / wrong | 15 / 4 / 4 | 14 / 6 / 4 |
| Symbol meanings judged | 60 | 69 |
| … right / partly right / wrong | 42 / 8 / 10 | 48 / 13 / 8 |

The items were judged against the paper text with the help of an AI assistant. A review sheet with 104 sampled
items for a human judgement is generated by `mathds/review_sheet.py`.

### Equation relations

`metric = sign × relatedness`. The relatedness is the weighted mean of four TF-IDF cosine similarities, each
with the median over all pairs subtracted, so a typical random pair gets 0.

| Component | Compares | Weight |
|---|---|---:|
| Formula | symbol pairs of the symbol layout tree (after the Tangent formula search engine), once exact and once with variables and numbers unified | 0.40 |
| Text | words of the info text | 0.25 |
| Symbols | meanings of the symbols | 0.20 |
| Name | words of the names | 0.15 |

The sign is −1 only if a rule fires: a negated relation between the same two sides (`a = b` against `a ≠ b`), an
opposite sign, an opposite operator (max/min), or antonym names. 94 % of the 431,985 pairs lie below 0.05, so
the 100 published pairs are a **stratified sample** over six bands of the metric. Mean inside a paper: 0.174;
between papers: 0.014.

### LLM test (manual RAG)

Retrieval is done by code without a language model (TF-IDF cosine between the question and every equation
entry). The five best entries form the context, and the message was pasted by hand into the university's chat
platform (Qwen 3.8 27B), one new chat per prompt. Of nine prompts, **seven answers were right and two partly
right**. Without context the model gave a formula from general theory; with context it answered correctly and
cited the equation ids. It also refused a question the dataset could not answer, and it found a wrong equation
name in the dataset.

## Limits

- **Names and meanings stay near 60 % and 70 %.** The remaining errors need understanding, not grammar. More
  rules only repaired cases that were already seen.
- **Shared lead-in.** A lead-in sentence that stands before several equations names all of them.
- **One meaning per symbol and paper.** A letter used in two senses inside one paper gets only one.
- **The relation metric rewards shared notation.** The same law written with other symbols is underrated, there
  are no labelled pairs, and the weights are set by hand.
- **Rule R1 biases the sample** towards papers that LaTeXML can convert.
- **The LLM test is a demonstration, not a measurement:** nine prompts, one model, one run each.

## Repository layout

```
mathds/                  the pipeline (Python package, about 9,000 lines, every function documented)
  selection.py           seeded paper selection and replacements
  download.py            polite arXiv client (robots.txt, crawl delay, cache)
  equation_finder.py     displayed equations and merge rules
  equation_text.py       name and info extraction
  symbols.py, mathml_symbols.py, symbol_meaning.py     symbols and their meanings
  formula_tree.py, relations.py                        relation metric
  llm_test.py            retrieval and test sheet for the manual RAG test
  generalization_check.py, review_sheet.py             quality checks
  verify.py              checks the project against the task rules
  audit.py               audit-trail helper
data/                    selection record and download logs (cached pages are not in the repo)
output/                  dataset, relations, relation statistics, quality checks, LLM test protocol
review/, llm_test/       generated HTML sheets for the human review and the manual test
papers.txt               candidate arXiv ids supplied with the course task
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt     # Windows
# .venv/bin/python -m pip install -r requirements.txt       # Linux / macOS
.venv\Scripts\python -m spacy download en_core_web_sm
```

## Reproduce

Run from the project root, in this order:

```bash
python -m mathds.selection       # choose the 50 papers (seed 180)
python -m mathds.download        # fetch the HTML pages; about 15 s per paper
python -m mathds.build_dataset   # output/dataset_18.json
python -m mathds.relations       # output/relations_18.json
python -m mathds.llm_test        # llm_test/test_sheet_18.html
python -m mathds.verify          # check everything against the task rules
```

`verify` reads only local files and reports eight checks (selection, downloads, code, docstrings, equations,
symbols, relations, LLM test).

## Use of AI tools

The AI coding assistant Claude Code (Anthropic) was used to plan the work, to write and debug the code and to
help judge the quality samples. The pipeline itself never prompts a language model; the only model involved is
the one of the manual LLM test.

## References

- B. R. Miller, *LaTeXML: A LaTeX to XML/HTML/MathML Converter*, NIST.
- R. Pagel and M. Schubotz, "Mathematical Language Processing Project," CICM Workshops, 2014.
- M. Schubotz et al., "Semantification of Identifiers in Mathematics for Better Math Information Retrieval," SIGIR 2016.
- R. Zanibbi et al., "Multi-Stage Math Formula Search: Using Appearance-Based Similarity Metrics at Scale," SIGIR 2016.
- G. Y. Kristianto, G. Topić and A. Aizawa, "Extracting Textual Descriptions of Mathematical Expressions in Scientific Papers," D-Lib Magazine, 2014.
- P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," NeurIPS 2020.

## License

Code: [MIT](LICENSE). The dataset contains short excerpts and formulas from arXiv papers; these remain the work
of their authors, and each entry names its source paper. Thank you to arXiv for use of its open access
interoperability.
