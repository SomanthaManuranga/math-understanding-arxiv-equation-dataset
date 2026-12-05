"""
Create a review sheet for a human quality check of the dataset.

A random sample of equations and symbol meanings is written to one HTML
page. For every item the page shows what the pipeline extracted, how the
equation looks in the paper (the MathML of the lines that were taken) and
a link to the exact place on arxiv.org. A person marks each item as right
or wrong; the marks are stored in the browser and can be downloaded as a
JSON file. :func:`score_results` turns this file into quality numbers.

The sample is drawn with the project seed, so the same sheet can be
created again. Two parts are sampled:

* ``dataset``: the 50 papers of the dataset,
* ``unseen``:  the check papers of the final round of
  :mod:`mathds.generalization_check` (only if that round was run), which
  were never used to write or change the rules.

Usage (from the project root)::

    python -m mathds.review_sheet                    # create the sheet
    python -m mathds.review_sheet results.json       # print the scores
"""

import html
import json
import random
import re
import sys
from collections import Counter, defaultdict

from mathds import config
from mathds.build_dataset import (DATASET_FILE, assign_equation_ids,
                                  load_paper)
from mathds.equation_finder import find_display_equations
from mathds.generalization_check import (CHECK_HTML_DIR, FINAL_ROUND,
                                         check_output_file)
from mathds.symbols import equation_maths

#: Folder and file of the review sheet.
REVIEW_DIR = config.PROJECT_ROOT / "review"
SHEET_FILE = REVIEW_DIR / f"review_sheet_{config.EXAM_ID}.html"

#: Sample sizes: (equations, symbol meanings) for each part.
SAMPLE_SIZES = {"dataset": (40, 40), "unseen": (12, 12)}

#: Questions: key -> (text, answers). The first answer is the good one.
EQUATION_QUESTIONS = {
    "latex": ("Is it the same equation as in the paper, complete and "
              "without extra parts?", ("yes", "no")),
    "name": ("Is the name right? (If there is no name: is it right that "
             "the paper gives none?)", ("yes", "no")),
    "info": ("Does the info explain this equation?",
             ("yes", "partly", "no")),
}
SYMBOL_QUESTIONS = {
    "meaning": ("Is this the right meaning of the symbol in this paper?",
                ("yes", "partly", "no")),
}

_ANNOTATION = re.compile(r"<annotation(-xml)?\b.*?</annotation(-xml)?>",
                         re.DOTALL)
_HTML_ID = re.compile(r"equation <([^>]+)>")

_STYLE = """
body{font-family:Arial,sans-serif;max-width:980px;margin:0 auto;padding:12px;
     background:#f4f4f4;color:#111}
h1{font-size:20px} h2{margin-top:28px;border-bottom:2px solid #888}
.item{background:#fff;border:1px solid #ccc;border-radius:6px;padding:10px 14px;
      margin:12px 0}
.item.done{border-left:6px solid #2a8a2a}
.id{font-weight:bold} .tag{background:#dde;border-radius:4px;padding:1px 6px;
      font-size:12px;margin-left:6px}
.label{font-size:12px;color:#555;margin-top:8px;text-transform:uppercase}
.latex{font-family:Consolas,monospace;font-size:12.5px;background:#f0f0f5;
       padding:6px;white-space:pre-wrap;word-break:break-all}
.math{overflow-x:auto;padding:6px;background:#fffbe8;font-size:17px}
.text{font-size:14px;line-height:1.35}
.q{margin-top:8px;font-size:14px} .q label{margin-right:14px}
#bar{position:sticky;top:0;background:#222;color:#fff;padding:8px 12px;
     border-radius:0 0 6px 6px;z-index:5}
#bar button{margin-left:14px;font-size:14px;padding:3px 10px}
a{color:#0645ad}
"""

_SCRIPT = """
const KEY = 'review_sheet_%(exam)s';
let marks = JSON.parse(localStorage.getItem(KEY) || '{}');
function refresh(){
  let done = 0; const items = document.querySelectorAll('.item');
  items.forEach(function(item){
    const groups = new Set(); const answered = new Set();
    item.querySelectorAll('input[type=radio]').forEach(function(r){
      groups.add(r.name); if (r.checked) answered.add(r.name);});
    const complete = groups.size === answered.size;
    item.classList.toggle('done', complete); if (complete) done += 1;});
  document.getElementById('count').textContent =
    done + ' of ' + items.length + ' items answered';
}
document.querySelectorAll('input[type=radio]').forEach(function(r){
  if (marks[r.name] === r.value) r.checked = true;
  r.addEventListener('change', function(){
    marks[r.name] = r.value; localStorage.setItem(KEY, JSON.stringify(marks));
    refresh();});
});
document.getElementById('save').addEventListener('click', function(){
  const blob = new Blob([JSON.stringify(marks, null, 1)],
                        {type: 'application/json'});
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = 'review_results_%(exam)s.json'; link.click();
});
refresh();
"""


def sample_items(dataset, n_equations, n_symbols, rng):
    """
    Draw a random sample of equations and symbol meanings.

    Half of the equations have a name and half have none, so both kinds
    of decisions of the name extraction are checked.

    Parameters
    ----------
    dataset : dict
        ``{"equations": {...}, "symbols": {...}}``.
    n_equations : int
        Number of equations in the sample.
    n_symbols : int
        Number of symbol meanings in the sample.
    rng : random.Random
        Random number generator.

    Returns
    -------
    equation_ids : list of str
        Sampled equation ids.
    meanings : list of tuple
        Sampled ``(symbol name, meaning item)`` pairs.
    """
    equations = dataset["equations"]
    named = sorted(k for k, v in equations.items() if v["name"])
    unnamed = sorted(k for k, v in equations.items() if not v["name"])
    half = n_equations // 2
    equation_ids = (rng.sample(named, min(half, len(named)))
                    + rng.sample(unnamed, min(n_equations - half,
                                              len(unnamed))))
    pairs = [(name, item) for name, entry in sorted(dataset["symbols"].items())
             for item in entry["meanings"]]
    meanings = rng.sample(pairs, min(n_symbols, len(pairs)))
    return equation_ids, meanings


def paper_mathml(equation_ids, html_dir):
    """
    Get the MathML of the lines that were extracted for some equations.

    Parameters
    ----------
    equation_ids : list of str
        Equation ids (``<arxiv id>-<counter>``).
    html_dir : pathlib.Path
        Folder with the cached paper pages.

    Returns
    -------
    dict
        Equation id -> HTML string with one ``<div>`` per equation line.
    """
    by_paper = defaultdict(list)
    for equation_id in equation_ids:
        by_paper[equation_id.rsplit("-", 1)[0]].append(equation_id)
    rendered = {}
    for paper, ids in by_paper.items():
        equations, _ = find_display_equations(load_paper(paper, html_dir))
        units = assign_equation_ids(paper, equations)
        for equation_id in ids:
            lines = []
            unit = units[equation_id]
            for row in unit.rows:
                maths = [m for m in equation_maths(unit)
                         if row in m.parents or m is row]
                cells = "&nbsp;".join(_ANNOTATION.sub("", str(m))
                                      for m in maths)
                if cells:
                    lines.append(f"<div>{cells}</div>")
            rendered[equation_id] = "\n".join(lines)
    return rendered


def _questions(item_id, questions):
    """
    Build the radio buttons of one item.

    Parameters
    ----------
    item_id : str
        Unique id of the item.
    questions : dict
        Question key -> (text, answers).

    Returns
    -------
    str
        HTML of the questions.
    """
    parts = []
    for key, (text, answers) in questions.items():
        name = html.escape(f"{item_id}|{key}", quote=True)
        buttons = "".join(
            f'<label><input type="radio" name="{name}" value="{answer}"> '
            f'{answer}</label>' for answer in answers)
        parts.append(f'<div class="q">{html.escape(text)}<br>{buttons}</div>')
    return "".join(parts)


def equation_card(part, equation_id, entry, mathml):
    """
    Build the HTML card of one equation.

    Parameters
    ----------
    part : str
        ``"dataset"`` or ``"unseen"``.
    equation_id : str
        Equation id.
    entry : dict
        Dataset entry of the equation.
    mathml : str
        MathML of the extracted lines.

    Returns
    -------
    str
        HTML of the card.
    """
    paper = equation_id.rsplit("-", 1)[0]
    found = " ".join(entry["audit-trail"].get("find_display_equations", []))
    anchor = _HTML_ID.search(found)
    url = f"{config.ARXIV_BASE}/html/{paper}" + (
        f"#{anchor.group(1)}" if anchor else "")
    name = entry["name"] if entry["name"] else "(no name found)"
    return (
        f'<div class="item"><span class="id">{html.escape(equation_id)}</span>'
        f'<span class="tag">{part}</span> '
        f'<a href="{html.escape(url, quote=True)}" target="_blank">'
        f'open this equation in the paper</a>'
        f'<div class="label">Equation as printed in the paper '
        f'(the lines we took)</div><div class="math">{mathml}</div>'
        f'<div class="label">Our LaTeX</div>'
        f'<div class="latex">{html.escape(entry["equation"])}</div>'
        f'<div class="label">Our name</div>'
        f'<div class="text"><b>{html.escape(name)}</b></div>'
        f'<div class="label">Our info</div>'
        f'<div class="text">{html.escape(entry["info"])}</div>'
        + _questions(f"{part}|eq|{equation_id}", EQUATION_QUESTIONS)
        + "</div>")


def symbol_card(part, name, item):
    """
    Build the HTML card of one symbol meaning.

    Parameters
    ----------
    part : str
        ``"dataset"`` or ``"unseen"``.
    name : str
        Symbol name (LaTeX).
    item : dict
        One element of the ``"meanings"`` list of the symbol.

    Returns
    -------
    str
        HTML of the card.
    """
    url = f"{config.ARXIV_BASE}/html/{item['paper']}"
    return (
        f'<div class="item"><span class="id">symbol &nbsp;'
        f'<span class="latex">{html.escape(name)}</span></span>'
        f'<span class="tag">{part}</span> paper {item["paper"]} '
        f'<a href="{html.escape(url, quote=True)}" target="_blank">'
        f'open the paper</a>'
        f'<div class="label">Our meaning</div>'
        f'<div class="text"><b>{html.escape(item["meaning"])}</b> '
        f'(confidence {item["confidence"]}, pattern: {item["pattern"]})</div>'
        f'<div class="label">Sentence it was taken from</div>'
        f'<div class="text">{html.escape(item["evidence"])}</div>'
        f'<div class="label">Used in equations</div>'
        f'<div class="text">{html.escape(", ".join(item["equations"][:6]))}'
        f'</div>'
        + _questions(f"{part}|sym|{item['paper']}|{name}", SYMBOL_QUESTIONS)
        + "</div>")


def build_sheet():
    """
    Create the review sheet.

    Returns
    -------
    counts : dict
        Part -> (number of equations, number of symbol meanings).
    """
    sources = {"dataset": (DATASET_FILE, config.HTML_DIR),
               "unseen": (check_output_file(FINAL_ROUND), CHECK_HTML_DIR)}
    titles = {"dataset": "Part A - the 50 papers of the dataset",
              "unseen": "Part B - new papers the rules have never seen"}
    rng = random.Random(config.RANDOM_SEED)
    body, counts = [], {}
    for part, (path, html_dir) in sources.items():
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as handle:
            dataset = json.load(handle)
        equation_ids, meanings = sample_items(dataset, *SAMPLE_SIZES[part],
                                              rng)
        mathml = paper_mathml(equation_ids, html_dir)
        body.append(f"<h2>{titles[part]}: equations</h2>")
        body += [equation_card(part, eq, dataset["equations"][eq], mathml[eq])
                 for eq in equation_ids]
        body.append(f"<h2>{titles[part]}: symbols</h2>")
        body += [symbol_card(part, name, item) for name, item in meanings]
        counts[part] = (len(equation_ids), len(meanings))

    page = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>Review sheet {config.EXAM_ID}</title>"
        f"<style>{_STYLE}</style></head><body>"
        f"<h1>Review sheet - Math Understanding dataset "
        f"(exam ID {config.EXAM_ID})</h1>"
        "<p>For every item: open the paper with the link, compare, and "
        "answer the questions. Your answers are saved in this browser "
        "automatically. When you are finished, press <b>Download "
        "results</b> and put the file into the <code>review</code> "
        "folder.</p>"
        "<div id='bar'><span id='count'></span>"
        "<button id='save'>Download results</button></div>"
        + "\n".join(body)
        + f"<script>{_SCRIPT % {'exam': config.EXAM_ID}}</script>"
        "</body></html>")
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)
    SHEET_FILE.write_text(page, encoding="utf-8")
    return counts


def score_results(path):
    """
    Turn the downloaded marks into quality numbers.

    Parameters
    ----------
    path : str or pathlib.Path
        JSON file downloaded from the review sheet.

    Returns
    -------
    dict
        ``(part, question)`` -> Counter of the answers.
    """
    with open(path, encoding="utf-8") as handle:
        marks = json.load(handle)
    scores = defaultdict(Counter)
    for key, answer in marks.items():
        part, kind = key.split("|")[:2]
        question = key.rsplit("|", 1)[1]
        scores[(part, f"{kind}:{question}")][answer] += 1
    return dict(scores)


def main():
    """Create the sheet, or print the scores of a results file."""
    if len(sys.argv) > 1:
        for (part, question), answers in sorted(
                score_results(sys.argv[1]).items()):
            total = sum(answers.values())
            share = 100 * answers.get("yes", 0) / total
            print(f"{part:8s} {question:12s} {dict(answers)}  "
                  f"-> {share:.0f}% yes of {total}")
        return
    for part, (n_equations, n_symbols) in build_sheet().items():
        print(f"{part}: {n_equations} equations, {n_symbols} symbol meanings")
    print(f"Saved: {SHEET_FILE}")


if __name__ == "__main__":
    main()
