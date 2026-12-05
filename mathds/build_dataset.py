"""
Build the dataset file from the downloaded papers.

Pipeline for every selected paper
---------------------------------
1. parse the cached arXiv HTML page,
2. find all displayed equations (:mod:`mathds.equation_finder`),
3. keep the first 25 in reading order and assign the ids
   ``<arxiv id>-<counter>``,
4. extract name and info from the text around each equation
   (:mod:`mathds.equation_text`),
5. find the symbols of the kept equations and their meaning in the text
   of the paper (:mod:`mathds.symbols`).

At the end the symbols of all papers are merged and
``{"equations": {...}, "symbols": {...}}`` is written as JSON.

Run ``python -m mathds.build_dataset`` from the project root. No network
access happens here: only the local cache in ``data/raw/html`` is read.
"""

import json

from bs4 import BeautifulSoup

from mathds import config
from mathds import download
from mathds import selection
from mathds.audit import AuditTrail
from mathds.context import ContextFinder, number_shared_lead_ins
from mathds.download import fetch_paper
from mathds.equation_finder import find_display_equations
from mathds.equation_text import describe_equation
from mathds.symbols import build_symbol_entries, extract_paper_symbols

#: Final dataset file (the task fixes no name for it).
DATASET_FILE = config.OUTPUT_DIR / f"dataset_{config.EXAM_ID}.json"


def load_paper(arxiv_id, html_dir=config.HTML_DIR):
    """
    Parse the cached HTML page of one paper.

    Parameters
    ----------
    arxiv_id : str
        arXiv identifier of a selected paper.
    html_dir : pathlib.Path, optional
        Folder with the cached pages.

    Returns
    -------
    bs4.BeautifulSoup
        Parsed HTML document.
    """
    path = html_dir / f"{arxiv_id}.html"
    return BeautifulSoup(path.read_text(encoding="utf-8"), "lxml")


def assign_equation_ids(arxiv_id, equations,
                        limit=config.MAX_EQUATIONS_PER_PAPER):
    """
    Apply the 25-equation cap and create the dataset ids.

    Parameters
    ----------
    arxiv_id : str
        arXiv identifier of the paper.
    equations : list of EquationUnit
        All displayed equations of the paper in reading order.
    limit : int, optional
        Maximum number of equations per paper (task: 25).

    Returns
    -------
    dict
        Equation id (``"<arxiv id>-<counter>"``, counter starts at 1) ->
        EquationUnit. Each kept equation gets an audit record.
    """
    kept = {}
    for counter, unit in enumerate(equations[:limit], start=1):
        equation_id = f"{arxiv_id}-{counter}"
        unit.audit.add(assign_equation_ids,
                       f"equation {counter} of {len(equations)} in reading "
                       f"order of paper {arxiv_id} -> id {equation_id} "
                       f"(cap {limit} per paper)")
        kept[equation_id] = unit
    return kept


def build_equation_entries(arxiv_id, log_entry, soup, finder):
    """
    Create the dataset entries for all kept equations of one paper.

    Parameters
    ----------
    arxiv_id : str
        arXiv identifier of the paper.
    log_entry : dict
        Download log entry of the paper (source URL, HTTP status).
    soup : bs4.BeautifulSoup
        Parsed paper.
    finder : ContextFinder
        Finds the text around equations (shared with the symbol step).

    Returns
    -------
    entries : dict
        Equation id -> ``{"equation", "name", "info", "audit-trail"}``.
    stats : dict
        Counts for the run summary (found, kept, dropped).
    units : dict
        Equation id -> EquationUnit of the kept equations.
    """
    equations, n_dropped = find_display_equations(soup)
    units = assign_equation_ids(arxiv_id, equations)
    entries = {}
    n_named = 0
    # text around every equation; equations that share one lead-in
    # sentence are numbered ("A and B are given by [EQ1] [EQ2]")
    contexts = {equation_id: finder.find_context(unit)
                for equation_id, unit in units.items()}
    number_shared_lead_ins(list(contexts.values()))
    for equation_id, unit in units.items():
        # name and explanation from the text around the equation
        context = contexts[equation_id]
        name, info, text_trail = describe_equation(unit, context)
        n_named += name is not None
        # The trail starts with the data source: this proves that the
        # equation comes from an allowed arXiv page, not from a prompt.
        trail = AuditTrail()
        trail.add(fetch_paper,
                  f"source {log_entry.get('html_url', 'arXiv HTML')} "
                  f"(HTTP {log_entry.get('html_status', 200)}, allowed by "
                  f"robots.txt), local file {log_entry['file']}")
        trail.extend(unit.audit)
        trail.extend(text_trail)
        entries[equation_id] = {
            "equation": unit.latex,
            "name": name,   # None if the paper gives no name
            "info": info,
            "audit-trail": trail.to_dict(),
        }
    stats = {"found": len(equations), "kept": len(entries),
             "dropped_filler": n_dropped, "named": n_named}
    return entries, stats, units


def build_parts(paper_ids, log, html_dir=config.HTML_DIR):
    """
    Run the whole extraction for a list of papers (nothing is saved).

    Parameters
    ----------
    paper_ids : list of str
        arXiv identifiers, in the order of the dataset.
    log : dict
        Paper id -> download log entry.
    html_dir : pathlib.Path, optional
        Folder with the cached pages of these papers.

    Returns
    -------
    dataset : dict
        ``{"equations": {...}, "symbols": {...}}``.
    summary : dict
        Paper id -> statistics of the equation extraction.
    symbol_stats : dict
        Counts of the symbol extraction over all papers.
    """
    dataset = {"equations": {}, "symbols": {}}
    summary = {}
    paper_symbols = []
    for arxiv_id in paper_ids:
        soup = load_paper(arxiv_id, html_dir)
        finder = ContextFinder(soup)   # caches the rendered paragraphs
        entries, stats, units = build_equation_entries(
            arxiv_id, log[arxiv_id], soup, finder)
        dataset["equations"].update(entries)
        summary[arxiv_id] = stats
        # symbols of the kept equations and their meaning in this paper
        paper_symbols.append(
            extract_paper_symbols(arxiv_id, soup, units, entries, finder))
    # one entry per symbol over all papers
    dataset["symbols"], symbol_stats = build_symbol_entries(paper_symbols)
    return dataset, summary, symbol_stats


def build_dataset():
    """
    Build the complete dataset for all selected papers and save it.

    Returns
    -------
    dataset : dict
        ``{"equations": {...}, "symbols": {...}}``.
    summary : dict
        Paper id -> statistics of the equation extraction.
    symbol_stats : dict
        Counts of the symbol extraction over all papers.
    """
    record = selection.load_record()
    dataset, summary, symbol_stats = build_parts(record["selected"],
                                                 download.load_log())

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATASET_FILE, "w", encoding="utf-8") as handle:
        # ensure_ascii=False keeps the file readable (LaTeX is ASCII anyway)
        json.dump(dataset, handle, indent=2, ensure_ascii=False)
    return dataset, summary, symbol_stats


def main():
    """Build the dataset and print a short summary."""
    dataset, summary, symbol_stats = build_dataset()
    found = sum(s["found"] for s in summary.values())
    capped = sum(1 for s in summary.values()
                 if s["found"] > config.MAX_EQUATIONS_PER_PAPER)
    print(f"Papers: {len(summary)}")
    print(f"Displayed equations found: {found}")
    print(f"Equations in dataset (cap {config.MAX_EQUATIONS_PER_PAPER}): "
          f"{len(dataset['equations'])}  ({capped} papers were cut)")
    named = sum(s["named"] for s in summary.values())
    print(f"Equations with a name: {named}")
    print(f"Different symbols in these equations: "
          f"{symbol_stats['symbols_found']}")
    print(f"Symbols in dataset (meaning found): "
          f"{symbol_stats['symbols_with_meaning']}")
    print(f"(paper, symbol) pairs with a meaning: "
          f"{symbol_stats['pairs_with_meaning']} of "
          f"{symbol_stats['paper_symbol_pairs']}")
    print(f"Saved: {DATASET_FILE}")


if __name__ == "__main__":
    main()
