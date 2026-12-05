"""
Test the method on papers that were never used to develop the rules.

The extraction rules were written while looking at the 50 papers of the
dataset. Quality numbers measured on these papers can therefore be too
optimistic. This module takes the next *unused* papers of the random
reserve list (same seed, same order as the selection), downloads them
with the same polite client and runs the unchanged pipeline on them.

The check papers are kept apart from the dataset:

* pages:   ``data/check/html``
* log:     ``data/check/check_log_<exam id>.json``
* result:  ``output/check_unseen_<exam id>.json`` (round 1),
  ``output/check_unseen_<exam id>_round<n>.json`` (later rounds)

Rounds
------
A test set is only fair as long as nobody looks at its errors and then
changes the rules. Round 1 (4 papers) showed weak points that were fixed
afterwards, so these papers are "seen" now. Every later round takes the
next 4 unused reserve papers. The quality numbers of the report come
from the last round (:data:`FINAL_ROUND`), whose errors were not used to
change any rule.

Run ``python -m mathds.generalization_check [round]`` from the project
root. The run can be repeated: papers that are already in the log are
not requested again.
"""

import json
import sys
from datetime import datetime, timezone

from mathds import config
from mathds import selection
from mathds.build_dataset import build_parts
from mathds.download import LATEXML_MARKER, PoliteClient, count_display_math

#: Folder for everything that belongs to the check (not to the dataset).
CHECK_DIR = config.DATA_DIR / "check"
CHECK_HTML_DIR = CHECK_DIR / "html"
CHECK_LOG_FILE = CHECK_DIR / f"check_log_{config.EXAM_ID}.json"
CHECK_OUTPUT_FILE = config.OUTPUT_DIR / f"check_unseen_{config.EXAM_ID}.json"

#: Number of unseen papers for one round of the check.
N_CHECK_PAPERS = 4

#: Upper limit of reserve papers that may be requested for one round
#: (papers without an HTML version or without displayed equations are
#: skipped).
MAX_REQUESTED_PAPERS = 14

#: The round whose papers were never used to change a rule.
FINAL_ROUND = 2


def check_output_file(round_number=1):
    """
    Return the result file of one round.

    Parameters
    ----------
    round_number : int, optional
        Number of the round (1 = first round).

    Returns
    -------
    pathlib.Path
        Path of the JSON file with the pipeline output of that round.
    """
    if round_number == 1:
        return CHECK_OUTPUT_FILE
    return config.OUTPUT_DIR / (
        f"check_unseen_{config.EXAM_ID}_round{round_number}.json")


def unused_reserve_papers(record):
    """
    Return the reserve papers that were not used for the dataset.

    Parameters
    ----------
    record : dict
        Selection record (``data/selection_<exam id>.json``).

    Returns
    -------
    list of str
        arXiv ids in the random order of the reserve list.
    """
    return record["reserve"][record["next_reserve_index"]:]


def load_check_log():
    """
    Load the log of the check downloads.

    Returns
    -------
    dict
        Paper id -> log entry; empty if no check was run before.
    """
    if not CHECK_LOG_FILE.exists():
        return {}
    with open(CHECK_LOG_FILE, encoding="utf-8") as handle:
        return json.load(handle)


def fetch_check_paper(client, arxiv_id):
    """
    Download the HTML page of one check paper.

    Parameters
    ----------
    client : PoliteClient
        HTTP client for arXiv (robots.txt, crawl delay).
    arxiv_id : str
        arXiv identifier.

    Returns
    -------
    dict
        Log entry with ``usable`` (True if the paper has an HTML version
        with at least one displayed equation).
    """
    url = f"{config.ARXIV_BASE}/html/{arxiv_id}"
    status, body, final_url = client.get(url)
    text = body.decode("utf-8", errors="replace")
    entry = {"id": arxiv_id, "html_url": final_url, "html_status": status,
             "time_utc": datetime.now(timezone.utc).isoformat(
                 timespec="seconds"),
             "n_display_math": None, "usable": False}
    if status == 200 and LATEXML_MARKER in text:
        entry["n_display_math"] = count_display_math(text)
        if entry["n_display_math"] > 0:
            CHECK_HTML_DIR.mkdir(parents=True, exist_ok=True)
            path = CHECK_HTML_DIR / f"{arxiv_id}.html"
            path.write_text(text, encoding="utf-8")
            entry.update(usable=True, file=path.name)
    return entry


def download_check_papers(n_papers=N_CHECK_PAPERS,
                          max_requested=MAX_REQUESTED_PAPERS):
    """
    Get the first usable unused reserve papers.

    Parameters
    ----------
    n_papers : int, optional
        Number of usable papers that are needed.
    max_requested : int, optional
        Stop after this many reserve papers were tried.

    Returns
    -------
    dict
        The check log (paper id -> log entry), also saved to disk.
    """
    record = selection.load_record()
    log = load_check_log()
    client = None
    for arxiv_id in unused_reserve_papers(record)[:max_requested]:
        usable = [entry for entry in log.values() if entry["usable"]]
        if len(usable) >= n_papers:
            break
        if arxiv_id in log:
            continue  # already requested in an earlier run
        if client is None:  # robots.txt is read only if a request is needed
            client = PoliteClient(config.ARXIV_BASE, config.USER_AGENT,
                                  config.MIN_REQUEST_DELAY,
                                  config.REQUEST_TIMEOUT, config.MAX_ATTEMPTS)
        entry = fetch_check_paper(client, arxiv_id)
        log[arxiv_id] = entry
        print(f"{arxiv_id}: HTTP {entry['html_status']}, display equations "
              f"= {entry['n_display_math']}, usable = {entry['usable']}",
              flush=True)
        # save after every paper, so an interrupted run can be continued
        CHECK_DIR.mkdir(parents=True, exist_ok=True)
        with open(CHECK_LOG_FILE, "w", encoding="utf-8") as handle:
            json.dump(log, handle, indent=2)
    return log


def build_check_dataset(log, round_number=1):
    """
    Run the unchanged pipeline on the check papers and save the result.

    Parameters
    ----------
    log : dict
        Check log from :func:`download_check_papers`.
    round_number : int, optional
        Round to build: round ``n`` uses the usable papers number
        ``4(n-1)+1`` to ``4n`` of the log.

    Returns
    -------
    dataset : dict
        ``{"equations": {...}, "symbols": {...}}`` of the check papers.
    summary : dict
        Paper id -> statistics of the equation extraction.
    symbol_stats : dict
        Counts of the symbol extraction.
    """
    usable = [arxiv_id for arxiv_id, entry in log.items() if entry["usable"]]
    paper_ids = usable[(round_number - 1) * N_CHECK_PAPERS:
                       round_number * N_CHECK_PAPERS]
    dataset, summary, symbol_stats = build_parts(paper_ids, log,
                                                 CHECK_HTML_DIR)
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(check_output_file(round_number), "w",
              encoding="utf-8") as handle:
        json.dump(dataset, handle, indent=2, ensure_ascii=False)
    return dataset, summary, symbol_stats


def main():
    """Download the check papers, run the pipeline, print a summary."""
    round_number = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    log = download_check_papers(round_number * N_CHECK_PAPERS,
                                round_number * MAX_REQUESTED_PAPERS)
    dataset, summary, symbol_stats = build_check_dataset(log, round_number)
    for arxiv_id, stats in summary.items():
        print(f"{arxiv_id}: {stats['found']} equations found, "
              f"{stats['kept']} kept, {stats['named']} named")
    print(f"Symbols with a meaning: {symbol_stats['symbols_with_meaning']} "
          f"of {symbol_stats['symbols_found']}")
    print(f"(paper, symbol) pairs with a meaning: "
          f"{symbol_stats['pairs_with_meaning']} of "
          f"{symbol_stats['paper_symbol_pairs']}")
    print(f"Saved: {check_output_file(round_number)}")


if __name__ == "__main__":
    main()
