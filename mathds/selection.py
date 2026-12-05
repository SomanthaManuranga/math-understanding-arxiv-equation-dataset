"""
Reproducible paper selection.

The project description requires that

* the selection contains a random part,
* the random number generator is seeded with ``exam_id * 10``,
* papers without any equation are removed and replaced by another
  randomly selected paper.

Approach
--------
1. Read ``papers.txt`` and keep only well-formed, unique arXiv IDs
   (deterministic cleaning rule; e.g. the truncated last line ``160``
   is rejected).
2. Sort the IDs, then shuffle the whole list once with
   ``random.Random(seed)``. Sorting first makes the result independent
   of the line order in the file.
3. The first ``N_PAPERS`` IDs of this random permutation are the primary
   selection. The following ``N_RESERVE`` IDs are the reserve list.
4. When a paper must be dropped (no equations, download failed, ...),
   the next unused reserve paper replaces it. Because the reserve is a
   continuation of the same random permutation, every replacement is
   itself a random pick, and the whole process is reproducible.

Run ``python -m mathds.selection`` from the project root to create the
selection file.
"""

import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

from mathds import config

# New-style arXiv identifiers (since April 2007): YYMM.NNNN (until 2014)
# or YYMM.NNNNN (from 2015). papers.txt only contains this style.
ARXIV_ID_PATTERN = re.compile(r"^\d{4}\.\d{4,5}$")


def load_paper_ids(path):
    """
    Read candidate arXiv IDs and split them into valid and rejected lines.

    Parameters
    ----------
    path : pathlib.Path
        Text file with one arXiv ID per line.

    Returns
    -------
    valid : list of str
        Unique, well-formed arXiv IDs, sorted ascending.
    rejected : list of str
        Non-empty lines that are not valid arXiv IDs (kept for the report).
    """
    valid = set()
    rejected = []
    with open(path, encoding="utf-8") as handle:
        for raw_line in handle:
            # strip() also removes Windows line endings (\r\n).
            line = raw_line.strip()
            if not line:
                continue
            if ARXIV_ID_PATTERN.match(line):
                valid.add(line)  # a set silently removes duplicates
            else:
                rejected.append(line)
    # Sorting removes any dependence on the file's line order.
    return sorted(valid), rejected


def random_permutation(ids, seed):
    """
    Return a seeded random permutation of the given IDs.

    Parameters
    ----------
    ids : list of str
        Candidate IDs (should already be sorted for reproducibility).
    seed : int
        Seed for Python's Mersenne-Twister generator.

    Returns
    -------
    list of str
        A new list with the same IDs in random order. The input list is
        not modified.
    """
    rng = random.Random(seed)  # private generator, no global side effects
    order = list(ids)
    rng.shuffle(order)
    return order


def build_selection(order, n_papers, n_reserve):
    """
    Split a random permutation into primary papers and a reserve list.

    Parameters
    ----------
    order : list of str
        Random permutation of all candidate IDs.
    n_papers : int
        Number of primary papers.
    n_reserve : int
        Number of reserve papers kept for later replacements.

    Returns
    -------
    selected : list of str
        The primary selection (first ``n_papers`` IDs).
    reserve : list of str
        The next ``n_reserve`` IDs, in the order they will be used.

    Raises
    ------
    ValueError
        If there are not enough candidates.
    """
    if len(order) < n_papers + n_reserve:
        raise ValueError(
            f"Only {len(order)} candidates, need {n_papers + n_reserve}."
        )
    selected = order[:n_papers]
    reserve = order[n_papers:n_papers + n_reserve]
    return selected, reserve


def create_selection_record(papers_file=config.PAPERS_FILE,
                            seed=config.RANDOM_SEED,
                            n_papers=config.N_PAPERS,
                            n_reserve=config.N_RESERVE):
    """
    Build the complete selection record (a JSON-serialisable dict).

    Parameters
    ----------
    papers_file : pathlib.Path, optional
        Candidate list, by default ``config.PAPERS_FILE``.
    seed : int, optional
        Random seed, by default ``config.RANDOM_SEED`` (exam ID * 10).
    n_papers : int, optional
        Number of primary papers, by default ``config.N_PAPERS``.
    n_reserve : int, optional
        Size of the reserve list, by default ``config.N_RESERVE``.

    Returns
    -------
    dict
        Record with the seed, cleaning statistics, the selected papers,
        the reserve list and an (initially empty) replacement log.
    """
    valid, rejected = load_paper_ids(papers_file)
    order = random_permutation(valid, seed)
    selected, reserve = build_selection(order, n_papers, n_reserve)
    return {
        "exam_id": config.EXAM_ID,
        "seed": seed,
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "method": (
            "valid unique IDs sorted ascending, shuffled once with "
            "random.Random(seed).shuffle; first n = selected, next = reserve"
        ),
        "candidates": {
            "valid": len(valid),
            "rejected_lines": rejected,
        },
        "selected": selected,
        "reserve": reserve,
        "next_reserve_index": 0,
        "replacements": [],
    }


def replace_paper(record, paper_id, reason):
    """
    Replace a selected paper by the next unused reserve paper.

    The record is modified in place and the replacement is logged, so
    the report can list every removed paper and the reason.

    Parameters
    ----------
    record : dict
        Selection record as created by :func:`create_selection_record`.
    paper_id : str
        Currently selected paper that must be removed.
    reason : str
        Short reason, e.g. ``"no display equations"``.

    Returns
    -------
    str
        arXiv ID of the replacement paper.

    Raises
    ------
    ValueError
        If ``paper_id`` is not selected.
    IndexError
        If the reserve list is used up.
    """
    if paper_id not in record["selected"]:
        raise ValueError(f"{paper_id} is not in the current selection.")
    idx = record["next_reserve_index"]
    if idx >= len(record["reserve"]):
        raise IndexError("Reserve list exhausted.")
    new_id = record["reserve"][idx]
    record["next_reserve_index"] = idx + 1
    # Keep the position, so the order of the selection stays stable.
    pos = record["selected"].index(paper_id)
    record["selected"][pos] = new_id
    record["replacements"].append(
        {"removed": paper_id, "reason": reason, "replacement": new_id}
    )
    return new_id


def save_record(record, path=config.SELECTION_FILE):
    """
    Write the selection record as pretty-printed JSON.

    Parameters
    ----------
    record : dict
        Selection record.
    path : pathlib.Path, optional
        Target file, by default ``config.SELECTION_FILE``.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)


def load_record(path=config.SELECTION_FILE):
    """
    Load a previously saved selection record.

    Parameters
    ----------
    path : pathlib.Path, optional
        Selection file, by default ``config.SELECTION_FILE``.

    Returns
    -------
    dict
        The selection record.
    """
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def main():
    """
    Create the selection file, unless it already exists.

    An existing file is never overwritten, because it may already contain
    logged replacements from later pipeline steps.
    """
    if config.SELECTION_FILE.exists():
        print(f"Selection already exists: {config.SELECTION_FILE}")
        return
    record = create_selection_record()
    save_record(record)
    print(f"Seed {record['seed']}: {record['candidates']['valid']} valid IDs, "
          f"rejected lines {record['candidates']['rejected_lines']}")
    print(f"Selected {len(record['selected'])} papers, "
          f"{len(record['reserve'])} in reserve -> {config.SELECTION_FILE}")


if __name__ == "__main__":
    main()
