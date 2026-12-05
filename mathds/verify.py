"""
Check that the project follows the rules of the task description.

Every check is a small function that returns ``(passed, detail)``. The
checks read only local files (code, logs, dataset); nothing is requested
from the network. Run ``python -m mathds.verify`` from the project root.

Checked rules
-------------
* paper selection: seed = exam id x 10, replacements in reserve order,
* downloads: only arxiv.org/html pages, at least 15 s between requests,
* code: only allowed packages, no other host, every function documented,
* dataset: format of the equation and symbol parts, limit of 25 equations
  per paper, id format, audit trails with real method names,
* relations: 100 pairs of dataset equations in the required format,
  metric in [-1, 1], values reproducible, opposition rules tested on
  constructed examples,
* LLM test: 5 to 10 prompts, contexts taken from the dataset only, the
  protocol holds prompt, context and answer of every experiment.
"""

import ast
import importlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime

from mathds import config
from mathds import download
from mathds import llm_test
from mathds import relations
from mathds import selection
from mathds.build_dataset import DATASET_FILE

#: Third-party packages that the code may import (no LLM library).
ALLOWED_PACKAGES = {"bs4", "spacy", "numpy", "mathds"}

#: Standard-library modules used by the project.
ALLOWED_STDLIB = {"ast", "collections", "dataclasses", "datetime",
                  "difflib", "functools", "importlib", "json", "math",
                  "pathlib", "random", "re", "sys", "time", "unicodedata",
                  "urllib", "html"}

#: Constructed formula pairs for the opposition rules: the two formulas
#: and whether they must count as opposite. The dataset itself holds
#: almost no opposite pairs, so the rules are tested here.
OPPOSITION_EXAMPLES = (
    ("a=b", "a\\neq b", True),             # negated relation
    ("x_{1}<y", "x_{1}\\geq y", True),     # negated relation
    ("x<y", "x>y", True),                   # reversed relation
    ("x<y", "y>x", False),                  # the same statement
    ("f=g", "f=-g", True),                  # opposite sign
    ("f=a+b", "f=-a+b", False),             # only one term changes
    ("\\max_{x}f(x)", "\\min_{x}f(x)", True),   # opposite operator
    ("a=b", "a=b", False),
    ("a=b", "c\\neq d", False),            # other sides
)

#: Constructed name pairs for the antonym rule.
NAME_EXAMPLES = (
    ("upper bound", "lower bound", True),
    ("Fourier transform", "inverse Fourier transform", True),
    ("symmetric state", "antisymmetric state", True),
    ("Hamiltonian", "total Hamiltonian", False),
    ("upper bound", "lower limit of the integral", False),
)

#: Words that would show a forbidden technique (LLM prompting, other APIs).
FORBIDDEN_WORDS = ("openai", "anthropic", "transformers", "ollama",
                   "langchain", "llama", "huggingface", "requests.post",
                   "api_key", "chat.completions")

#: Maximum length of one audit message (see :mod:`mathds.audit`).
MAX_AUDIT_CHARS = 230

_EQUATION_ID = re.compile(r"^(\d{4}\.\d{4,5})-(\d+)$")
_HOST = re.compile(r"https?://([A-Za-z0-9.\-]+)")

_PACKAGE_DIR = config.PROJECT_ROOT / "mathds"


def _load_dataset():
    """Load the dataset file."""
    with open(DATASET_FILE, encoding="utf-8") as handle:
        return json.load(handle)


def _project_functions():
    """
    Collect the names of all functions and classes of the package.

    Returns
    -------
    set of str
        Names that may appear as keys of an audit trail.
    """
    names = set()
    for path in _PACKAGE_DIR.glob("*.py"):
        if path.stem == "__init__":
            continue
        module = importlib.import_module("mathds." + path.stem)
        names |= {name for name in dir(module)
                  if callable(getattr(module, name))}
    return names


def check_selection():
    """
    Recompute the paper selection from papers.txt and the seed.

    Returns
    -------
    passed : bool
        True if the stored selection is exactly reproduced.
    detail : str
        Seed, number of papers and number of replacements.
    """
    record = selection.load_record()
    ids, _ = selection.load_paper_ids(config.PAPERS_FILE)
    order = selection.random_permutation(ids, config.RANDOM_SEED)
    selected, reserve = selection.build_selection(
        order, config.N_PAPERS, config.N_RESERVE)
    # apply the logged replacements: each one must take the next reserve
    # paper, in the random order of the reserve list
    in_order = True
    for number, item in enumerate(record["replacements"]):
        in_order &= item["replacement"] == reserve[number]
        in_order &= item["removed"] in selected
        if item["removed"] in selected:
            selected[selected.index(item["removed"])] = item["replacement"]
    passed = (config.RANDOM_SEED == config.EXAM_ID * 10
              and record["seed"] == config.RANDOM_SEED
              and reserve == record["reserve"] and in_order
              and sorted(selected) == sorted(record["selected"])
              and len(set(record["selected"])) == config.N_PAPERS)
    reasons = Counter(item["reason"].split(":")[0].split("(")[0].strip()
                      for item in record["replacements"])
    return passed, (f"seed {record['seed']} = exam id {config.EXAM_ID} x 10; "
                    f"{len(record['selected'])} papers; "
                    f"{len(record['replacements'])} replacements in reserve "
                    f"order {dict(reasons)}")


def check_downloads():
    """
    Check the download log: allowed pages only, polite request rate.

    Returns
    -------
    passed : bool
        True if all selected papers come from ``arxiv.org/html`` and no
        two logged requests are closer than the crawl delay.
    detail : str
        Number of requests and the smallest time gap.
    """
    record = selection.load_record()
    log = download.load_log()
    prefix = config.ARXIV_BASE + "/html/"
    pages_ok = all(
        log[paper]["source"] == "html"
        and log[paper].get("html_url", prefix).startswith(prefix)
        and (config.HTML_DIR / log[paper]["file"]).exists()
        for paper in record["selected"])
    hosts = {match.group(1) for entry in log.values()
             for key in ("html_url", "pdf_url") if entry.get(key)
             for match in [_HOST.match(entry[key])] if match}
    times = sorted(datetime.fromisoformat(entry["time_utc"])
                   for entry in log.values() if not entry.get("cached"))
    gaps = [(later - earlier).total_seconds()
            for earlier, later in zip(times, times[1:])]
    smallest = min(gaps) if gaps else float("inf")
    passed = (pages_ok and hosts <= {"arxiv.org"}
              and smallest >= config.MIN_REQUEST_DELAY)
    return passed, (f"{len(times)} logged requests, hosts {sorted(hosts)}, "
                    f"smallest gap {smallest:.0f} s (limit "
                    f"{config.MIN_REQUEST_DELAY:.0f} s)")


def check_code():
    """
    Scan the source code for forbidden techniques.

    Returns
    -------
    passed : bool
        True if only allowed packages are imported, arxiv.org is the only
        host and no LLM or API library is mentioned.
    detail : str
        Imported third-party packages and hosts found.
    """
    packages, hosts, forbidden = set(), set(), []
    for path in sorted(_PACKAGE_DIR.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                packages |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                packages.add(node.module.split(".")[0])
            # string constants that are real values (docstrings excluded)
            elif isinstance(node, ast.Assign) and isinstance(
                    node.value, ast.Constant) and isinstance(
                    node.value.value, str):
                hosts |= set(_HOST.findall(node.value.value))
        if path.name != "verify.py":   # this file lists the words itself
            forbidden += [f"{path.name}: {word}" for word in FORBIDDEN_WORDS
                          if word in text.lower()]
    third_party = packages - ALLOWED_STDLIB
    passed = (third_party <= ALLOWED_PACKAGES and hosts <= {"arxiv.org"}
              and not forbidden)
    return passed, (f"third-party imports {sorted(third_party - {'mathds'})}, "
                    f"hosts {sorted(hosts)}, forbidden words {forbidden}")


def check_docstrings():
    """
    Check that every module, class and function has a docstring.

    Returns
    -------
    passed : bool
        True if nothing is undocumented.
    detail : str
        Number of documented objects and the names without docstring.
    """
    missing, total = [], 0
    for path in sorted(_PACKAGE_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        nodes = [tree] + [node for node in ast.walk(tree) if isinstance(
            node, (ast.FunctionDef, ast.ClassDef))]
        for node in nodes:
            total += 1
            if ast.get_docstring(node) is None:
                missing.append(f"{path.name}:{getattr(node, 'name', 'module')}")
    return not missing, f"{total} modules/classes/functions, missing {missing}"


def check_equations():
    """
    Check the equation part of the dataset.

    Returns
    -------
    passed : bool
        True if ids, keys, the 25-equation limit and the audit trails
        follow the task description.
    detail : str
        Counts and the first problems found.
    """
    dataset = _load_dataset()
    record = selection.load_record()
    functions = _project_functions()
    problems = []
    if set(dataset) != {"equations", "symbols"}:
        problems.append("top-level keys")
    counters = defaultdict(list)
    for equation_id, entry in dataset["equations"].items():
        match = _EQUATION_ID.match(equation_id)
        if not match:
            problems.append(f"{equation_id}: id format")
            continue
        counters[match.group(1)].append(int(match.group(2)))
        if set(entry) != {"equation", "name", "info", "audit-trail"}:
            problems.append(f"{equation_id}: keys")
        if not entry["equation"].strip() or not entry["info"].strip():
            problems.append(f"{equation_id}: empty field")
        trail = entry["audit-trail"]
        source = " ".join(trail.get("fetch_paper", []))
        if config.ARXIV_BASE + "/html/" not in source:
            problems.append(f"{equation_id}: source not proven")
        for method, messages in trail.items():
            if method not in functions:
                problems.append(f"{equation_id}: unknown method {method}")
            if any(len(message) > MAX_AUDIT_CHARS for message in messages):
                problems.append(f"{equation_id}: long audit message")
    for paper, numbers in counters.items():
        # counters must be 1, 2, ..., n with n <= 25
        if numbers != list(range(1, len(numbers) + 1)) \
                or len(numbers) > config.MAX_EQUATIONS_PER_PAPER:
            problems.append(f"{paper}: counters")
    if set(counters) != set(record["selected"]):
        problems.append("papers of the dataset differ from the selection")
    largest = max(len(numbers) for numbers in counters.values())
    return not problems, (f"{len(dataset['equations'])} equations from "
                          f"{len(counters)} papers, at most {largest} per "
                          f"paper, problems {problems[:5]}")


def check_symbols():
    """
    Check the symbol part of the dataset.

    Returns
    -------
    passed : bool
        True if every symbol has a meaning, references to existing papers
        and equations, and an audit trail with real method names.
    detail : str
        Counts and the first problems found.
    """
    dataset = _load_dataset()
    equations = dataset["equations"]
    functions = _project_functions()
    problems = []
    for name, entry in dataset["symbols"].items():
        if not entry.get("meaning") or not entry.get("meanings"):
            problems.append(f"{name}: no meaning")
        papers = {eq.rsplit("-", 1)[0] for eq in entry["equations"]}
        if not set(entry["equations"]) <= set(equations) \
                or papers != set(entry["papers"]):
            problems.append(f"{name}: references")
        for method, messages in entry["audit-trail"].items():
            if method not in functions:
                problems.append(f"{name}: unknown method {method}")
            if any(len(message) > MAX_AUDIT_CHARS for message in messages):
                problems.append(f"{name}: long audit message")
    return not problems, (f"{len(dataset['symbols'])} symbols, "
                          f"problems {problems[:5]}")


def check_relations():
    """
    Check the relations file and the relation metric.

    Returns
    -------
    passed : bool
        True if the file has 100 different pairs of dataset equations in
        the required format, every metric lies in [-1, 1] and is
        reproduced by a fresh computation, the metric does not depend on
        the order of the two equations, an equation compared with itself
        gives 1, and the opposition rules decide the constructed
        examples correctly.
    detail : str
        Counts and the first problems found.
    """
    dataset = _load_dataset()
    equations = dataset["equations"]
    functions = _project_functions()
    with open(relations.RELATIONS_FILE, encoding="utf-8") as handle:
        stored = json.load(handle)
    problems = []
    if len(stored) != relations.N_PAIRS:
        problems.append(f"{len(stored)} pairs")
    model = relations.RelationModel(dataset)
    seen = set()
    for key, entry in stored.items():
        ids = key.split("REL")
        if len(ids) != 2 or not set(ids) <= set(equations) \
                or ids[0] == ids[1] or frozenset(ids) in seen:
            problems.append(f"{key}: key")
            continue
        seen.add(frozenset(ids))
        if set(entry) != {"metric", "audit-trail"}:
            problems.append(f"{key}: keys")
        if not -1.0 <= entry["metric"] <= 1.0:
            problems.append(f"{key}: range")
        # the same number again, in both orders of the two equations
        if {relations.relation_metric(model, ids[0], ids[1])[0],
                relations.relation_metric(model, ids[1], ids[0])[0],
                float(model.metric[model.index[ids[0]],
                                   model.index[ids[1]]])} \
                != {entry["metric"]}:
            problems.append(f"{key}: not reproduced")
        if relations.relation_metric(model, ids[0], ids[0])[0] != 1.0:
            problems.append(f"{ids[0]}: self relation is not 1")
        for method, messages in entry["audit-trail"].items():
            if method not in functions:
                problems.append(f"{key}: unknown method {method}")
            if any(len(message) > MAX_AUDIT_CHARS for message in messages):
                problems.append(f"{key}: long audit message")
    if abs(model.metric).max() > 1.0 \
            or (model.metric != model.metric.T).any():
        problems.append("metric matrix: range or symmetry")
    for first, second, opposite in OPPOSITION_EXAMPLES:
        if bool(relations.formula_opposition(first, second)[0]) != opposite \
                or bool(relations.formula_opposition(second, first)[0]) \
                != opposite:
            problems.append(f"rule example {first} / {second}")
    for first, second, opposite in NAME_EXAMPLES:
        if bool(relations.name_opposition(first, second)[0]) != opposite:
            problems.append(f"name example {first} / {second}")
    values = [entry["metric"] for entry in stored.values()]
    return not problems, (
        f"{len(stored)} pairs, metric from {min(values)} to {max(values)}, "
        f"{sum(value < 0 for value in values)} negative, "
        f"{len(OPPOSITION_EXAMPLES) + len(NAME_EXAMPLES)} rule examples, "
        f"problems {problems[:5]}")


def check_llm_test():
    """
    Check the prompts of the LLM test and the protocol file.

    Returns
    -------
    passed : bool
        True if there are 5 to 10 different prompts, every context
        holds only entries of the dataset, and the protocol exists with
        prompt, context and a non-empty answer for every prompt, the
        contexts being the same as a fresh retrieval gives, and with
        web search and deep research marked as switched off.
    detail : str
        Counts and the first problems found.
    """
    dataset = _load_dataset()
    experiments = llm_test.prepare_experiments(dataset)
    problems = []
    questions = {item["case"]["id"] for item in experiments}
    if not 5 <= len(experiments) <= 10 or len(questions) != len(experiments):
        problems.append(f"{len(experiments)} prompts")
    for item in experiments:
        context = item["context"] or {"equations": {}, "symbols": {}}
        if not set(context["equations"]) <= set(dataset["equations"]) \
                or not set(context["symbols"]) <= set(dataset["symbols"]):
            problems.append(f"{item['case']['id']}: context not from dataset")
        if item["case"]["context"] and not context["equations"]:
            problems.append(f"{item['case']['id']}: empty context")
    if not llm_test.PROTOCOL_FILE.exists():
        return False, (f"{len(experiments)} prompts prepared, problems "
                       f"{problems[:5]}; protocol file is missing: the "
                       f"manual test is not done yet")
    with open(llm_test.PROTOCOL_FILE, encoding="utf-8") as handle:
        protocol = json.load(handle)
    stored = {item["id"]: item for item in protocol["experiments"]}
    if set(stored) != questions:
        problems.append("protocol: other prompts than the test cases")
    for item in experiments:
        record = stored.get(item["case"]["id"])
        if record is None:
            continue
        if not {"prompt", "context", "answer"} <= set(record):
            problems.append(f"{record['id']}: keys")
        if not record.get("answer", "").strip():
            problems.append(f"{record['id']}: no answer")
        if item["case"]["question"] not in record.get("prompt", ""):
            problems.append(f"{record['id']}: other question")
        if record["context"].get("content") != item["context"]:
            problems.append(f"{record['id']}: context differs from dataset")
    settings = protocol.get("settings", {})
    if not protocol.get("model") or not settings.get("websearch_off") \
            or not settings.get("deepresearch_off"):
        problems.append("protocol: model name or settings missing")
    return not problems, (
        f"{len(experiments)} prompts, {len(stored)} experiments in the "
        f"protocol, model '{protocol.get('model', '')}', problems "
        f"{problems[:5]}")


#: All checks in the order of the report.
CHECKS = (check_selection, check_downloads, check_code, check_docstrings,
          check_equations, check_symbols, check_relations, check_llm_test)


def main():
    """Run all checks and print one line per check."""
    all_passed = True
    for check in CHECKS:
        passed, detail = check()
        all_passed &= passed
        print(f"[{'PASS' if passed else 'FAIL'}] {check.__name__}: {detail}")
    print("All checks passed." if all_passed else "Some checks FAILED.")


if __name__ == "__main__":
    main()
