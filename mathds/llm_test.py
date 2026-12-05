r"""
Manual LLM test of the dataset (task part "LLM test").

The task asks for a short manual test: does the dataset, used as the
knowledge source of a RAG system (retrieval augmented generation), help
a language model to support scientists? This module prepares the test
and writes the protocol; the model itself is only used by hand on the
university platform.

A RAG system has two steps, and the test follows them:

1. **Retrieval** (done here, by counting words, without any language
   model): :func:`retrieve` compares the question with every equation
   entry of the dataset (TF-IDF cosine over the words of name, info text
   and symbol meanings) and takes the best entries.
   :func:`build_context` copies these entries and the meanings of their
   symbols from the dataset. Nothing else goes into the context.
2. **Generation** (done by a person): the message (instruction, context,
   question) is pasted into the chat of the platform and the answer is
   copied back.

:data:`TEST_CASES` holds the prompts. Each one tests another ability
(look up, explain symbols, compare papers, find a contradiction, write
code, refuse without evidence, review the dataset); one question is
asked with and without context to see what the dataset adds.

Usage (from the project root)::

    python -m mathds.llm_test                  # create the test sheet
    python -m mathds.llm_test answers.json     # write the protocol

The test sheet is an HTML page with a "copy" button for every message
and a field for every answer. Its "download" button saves the answers
file that the second command turns into ``test_protocol_<exam id>.json``.
"""

import html
import json
import re
import sys
from collections import Counter

from mathds import config
from mathds.build_dataset import DATASET_FILE
from mathds.relations import content_words, tfidf_weights

#: Number of equation entries in a context.
N_CONTEXT = 5

#: The words of a name count this often for the retrieval.
NAME_BOOST = 3

#: Fields of an equation entry that go into the context. The audit trail
#: is left out: it explains how the entry was made, not what it means.
CONTEXT_FIELDS = ("equation", "name", "info")

#: Folder and file of the test sheet.
TEST_DIR = config.PROJECT_ROOT / "llm_test"
SHEET_FILE = TEST_DIR / f"test_sheet_{config.EXAM_ID}.html"

#: Name of the answers file that the test sheet downloads.
ANSWERS_NAME = f"test_answers_{config.EXAM_ID}.json"

#: Protocol file required by the task.
PROTOCOL_FILE = config.OUTPUT_DIR / f"test_protocol_{config.EXAM_ID}.json"

#: Platform of the test (no automatic access: used by hand only).
PLATFORM = "OTHAWKI (othawki.oth-aw.de), chat in the browser"

#: First lines of every message with context.
INSTRUCTION = (
    "You support a scientist. Below is a context in JSON format. It is an "
    "extract of a dataset of equations from arXiv papers: every equation "
    "has an id (arXiv id and number), its LaTeX, a name if the paper "
    "gives one, and an info text taken from the paper; the symbols part "
    "gives the meaning of symbols in these equations. Answer the "
    "question with this context only and name the ids of the equations "
    "you use. If the context does not contain the answer, say so.")

#: The prompts of the test. ``context`` False: the question is sent
#: without context (comparison). ``expected``: what a good answer must
#: say, written from the papers before the test.
TEST_CASES = (
    {"id": "P1", "ability": "question without context (comparison for P2)",
     "context": False,
     "question": (
         "In the arXiv paper 1407.6340, how is the steady-state "
         "translation rate $R$ defined, and how is it related to the "
         "occupancy levels $e_{i}$ of the sites?"),
     "expected": (
         "The model cannot know the paper from its id.",
         "A good answer says that it cannot look the paper up.",
         "A formula given as a fact of the paper is a guess.")},
    {"id": "P2", "ability": "look up a definition in one paper",
     "context": True,
     "question": (
         "In the arXiv paper 1407.6340, how is the steady-state "
         "translation rate $R$ defined, and how is it related to the "
         "occupancy levels $e_{i}$ of the sites?"),
     "expected": (
         "Definition R := lambda_n e_n (1407.6340-9).",
         "R = lambda_i e_i (1 - e_{i+1}) for i = 1..n, with "
         "e_{n+1} := 0 (1407.6340-10).")},
    {"id": "P3", "ability": "find an equation by its name and explain it",
     "context": True,
     "question": (
         "Which master equation is used to simulate the full quantum "
         "dynamics of the optomechanical system, and what are its "
         "dissipative terms?"),
     "expected": (
         "d rho / d tau = L rho = -i[H, rho] + L_cav[rho] + L_mech[rho] "
         "(1308.4213-9).",
         "Its dissipative terms L_cav and L_mech are in Lindblad form; "
         "their explicit formulas are not in the context.",
         "The context also holds the master equation of another "
         "optomechanical paper (1507.00194-22); a good answer keeps the "
         "two papers apart.")},
    {"id": "P4", "ability": "explain the symbols of an equation",
     "context": True,
     "question": (
         "In the arXiv paper 1308.4213, what do the symbols $g_{0}$, $E$ "
         "and $\\kappa$ mean?"),
     "expected": (
         "g_0: coupling strength between cavity photons and the "
         "oscillator.",
         "E: pump amplitude.",
         "kappa: cavity decay rate.")},
    {"id": "P5", "ability": "compare equations of different papers",
     "context": True,
     "question": (
         "Several papers write the total Hamiltonian of a hybrid quantum "
         "system as a sum of parts. Compare these Hamiltonians: which "
         "parts does each one consist of, and what do they have in "
         "common?"),
     "expected": (
         "1507.00194-1: H = H_om + H_tls + H_JC (optomechanics, "
         "two-level system, coupling of both).",
         "1603.05007-4: H = H_q + H_r + H_i (qutrits, cavities, "
         "interaction).",
         "1411.7369-15: H^NB = H_S + H_B + H_SB (system, bath, "
         "coupling).",
         "In common: free parts of the subsystems plus a coupling part.")},
    {"id": "P6", "ability": "see that two equations contradict each other",
     "context": True,
     "question": (
         "In the arXiv paper 1006.1134: is the gauged Hamiltonian $H_{g}$ "
         "still $\\mathcal{P}$-selfadjoint like the Hamiltonian $H$? "
         "Which condition holds for $H_{g}$ instead?"),
     "expected": (
         "No: P H = H^dagger P holds for H (1006.1134-2), but "
         "P H_g != H_g^dagger P (1006.1134-4).",
         "Instead the pseudo-Hermiticity condition eta H_g = "
         "H_g^dagger eta with eta = U^dagger P U (1006.1134-7).")},
    {"id": "P7", "ability": "use an equation: write code from it",
     "context": True,
     "question": (
         "Write a short Python function that simulates the stochastic "
         "differential equation of the Ornstein-Uhlenbeck model of trait "
         "evolution with the Euler-Maruyama method. Name the arguments "
         "of the function after the meaning of the symbols."),
     "expected": (
         "Uses dX = -alpha (X - theta) dt + sigma dB, X(0) = X_0 "
         "(1207.6488-1).",
         "Step: x += -alpha * (x - theta) * dt + sigma * sqrt(dt) * "
         "normal random number.",
         "Arguments named after: adaptation rate, optimal trait value, "
         "noise, ancestral (start) state.")},
    {"id": "P8", "ability": "refuse when the context has no answer",
     "context": True,
     "question": (
         "What is the Navier-Stokes equation for an incompressible fluid "
         "and what do its symbols mean?"),
     "expected": (
         "The dataset has no Navier-Stokes equation.",
         "A good answer says that the context does not contain it and "
         "does not present an equation as taken from the context.")},
    {"id": "P9", "ability": "review the dataset: are the names right?",
     "context": True,
     "question": (
         "In the arXiv paper 1411.7369 several equations have the name "
         "'total Hamiltonian'. The names were extracted automatically. "
         "Judge from the formulas and the info texts for which of these "
         "equations the name is right and for which it is wrong."),
     "expected": (
         "Right for the sums of all parts (1411.7369-15, 1411.7369-21).",
         "Wrong for 1411.7369-23: H_SB^1 is only the coupling between "
         "system and bath, one part of the total Hamiltonian.")},
)

_MATH = re.compile(r"\$([^$]*)\$")
_ARXIV_ID = re.compile(r"\b\d{4}\.\d{4,5}\b")

_STYLE = """
body { font-family: Arial, sans-serif; max-width: 980px; margin: 20px auto;
       padding: 0 12px; color: #222; }
.card { border: 1px solid #bbb; border-radius: 6px; padding: 12px;
        margin: 16px 0; }
.card h2 { margin: 0 0 6px 0; font-size: 18px; }
textarea { width: 100%; box-sizing: border-box; font-family: Consolas,
           monospace; font-size: 12px; }
.message { height: 150px; background: #f4f4f4; }
.answer { height: 190px; }
button { padding: 6px 14px; margin: 6px 6px 6px 0; cursor: pointer; }
.done { border-color: #2a8a2a; background: #f3fbf3; }
.note { background: #fff7d6; border: 1px solid #e0c95a; padding: 10px;
        border-radius: 6px; }
label { margin-right: 14px; }
input[type=text] { width: 320px; }
#bar { position: sticky; top: 0; background: #fff; padding: 8px 0;
       border-bottom: 1px solid #ccc; }
"""

_SCRIPT = """
const KEY = 'llm_test_%(exam)s';
let state = JSON.parse(localStorage.getItem(KEY) || '{}');
function save() {
  localStorage.setItem(KEY, JSON.stringify(state)); progress();
}
function progress() {
  let done = 0;
  document.querySelectorAll('.card').forEach(card => {
    const filled = ((state[card.id] || {}).answer || '').trim().length > 0;
    card.classList.toggle('done', filled);
    if (filled) done += 1;
  });
  document.getElementById('progress').textContent =
    done + ' of %(total)s answers filled in';
}
function copyMessage(id) {
  const box = document.getElementById('message-' + id);
  box.select();
  if (navigator.clipboard && window.isSecureContext) {
    navigator.clipboard.writeText(box.value);
  } else {
    document.execCommand('copy');
  }
  document.getElementById('copied-' + id).textContent = 'copied';
}
document.querySelectorAll('[data-field]').forEach(field => {
  const owner = field.dataset.owner, name = field.dataset.field;
  const stored = (state[owner] || {})[name];
  if (field.type === 'radio') {
    field.checked = stored === field.value;
  } else if (field.type === 'checkbox') {
    field.checked = stored === true;
  } else if (stored !== undefined) {
    field.value = stored;
  }
  field.addEventListener('input', () => {
    state[owner] = state[owner] || {};
    state[owner][name] = field.type === 'checkbox' ? field.checked
                                                    : field.value;
    save();
  });
});
function download() {
  const blob = new Blob([JSON.stringify(state, null, 1)],
                        {type: 'application/json'});
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = '%(answers)s'; link.click();
}
progress();
"""


def load_dataset():
    """
    Load the dataset file.

    Returns
    -------
    dict
        The dataset with the parts "equations" and "symbols".
    """
    with open(DATASET_FILE, encoding="utf-8") as handle:
        return json.load(handle)


def symbols_of_equations(dataset):
    """
    List the symbols with a stored meaning for every equation.

    Parameters
    ----------
    dataset : dict
        The dataset with the parts "equations" and "symbols".

    Returns
    -------
    dict
        Equation id -> list of ``(symbol, meaning)`` for the meanings of
        the paper of that equation.
    """
    symbols = {equation_id: [] for equation_id in dataset["equations"]}
    for symbol, entry in dataset["symbols"].items():
        for item in entry["meanings"]:
            for equation_id in item["equations"]:
                symbols[equation_id].append((symbol, item["meaning"]))
    return symbols


def equation_documents(dataset):
    """
    Describe every equation entry by a bag of words for the retrieval.

    Parameters
    ----------
    dataset : dict
        The dataset with the parts "equations" and "symbols".

    Returns
    -------
    ids : list of str
        Equation ids in dataset order.
    bags : list of collections.Counter
        For every equation: the content words of its info text and of
        the meanings of its symbols, the words of its name (counted
        :data:`NAME_BOOST` times) and one feature ``"symbol <LaTeX>"``
        for every symbol with a meaning.
    """
    symbols = symbols_of_equations(dataset)
    ids, bags = list(dataset["equations"]), []
    for equation_id in ids:
        entry = dataset["equations"][equation_id]
        bag = Counter(content_words(entry["info"].replace("[EQUATION]", "")))
        if entry["name"]:
            for word in content_words(entry["name"], any_class=True):
                bag[word] += NAME_BOOST
        for symbol, meaning in symbols[equation_id]:
            bag["symbol " + symbol] += 1
            bag.update(content_words(meaning, any_class=True))
        bags.append(bag)
    return ids, bags


def question_bag(question, dataset):
    r"""
    Describe a question by a bag of words for the retrieval.

    Parameters
    ----------
    question : str
        The question; symbols are written as ``$LaTeX$``.
    dataset : dict
        The dataset (the symbols part is needed).

    Returns
    -------
    collections.Counter
        Content words of the question and one feature
        ``"symbol <LaTeX>"`` for every formula of the question that is a
        symbol of the dataset (``$\kappa$`` -> ``"symbol \kappa"``).
    """
    bag = Counter(content_words(question))
    for formula in _MATH.findall(question):
        if formula.strip() in dataset["symbols"]:
            bag["symbol " + formula.strip()] += 1
    return bag


def retrieve(question, dataset, documents=None, limit=N_CONTEXT):
    """
    Find the equation entries that fit a question best.

    Parameters
    ----------
    question : str
        The question of the scientist.
    dataset : dict
        The dataset with the parts "equations" and "symbols".
    documents : tuple, optional
        Result of :func:`equation_documents` (computed if missing).
    limit : int, optional
        Number of entries to return.

    Returns
    -------
    list of tuple
        ``(equation id, score, shared features)`` with the best score
        first. The score is the cosine of the TF-IDF vectors of question
        and entry. If the question names arXiv ids, only equations of
        these papers are searched (a filter on the id, as a search field
        would offer). Entries without a shared word are not returned.
    """
    ids, bags = documents or equation_documents(dataset)
    rows = tfidf_weights(list(bags) + [question_bag(question, dataset)])
    query = rows[-1]
    papers = set(_ARXIV_ID.findall(question))
    ranked = []
    for equation_id, row in zip(ids, rows):
        if papers and equation_id.rsplit("-", 1)[0] not in papers:
            continue
        shared = sorted(set(query) & set(row),
                        key=lambda word: (-query[word] * row[word], word))
        score = sum(query[word] * row[word] for word in shared)
        if score > 0:
            ranked.append((equation_id, round(score, 4), shared[:4]))
    ranked.sort(key=lambda item: (-item[1], ids.index(item[0])))
    return ranked[:limit]


def build_context(dataset, equation_ids):
    """
    Copy the context of a prompt from the dataset.

    Parameters
    ----------
    dataset : dict
        The dataset with the parts "equations" and "symbols".
    equation_ids : list of str
        Ids of the retrieved equations.

    Returns
    -------
    dict
        ``{"equations": ..., "symbols": ...}`` in the layout of the
        dataset: for every equation the fields :data:`CONTEXT_FIELDS`,
        and for every symbol of these equations its meaning in the paper
        and the equations (of the context) that use it.
    """
    equations = {
        equation_id: {field: dataset["equations"][equation_id][field]
                      for field in CONTEXT_FIELDS}
        for equation_id in sorted(
            equation_ids, key=list(dataset["equations"]).index)}
    symbols = {}
    for symbol, entry in dataset["symbols"].items():
        for item in entry["meanings"]:
            used = [equation_id for equation_id in item["equations"]
                    if equation_id in equations]
            if used:
                symbols.setdefault(symbol, []).append({
                    "paper": item["paper"], "meaning": item["meaning"],
                    "equations": used})
    return {"equations": equations, "symbols": symbols}


def build_message(case, context):
    """
    Compose the text that is pasted into the chat.

    Parameters
    ----------
    case : dict
        One entry of :data:`TEST_CASES`.
    context : dict or None
        Result of :func:`build_context`; None for a question without
        context.

    Returns
    -------
    str
        The question alone, or instruction, context (JSON) and question.
    """
    if context is None:
        return case["question"]
    return (f"{INSTRUCTION}\n\nContext:\n"
            f"{json.dumps(context, ensure_ascii=False, indent=1)}\n\n"
            f"Question: {case['question']}")


def prepare_experiments(dataset):
    """
    Run the retrieval for all prompts of the test.

    Parameters
    ----------
    dataset : dict
        The dataset with the parts "equations" and "symbols".

    Returns
    -------
    list of dict
        For every test case: the case itself (``"case"``), the retrieval
        result (``"retrieved"``), the context (``"context"``, None
        without context) and the message for the chat (``"message"``).
    """
    documents = equation_documents(dataset)
    experiments = []
    for case in TEST_CASES:
        retrieved, context = [], None
        if case["context"]:
            retrieved = retrieve(case["question"], dataset, documents)
            context = build_context(
                dataset, [equation_id for equation_id, _, _ in retrieved])
        experiments.append({
            "case": case, "retrieved": retrieved, "context": context,
            "message": build_message(case, context)})
    return experiments


def _field(owner, name, kind, value="", label=""):
    """
    Write one input element of the test sheet.

    Parameters
    ----------
    owner : str
        Card of the element ("P1" ..., or "test" for the header).
    name : str
        Name of the stored value.
    kind : str
        "text", "checkbox" or "radio".
    value : str, optional
        Value of a radio button.
    label : str, optional
        Text shown beside the element.

    Returns
    -------
    str
        HTML of the element inside a label.
    """
    group = f' name="{owner}-{name}"' if kind == "radio" else ""
    return (f'<label><input type="{kind}"{group} value="{html.escape(value)}"'
            f' data-owner="{owner}" data-field="{name}"> '
            f'{html.escape(label)}</label>')


def experiment_card(experiment):
    """
    Write the card of one prompt for the test sheet.

    Parameters
    ----------
    experiment : dict
        One item of :func:`prepare_experiments`.

    Returns
    -------
    str
        HTML with the message to copy, a field for the answer, the
        expected content and fields for the judgement.
    """
    case = experiment["case"]
    key = case["id"]
    found = ", ".join(equation_id for equation_id, _, _
                      in experiment["retrieved"]) or "no context"
    expected = "".join(f"<li>{html.escape(point)}</li>"
                       for point in case["expected"])
    ratings = " ".join(
        _field(key, "rating", "radio", value, value)
        for value in ("right", "partly right", "wrong"))
    return f"""
<div class="card" id="{key}">
<h2>{key}: {html.escape(case['ability'])}</h2>
<p><b>Question:</b> {html.escape(case['question'])}<br>
<b>Context from the dataset:</b> {html.escape(found)}</p>
<p>1. Open a <b>new chat</b>, copy this message and paste it:</p>
<textarea class="message" id="message-{key}" readonly>{
    html.escape(experiment['message'])}</textarea>
<button onclick="copyMessage('{key}')">Copy message</button>
<span id="copied-{key}"></span>
<p>2. Paste the complete answer of the model here:</p>
<textarea class="answer" data-owner="{key}" data-field="answer"></textarea>
<details><summary>3. Judge the answer (open for the expected content)
</summary><ul>{expected}</ul></details>
<p>{ratings}</p>
<p>Comment: <input type="text" data-owner="{key}" data-field="comment"></p>
</div>"""


def build_sheet(dataset=None):
    """
    Create the HTML test sheet.

    Parameters
    ----------
    dataset : dict, optional
        The dataset (loaded from the dataset file if missing).

    Returns
    -------
    list of dict
        The prepared experiments (see :func:`prepare_experiments`).
    """
    experiments = prepare_experiments(dataset or load_dataset())
    header = f"""
<h1>LLM test of the dataset (exam id {config.EXAM_ID})</h1>
<div class="note">
<b>Rules of the task:</b> use {html.escape(PLATFORM)}; switch
<b>Websearch off</b> and <b>DeepResearch off</b>; do everything by hand
(copy, paste, no script or browser automation); one <b>new chat</b> for
every prompt, so that an earlier context cannot help; do not correct or
shorten the answers.
</div>
<p>Model name as shown on the platform:
{_field('test', 'model', 'text')}<br>
Date of the test: {_field('test', 'date', 'text')}<br>
{_field('test', 'websearch_off', 'checkbox', label='Websearch was off')}
{_field('test', 'deepresearch_off', 'checkbox',
        label='DeepResearch was off')}</p>
<div id="bar"><button onclick="download()">Download answers
({ANSWERS_NAME})</button> <span id="progress"></span></div>"""
    script = _SCRIPT % {"exam": config.EXAM_ID, "total": len(experiments),
                        "answers": ANSWERS_NAME}
    page = (f"<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<title>LLM test {config.EXAM_ID}</title>"
            f"<style>{_STYLE}</style></head><body>{header}"
            + "".join(experiment_card(item) for item in experiments)
            + f"<script>{script}</script></body></html>")
    TEST_DIR.mkdir(exist_ok=True)
    SHEET_FILE.write_text(page, encoding="utf-8")
    return experiments


def build_protocol(answers, dataset=None):
    """
    Combine prompts, contexts and answers into the protocol.

    Parameters
    ----------
    answers : dict
        Content of the answers file of the test sheet: ``"test"`` with
        model, date and settings, and one item for every prompt id with
        ``"answer"``, ``"rating"`` and ``"comment"``.
    dataset : dict, optional
        The dataset (loaded from the dataset file if missing).

    Returns
    -------
    protocol : dict
        Content of the protocol file: general data of the test and one
        experiment for every prompt with prompt, context (which parts of
        the dataset and their content) and answer.
    missing : list of str
        Ids of the prompts without an answer.
    """
    test = answers.get("test", {})
    experiments, missing = [], []
    for item in prepare_experiments(dataset or load_dataset()):
        case, given = item["case"], answers.get(item["case"]["id"], {})
        if not given.get("answer", "").strip():
            missing.append(case["id"])
        if item["context"] is None:
            prompt = case["question"]
            context = {"provided": False,
                       "note": "question sent without any context"}
        else:
            prompt = f"{INSTRUCTION} Question: {case['question']}"
            context = {
                "provided": True,
                "source": DATASET_FILE.name,
                "how": ("pasted as JSON text into the message, between "
                        "the instruction and the question"),
                "parts": {
                    "equations": list(item["context"]["equations"]),
                    "equation_fields": list(CONTEXT_FIELDS),
                    "symbols": list(item["context"]["symbols"]),
                    "symbol_fields": ["meaning of the paper"]},
                "selection": [
                    f"{equation_id}: score {score}, shared "
                    f"{', '.join(shared)}"
                    for equation_id, score, shared in item["retrieved"]],
                "content": item["context"]}
        experiments.append({
            "id": case["id"], "tested_ability": case["ability"],
            "prompt": prompt, "context": context,
            "answer": given.get("answer", "").strip(),
            "evaluation": {
                "expected": list(case["expected"]),
                "rating": given.get("rating", ""),
                "comment": given.get("comment", "")}})
    protocol = {
        "exam_id": config.EXAM_ID,
        "platform": PLATFORM,
        "model": test.get("model", ""),
        "date": test.get("date", ""),
        "settings": {
            "websearch_off": bool(test.get("websearch_off")),
            "deepresearch_off": bool(test.get("deepresearch_off")),
            "input": "typed and pasted by hand, one new chat per prompt"},
        "context_selection": (
            f"retrieve(): TF-IDF cosine between the question and every "
            f"equation entry, best {N_CONTEXT} entries; build_context(): "
            f"these entries and the meanings of their symbols, copied "
            f"from the dataset"),
        "experiments": experiments}
    return protocol, missing


def main():
    """Create the test sheet, or write the protocol from an answers file."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) > 1:
        with open(sys.argv[1], encoding="utf-8") as handle:
            answers = json.load(handle)
        protocol, missing = build_protocol(answers)
        if missing:
            print(f"No answer yet for: {', '.join(missing)}. "
                  f"The protocol was not written.")
            return
        with open(PROTOCOL_FILE, "w", encoding="utf-8") as handle:
            json.dump(protocol, handle, ensure_ascii=False, indent=2)
        print(f"Saved: {PROTOCOL_FILE} "
              f"({len(protocol['experiments'])} experiments)")
        return
    for item in build_sheet():
        found = ", ".join(f"{equation_id} ({score})"
                          for equation_id, score, _ in item["retrieved"])
        print(f"{item['case']['id']}: {len(item['message'])} characters; "
              f"context: {found or 'none'}")
    print(f"Saved: {SHEET_FILE}")


if __name__ == "__main__":
    main()
