"""
Central configuration for the Math Understanding project.

All constants that the project description fixes (exam ID, seed rule,
number of papers, equation cap) live here, so that every module uses the
same values and they are easy to find for a reviewer.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Values fixed by the project description
# ---------------------------------------------------------------------------

#: Exam ID of the student. Used for the seed and for output file names.
EXAM_ID = 18

#: Random seed rule from the task description: "exam id times 10".
RANDOM_SEED = EXAM_ID * 10

#: Number of papers that must end up in the dataset.
N_PAPERS = 50

#: Maximum number of display equations kept per paper.
MAX_EQUATIONS_PER_PAPER = 25

# ---------------------------------------------------------------------------
# Paths (all relative to the project root, so the code runs on any PC,
# including the DC 1.07 lab computers)
# ---------------------------------------------------------------------------

#: Project root = the folder that contains the ``mathds`` package.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: Curated list of candidate arXiv IDs supplied with the task (Moodle).
PAPERS_FILE = PROJECT_ROOT / "papers.txt"

#: Folder for intermediate data (selection record, downloads, ...).
DATA_DIR = PROJECT_ROOT / "data"

#: Folder for the final deliverables (dataset, relations, test protocol).
OUTPUT_DIR = PROJECT_ROOT / "output"

#: JSON file that records the paper selection and all later replacements.
SELECTION_FILE = DATA_DIR / f"selection_{EXAM_ID}.json"

#: Number of reserve papers stored after the 50 primary picks. Reserve
#: papers replace primary papers that turn out to have no equations (or
#: cannot be processed). 200 is far more than will ever be needed.
N_RESERVE = 200

# ---------------------------------------------------------------------------
# arXiv access (see https://arxiv.org/robots.txt)
# ---------------------------------------------------------------------------
# robots.txt (checked 2026-12-01) for "User-agent: *":
#   Crawl-delay: 15, Allow: /abs /pdf /html, Disallow: /e-print /src ...
# Therefore we only use /html (main source) and /pdf (fallback), never the
# LaTeX source endpoints, and wait at least 15 s between ALL requests.

#: Base URL of arXiv.
ARXIV_BASE = "https://arxiv.org"

#: Minimum pause between two requests in seconds. The downloader uses the
#: larger of this value and the Crawl-delay announced in robots.txt.
MIN_REQUEST_DELAY = 15.0

#: Identifying user agent (no personal data).
USER_AGENT = "mathds-student-project/0.1 (university NLP course prototype)"

#: Network timeout per request in seconds.
REQUEST_TIMEOUT = 60

#: Number of attempts per URL for temporary errors (HTTP 5xx, timeouts).
MAX_ATTEMPTS = 3

#: Deterministic selection rule R1: a paper is only used if arXiv offers
#: an HTML version of it. Reason: robots.txt forbids automated access to
#: the LaTeX source, and the HTML version is the only allowed source that
#: contains the authors' ORIGINAL LaTeX of every equation. Converting a
#: PDF back to LaTeX (OCR) would add recognition errors to the dataset.
#: Papers without HTML are replaced by the next random reserve paper.
REQUIRE_HTML = True

#: Download the PDF when no HTML exists. Only useful if REQUIRE_HTML is
#: False (otherwise the PDF would never be used and the request is wasted).
PDF_FALLBACK = not REQUIRE_HTML

#: Local cache folders: each paper is downloaded at most once.
HTML_DIR = DATA_DIR / "raw" / "html"
PDF_DIR = DATA_DIR / "raw" / "pdf"

#: Log of all downloads (URL, status, size, time, equation count).
DOWNLOAD_LOG_FILE = DATA_DIR / f"download_log_{EXAM_ID}.json"
