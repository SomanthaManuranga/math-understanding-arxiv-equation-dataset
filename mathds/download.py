"""
Polite downloader for the selected arXiv papers.

Why HTML and not LaTeX source?
------------------------------
arXiv's robots.txt forbids automated access to the LaTeX source
endpoints (``/e-print``, ``/src``) but allows ``/html`` and ``/pdf``.
arXiv's HTML pages are generated from the LaTeX source by LaTeXML and
keep the original LaTeX of every formula in the ``alttext`` attribute of
the ``<math>`` element. Display (centred) formulas carry
``display="block"``, inline formulas ``display="inline"``. The HTML page
therefore gives us exactly what the dataset needs (equations in LaTeX
and the surrounding text) without breaking any arXiv rule.
If no HTML version exists, the paper is replaced by the next random
reserve paper (rule R1, ``config.REQUIRE_HTML``). With
``REQUIRE_HTML = False`` the PDF (also allowed) is stored as fallback.

Politeness rules implemented here
---------------------------------
* every URL is checked against robots.txt before it is requested,
* at least ``max(Crawl-delay, MIN_REQUEST_DELAY)`` seconds between ALL
  requests (15 s for arXiv),
* identifying User-Agent, limited retries with growing back-off,
* every paper is downloaded only once (local cache in ``data/raw``).

Run ``python -m mathds.download`` from the project root.
"""

import json
import re
import time
import urllib.error
import urllib.request
import urllib.robotparser
from datetime import datetime, timezone

from mathds import config
from mathds import selection

# A LaTeXML display equation block. LaTeXML wraps EVERY displayed math
# environment (equation, equation*, \[..\], $$..$$, align, eqnarray,
# gather, multline, ...) in <table class="ltx_equation ..."> or
# <table class="ltx_equationgroup ...">. Note: counting
# <math display="block"> is NOT sufficient, because the cells of
# align/eqnarray blocks are marked display="inline" by LaTeXML
# (found by manual inspection of 1210.7801 and 1306.6431).
DISPLAY_MATH_PATTERN = re.compile(
    r'<table\b[^>]*\bclass="ltx_equation(?:group)?\b')

# Marker that the response is a real LaTeXML paper page and not an
# error page ("HTML is not available for this paper", ...).
LATEXML_MARKER = "ltx_document"


class PoliteClient:
    """
    Minimal HTTP client that respects robots.txt and a crawl delay.

    Parameters
    ----------
    base_url : str
        Site root, e.g. ``"https://arxiv.org"``.
    user_agent : str
        User-Agent header sent with every request.
    min_delay : float
        Lower bound for the pause between requests in seconds.
    timeout : float
        Socket timeout per request in seconds.
    max_attempts : int
        Attempts per URL for temporary errors.

    Attributes
    ----------
    delay : float
        Effective pause between requests (max of robots Crawl-delay and
        ``min_delay``).
    n_requests : int
        Number of HTTP requests sent so far (including robots.txt).
    """

    def __init__(self, base_url, user_agent, min_delay, timeout, max_attempts):
        """Store the settings and read robots.txt (see the class docstring)."""
        self.base_url = base_url.rstrip("/")
        self.user_agent = user_agent
        self.timeout = timeout
        self.max_attempts = max_attempts
        self.n_requests = 0
        self._last_request = None  # time.monotonic() of the last request
        # robots.txt is read once; this request also counts for the delay.
        self.robots = urllib.robotparser.RobotFileParser(
            self.base_url + "/robots.txt")
        self._wait()
        self.robots.read()
        self._last_request = time.monotonic()
        self.n_requests += 1
        crawl_delay = self.robots.crawl_delay(user_agent) or 0
        self.delay = max(float(crawl_delay), float(min_delay))

    def _wait(self):
        """Sleep until the crawl delay since the last request has passed."""
        if self._last_request is None:
            return
        delay = getattr(self, "delay", 0)
        remaining = delay - (time.monotonic() - self._last_request)
        if remaining > 0:
            time.sleep(remaining)

    def allowed(self, url):
        """
        Check a URL against robots.txt.

        Parameters
        ----------
        url : str
            Absolute URL.

        Returns
        -------
        bool
            True if the user agent may fetch the URL.
        """
        return self.robots.can_fetch(self.user_agent, url)

    def get(self, url):
        """
        Fetch a URL politely.

        Temporary failures (HTTP 429/5xx, network errors) are retried
        with an increasing pause; permanent ones (e.g. 404) are returned.

        Parameters
        ----------
        url : str
            Absolute URL; must be allowed by robots.txt.

        Returns
        -------
        status : int
            HTTP status code, or 0 if no response was received at all.
        body : bytes
            Response body (empty on failure).
        final_url : str
            URL after redirects.

        Raises
        ------
        PermissionError
            If robots.txt disallows the URL (we never fetch it).
        """
        if not self.allowed(url):
            raise PermissionError(f"robots.txt disallows {url}")
        request = urllib.request.Request(
            url, headers={"User-Agent": self.user_agent})
        status, body, final_url = 0, b"", url
        for attempt in range(1, self.max_attempts + 1):
            self._wait()
            self.n_requests += 1
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    return resp.status, resp.read(), resp.geturl()
            except urllib.error.HTTPError as err:
                status, body, final_url = err.code, b"", url
                if err.code not in (429, 500, 502, 503, 504):
                    return status, body, final_url  # permanent error
            except (urllib.error.URLError, TimeoutError, OSError):
                status = 0  # network problem: retry
            finally:
                self._last_request = time.monotonic()
            # back-off: extra 30 s, 60 s, ... on top of the normal delay
            time.sleep(30 * attempt)
        return status, body, final_url


def count_display_math(html_text):
    """
    Count LaTeXML display equation blocks in an arXiv HTML page.

    This is only a quick check whether a paper contains centred
    equations at all; the real equation extraction happens later.

    Parameters
    ----------
    html_text : str
        HTML source of the paper page.

    Returns
    -------
    int
        Number of ``ltx_equation`` / ``ltx_equationgroup`` tables, i.e.
        displayed (centred) equation blocks.
    """
    return len(DISPLAY_MATH_PATTERN.findall(html_text))


def fetch_paper(client, arxiv_id, pdf_fallback=config.PDF_FALLBACK):
    """
    Get one paper as HTML (preferred) or PDF (fallback), using the cache.

    Parameters
    ----------
    client : PoliteClient
        HTTP client for arXiv.
    arxiv_id : str
        arXiv identifier, e.g. ``"1408.6981"``.
    pdf_fallback : bool, optional
        If True, download the PDF when no HTML version exists. By default
        ``config.PDF_FALLBACK``.

    Returns
    -------
    dict
        Log entry with ``source`` ("html", "pdf", "no_html" or "failed"),
        the URLs, HTTP status codes, file size and the number of display
        equation blocks (HTML only, else ``None``).
    """
    html_path = config.HTML_DIR / f"{arxiv_id}.html"
    pdf_path = config.PDF_DIR / f"{arxiv_id}.pdf"
    entry = {"id": arxiv_id,
             "time_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}

    # --- 1. HTML (from cache or arXiv) --------------------------------
    if html_path.exists():
        html_text = html_path.read_text(encoding="utf-8")
        entry.update(source="html", cached=True, file=html_path.name)
    else:
        url = f"{config.ARXIV_BASE}/html/{arxiv_id}"
        status, body, final_url = client.get(url)
        html_text = body.decode("utf-8", errors="replace")
        entry.update(html_url=final_url, html_status=status)
        if status == 200 and LATEXML_MARKER in html_text:
            html_path.parent.mkdir(parents=True, exist_ok=True)
            html_path.write_text(html_text, encoding="utf-8")
            entry.update(source="html", cached=False, file=html_path.name)
        else:
            html_text = None  # no usable HTML version

    if html_text is not None:
        entry["bytes"] = len(html_text.encode("utf-8"))
        entry["n_display_math"] = count_display_math(html_text)
        return entry

    # --- 2. No usable HTML ------------------------------------------------
    if not pdf_fallback:
        # 404 = arXiv has no HTML version (permanent). Any other status
        # (0 = network error, 5xx) is a temporary failure.
        source = "no_html" if entry.get("html_status") == 404 else "failed"
        entry.update(source=source, n_display_math=None)
        return entry

    # --- 3. PDF fallback -------------------------------------------------
    if pdf_path.exists():
        entry.update(source="pdf", cached=True, file=pdf_path.name,
                     bytes=pdf_path.stat().st_size, n_display_math=None)
        return entry
    url = f"{config.ARXIV_BASE}/pdf/{arxiv_id}"
    status, body, final_url = client.get(url)
    entry.update(pdf_url=final_url, pdf_status=status)
    if status == 200 and body.startswith(b"%PDF"):
        pdf_path.parent.mkdir(parents=True, exist_ok=True)
        pdf_path.write_bytes(body)
        entry.update(source="pdf", cached=False, file=pdf_path.name,
                     bytes=len(body), n_display_math=None)
    else:
        entry.update(source="failed", n_display_math=None)
    return entry


def is_temporary_failure(entry):
    """
    Decide whether a failed download should simply be retried.

    Parameters
    ----------
    entry : dict
        Log entry from :func:`fetch_paper`.

    Returns
    -------
    bool
        True if the paper failed, but not with a permanent "not found"
        (HTTP 404/410) answer for the last URL that was tried.
    """
    if entry["source"] != "failed":
        return False
    last_status = entry.get("pdf_status", entry.get("html_status"))
    return last_status not in (404, 410)


def replacement_reason(entry):
    """
    Apply the paper replacement rules to one log entry.

    Rules (each one leads to replacement by the next random reserve paper):

    * no display equation in the paper (rule from the task description),
    * the paper cannot be obtained at all, e.g. withdrawn (HTTP 404),
    * rule R1 (``config.REQUIRE_HTML``): arXiv has no HTML version.

    Parameters
    ----------
    entry : dict
        Log entry from :func:`fetch_paper`.

    Returns
    -------
    str or None
        Short reason for the replacement, or None if the paper is kept.
    """
    source = entry["source"]
    if source == "html" and entry["n_display_math"] == 0:
        return "no display equations in arXiv HTML"
    if source == "failed":
        return (f"not obtainable (HTML {entry.get('html_status')}, "
                f"PDF {entry.get('pdf_status')}), e.g. withdrawn")
    if source in ("pdf", "no_html") and config.REQUIRE_HTML:
        return "rule R1: no arXiv HTML version (HTML 404)"
    return None


def load_log():
    """
    Load the download log (paper ID -> log entry).

    Returns
    -------
    dict
        Existing log, or an empty dict if none exists yet.
    """
    if config.DOWNLOAD_LOG_FILE.exists():
        with open(config.DOWNLOAD_LOG_FILE, encoding="utf-8") as handle:
            return json.load(handle)
    return {}


def save_log(log):
    """
    Save the download log as pretty-printed JSON.

    Parameters
    ----------
    log : dict
        Paper ID -> log entry.
    """
    config.DOWNLOAD_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(config.DOWNLOAD_LOG_FILE, "w", encoding="utf-8") as handle:
        json.dump(log, handle, indent=2)


def download_selection():
    """
    Download all selected papers and replace papers without equations.

    The loop walks over the 50 positions of the selection. If a paper's
    HTML has no display formula, it is replaced by the next reserve paper
    (logged in the selection file) and the same position is processed
    again. Progress is saved after every paper, so the script can be
    stopped and restarted at any time without repeating downloads.

    Returns
    -------
    dict
        The final download log for the selected papers.
    """
    record = selection.load_record()
    log = load_log()
    client = PoliteClient(config.ARXIV_BASE, config.USER_AGENT,
                          config.MIN_REQUEST_DELAY, config.REQUEST_TIMEOUT,
                          config.MAX_ATTEMPTS)
    print(f"robots.txt read, delay between requests: {client.delay:.0f} s")

    pos = 0
    while pos < len(record["selected"]):
        arxiv_id = record["selected"][pos]
        # Re-use a finished log entry instead of contacting arXiv again.
        entry = log.get(arxiv_id)
        if entry is not None and is_temporary_failure(entry):
            entry = None  # forget the failed attempt and try again
        if entry is None:
            entry = fetch_paper(client, arxiv_id)
            log[arxiv_id] = entry
            save_log(log)
        elif entry["source"] == "html":
            # Recount from the cached file, so a corrected counting rule
            # is applied without any new request.
            html_text = (config.HTML_DIR / entry["file"]).read_text(
                encoding="utf-8")
            entry["n_display_math"] = count_display_math(html_text)
            save_log(log)
        print(f"[{pos + 1:2d}/{len(record['selected'])}] {arxiv_id}: "
              f"{entry['source']}, display equations = "
              f"{entry['n_display_math']}")

        if is_temporary_failure(entry):
            # Never replace a paper because of a short network/server
            # problem: that would make the selection depend on luck.
            raise RuntimeError(
                f"Temporary download failure for {arxiv_id} "
                f"({entry.get('html_status')}). Progress is saved; "
                "please run the script again later.")

        reason = replacement_reason(entry)
        if reason:
            new_id = selection.replace_paper(record, arxiv_id, reason)
            selection.save_record(record)
            print(f"      replaced by {new_id} ({reason})")
            continue  # process the replacement at the same position
        pos += 1

    print(f"Done. HTTP requests sent: {client.n_requests}")
    return {pid: log[pid] for pid in record["selected"]}


if __name__ == "__main__":
    download_selection()
