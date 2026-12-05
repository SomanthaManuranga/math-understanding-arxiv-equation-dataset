"""
Audit trail for dataset entries.

The task requires an ``"audit-trail"`` dictionary for every dataset entry:
the keys are the names of the methods that extracted information, the
values are short, meaningful outputs of these methods.

Design decisions
----------------
* JSON objects cannot contain the same key twice, but a method is often
  called several times for one entry (e.g. one call per symbol). The value
  is therefore always a **list of short strings**, one per call.
* Methods are passed as function objects, not as free text. The key is
  taken from ``function.__name__``, so every key is guaranteed to be the
  name of a function that really exists in the code.
* Messages are cut to a fixed maximum length to keep the trail short.
"""

#: Maximum length of one audit message in characters.
MAX_MESSAGE_LENGTH = 220


def shorten(text, limit=MAX_MESSAGE_LENGTH):
    """
    Collapse whitespace and cut a text to a maximum length.

    Parameters
    ----------
    text : str
        Any text.
    limit : int, optional
        Maximum number of characters, by default ``MAX_MESSAGE_LENGTH``.

    Returns
    -------
    str
        Single-line text; if it was cut, it ends with ``" ..."``.
    """
    text = " ".join(str(text).split())
    if len(text) > limit:
        text = text[:limit - 4].rstrip() + " ..."
    return text


class AuditTrail:
    """
    Ordered record of which method extracted which information.

    Examples
    --------
    >>> def extract_eq(): pass
    >>> trail = AuditTrail()
    >>> trail.add(extract_eq, "Found equation a+phi=0")
    >>> trail.to_dict()
    {'extract_eq': ['Found equation a+phi=0']}
    """

    def __init__(self):
        """Create an empty trail."""
        # dicts keep insertion order -> the trail reads in pipeline order
        self._entries = {}

    def add(self, method, message):
        """
        Record one short output of an extraction method.

        Parameters
        ----------
        method : callable or str
            The function that produced the information (preferred), or
            its name.
        message : str
            Short description of what the method found or decided.
        """
        name = method if isinstance(method, str) else method.__name__
        self._entries.setdefault(name, []).append(shorten(message))

    def extend(self, other):
        """
        Append all records of another trail to this one.

        Parameters
        ----------
        other : AuditTrail
            Trail whose records are copied (in order).
        """
        for name, messages in other._entries.items():
            self._entries.setdefault(name, []).extend(messages)

    def to_dict(self):
        """
        Return the trail as a JSON-serialisable dictionary.

        Returns
        -------
        dict
            Method name -> list of short messages.
        """
        return {name: list(messages)
                for name, messages in self._entries.items()}
