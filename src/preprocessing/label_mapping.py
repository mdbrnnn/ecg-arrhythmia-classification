"""
Mapping MIT-BIH annotation symbols to AAMI classes.
"""

AAMI_MAP = {
    # Normal beats
    "N": "N",
    "L": "N",
    "R": "N",
    "e": "N",
    "j": "N",

    # Supraventricular ectopic beats
    "A": "S",
    "a": "S",
    "J": "S",
    "S": "S",

    # Ventricular ectopic beats
    "V": "V",
    "E": "V",

    # Fusion beat
    "F": "F",

    # Unknown / Paced
    "/": "Q",
    "f": "Q",
    "Q": "Q"
}


def map_label(symbol):
    """
    Convert MIT-BIH annotation symbol to AAMI class.

    Parameters
    ----------
    symbol : str

    Returns
    -------
    str or None
    """

    return AAMI_MAP.get(symbol, None)