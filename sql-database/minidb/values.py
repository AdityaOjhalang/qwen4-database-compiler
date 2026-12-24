"""The SQLite value model: the five storage classes and every conversion
between them, probed against SQLite 3.49.

A value is one of: None (NULL), int (INTEGER, any int64 value), float
(REAL), str (TEXT) or bytes (BLOB). This module holds the rules the
evaluator (expr.py) needs, each one matched to what SQLite 3.49 does:

- numerify: text and blob to number. The text is scanned for a numeric
  prefix: spaces, one sign, digits. When the digits are followed by
  nothing that continues a float (a dot, or an exponent with digits),
  the result is an INTEGER when the digits fit in int64 and a REAL when
  they do not; a dot or a real exponent makes it a REAL; no digits at
  all is the INTEGER 0. Trailing garbage is fine ('12abc' is 12).
- to_int64: any value to a signed 64-bit integer for the bitwise
  operators and %: numerify first, then a real truncates toward zero
  and saturates at INT64_MAX / INT64_MIN.
- float_to_text: a REAL to text is '%.15g' with a '.0' inserted when
  the mantissa has no dot, 'Inf'/'-Inf' for the infinities, '0.0' for
  zero (SQLite never renders -0.0).
- truth3: the three-valued truth of a value for WHERE, AND, OR, CASE,
  NOT and IS TRUE: NULL stays NULL, a number is true when non-zero,
  text and blob go through numerify first.
- compare: the type order NULL < numbers < text < blob, numbers
  compared exactly (an int64 next to a real compares as the exact
  Python int/float comparison, not via the double), text by bytes
  under the collation (BINARY, NOCASE folding ASCII letters only,
  RTRIM ignoring trailing spaces), blobs by bytes.
- The integer arithmetic rules: exact int64 arithmetic, overflow
  turning the result into a REAL, division and % truncating toward
  zero with the remainder taking the sign of the dividend, x/0, x%0
  and any NaN result being NULL.

Every function here is pure; the evaluator wraps the calls that can
fail (abs of INT64_MIN, an unknown collation) with its own errors.
"""

import math

# The int64 bounds. Every INTEGER value of SQLite is inside them.
INT64_MIN = -(2 ** 63)
INT64_MAX = 2 ** 63 - 1

# The characters SQLite counts as space when scanning text for a number:
# 0x09..0x0D and 0x20 and nothing else (a non-breaking space is not one).
_WS = "\t\n\v\f\r "

# Storage-class ranks for the comparison type order: numbers, text, blob.
_RANK_NUM = 0
_RANK_TEXT = 1
_RANK_BLOB = 2

# The collations this layer knows; anything else is an error.
COLLATIONS = frozenset(("binary", "nocase", "rtrim"))

# NOCASE folds the ASCII letters and nothing else (probed: 'Ä' = 'ä'
# under NOCASE is 0), so folding is a per-character map A-Z to a-z.
_NOCASE_FOLD = {ord(c): ord(c.lower()) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"}


def rank(v):
    """The storage-class rank of a non-NULL value: 0 number, 1 text,
    2 blob. SQLite's type order for comparisons is numbers < text <
    blob."""
    if isinstance(v, str):
        return _RANK_TEXT
    if isinstance(v, (bytes, bytearray)):
        return _RANK_BLOB
    return _RANK_NUM


def fits_int64(v):
    return INT64_MIN <= v <= INT64_MAX


def numerify_scan(s, i=0):
    """Scan the numeric prefix of the string s from index i.

    Returns (value, end): value is an int when the prefix is plain
    digits that fit in int64 ('12', '  -5', '00012'), a float when the
    prefix has a dot or a real exponent ('1.5', '.5', '5.', '1e3',
    '1e400' -> inf) or the digits do not fit in int64, and the int 0
    when there is no numeric prefix at all ('abc', '', '.', '+-12').
    end is the index just past the scanned prefix, so a caller can see
    whether trailing text was left ('12abc' scans 12 and stops at 2).

    The grammar, probed against SQLite: leading spaces, one optional
    sign, then digits; after the digits a '.' (with or without further
    digits) or an exponent ('e'/'E', optional sign, at least one digit)
    turns the whole prefix into a float, anything else leaves it an
    integer. Without leading digits only '.5'-style prefixes count.
    """
    n = len(s)
    j = i
    while j < n and s[j] in _WS:
        j += 1
    start = j
    if j < n and (s[j] == "+" or s[j] == "-"):
        j += 1
    digits_at = j
    while j < n and "0" <= s[j] <= "9":
        j += 1
    has_digits = j > digits_at
    is_float = False
    if has_digits:
        if j < n and s[j] == ".":
            j += 1
            while j < n and "0" <= s[j] <= "9":
                j += 1
            is_float = True
    elif j < n and s[j] == ".":
        # No digits before the dot: '.5' and '+.5' are floats, '.' and
        # '.e5' and '+' are not.
        k = j + 1
        while k < n and "0" <= s[k] <= "9":
            k += 1
        if k > j + 1:
            is_float = True
            j = k
    # An exponent may follow the digits or the fraction ('1e3', '1.5e3',
    # '12.9e3' is 12900.0, '.5e3' is 500.0, as C's strtod reads them);
    # an 'e' with no digits after it (and optional sign) is not one.
    if is_float or has_digits:
        if j < n and (s[j] == "e" or s[j] == "E"):
            k = j + 1
            if k < n and (s[k] == "+" or s[k] == "-"):
                k += 1
            if k < n and "0" <= s[k] <= "9":
                while k < n and "0" <= s[k] <= "9":
                    k += 1
                is_float = True
                j = k
    if not is_float and not has_digits:
        return 0, i
    if is_float:
        return float(s[start:j]), j
    value = int(s[start:j])
    if fits_int64(value):
        return value, j
    return float(value), j


def numerify(v):
    """A value to a number for the arithmetic operators: int and float
    stay, text and blob go through numerify_scan (a blob is scanned as
    its raw bytes, probed: x'3132' is 12 and x'41' is 0). Never None
    (the caller checks for NULL first)."""
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        return v
    if isinstance(v, (bytes, bytearray)):
        v = bytes(v).decode("latin-1")
    value, _end = numerify_scan(v)
    return value


def prefix_int(s):
    """Text parsed with INTEGER affinity: spaces, one sign, digits -
    the first non-digit stops it ('1e3' is 1, '12.9e3' is 12, ' + 12'
    is 0), and the value saturates at the int64 bounds ('999...' is
    INT64_MAX). This is the conversion the bitwise operators, the
    shifts, ~ and % use for text and blob (probed: '1e3' & 1 is 1, so
    the exponent stops the digit scan - this is NOT numerify)."""
    n = len(s)
    j = 0
    while j < n and s[j] in _WS:
        j += 1
    start = j
    if j < n and (s[j] == "+" or s[j] == "-"):
        j += 1
    digits_at = j
    while j < n and "0" <= s[j] <= "9":
        j += 1
    if j == digits_at:
        return 0
    value = int(s[start:j])
    if value > INT64_MAX:
        return INT64_MAX
    if value < INT64_MIN:
        return INT64_MIN
    return value


def to_int64(v):
    """A value to a signed 64-bit integer, for the bitwise operators,
    the shifts, ~ and %: text and blob go through prefix_int (probed:
    '1e3' & 1 is 1, ~'1e3' is -2, x'316533' & 1 is 1), a real
    truncates toward zero and saturates at INT64_MAX / INT64_MIN
    (probed: 1e300 & 1 is 1, -1e300 & 1 is 0, 3.9 & 1 is 1)."""
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        if v != v:            # NaN cannot reach here; be safe anyway
            return 0
        if v == math.inf:
            return INT64_MAX
        if v == -math.inf:
            return INT64_MIN
        t = int(v)            # truncates toward zero
        if t > INT64_MAX:
            return INT64_MAX
        if t < INT64_MIN:
            return INT64_MIN
        return t
    if isinstance(v, (bytes, bytearray)):
        v = bytes(v).decode("latin-1")
    return prefix_int(v)


def int_text(v):
    """An INTEGER to text: the exact decimal, any int64 value."""
    return str(v)


def float_to_text(r):
    """A REAL to text, exactly as SQLite renders it (probed): 15
    significant digits in %g style, with '.0' inserted when the
    mantissa has no dot ('1.0e+16', '1000000.0', '2.0'), 'Inf' and
    '-Inf' for the infinities, and '0.0' for zero (SQLite never shows
    -0.0)."""
    if r != r:
        return "NULL"          # a NaN can never be a value; be safe
    if r == math.inf:
        return "Inf"
    if r == -math.inf:
        return "-Inf"
    if r == 0.0:
        return "0.0"
    s = "%.15g" % r
    if "e" in s:
        mant, exp = s.split("e", 1)
        if "." not in mant:
            mant += ".0"
        s = mant + "e" + exp
    elif "." not in s:
        s += ".0"
    return s


def value_text(v):
    """Any non-NULL value to the text SQLite's || and CAST(... AS
    TEXT) and length() use for it."""
    if isinstance(v, str):
        return v
    if isinstance(v, int):
        return int_text(v)
    if isinstance(v, float):
        return float_to_text(v)
    # A blob becomes text holding its raw bytes; undecodable bytes come
    # back through surrogateescape so re-encoding gives them unchanged.
    return bytes(v).decode("utf-8", "surrogateescape")


def truth3(v):
    """The three-valued truth of a value: None for NULL, else True or
    False. A number is true when non-zero; text and blob go through
    numerify first (probed: '2abc' is true, '0.0' and x'01' and '' are
    false, x'31' is true)."""
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return bool(v != 0)
    return bool(numerify(v) != 0)


def _cmp_ranked(ra, rb):
    if ra < rb:
        return -1
    if ra > rb:
        return 1
    return 0


def compare(a, b, collation="binary"):
    """Compare two non-NULL values; -1, 0 or 1. The type order decides
    first (numbers < text < blob); two numbers compare exactly (Python
    compares int with float exactly, which is what SQLite does: probed,
    9223372036854775807 = 9.223372036854776e18 is 0); two texts
    compare under the collation; two blobs by bytes."""
    ra = rank(a)
    rb = rank(b)
    if ra != rb:
        return _cmp_ranked(ra, rb)
    if ra == _RANK_NUM:
        if a < b:
            return -1
        if a > b:
            return 1
        return 0
    if ra == _RANK_TEXT:
        if collation == "nocase":
            a = a.translate(_NOCASE_FOLD)
            b = b.translate(_NOCASE_FOLD)
        elif collation == "rtrim":
            a = a.rstrip(" ")
            b = b.rstrip(" ")
    if a < b:
        return -1
    if a > b:
        return 1
    return 0


def check_collation(name):
    """The collation name of a COLLATE node, lower-cased; raises
    ValueError for a name SQLite does not know."""
    low = name.lower()
    if low not in COLLATIONS:
        raise ValueError(name)
    return low


def wrap64(x):
    """An integer wrapped to the signed 64-bit range, as C does for
    the << operator (probed: 1 << 63 is INT64_MIN, INT64_MIN << 1 is 0,
    9223372036854775807 << 1 is -2)."""
    x &= (2 ** 64) - 1
    if x >= 2 ** 63:
        x -= 2 ** 64
    return x


def trunc_div(a, b):
    """Integer division truncating toward zero (C semantics: -5 / 2 is
    -2, 5 / -2 is -2)."""
    q = abs(a) // abs(b)
    if (a < 0) != (b < 0):
        return -q
    return q


def trunc_mod(a, b):
    """Integer remainder taking the sign of the dividend (C semantics:
    -5 % 2 is -1, 5 % -2 is 1). b must not be 0; b == -1 gives 0."""
    if b == -1:
        return 0
    return a - trunc_div(a, b) * b