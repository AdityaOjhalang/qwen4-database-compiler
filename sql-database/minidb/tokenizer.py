"""The SQL tokenizer: text in, a flat list of tokens out.

Follows the SQLite 3.49 tokenizer for everything the parser needs:
integer, hex, real and underscored numbers, strings with '' escaping
(which also makes '''x''' work naturally), blob literals x'00ff',
?/:/@/$ parameters, quoted names in "..." [...] `...`, the operators
(|| << >> <= >= <> != == and the rest), -- and /* */ comments. An
unterminated /* comment runs to the end of the text, as in SQLite.
Every bad character or unfinished literal raises SQLError with the
offset and the word it is about; no other exception escapes.

Keywords are not recognised here: every bare word is a 'name' token and
the parser decides which words are keywords, case-insensitively.
"""

from . import SQLError

# Token kinds.
NAME = "name"        # bare word (keyword or identifier, as written)
QNAME = "qname"      # quoted name "a b" / [a b] / `a b`; value is decoded
INT = "int"          # value: int, exact, any size (SQLite decides int/real)
FLOAT = "float"      # value: float; text keeps the original spelling
STRING = "string"    # value: str, '' already decoded to '
BLOB = "blob"        # value: bytes
PARAM = "param"      # value: the raw text (?, ?1, :n, @n, $n, ...)
PUNCT = "punct"      # value: the operator text (+, ||, ;, ... )
EOF = "eof"

_DIGITS = "0123456789"
_HEXDIGITS = "0123456789abcdefABCDEF"
# Two-character operators, longest match first at each start character.
_TWO_CHAR = ("||", "<<", ">>", "<=", ">=", "<>", "!=", "==")
_ONE_CHAR = "+-*/%&|~<>=(),.;"


class Token:
    """One token: kind, decoded value, raw text, and [start, end) offsets."""

    __slots__ = ("kind", "value", "text", "start", "end")

    def __init__(self, kind, value, text, start, end):
        self.kind = kind
        self.value = value
        self.text = text
        self.start = start
        self.end = end

    def __repr__(self):
        return "Token(%s, %r, %d..%d)" % (self.kind, self.value, self.start, self.end)


def _is_id_start(c):
    # SQLite: ascii letters and _, plus any character above 0x7F.
    return (not c.isascii()) or c.isalpha() or c == "_"


def _is_id_char(c):
    return (not c.isascii()) or c.isalnum() or c == "_" or c == "$"


def _is_digit(c):
    return "0" <= c <= "9"


def _is_hexdigit(c):
    return c in _HEXDIGITS


def _alnum_run(sql, i):
    """End of the maximal [alnum/_]+ run starting at i (for error words)."""
    n = len(sql)
    while i < n and (sql[i].isalnum() or sql[i] == "_"):
        i += 1
    return i


def _id_run(sql, i):
    """End of the maximal identifier-character run starting at i: what
    SQLite glues onto a bad number token ("1$a", "1\ufeff")."""
    n = len(sql)
    while i < n and _is_id_char(sql[i]):
        i += 1
    return i


class _Tokenizer:
    def __init__(self, sql):
        self.sql = sql
        self.n = len(sql)
        self.toks = []

    def error(self, message, position, word=None):
        raise SQLError(message, position=position, word=word)

    def add(self, kind, value, start, end, text=None):
        if text is None:
            text = self.sql[start:end]
        self.toks.append(Token(kind, value, text, start, end))

    def tokenize(self):
        sql = self.sql
        n = self.n
        i = 0
        while i < n:
            c = sql[i]
            if c in " \t\r\n\f\ufeff":
                # SQLite skips a byte order mark wherever a token may
                # start; glued to a word or number it is an identifier
                # character instead (see _is_id_char and _number).
                i += 1
                continue
            if c == "-" and sql[i + 1:i + 2] == "-":
                j = sql.find("\n", i)
                i = n if j < 0 else j
                continue
            if c == "/" and sql[i + 1:i + 2] == "*":
                j = sql.find("*/", i + 2)
                # An unterminated comment runs to the end, as in SQLite.
                i = n if j < 0 else j + 2
                continue
            if c == "'":
                i = self._string(i)
                continue
            if c in "xX" and sql[i + 1:i + 2] == "'":
                i = self._blob(i)
                continue
            if _is_digit(c) or (c == "." and _is_digit(sql[i + 1:i + 2])):
                i = self._number(i)
                continue
            if _is_id_start(c):
                i = self._name(i)
                continue
            if c in ":@$":
                i = self._param(i)
                continue
            if c == "?":
                j = i + 1
                while j < n and _is_digit(sql[j]):
                    j += 1
                self.add(PARAM, sql[i:j], i, j)
                i = j
                continue
            if c == "[":
                i = self._bracket(i)
                continue
            if c == '"' or c == "`":
                i = self._quoted(i, c)
                continue
            if c == "!":
                if sql[i + 1:i + 2] == "=":
                    self.add(PUNCT, "!=", i, i + 2)
                    i += 2
                    continue
                self.error("unrecognized token", i, sql[i:_alnum_run(sql, i + 1)])
            two = sql[i:i + 2]
            if two in _TWO_CHAR:
                self.add(PUNCT, two, i, i + 2)
                i += 2
                continue
            if c in "+-*/%&|~<>=(),.;":
                self.add(PUNCT, c, i, i + 1)
                i += 1
                continue
            self.error("unrecognized token", i, c)
        self.toks.append(Token(EOF, None, "", n, n))
        return self.toks

    # -- literals ---------------------------------------------------------

    def _string(self, i):
        sql, n = self.sql, self.n
        parts = []
        j = i + 1
        while j < n:
            if sql[j] == "'":
                if sql[j + 1:j + 2] == "'":
                    parts.append("'")
                    j += 2
                    continue
                break
            parts.append(sql[j])
            j += 1
        if j >= n:
            self.error("unterminated string literal", i, sql[i:n])
        self.add(STRING, "".join(parts), i, j + 1)
        return j + 1

    def _blob(self, i):
        sql, n = self.sql, self.n
        j = i + 2
        digits = []
        while j < n and _is_hexdigit(sql[j]):
            digits.append(sql[j])
            j += 1
        if j >= n or sql[j] != "'":
            # Bad blob: the error word spans x'...' up to the next quote.
            k = sql.find("'", j)
            word = sql[i:n] if k < 0 else sql[i:k + 1]
            self.error("unrecognized token", i, word)
        content = "".join(digits)
        if len(content) % 2:
            self.error("unrecognized token", i, sql[i:j + 1])
        self.add(BLOB, bytes.fromhex(content), i, j + 1)
        return j + 1

    def _number(self, i):
        sql, n = self.sql, self.n
        start = i
        if sql[i] == "0" and sql[i + 1:i + 2] in ("x", "X"):
            j = i + 2
            digits = []
            while j < n:
                c = sql[j]
                if _is_hexdigit(c):
                    digits.append(c)
                    j += 1
                elif c == "_" and digits and j + 1 < n and _is_hexdigit(sql[j + 1]):
                    j += 1
                else:
                    break
            if not digits or (j < n and _is_id_char(sql[j])):
                self.error("unrecognized token", start,
                           sql[start:_id_run(sql, j)])
            # SQLite reads a hex literal as a signed 64-bit integer: the
            # value must fit in 64 bits (else "hex literal too big") and
            # is then taken as two's complement, so 0xFFFFFFFFFFFFFFFF
            # is -1 and 0x8000000000000000 is -9223372036854775808.
            value = int("".join(digits), 16)
            if value >= 1 << 64:
                self.error("hex literal too big", start, sql[start:j])
            if value >= 1 << 63:
                value -= 1 << 64
            self.add(INT, value, start, j)
            return j
        is_float = False
        j = i
        while j < n:
            c = sql[j]
            if _is_digit(c):
                j += 1
            elif c == "_" and j + 1 < n and _is_digit(sql[j + 1]):
                j += 1
            else:
                break
        if j < n and sql[j] == ".":
            is_float = True
            j += 1
            while j < n:
                c = sql[j]
                if _is_digit(c):
                    j += 1
                elif c == "_" and j + 1 < n and _is_digit(sql[j + 1]):
                    j += 1
                else:
                    break
        if j < n and sql[j] in "eE":
            k = j + 1
            if k < n and sql[k] in "+-":
                k += 1
            if k < n and _is_digit(sql[k]):
                is_float = True
                j = k
                while j < n:
                    c = sql[j]
                    if _is_digit(c):
                        j += 1
                    elif c == "_" and j + 1 < n and _is_digit(sql[j + 1]):
                        j += 1
                    else:
                        break
            else:
                # "1e", "1e+", "1ex": the whole run is one bad token.
                self.error("unrecognized token", start, sql[start:_alnum_run(sql, j + 1)])
        if j < n and _is_id_char(sql[j]):
            self.error("unrecognized token", start,
                       sql[start:_id_run(sql, j)])
        text = sql[start:j]
        clean = text.replace("_", "")
        if is_float:
            self.add(FLOAT, float(clean), start, j, text=text)
        else:
            self.add(INT, int(clean), start, j, text=text)
        return j

    # -- names and parameters ----------------------------------------------

    def _name(self, i):
        sql, n = self.sql, self.n
        j = i + 1
        while j < n and _is_id_char(sql[j]):
            j += 1
        self.add(NAME, sql[i:j], i, j)
        return j

    def _param(self, i):
        sql, n = self.sql, self.n
        j = i + 1
        while j < n and (sql[j].isascii() and (sql[j].isalnum() or sql[j] == "_")):
            j += 1
        if j == i + 1:
            self.error("unrecognized token", i, sql[i:i + 1])
        self.add(PARAM, sql[i:j], i, j)
        return j

    def _bracket(self, i):
        sql, n = self.sql, self.n
        j = sql.find("]", i + 1)
        if j < 0:
            self.error("unterminated quoted name", i, sql[i:n])
        self.add(QNAME, sql[i + 1:j], i, j + 1)
        return j + 1

    def _quoted(self, i, quote):
        sql, n = self.sql, self.n
        parts = []
        j = i + 1
        while j < n:
            if sql[j] == quote:
                if sql[j + 1:j + 2] == quote:
                    parts.append(quote)
                    j += 2
                    continue
                break
            parts.append(sql[j])
            j += 1
        if j >= n:
            self.error("unterminated quoted name", i, sql[i:n])
        self.add(QNAME, "".join(parts), i, j + 1)
        return j + 1


def tokenize(sql):
    """Split SQL text into a list of Token, ending with one EOF token.

    Raises SQLError (with position and word) for any bad text; no other
    exception escapes.
    """
    if not isinstance(sql, str):
        raise SQLError("SQL text must be a string, not "
                       + type(sql).__name__)
    try:
        return _Tokenizer(sql).tokenize()
    except SQLError:
        raise
    except RecursionError:
        raise SQLError("the text is too long to tokenize")
    except Exception as exc:  # the contract: only SQLError ever escapes
        raise SQLError("tokenizer failure: %s: %s" % (type(exc).__name__, exc))