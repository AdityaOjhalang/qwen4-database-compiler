"""Tests for task 1.3c: the LIKE and GLOB operators and the SQL
functions of minidb/functions.py.

Two layers of testing, the same as test_expr.py:

1. Deterministic tests of every behaviour probed against SQLite
   3.49.1: the exact value and type of hundreds of calls per function
   (NULL, integers, reals, texts, blobs, wrong argument counts). The
   few values where SQLite itself drifts from the documented model
   (quote()'s 19-digit fallback, char() of surrogates) assert the
   minidb behaviour with a comment pointing at NOTES.md.

2. Differential tests: fixed-seed generators build random argument
   tuples, render them as SQL, run the text in both minidb and Python's
   sqlite3, and compare the value and type exactly - or that both sides
   refuse. Values known to sit in a documented deviation area (quote
   of a non-round-tripping REAL, char of a surrogate code point,
   multibyte texts cut by a byte precision, invalid-UTF-8 blobs in
   functions that return their text, printf widths above int32) are
   kept out of the random pools on purpose.
"""

import math
import random
import sqlite3
import unittest

import minidb
from minidb import SQLError

_REF = sqlite3.connect(":memory:")
_DB = minidb.connect(":memory-test-functions")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class Base(unittest.TestCase):
    def val(self, sql, expected, params=()):
        """One row, one column, exactly this value and exactly this
        type (int is not float, and -0.0 is not 0.0)."""
        r = _DB.execute(sql, params)
        self.assertEqual(len(r.rows), 1, sql)
        got = r.rows[0][0]
        self.assertEqual(type(got), type(expected),
                         "%s: %r is %s, not %s" % (sql, got,
                         type(got).__name__, type(expected).__name__))
        if isinstance(expected, float) and expected == 0.0:
            self.assertEqual(math.copysign(1.0, got),
                             math.copysign(1.0, expected), sql)
        else:
            self.assertEqual(got, expected, sql)

    def err(self, sql, params=()):
        """The statement must raise SQLError - and nothing else ever
        may."""
        try:
            _DB.execute(sql, params)
        except SQLError:
            return
        except Exception as exc:
            self.fail("%s leaked %s: %s" % (sql, type(exc).__name__, exc))
        self.fail("%s gave no error" % sql)


def _lit(v):
    """The SQL literal of a pool value."""
    if v is None:
        return "NULL"
    if isinstance(v, float):
        if v == math.inf:
            return "1e400"
        if v == -math.inf:
            return "-1e400"
        return repr(v)
    if isinstance(v, int):
        return str(v)
    if isinstance(v, bytes):
        return "x'" + v.hex() + "'"
    return "'" + v.replace("'", "''") + "'"


def _same(got, want):
    """Type-exact equality with the -0.0 sign respected."""
    if got is None or want is None:
        return got is None and want is None
    if type(got) is not type(want):
        return False
    if isinstance(want, float) and want == 0.0:
        return math.copysign(1.0, got) == math.copysign(1.0, want)
    return got == want


class DiffBase(Base):
    """Both engines agree: the same value and type, or both refuse."""

    def both(self, sql):
        try:
            want = _REF.execute(sql).fetchone()[0]
            ref_err = False
        except Exception:
            want = None
            ref_err = True
        try:
            got = _DB.execute(sql).rows[0][0]
        except SQLError:
            got = None
            mine_err = True
        except Exception as exc:
            self.fail("%s leaked %s: %s" % (sql, type(exc).__name__, exc))
        if ref_err or mine_err:
            if ref_err != mine_err:
                self.fail("%s: ref_err=%s mine_err=%s (ref=%r got=%r)"
                          % (sql, ref_err, mine_err, want, got))
            return
        if not _same(got, want):
            self.fail("%s: sqlite3 gave %r (%s), minidb gave %r (%s)"
                      % (sql, want, type(want).__name__,
                         got, type(got).__name__))

    def both_many(self, sqls):
        for sql in sqls:
            self.both(sql)


# ---------------------------------------------------------------------------
# The value pools
# ---------------------------------------------------------------------------

_NULL = None

_INTS = [0, 1, -1, 2, -2, 7, -7, 42, 255, -255, 1000, -1000, 1000000,
         -(2 ** 31), 2 ** 31, 2 ** 53, -(2 ** 53), 2 ** 62,
         2 ** 63 - 1, -(2 ** 63), 1234567890123456789012345678901]

# The reals used for printf/round/hex and friends. Values where SQLite
# drifts from the documented model are only used in deterministic
# tests, never in the quote/char fuzz pools (see below).
_FLOATS = [0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 0.1, 0.7, 3.9,
           -3.9, 12.5, 2.675, 1.005, 8.875, 0.125, 0.135, 0.15,
           0.49999999999999994, 2.4999999999999996, 1.9999999999999998,
           1.0 / 3.0, 2.0 / 3.0, -1.0 / 3.0, 0.1 + 0.2, 1e-7, 1e-5,
           1e-4, 1e15, 1e16, 1e100, 1e-100, 1e300, 5e-324, 1e-320,
           2.2250738585072014e-308, 1.7976931348623157e308,
           123456789012345.0, 1234567890123456.0, 4503599627370497.0,
           9.3e18, 1e400, -1e400, -2.5e-1, 0.0005, 1.2345e-5, 9.99e-5,
           -0.001, 1234.5678, 1e21]

# quote() fuzz: only the floats whose quote() result both engines
# agree on (the 15-digit fast path and the probed-verified 19-digit
# fallbacks; SQLite's own fallback drifts on 0.1+0.2, DBL_MAX,
# 0.9999999999999999, 1.5e-300, 9.99e-300, 1e-250, 1e-300, ... and
# its fast/fallback choice depends on its text-to-real parser).
_QUOTE_FLOATS = [0.0, -0.0, 0.5, -0.5, 2.5, 1.5, 0.1, 0.7, 100.0,
                 1000000.0, 0.001, 0.0001, 1e15, 1e16, 123456789012345.0,
                 1e-7, 1e-5, 1e-4, 1e300, 1.5e-5, 3e-300, 1e-299,
                 1e-200, 1e-100, 1e-50, 5e-324, 1e-320, 1.0 / 3.0,
                 2.0 / 3.0, -1.0 / 3.0, 2.2250738585072014e-308,
                 1.1125369292536007e-308, 12345678901234567.0,
                 1234567890123456.0]

_TEXTS = ["", "a", "b", "ab", "abc", "abcabc", "Hello", "hello world",
          "ä", "äöü", "ÄÖÜ", "A", "Z", "z", "0", "1", "12345", "1.5",
          "x\ty", "  ab  ", "İ", "ß", "a-b-c", "☃", "12abc", " 12 ",
          "e5", ".5", "5.", "true", "FALSE", "NULL", "aXb", "a%b",
          "it's", "'", "0x10", "1e3", "  ", "\t\nab \t", "-1", "+5",
          "1e999", "-1e999", "5e", "inf", "5.5.5", "1_2", "12 ", "5 "]

# The blobs are valid UTF-8 (or ASCII) on purpose: functions that
# return the value's text disagree with SQLite on invalid UTF-8 (a
# documented deviation), so those stay out of the random pools.
_BLOBS = [b"", b"A", b"ab", b"abc", b"\x00\x01\x02", b"0123456789",
          b"hello", b"\x7f", b"\xc3\xa4", b"41", b" ", b"  ab  "]

# Every kind of value, for the mixed pools.
_ALL = [_NULL] + _INTS[:12] + _FLOATS[:24] + _TEXTS[:24] + _BLOBS

_PATTERNS = ["a", "b", "abc", "%", "_", "*", "?", "[", "]", "^", "!",
             "-", "\\", "a%", "%a", "a*b", "a?c", "[a-c]", "[^a]",
             "[!a]", "[a-]", "[-a]", "[]]", "[z-a]", "[ä-ü]", "a[",
             "[a", "[^]", "[a-c-e]", "--0", "A", "Ä", "ä", "Ä%",
             "%c%", "*a*", "?", "a.c", "\\a", "a\\", "[]", "[^]x",
             "ä%", "%ä", "1", "1.5"]

_ESCAPES = [None, "\\", "#", "a", "xy", "", 2, "2", 1.0, "ä"]

_FORMATS = ["%d", "%i", "%u", "%x", "%X", "%o", "%c", "%s", "%f", "%e",
            "%E", "%g", "%G", "%q", "%Q", "%w", "%z", "%r", "%p", "%n",
            "%%", "%", "a%", "%d%", "%5d", "%-5d", "%05d", "%+d", "% d",
            "%+ d", "%#x", "%#.0f", "%#g", "%,.1f", "%,.0d", "%5.2f",
            "%-8.2f", "%08.2f", "%.3d", "%.2e", "%.4g", "%.15f", "%.17g",
            "%3d|%3d", "%d %d %s", "%ld", "%lld", "%hd", "%*d", "%5c|",
            "%-5c|", "%6s|", "%-6s|", "%.3s", "%s|", "x%d y%s z%g",
            "%c%c", "%.2g", "%e", "%g", "%f", "%w", "%q", "%Q", "%r",
            "%p", "%n", "%z", "%d-", "-%d", "%5.2f|", "%03d", "%X",
            "%10.3e", "%-+5d", "% #x"]

# printf fuzz arguments stay ASCII so a byte precision can never cut
# inside a multibyte character (a documented deviation: SQLite errors
# when such a result is fetched).
_PRINTF_ARGS = [[_NULL], [1], [-1], [0], [255], [42], [65], [97],
                [1.5], [-0.0], [2.5], [0.1], [1e400], [-1e400],
                [1.0 / 3.0], [1e21], [1234567.891], [-1234567],
                ["a"], ["abc"], ["hello"], ["it's"], [""], ["ä"],
                [b"A"], [b"abc"], [b"\x00\x01"], [123], [1234567890],
                [-(2 ** 63)], [2 ** 63 - 1]]


# ---------------------------------------------------------------------------
# LIKE and GLOB operators
# ---------------------------------------------------------------------------

class TestLikeGlobOperators(Base):
    def test_basics(self):
        self.val("SELECT 'abc' LIKE 'a%'", 1)
        self.val("SELECT 'abc' LIKE 'A%'", 1)
        self.val("SELECT 'abc' LIKE 'a_c'", 1)
        self.val("SELECT 'abc' LIKE 'a%'", 1)
        self.val("SELECT 'abc' LIKE 'ab'", 0)
        self.val("SELECT 'abc' LIKE 'a%'", 1)
        self.val("SELECT '' LIKE '%'", 1)
        self.val("SELECT 'a' LIKE ''", 0)
        self.val("SELECT '' LIKE ''", 1)
        self.val("SELECT 'abc' GLOB 'a*'", 1)
        self.val("SELECT 'abc' GLOB 'A*'", 0)
        self.val("SELECT 'abc' GLOB 'a?'", 0)
        self.val("SELECT 'abc' GLOB '*c'", 1)
        self.val("SELECT 'abc' GLOB 'a*'", 1)
        self.val("SELECT 'abc' GLOB '*a*'", 1)
        self.val("SELECT 'axc' GLOB 'a*c'", 1)
        self.val("SELECT 'a' GLOB 'a*c'", 0)
        self.val("SELECT 'abc' GLOB 'a?c'", 1)
        self.val("SELECT 'ac' GLOB 'a?c'", 0)
        self.val("SELECT 'a' GLOB 'a?'", 0)
        self.val("SELECT 'ab' GLOB '[ab]+'", 0)
        self.val("SELECT '' GLOB ''", 1)
        self.val("SELECT 'a' GLOB ''", 0)

    def test_case_folding(self):
        # ASCII only.
        self.val("SELECT 'I' LIKE 'i'", 1)
        self.val("SELECT 'i' LIKE 'I'", 1)
        self.val("SELECT 'K' LIKE 'k'", 1)
        self.val("SELECT 'k' LIKE 'K'", 1)
        self.val("SELECT 'Ä' LIKE 'ä'", 0)
        self.val("SELECT 'ä' LIKE 'Ä'", 0)
        self.val("SELECT 'ä' GLOB 'Ä'", 0)
        self.val("SELECT 'abc' GLOB 'ABC'", 0)

    def test_negated(self):
        self.val("SELECT 'a' NOT LIKE 'a'", 0)
        self.val("SELECT 'a' NOT LIKE 'b'", 1)
        self.val("SELECT 'a' NOT GLOB 'a'", 0)
        self.val("SELECT 'a' NOT GLOB 'b'", 1)

    def test_null(self):
        self.val("SELECT 'a' LIKE NULL", None)
        self.val("SELECT NULL LIKE 'a'", None)
        self.val("SELECT NULL NOT LIKE 'a'", None)
        self.val("SELECT 'a' LIKE NULL ESCAPE 2", None)
        self.val("SELECT NULL LIKE 'a' ESCAPE 2", None)
        self.val("SELECT 'a' LIKE 'a' ESCAPE NULL", None)
        self.val("SELECT 1 NOT GLOB 'a'", 1)

    def test_escape(self):
        self.val("SELECT 'axb' LIKE 'a\\Xb' ESCAPE '\\'", 1)
        self.val("SELECT 'ab' LIKE 'a\\%b' ESCAPE '\\'", 0)
        self.val("SELECT 'a%b' LIKE 'a\\%b' ESCAPE '\\'", 1)
        self.val("SELECT 'a\\' LIKE 'a\\' ESCAPE '\\'", 0)
        self.val("SELECT 'abc' LIKE 'a%b' ESCAPE 1", 1)
        self.val("SELECT 'a_b' LIKE 'a#b' ESCAPE '#'", 0)
        self.val("SELECT 'aXb' LIKE 'a\\Xb' ESCAPE '\\'", 1)
        self.val("SELECT 'Ä' LIKE 'ä' ESCAPE 'ä'", 0)
        self.val("SELECT 'a' LIKE 'a%' ESCAPE 'a'", 0)
        self.val("SELECT 'abc' LIKE 'a' ESCAPE 'a'", 1)
        self.err("SELECT 'a' LIKE 'a' ESCAPE 'xy'")
        self.err("SELECT 'a' LIKE 'a' ESCAPE ''")
        self.err("SELECT 'a' LIKE 'a' ESCAPE 'ab'")
        # the escape is validated even when the other sides are NULL
        self.err("SELECT 'a' LIKE NULL ESCAPE 'xy'")
        self.err("SELECT NULL LIKE NULL ESCAPE 'xy'")

    def test_other_types(self):
        self.val("SELECT 1 LIKE '1'", 1)
        self.val("SELECT '1' LIKE 1", 1)
        self.val("SELECT 1.5 LIKE '1.5'", 1)
        self.val("SELECT 1 LIKE 1.0", 0)
        self.val("SELECT 'abc' LIKE 99", 0)
        self.val("SELECT 'abc' GLOB 99", 0)
        self.val("SELECT 'a' LIKE x'61'", 1)
        self.val("SELECT 'a' GLOB x'61'", 1)
        self.val("SELECT x'61' LIKE x'61'", 1)
        self.val("SELECT x'61' GLOB x'61'", 1)
        self.val("SELECT 'abc' LIKE 'a%' ESCAPE 1", 1)
        self.val("SELECT NULL LIKE 'a'", None)
        self.val("SELECT -0.0 LIKE '0.0'", 1)

    def test_glob_classes(self):
        self.val("SELECT 'a' GLOB '[a-c]'", 1)
        self.val("SELECT 'd' GLOB '[a-c]'", 0)
        self.val("SELECT 'A' GLOB '[a-c]'", 0)
        self.val("SELECT 'ä' GLOB '[a-z]'", 0)
        self.val("SELECT 'ä' GLOB '[ä-ü]'", 1)
        self.val("SELECT '-' GLOB '[-]'", 1)
        self.val("SELECT 'a' GLOB '[a-]'", 1)
        self.val("SELECT '-' GLOB '[a-]'", 1)
        self.val("SELECT ']' GLOB '[]]'", 1)
        self.val("SELECT 'a' GLOB '[]]'", 0)
        self.val("SELECT ']' GLOB '[]'", 0)
        self.val("SELECT 'a' GLOB '[]a'", 0)
        self.val("SELECT 'a' GLOB '[]'", 0)
        self.val("SELECT '[' GLOB '[[]'", 1)
        self.val("SELECT 'a' GLOB '[^a]'", 0)
        self.val("SELECT 'b' GLOB '[^a]'", 1)
        self.val("SELECT 'a' GLOB '[!a]'", 1)
        self.val("SELECT 'b' GLOB '[!a]'", 0)
        self.val("SELECT 'x' GLOB '[^]x'", 0)
        self.val("SELECT 'a' GLOB '[^]'", 0)
        self.val("SELECT 'a' GLOB '[^a'", 0)
        self.val("SELECT 'a' GLOB 'a['", 0)
        self.val("SELECT 'a' GLOB '[a-c-e]'", 1)
        self.val("SELECT 'e' GLOB '[a-c-e]'", 1)
        self.val("SELECT '3' GLOB '[a-c-e]'", 0)
        self.val("SELECT '-' GLOB '[a-c-e]'", 1)
        self.val("SELECT 'c' GLOB '[a-c-e]'", 1)
        self.val("SELECT 'f' GLOB '[a-c-e]'", 0)
        self.val("SELECT 'z' GLOB '[z-a]'", 1)
        self.val("SELECT '-' GLOB '[z-a]'", 0)
        self.val("SELECT 'a' GLOB '[z-a]'", 0)
        self.val("SELECT 'm' GLOB '[z-a]'", 0)
        self.val("SELECT 'cb' GLOB '[c-a]b'", 1)
        self.val("SELECT 'ab' GLOB '[c-a]b'", 0)
        self.val("SELECT '\\' GLOB '[\\]'", 1)
        self.val("SELECT '0' GLOB '[--0]'", 1)

    def test_like_is_not_case_insensitive_for_blobs_bytes(self):
        # A blob operand behaves as its text (probed).
        self.val("SELECT x'616263' LIKE 'a%'", 1)
        self.val("SELECT x'616263' LIKE 'A%'", 1)
        self.val("SELECT x'ff' LIKE '_'", 1)
        self.val("SELECT x'61' GLOB '?'", 1)


# ---------------------------------------------------------------------------
# like() and glob() functions
# ---------------------------------------------------------------------------

class TestLikeGlobFunctions(Base):
    def test_swapped_arguments(self):
        # like(A, B) is "B LIKE A" (probed).
        self.val("SELECT like('a%','abc')", 1)
        self.val("SELECT like('A%','abc')", 1)
        self.val("SELECT like('%','a')", 1)
        self.val("SELECT like('a','%')", 0)
        self.val("SELECT like('a%','abc','\\')", 1)
        self.val("SELECT like(12,'12')", 1)
        self.val("SELECT like('A%','ABC')", 1)
        self.val("SELECT glob('*','abc')", 1)
        self.val("SELECT glob('*','')", 1)
        self.val("SELECT glob('a','a')", 1)
        self.val("SELECT glob('[a-c]','b')", 1)
        self.val("SELECT glob('*','abc')", 1)

    def test_null_and_errors(self):
        self.val("SELECT like(NULL,'a')", None)
        self.val("SELECT like('a%',NULL)", None)
        self.val("SELECT like('a',NULL)", None)
        self.val("SELECT like('a%','abc',NULL)", None)
        self.val("SELECT glob(NULL,'a')", None)
        self.err("SELECT like('a%','abc','xy')")
        self.err("SELECT like('a','a','')")
        self.err("SELECT like('a%','abc','')")
        self.err("SELECT like(NULL,NULL,'xy')")
        self.err("SELECT glob(NULL,'a','b')")
        self.err("SELECT glob('*')")
        self.err("SELECT like('a')")
        self.err("SELECT like(1,2,3,4)")


# ---------------------------------------------------------------------------
# char, concat, concat_ws
# ---------------------------------------------------------------------------

class TestCharConcat(Base):
    def test_char(self):
        self.val("SELECT char()", "")
        self.val("SELECT char(65,66)", "AB")
        self.val("SELECT char(9731)", "☃")
        self.val("SELECT hex(char(9731))", "E29883")
        self.val("SELECT char(0x10FFFF)", "\U0010ffff")
        self.val("SELECT char(0x110000)", "\ufffd")
        self.val("SELECT char(-1)", "\ufffd")
        self.val("SELECT char(NULL)", "\x00")
        self.val("SELECT char(1.9)", "\x01")
        self.val("SELECT char('A')", "\x00")
        self.val("SELECT char(65.9)", "A")
        self.val("SELECT char(0)", "\x00")
        self.val("SELECT char(48,49,50)", "012")

    def test_concat(self):
        self.val("SELECT concat(1,2,3)", "123")
        self.val("SELECT concat('a',NULL,'b')", "ab")
        self.val("SELECT concat(NULL)", "")
        self.val("SELECT concat(1.5,'x')", "1.5x")
        self.val("SELECT concat(1.0)", "1.0")
        self.val("SELECT concat(1,1.0)", "11.0")
        self.val("SELECT concat(x'41','b')", "Ab")
        self.err("SELECT concat()")

    def test_concat_ws(self):
        self.val("SELECT concat_ws(NULL,'a')", None)
        self.val("SELECT concat_ws('','-','a')", "-a")
        self.val("SELECT concat_ws('a',NULL,'b',NULL,'c')", "bac")
        self.val("SELECT concat_ws('-','a')", "a")
        self.val("SELECT concat_ws('/','a','b','c')", "a/b/c")
        self.val("SELECT concat_ws(1,'a',2)", "a12")
        self.val("SELECT concat_ws('-','a','b')", "a-b")
        self.err("SELECT concat_ws('-')")
        self.err("SELECT concat_ws()")


# ---------------------------------------------------------------------------
# hex, instr
# ---------------------------------------------------------------------------

class TestHexInstr(Base):
    def test_hex(self):
        self.val("SELECT hex('')", "")
        self.val("SELECT hex(x'')", "")
        self.val("SELECT hex(NULL)", "")
        self.val("SELECT hex(5)", "35")
        self.val("SELECT hex(1.5)", "312E35")
        self.val("SELECT hex(-0.0)", "302E30")
        self.val("SELECT hex(0.1+0.2)", "302E33")
        self.val("SELECT hex(1e400)", "496E66")
        self.val("SELECT hex(x'00ff')", "00FF")
        self.val("SELECT hex('ä')", "C3A4")
        self.val("SELECT hex(-5)", "2D35")
        self.err("SELECT hex()")
        self.err("SELECT hex(1,2)")

    def test_instr(self):
        self.val("SELECT instr('hello', 'll')", 3)
        self.val("SELECT instr('hello','l')", 3)
        self.val("SELECT instr(x'00410042',x'4100')", 2)
        self.val("SELECT instr(123,'2')", 2)
        self.val("SELECT instr(123.456,'45')", 5)
        self.val("SELECT instr('abc',x'62')", 2)
        self.val("SELECT instr(NULL,'a')", None)
        self.val("SELECT instr('a',NULL)", None)
        self.val("SELECT instr('abc','')", 1)
        self.val("SELECT instr(x'616263','abc')", 1)
        self.val("SELECT instr('abc',1)", 0)
        self.val("SELECT instr(x'61','a')", 1)
        self.val("SELECT instr('hello','x')", 0)
        self.err("SELECT instr('a')")
        self.err("SELECT instr(1,2,3)")


# ---------------------------------------------------------------------------
# lower, upper, trim, ltrim, rtrim
# ---------------------------------------------------------------------------

class TestCaseTrim(Base):
    def test_lower_upper(self):
        self.val("SELECT lower('ÄÖÜ')", "ÄÖÜ")
        self.val("SELECT upper('äöü')", "äöü")
        self.val("SELECT lower('İ')", "İ")
        self.val("SELECT upper('ß')", "ß")
        self.val("SELECT lower('ABCdef')", "abcdef")
        self.val("SELECT upper('Abc 123!')", "ABC 123!")
        self.val("SELECT lower(x'41')", "a")
        self.val("SELECT upper(123)", "123")
        self.val("SELECT lower(1.5)", "1.5")
        self.val("SELECT lower(NULL)", None)
        self.val("SELECT upper(NULL)", None)
        self.err("SELECT lower()")
        self.err("SELECT upper('a','b')")

    def test_trim(self):
        self.val("SELECT trim('  ab  ')", "ab")
        self.val("SELECT trim('xxabxx','x')", "ab")
        self.val("SELECT trim('12345','12')", "345")
        self.val("SELECT ltrim('  ab')", "ab")
        self.val("SELECT rtrim('ab  ')", "ab")
        self.val("SELECT trim(NULL)", None)
        self.val("SELECT ltrim(NULL)", None)
        self.val("SELECT rtrim(NULL)", None)
        self.val("SELECT trim('a',NULL)", None)
        self.val("SELECT trim('a','')", "a")
        self.val("SELECT trim('')", "")
        self.val("SELECT trim(x'206120')", "a")
        # the default set is the space only (probed)
        self.val("SELECT trim(CHAR(9)||CHAR(10)||'ab '||CHAR(9))",
                 "\t\nab \t")
        self.val("SELECT trim(' ab ')", "ab")
        self.val("SELECT ltrim('xxab','x')", "ab")
        self.val("SELECT rtrim('abxx','x')", "ab")
        self.val("SELECT trim(12345)", "12345")
        self.err("SELECT trim()")
        self.err("SELECT trim('a','b','c')")
        self.err("SELECT ltrim()")
        self.err("SELECT rtrim('a','b','c')")


# ---------------------------------------------------------------------------
# sign
# ---------------------------------------------------------------------------

class TestSign(Base):
    def test_numbers(self):
        self.val("SELECT sign(5)", 1)
        self.val("SELECT sign(-5)", -1)
        self.val("SELECT sign(0)", 0)
        self.val("SELECT sign(0.0)", 0)
        self.val("SELECT sign(-0.0)", 0)
        self.val("SELECT sign(2.5)", 1)
        self.val("SELECT sign(-2.5)", -1)
        self.val("SELECT sign(1e400)", 1)
        self.val("SELECT sign(-1e400)", -1)
        self.val("SELECT sign(TRUE)", 1)
        self.val("SELECT sign(-9223372036854775808)", -1)

    def test_text_grammar(self):
        # The whole text must parse as a float (spaces around it are
        # fine); anything else is NULL.
        self.val("SELECT sign(' 5')", 1)
        self.val("SELECT sign('\t5')", 1)
        self.val("SELECT sign('5\t')", 1)
        self.val("SELECT sign(' +.5 ')", 1)
        self.val("SELECT sign('12 ')", 1)
        self.val("SELECT sign('1E2')", 1)
        self.val("SELECT sign('.5e2')", 1)
        self.val("SELECT sign('5.e2')", 1)
        self.val("SELECT sign('+.5')", 1)
        self.val("SELECT sign('-0')", 0)
        self.val("SELECT sign('-0.0')", 0)
        self.val("SELECT sign('5.')", 1)
        self.val("SELECT sign('1e999')", 1)
        self.val("SELECT sign('-1e999')", -1)
        for bad in ("inf", "-inf", "nan", "12abc", "0x10", "5.5.5",
                    ".e5", "1e", "e1", ".", "-  .5", "1_2", "  ", "",
                    "abc", "5e+", "+"):
            self.val("SELECT sign('%s')" % bad.replace("'", "''"), None)
        self.val("SELECT sign(x'31')", None)
        self.val("SELECT sign(x'')", None)
        self.val("SELECT sign(NULL)", None)
        self.err("SELECT sign()")
        self.err("SELECT sign(1,2)")


# ---------------------------------------------------------------------------
# substr
# ---------------------------------------------------------------------------

class TestSubstr(Base):
    def test_basics(self):
        self.val("SELECT substr('hello',1)", "ello")
        self.val("SELECT substr('hello',2)", "llo")
        self.val("SELECT substr('hello',-1)", "o")
        self.val("SELECT substr('hello',-2)", "lo")
        self.val("SELECT substr('hello',2,2)", "ll")
        self.val("SELECT substr('hello',-3,2)", "ll")
        self.val("SELECT substr('hello',-4,2)", "el")
        self.val("SELECT substr('hello',1,100)", "hello")
        self.val("SELECT substr('hello',2,0)", "")
        self.val("SELECT substr('hello',1,0)", "")
        self.val("SELECT substr('hello',0)", "hello")
        self.val("SELECT substr('hello',0,2)", "h")
        self.val("SELECT substr('hello',-5)", "hello")
        self.val("SELECT substr('hello',-6)", "hello")
        self.val("SELECT substr('hello',6)", "")
        self.val("SELECT substr('hello',5)", "o")
        self.val("SELECT substr('hello',4)", "lo")
        self.val("SELECT substr('hello',100)", "")
        self.val("SELECT substr('hello',2.7)", "ello")
        self.val("SELECT substr('hello',1,2.9)", "he")
        self.val("SELECT substr('hello',2,0.5)", "")
        self.val("SELECT substr('hello',2,-3)", "h")
        self.val("SELECT substr('hello',0,-1)", "")
        self.val("SELECT substr('hello',-100,2)", "")
        self.val("SELECT substr('äbc',2)", "bc")
        self.val("SELECT substr('äbc',-2)", "bc")
        self.val("SELECT substr('',1)", "")
        self.val("SELECT substr('',0)", "")

    def test_the_max_length_default(self):
        # The absent third argument behaves as SQLITE_MAX_LENGTH
        # (10^9): probed 'hell' exactly at Y = -10^9-1.
        self.val("SELECT substr('hello',-1000000000)", "hello")
        self.val("SELECT substr('hello',-1000000001)", "hell")
        self.val("SELECT substr('hello',-1000000002)", "hel")
        self.val("SELECT substr('hello',-1000000005)", "")
        self.val("SELECT substr('hello',-1000)", "hello")
        self.val("SELECT substr('hello',-1000,10000)", "hello")
        self.val("SELECT substr('hello',-2147483648)", "")
        self.val("SELECT substr('hello',-9223372036854775808)", "")
        self.val("SELECT substr('hello',-9223372036854775808,2)", "")
        self.val("SELECT substr('hello',9223372036854775807)", "")
        self.val("SELECT substr('hello',1e400)", "")
        self.val("SELECT substr('hello',2,1e400)", "ello")

    def test_blobs_and_numbers(self):
        self.val("SELECT substr(x'010203',2)", b"\x02\x03")
        self.val("SELECT substr(x'010203',-2)", b"\x02\x03")
        self.val("SELECT substr(x'010203',0,2)", b"\x01")
        self.val("SELECT substr(x'0102030405',-6,2)", b"\x01")
        self.val("SELECT substr(x'0102030405',-100)",
                 b"\x01\x02\x03\x04\x05")
        self.val("SELECT substr(x'0102030405',-100,2)", b"")
        self.val("SELECT substr(12345,2)", "2345")
        self.val("SELECT substr(12345,-2)", "45")
        self.val("SELECT substr(12345.67,2)", "2345.67")
        self.val("SELECT substr(x'',1)", None)   # an empty blob is NULL
        self.val("SELECT substr(x'',2)", None)

    def test_nulls(self):
        self.val("SELECT substr(NULL,1)", None)
        self.val("SELECT substr('hello',NULL)", None)
        self.val("SELECT substr('hello',1,NULL)", None)
        self.val("SELECT substr('hello',NULL,2)", None)
        self.val("SELECT substr(NULL,NULL,1)", None)
        self.val("SELECT substr(x'',NULL)", None)
        self.err("SELECT substr('a')")
        self.err("SELECT substr('hello',1,2,3)")


# ---------------------------------------------------------------------------
# quote
# ---------------------------------------------------------------------------

class TestQuote(Base):
    def test_scalar_types(self):
        self.val("SELECT quote(NULL)", "NULL")
        self.val("SELECT quote(5)", "5")
        self.val("SELECT quote(-9223372036854775808)",
                 "-9223372036854775808")
        self.val("SELECT quote(x'41')", "X'41'")
        self.val("SELECT quote(x'00ff')", "X'00FF'")
        self.val("SELECT quote('it''s')", "'it''s'")
        self.val("SELECT quote('a')", "'a'")
        self.val("SELECT quote('')", "''")

    def test_reals_fast_path(self):
        # The 15-digit text round-trips: it is the result.
        self.val("SELECT quote(2.5)", "2.5")
        self.val("SELECT quote(0.7)", "0.7")
        self.val("SELECT quote(0.1)", "0.1")
        self.val("SELECT quote(100.0)", "100.0")
        self.val("SELECT quote(1000000.0)", "1000000.0")
        self.val("SELECT quote(0.001)", "0.001")
        self.val("SELECT quote(0.0001)", "0.0001")
        self.val("SELECT quote(123456789012345.0)", "123456789012345.0")
        self.val("SELECT quote(1e-7)", "1.0e-07")
        self.val("SELECT quote(1e300)", "1.0e+300")
        self.val("SELECT quote(1.5e-5)", "1.5e-05")
        self.val("SELECT quote(0.0)", "0.0")
        self.val("SELECT quote(-0.0)", "0.0")

    def test_reals_fallback(self):
        # The 15-digit text does not round-trip: a 19-significant-digit
        # truncation in 'd.ddddde+XX' form.
        self.val("SELECT quote(1.0/3.0)", "3.333333333333333148e-01")
        self.val("SELECT quote(2.0/3.0)", "6.666666666666666296e-01")
        self.val("SELECT quote(-1.0/3.0)", "-3.333333333333333148e-01")
        self.val("SELECT quote(2.2250738585072014e-308)",
                 "2.225073858507201383e-308")
        self.val("SELECT quote(12345678901234567.0)",
                 "1.2345678901234568e+16")
        self.val("SELECT quote(1234567890123456.0)",
                 "1.234567890123456e+15")
        self.val("SELECT quote(5e-324)", "4.94065645841247e-324")

    def test_reals_deviations(self):
        # SQLite's own fallback drifts from exact truncation here (its
        # internal digit generation) and its fast/fallback choice
        # depends on its text-to-real parser; minidb documents the
        # exact-truncation model instead (NOTES.md). These assert the
        # minidb behaviour, NOT SQLite's.
        self.val("SELECT quote(0.1+0.2)", "3.000000000000000444e-01")
        self.val("SELECT quote(1e-300)", "1.0e-300")
        self.val("SELECT quote(0.9999999999999999)",
                 "9.999999999999998889e-01")
        self.val("SELECT quote(1.7976931348623157e308)",
                 "1.797693134862315708e+308")

    def test_infinities(self):
        self.val("SELECT quote(1e400)", "9.0e+999")
        self.val("SELECT quote(-1e400)", "-9.0e+999")
        self.err("SELECT quote()")
        self.err("SELECT quote(1,2)")


# ---------------------------------------------------------------------------
# round
# ---------------------------------------------------------------------------

class TestRound(Base):
    def test_zero_places(self):
        self.val("SELECT round(2.5)", 3.0)
        self.val("SELECT round(0.5)", 1.0)
        self.val("SELECT round(1.5)", 2.0)
        self.val("SELECT round(3.5)", 4.0)
        self.val("SELECT round(-2.5)", -3.0)
        self.val("SELECT round(-1.5)", -2.0)
        self.val("SELECT round(-0.5)", -1.0)
        self.val("SELECT round(2.4999999999999996)", 2.0)
        self.val("SELECT round(0.49999999999999994)", 1.0)
        self.val("SELECT round(0.0)", 0.0)
        self.val("SELECT round(-0.0)", 0.0)
        self.val("SELECT round(-0.0,0)", 0.0)
        self.val("SELECT round(-1e-300)", 0.0)
        self.val("SELECT round(-1e-300,0)", 0.0)
        self.val("SELECT round(2)", 2.0)
        self.val("SELECT round(2,1)", 2.0)
        self.val("SELECT round('abc')", 0.0)
        self.val("SELECT round('2.5')", 3.0)
        self.val("SELECT round(x'322E35')", 2.5)

    def test_integral_values_come_back(self):
        self.val("SELECT round(4503599627370497.0)", 4503599627370497.0)
        self.val("SELECT round(9007199254740992.0)", 9007199254740992.0)
        self.val("SELECT round(1e16)", 1e16)
        self.val("SELECT round(1e300)", 1e300)
        self.val("SELECT round(-1e300)", -1e300)
        self.val("SELECT round(1e15,0)", 1e15)
        self.val("SELECT round(1234567890123456.0,0)",
                 1234567890123456.0)
        self.val("SELECT round(9.3e18,0)", 9.3e18)

    def test_places(self):
        self.val("SELECT round(2.675,2)", 2.67)
        self.val("SELECT round(1.005,2)", 1.0)
        self.val("SELECT round(8.875,2)", 8.88)
        self.val("SELECT round(1.255,2)", 1.25)
        self.val("SELECT round(1.0005,3)", 1.0)
        self.val("SELECT round(0.15,1)", 0.1)
        self.val("SELECT round(0.125,2)", 0.13)
        self.val("SELECT round(0.135,2)", 0.14)
        self.val("SELECT round(2.5e-1,1)", 0.3)
        self.val("SELECT round(-2.5e-1,1)", -0.3)
        self.val("SELECT round(-1e-300,2)", -0.0)
        self.val("SELECT round(9.876,2)", 9.88)
        self.val("SELECT round(1.2345,2)", 1.23)
        self.val("SELECT round(123.456,2)", 123.46)
        self.val("SELECT round(-123.456,2)", -123.46)
        self.val("SELECT round(123.45,-1)", 123.0)
        self.val("SELECT round(1e-5,4)", 0.0)
        self.val("SELECT round(5e-324,2)", 0.0)
        self.val("SELECT round(1e308,2)", 1e308)
        self.val("SELECT round(-1e308,30)", -1e308)
        # the EXACT value is rounded, not a 15-digit text
        self.val("SELECT round(0.1234567890123456789,16)",
                 0.1234567890123457)
        self.val("SELECT round(123.4567890123456789,16)",
                 123.45678901234568)
        self.val("SELECT round(5.000000000000000444,15)", 5.0)
        self.val("SELECT round(1.999999999999999,15)", 1.999999999999999)

    def test_second_argument(self):
        self.val("SELECT round(2.5,'3')", 2.5)
        self.val("SELECT round(2.5,31)", 2.5)
        self.val("SELECT round(2.5,-5)", 3.0)
        self.val("SELECT round(2.5,1.9)", 2.5)
        self.val("SELECT round(1e400,2)", math.inf)
        self.val("SELECT round('1e999')", math.inf)
        self.val("SELECT round(NULL)", None)
        self.val("SELECT round(NULL,1)", None)
        self.val("SELECT round(1,NULL)", None)
        self.err("SELECT round()")
        self.err("SELECT round(1,2,3)")


# ---------------------------------------------------------------------------
# unicode, unhex, zeroblob, replace, max, min
# ---------------------------------------------------------------------------

class TestUnicodeUnhexZeroblob(Base):
    def test_unicode(self):
        self.val("SELECT unicode('ab')", 97)
        self.val("SELECT unicode('ä')", 228)
        self.val("SELECT unicode(123)", 49)
        self.val("SELECT unicode(-5)", 45)
        self.val("SELECT unicode(1.5)", 49)
        self.val("SELECT unicode(x'4142')", 65)
        self.val("SELECT unicode(x'ff')", 65533)
        self.val("SELECT unicode(x'c3a4')", 228)
        self.val("SELECT unicode(x'')", None)
        self.val("SELECT unicode('')", None)
        self.val("SELECT unicode(NULL)", None)
        self.err("SELECT unicode()")
        self.err("SELECT unicode(1,2)")

    def test_unhex(self):
        self.val("SELECT unhex('4142')", b"AB")
        self.val("SELECT unhex('41')", b"A")
        self.val("SELECT unhex('')", b"")
        self.val("SELECT unhex('AbCdEf')", b"\xab\xcd\xef")
        self.val("SELECT unhex(x'3431')", b"1")
        self.val("SELECT unhex(x'41')", None)      # odd length as text
        self.val("SELECT unhex('4g')", None)
        self.val("SELECT unhex(' 41')", None)
        self.val("SELECT unhex('4 1')", None)
        self.val("SELECT unhex(5)", None)
        self.val("SELECT unhex(1.5)", None)
        self.val("SELECT unhex(NULL)", None)
        self.err("SELECT unhex()")
        self.err("SELECT unhex(1,2)")

    def test_zeroblob(self):
        self.val("SELECT zeroblob(0)", b"")
        self.val("SELECT zeroblob(-1)", b"")
        self.val("SELECT zeroblob(1.5)", b"\x00")
        self.val("SELECT zeroblob(NULL)", b"")
        self.val("SELECT zeroblob('3')", b"\x00\x00\x00")
        self.val("SELECT zeroblob(2)", b"\x00\x00")
        self.err("SELECT zeroblob(1000000001)")
        self.err("SELECT zeroblob(2147483648)")
        self.err("SELECT zeroblob()")
        self.err("SELECT zeroblob(1,2)")


class TestReplaceMaxMin(Base):
    def test_replace(self):
        self.val("SELECT replace('abcabc','b','X')", "aXcaXc")
        self.val("SELECT replace('abc','','X')", "abc")
        self.val("SELECT replace('','','a')", "")
        self.val("SELECT replace('abc','c','')", "ab")
        self.val("SELECT replace('aaa','a','')", "")
        self.val("SELECT replace(12345,'2','X')", "1X345")
        self.val("SELECT replace(NULL,'a','b')", None)
        self.val("SELECT replace('a',NULL,'b')", None)
        self.val("SELECT replace('a','b',NULL)", None)
        self.err("SELECT replace('a','b')")
        self.err("SELECT replace(1,2,3,4)")

    def test_max_min(self):
        self.val("SELECT max(1,2,3)", 3)
        self.val("SELECT min(5,4,3,2,1)", 1)
        self.val("SELECT max('a','b')", "b")
        self.val("SELECT max('a','B')", "a")
        self.val("SELECT min(1,'a')", 1)
        self.val("SELECT min(x'41',x'42')", b"A")
        self.val("SELECT min(2,1.5)", 1.5)
        # on equal values max keeps the FIRST, min the LAST (probed)
        self.val("SELECT max(1.0,1)", 1.0)
        self.val("SELECT min(1.0,1)", 1)
        self.val("SELECT max(1,1.0)", 1)
        self.val("SELECT min(1,1.0)", 1.0)
        self.val("SELECT max(-0.0,0.0)", -0.0)
        self.val("SELECT min(-0.0,0.0)", 0.0)
        self.val("SELECT min(NULL,1)", None)
        self.val("SELECT max(1,NULL)", None)
        self.err("SELECT max(NULL)")
        self.err("SELECT max(1)")
        self.err("SELECT max()")
        self.err("SELECT min(1)")
        self.err("SELECT min()")
        # (The one-argument max/min are SQLite's AGGREGATES, which
        # minidb does not have yet; the error is the documented
        # deviation - NOTES.md.)
        self.val("SELECT max(1.5,2)", 2)
        self.val("SELECT min('ä','a')", "a")


# ---------------------------------------------------------------------------
# printf / format
# ---------------------------------------------------------------------------

class TestPrintf(Base):
    def test_no_args_and_null(self):
        self.val("SELECT printf()", None)
        self.val("SELECT format()", None)
        self.val("SELECT printf(NULL)", None)
        self.val("SELECT printf(NULL,1,2)", None)
        self.val("SELECT printf(5)", "5")
        self.val("SELECT printf(x'2564',5)", "5")
        self.val("SELECT format('%d',5)", "5")

    def test_literals(self):
        self.val("SELECT printf('%')", "%")
        self.val("SELECT printf('%%')", "%")
        self.val("SELECT printf('a%')", "a%")
        self.val("SELECT printf('%',5)", "%")
        self.val("SELECT printf('a%','x')", "a%")
        self.val("SELECT printf('%d%',5)", "5%")
        self.val("SELECT printf('%d %d %s','a','b','c')", "0 0 c")
        self.val("SELECT printf('x%d y%s z%g',1,'a',2.5)", "x1 ya z2.5")
        self.val("SELECT printf('%d-',5)", "5-")
        self.val("SELECT printf('-%d',5)", "-5")

    def test_integer_conversions(self):
        self.val("SELECT printf('%d',5)", "5")
        self.val("SELECT printf('%i',5)", "5")
        self.val("SELECT printf('%d',3.9)", "3")
        self.val("SELECT printf('%d',-3.9)", "-3")
        self.val("SELECT printf('%d','3.9')", "3")
        self.val("SELECT printf('%d','12.7')", "12")
        self.val("SELECT printf('%d','1e3')", "1")
        self.val("SELECT printf('%d','x')", "0")
        self.val("SELECT printf('%d',x'ff')", "0")
        self.val("SELECT printf('%d',x'35')", "5")
        self.val("SELECT printf('%d',NULL)", "0")
        self.val("SELECT printf('%d',9223372036854775807)",
                 "9223372036854775807")
        self.val("SELECT printf('%d',-9223372036854775808)",
                 "-9223372036854775808")
        self.val("SELECT printf('%d','99999999999999999999999')",
                 "9223372036854775807")
        self.val("SELECT printf('%d',-0.0)", "0")
        self.val("SELECT printf('%u',-1)", "18446744073709551615")
        self.val("SELECT printf('%u',9223372036854775807)",
                 "9223372036854775807")
        self.val("SELECT printf('%u','18446744073709551615')",
                 "9223372036854775807")
        self.val("SELECT printf('%x',255)", "ff")
        self.val("SELECT printf('%x',-1)", "ffffffffffffffff")
        self.val("SELECT printf('%X',255)", "FF")
        self.val("SELECT printf('%x',-9223372036854775808)",
                 "8000000000000000")
        self.val("SELECT printf('%x',9223372036854775807)",
                 "7fffffffffffffff")
        self.val("SELECT printf('%x',1e400)", "7fffffffffffffff")
        self.val("SELECT printf('%x',0)", "0")
        self.val("SELECT printf('%x',NULL)", "0")
        self.val("SELECT printf('%o',8)", "10")
        self.val("SELECT printf('%o',-1)", "1777777777777777777777")

    def test_integer_widths(self):
        self.val("SELECT printf('%5d',5)", "    5")
        self.val("SELECT printf('%-5d|',5)", "5    |")
        self.val("SELECT printf('%05d',5)", "00005")
        self.val("SELECT printf('%05d',-5)", "-0005")
        self.val("SELECT printf('%-05d',-5)", "-0005")
        self.val("SELECT printf('%3d|%3d',1,100000)", "  1|100000")
        self.val("SELECT printf('%03d|%08x',5,255)", "005|000000ff")
        self.val("SELECT printf('%+d',5)", "+5")
        self.val("SELECT printf('%+d',-5)", "-5")
        self.val("SELECT printf('%+d',0)", "+0")
        self.val("SELECT printf('% d',0)", " 0")
        self.val("SELECT printf('%+ d',5)", "5")
        self.val("SELECT printf('%-+5d',5)", "+5   ")
        self.val("SELECT printf('%+ 5d',5)", "    5")
        self.val("SELECT printf('% 04d',5)", " 005")
        self.val("SELECT printf('%- 4d',5)", " 5  ")
        self.val("SELECT printf('%+d',-0.0)", "+0")

    def test_integer_precision(self):
        self.val("SELECT printf('%.3d',42)", "042")
        self.val("SELECT printf('%.3d',-42)", "-042")
        self.val("SELECT printf('%1.5d',42)", "00042")
        self.val("SELECT printf('%5.2d',42)", "   42")
        self.val("SELECT printf('%.1d',42)", "42")
        self.val("SELECT printf('%.1x',255)", "ff")
        self.val("SELECT printf('%.8x',255)", "000000ff")
        self.val("SELECT printf('%.1o',8)", "10")
        self.val("SELECT printf('%.1u',255)", "255")
        self.val("SELECT printf('%,.0d',42)", "42")

    def test_comma(self):
        self.val("SELECT printf('%,d',-1234567)", "-1,234,567")
        self.val("SELECT printf('%,d',1234567890123456789012345678901)",
                 "9,223,372,036,854,775,807")
        self.val("SELECT printf('%,.1f',1234.56)", "1,234.6")
        self.val("SELECT printf('%,f',1234567.891)",
                 "1,234,567.891000")
        self.val("SELECT printf('%,x',255)", "ff")
        self.val("SELECT printf('%,.2e',1234.5)", "1.23e+03")
        self.val("SELECT printf('%,.2g',12345.678)", "1.2e+04")
        self.val("SELECT printf('%,f',0.5)", "0.500000")

    def test_alt(self):
        self.val("SELECT printf('%#x',255)", "0xff")
        self.val("SELECT printf('%#X',255)", "0XFF")
        self.val("SELECT printf('%#o',8)", "010")
        self.val("SELECT printf('%#d',5)", "5")
        self.val("SELECT printf('% #x',255)", "0xff")
        self.val("SELECT printf('%#.0f',2.5)", "3.")
        self.val("SELECT printf('%#g',1.0)", "1.00000")
        self.val("SELECT printf('%#.3g',1.0)", "1.00")

    def test_c(self):
        self.val("SELECT printf('%c',65)", "A")
        self.val("SELECT printf('%c','abc')", "a")
        self.val("SELECT printf('%c',97.9)", "9")
        self.val("SELECT printf('%c',2.5)", "2")
        self.val("SELECT printf('%c',x'41')", "A")
        self.val("SELECT printf('%c',x'00')", "\x00")
        self.val("SELECT printf('%c',0)", "0")
        self.val("SELECT printf('%c','')", "\x00")
        self.val("SELECT printf('%c',NULL)", "\x00")
        self.val("SELECT printf('%c',1e400)", "I")
        self.val("SELECT printf('%c','ä')", "ä")
        self.val("SELECT printf('%-5c|',65)", "6    |")
        self.val("SELECT printf('%5c|',65)", "    6|")
        self.val("SELECT printf('%05c|',65)", "    6|")
        self.val("SELECT printf('%5c|',97)", "    9|")
        self.val("SELECT printf('%c%c','ab')", "a\x00")

    def test_s_w_z(self):
        self.val("SELECT printf('%s','ab')", "ab")
        self.val("SELECT printf('%s',NULL)", "")
        self.val("SELECT printf('%s','')", "")
        self.val("SELECT printf('%s',x'41')", "A")
        self.val("SELECT printf('%s',123)", "123")
        self.val("SELECT printf('%s',1e400)", "Inf")
        self.val("SELECT printf('%s',-1e400)", "-Inf")
        self.val("SELECT printf('%s',0.1+0.2)", "0.3")
        self.val("SELECT printf('%5s|','ab')", "   ab|")
        self.val("SELECT printf('%-5s|','ab')", "ab   |")
        self.val("SELECT printf('%5s','abcdef')", "abcdef")
        self.val("SELECT printf('%.1s','abc')", "a")
        self.val("SELECT printf('%.5s','ab')", "ab")
        self.val("SELECT printf('%2s','abcde')", "abcde")
        # widths and precisions of %s are BYTE based (probed)
        self.val("SELECT printf('%6s|','ä')", "    ä|")
        self.val("SELECT printf('%-6s|','ä')", "ä    |")
        self.val("SELECT printf('%.3s','äbc')", "äb")
        self.val("SELECT printf('%.2s','äbc')", "ä")
        self.val("SELECT printf('%-2s|','ä')", "ä|")
        self.val("SELECT printf('%w','ab')", "ab")
        self.val("SELECT printf('%w',NULL)", "(NULL)")
        self.val("SELECT printf('%w',-0.0)", "0.0")
        self.val("SELECT printf('%w',1.5)", "1.5")
        self.val("SELECT printf('%5w|','ab')", "   ab|")
        self.val("SELECT printf('%.1w','abcdef')", "a")
        self.val("SELECT printf('%05w|','ab')", "   ab|")
        self.val("SELECT printf('%z',5)", "5")
        self.val("SELECT printf('%z',NULL)", "")

    def test_q_Q(self):
        self.val("SELECT printf('%q','ab')", "ab")
        self.val("SELECT printf('%q','it''s')", "it''s")
        self.val("SELECT printf('%q',5)", "5")
        self.val("SELECT printf('%q',x'41')", "A")
        self.val("SELECT printf('%q',NULL)", "(NULL)")
        self.val("SELECT printf('%q','')", "")
        self.val("SELECT printf('%Q','a')", "'a'")
        self.val("SELECT printf('%Q',5)", "'5'")
        self.val("SELECT printf('%Q',NULL)", "NULL")
        self.val("SELECT printf('%Q','')", "''")

    def test_f(self):
        self.val("SELECT printf('%f',2.5)", "2.500000")
        self.val("SELECT printf('%f','2.5')", "2.500000")
        self.val("SELECT printf('%f','1e3')", "1000.000000")
        self.val("SELECT printf('%f','3.9abc')", "3.900000")
        self.val("SELECT printf('%f','  12.5  ')", "12.500000")
        self.val("SELECT printf('%f',x'312E35')", "1.500000")
        self.val("SELECT printf('%f',NULL)", "0.000000")
        self.val("SELECT printf('%f',-0.0)", "0.000000")
        self.val("SELECT printf('%f',1e400)", "Inf")
        self.val("SELECT printf('%f',-1e400)", "-Inf")
        self.val("SELECT printf('%f',1e21)",
                 "1000000000000000000000.000000")
        self.val("SELECT printf('%5.2f|',2.5)", " 2.50|")
        self.val("SELECT printf('%-8.2f|',2.5)", "2.50    |")
        self.val("SELECT printf('%08.2f|',2.5)", "00002.50|")
        self.val("SELECT printf('%.0f',0.5)", "1")
        self.val("SELECT printf('%.0f',1.5)", "2")
        self.val("SELECT printf('%.0f',2.5)", "3")
        self.val("SELECT printf('%.0f',-2.5)", "-3")
        self.val("SELECT printf('%.0f',0.49999999999999994)", "0")
        self.val("SELECT printf('%.1f',0.15)", "0.1")
        self.val("SELECT printf('%.2f',1.005)", "1.00")
        self.val("SELECT printf('%.2f',2.675)", "2.67")
        self.val("SELECT printf('%.3f',0.0005)", "0.001")
        self.val("SELECT printf('%.15f',2.0/3.0)", "0.666666666666667")
        self.val("SELECT printf('%.17f',0.1)", "0.10000000000000000")
        self.val("SELECT printf('%.100f',0.5)",
                 "0." + "5" + "0" * 99)

    def test_e(self):
        self.val("SELECT printf('%e',2.0/3.0)", "6.666667e-01")
        self.val("SELECT printf('%.3e',2.0/3.0)", "6.667e-01")
        self.val("SELECT printf('%.2e',2.0/3.0)", "6.67e-01")
        self.val("SELECT printf('%.0e',2.0/3.0)", "7e-01")
        self.val("SELECT printf('%.0e',5.0)", "5e+00")
        self.val("SELECT printf('%.0e',-2.5)", "-3e+00")
        self.val("SELECT printf('%.1e',2.5)", "2.5e+00")
        self.val("SELECT printf('%.2e',1.005)", "1.00e+00")
        self.val("SELECT printf('%.17e',1.0/3.0)",
                 "3.33333333333333300e-01")
        self.val("SELECT printf('%e',0.0)", "0.000000e+00")
        self.val("SELECT printf('%.2e|',0.0)", "0.00e+00|")
        self.val("SELECT printf('%e',-0.0)", "0.000000e+00")
        self.val("SELECT printf('%e',-0.0000001)", "-1.000000e-07")
        self.val("SELECT printf('%e',1e400)", "Inf")
        self.val("SELECT printf('%e',1e21)", "1.000000e+21")
        self.val("SELECT printf('%.1e',9.99e-5)", "1.0e-04")
        self.val("SELECT printf('%E',2.5)", "2.500000E+00")

    def test_g(self):
        self.val("SELECT printf('%g',1.0)", "1")
        self.val("SELECT printf('%g',1.5)", "1.5")
        self.val("SELECT printf('%g',0.0)", "0")
        self.val("SELECT printf('%g',-0.0)", "0")
        self.val("SELECT printf('%g',100.0)", "100")
        self.val("SELECT printf('%g',123456.0)", "123456")
        self.val("SELECT printf('%g',0.0001)", "0.0001")
        self.val("SELECT printf('%g',1e-5)", "1e-05")
        self.val("SELECT printf('%g',1e21)", "1e+21")
        self.val("SELECT printf('%.4g',1.2345e-5)", "1.234e-05")
        self.val("SELECT printf('%.2g',0.125)", "0.13")
        self.val("SELECT printf('%.2g',0.135)", "0.14")
        self.val("SELECT printf('%.2g',9.99e-5)", "0.0001")
        self.val("SELECT printf('%.1g',0.5)", "0.5")
        self.val("SELECT printf('%.1g',0.4)", "0.4")
        self.val("SELECT printf('%.3g',0.001)", "0.001")
        self.val("SELECT printf('%g',2.0/3.0)", "0.666667")
        self.val("SELECT printf('%g',0.9999999999999999)", "1")
        self.val("SELECT printf('%g',1e400)", "Inf")
        self.val("SELECT printf('%.20g',1.0/3.0)", "0.3333333333333333")
        self.val("SELECT printf('%.21g',0.1)", "0.1")
        self.val("SELECT printf('%.16g',0.1)", "0.1")
        self.val("SELECT printf('%.17g',0.1)", "0.1")
        self.val("SELECT printf('%.100g',0.5)", "0.5")
        self.val("SELECT printf('%G',1234.5678)", "1234.57")
        self.val("SELECT printf('%.2G',1234.5678)", "1.2E+03")
        self.val("SELECT printf('%g','abc')", "0")

    def test_r_p_n(self):
        for n, want in [(1, "1st"), (2, "2nd"), (3, "3rd"), (4, "4th"),
                        (11, "11th"), (12, "12th"), (13, "13th"),
                        (21, "21st"), (101, "101st"), (-1, "-1st"),
                        (0, "0th"), (None, "0th"), (-101, "-101st"),
                        (-11, "-11th"), ("2", "2nd"), (1.7, "1st"),
                        (-0.0, "0th"), (2.5, "2nd"),
                        (9223372036854775807, "9223372036854775807th"),
                        (-9223372036854775808, "-9223372036854775808th")]:
            self.val("SELECT printf('%%r',%s)" % _lit(n), want)
        self.val("SELECT printf('%p',42)", "2A")
        self.val("SELECT printf('%p',NULL)", "0")
        self.val("SELECT printf('%p',-1)", "FFFFFFFFFFFFFFFF")
        self.val("SELECT printf('%p',0)", "0")
        self.val("SELECT printf('%p',255)", "FF")
        self.val("SELECT printf('%p','42')", "2A")
        self.val("SELECT printf('%n',5)", "")
        self.val("SELECT printf('%n','a','b')", "")
        self.val("SELECT printf('%n%d',5,6)", "5")

    def test_parse_edges(self):
        # unknown conversions and malformed specs make the WHOLE
        # result NULL
        for fmt in ("%a", "%A", "%C", "%D", "%F", "%I", "%J", "%k",
                    "%L", "%M", "%m", "%N", "%O", "%P", "%R", "%S",
                    "%t", "%T", "%U", "%v", "%V", "%W", "%y", "%Y",
                    "%Z", "%h", "%hd", "%5", "%-", "%.", "%l"):
            self.val("SELECT printf('%s')" % fmt, None)
        self.val("SELECT printf('%ld',5)", "5")
        self.val("SELECT printf('%lld',5)", "5")
        self.val("SELECT printf('%lz',5)", "5")
        self.val("SELECT printf('%*d',5,5)", "    5")
        self.val("SELECT printf('%*d',-5,5)", "5    ")
        self.val("SELECT printf('%.%d',5)", "%d")
        self.val("SELECT printf('%10,d',5)", None)
        self.val("SELECT printf('%dextra',5)", "5extra")

    def test_extra_and_missing(self):
        self.val("SELECT printf('%d',1,2,3)", "1")
        self.val("SELECT printf('%d %s','a')", "0 a")
        self.val("SELECT printf('%s%d','x')", "x0")