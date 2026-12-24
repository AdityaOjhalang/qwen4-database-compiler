"""Tests for task 1.3b: values, the expression evaluator, the database.

Two layers of testing:

1. Deterministic tests of every behaviour probed against SQLite 3.49.1
   (the version this Python's sqlite3 module carries): the exact value
   and type of hundreds of expressions, error cases, params, column
   names, LIMIT rules and deep chains.

2. A differential test: a fixed-seed generator builds random syntax
   trees, renders them with to_sql, runs the text in both minidb and
   Python's sqlite3, and compares column names, values and types - or
   that both sides refuse the statement (minidb only ever raises
   SQLError). The run stays well inside the time budget.
"""

import datetime
import math
import random
import sqlite3
import unittest

import minidb
from minidb import SQLError
from minidb import values
from minidb.parser import (BinaryOp, BoolLiteral, BlobLiteral, Between,
                           Case, Cast, Collate, FloatLiteral, FuncCall,
                           InList, IntegerLiteral, IsBool, IsNull,
                           NullLiteral, ResultItem, Select, StringLiteral,
                           UnaryOp, parse, to_sql)

_REF = sqlite3.connect(":memory:")
_DB = minidb.connect(":memory-test-expr")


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


# ---------------------------------------------------------------------------
# The interface
# ---------------------------------------------------------------------------

class TestInterface(Base):
    def test_connect_and_result(self):
        db = minidb.connect(":memory-x")
        self.assertIsInstance(db, minidb.Database)
        r = db.execute("SELECT 1+1 AS x, 'a'")
        self.assertEqual(r.columns, ["x", "'a'"])
        self.assertEqual(r.rows, [(2, "a")])
        self.assertEqual(r.rowcount, 1)
        db.close()

    def test_empty_statement_gives_empty_result(self):
        for sql in ("", "   ", ";", ";;", "-- only a comment",
                    "/* only a comment */", " \n "):
            r = _DB.execute(sql)
            self.assertEqual((r.columns, r.rows, r.rowcount), ([], [], 0),
                             repr(sql))

    def test_trailing_semicolon(self):
        self.val("SELECT 1;", 1)
        self.val("SELECT 2 ; ", 2)

    def test_close_is_safe(self):
        db = minidb.connect(":memory-y")
        db.close()
        db.close()


# ---------------------------------------------------------------------------
# Literals and typeof
# ---------------------------------------------------------------------------

class TestLiterals(Base):
    def test_integers(self):
        self.val("SELECT 0", 0)
        self.val("SELECT 42", 42)
        self.val("SELECT -5", -5)
        self.val("SELECT 0x10", 16)
        self.val("SELECT 0xFFFFFFFFFFFFFFFF", -1)
        self.val("SELECT 0x8000000000000000", -9223372036854775808)
        self.val("SELECT 1_000", 1000)
        self.val("SELECT 9007199254740993", 9007199254740993)

    def test_literal_beyond_int64_is_a_real(self):
        # SQLite decides at run time: a decimal literal that does not
        # fit in int64 is a REAL of its true magnitude.
        self.val("SELECT 9223372036854775808", 9.223372036854776e18)
        self.val("SELECT 18446744073709551616", 1.8446744073709552e19)
        self.val("SELECT 18446744073709551617", 1.8446744073709552e19)
        self.val("SELECT typeof(9223372036854775808)", "real")

    def test_unary_minus_folds_into_a_decimal_literal(self):
        # Probed: -(9223372036854775808) is the INTEGER INT64_MIN,
        # while -9223372036854775809 overflows the fold and is a REAL.
        self.val("SELECT -(9223372036854775808)", -9223372036854775808)
        self.val("SELECT -9223372036854775808", -9223372036854775808)
        self.val("SELECT typeof(-9223372036854775808)", "integer")
        self.val("SELECT -9223372036854775809", -9.223372036854776e18)
        self.val("SELECT -(18446744073709551617)", -1.8446744073709552e19)
        self.val("SELECT typeof(-(18446744073709551617))", "real")
        self.val("SELECT 0-9223372036854775808", -9.223372036854776e18)
        self.val("SELECT -9223372036854775808+0", -9223372036854775808)

    def test_reals(self):
        self.val("SELECT 2.5", 2.5)
        self.val("SELECT .5", 0.5)
        self.val("SELECT 5.", 5.0)
        self.val("SELECT 1e3", 1000.0)
        self.val("SELECT 1_0.5", 10.5)
        self.val("SELECT -0.0", -0.0)
        self.val("SELECT 1e400", float("inf"))
        self.val("SELECT -1e400", float("-inf"))

    def test_strings_and_blobs(self):
        self.val("SELECT 'it''s'", "it's")
        self.val("SELECT '''x'''", "'x'")
        self.val("SELECT ''", "")
        self.val("SELECT x'00ff'", b"\x00\xff")
        self.val("SELECT X'AB'", b"\xab")
        self.val("SELECT x''", b"")

    def test_null_and_bools(self):
        self.val("SELECT NULL", None)
        self.val("SELECT TRUE", 1)
        self.val("SELECT FALSE", 0)
        self.val("SELECT typeof(TRUE)", "integer")

    def test_typeof(self):
        self.val("SELECT typeof(1)", "integer")
        self.val("SELECT typeof(1.0)", "real")
        self.val("SELECT typeof('a')", "text")
        self.val("SELECT typeof(x'41')", "blob")
        self.val("SELECT typeof(NULL)", "null")
        self.val("SELECT typeof(1/2)", "integer")
        self.val("SELECT typeof(1.0/2)", "real")
        self.val("SELECT typeof(1||1)", "text")


# ---------------------------------------------------------------------------
# Arithmetic: + - * / %
# ---------------------------------------------------------------------------

class TestArithmetic(Base):
    def test_integer_arithmetic(self):
        self.val("SELECT 5/2", 2)
        self.val("SELECT -5/2", -2)
        self.val("SELECT 5/-2", -2)
        self.val("SELECT -5/-2", 2)
        self.val("SELECT 5%2", 1)
        self.val("SELECT -5%2", -1)
        self.val("SELECT 5%-2", 1)
        self.val("SELECT -5%-2", -1)
        self.val("SELECT 7%2", 1)
        self.val("SELECT -7%2", -1)
        self.val("SELECT 7%-2", 1)
        self.val("SELECT -7%-2", -1)
        self.val("SELECT -9223372036854775808%3", -2)
        self.val("SELECT -9223372036854775808%-1", 0)
        self.val("SELECT 9223372036854775807/-1", -9223372036854775807)
        self.val("SELECT 2-5", -3)
        self.val("SELECT -2*3", -6)

    def test_integer_overflow_becomes_a_real(self):
        self.val("SELECT 9223372036854775807+1", 9.223372036854776e18)
        self.val("SELECT -9223372036854775808-1", -9.223372036854776e18)
        self.val("SELECT 9223372036854775807*2", 1.8446744073709552e19)
        self.val("SELECT -9223372036854775808/-1", 9.223372036854776e18)
        self.val("SELECT 9223372036854775807+1-9223372036854775807", 0.0)
        self.val("SELECT 3037000500*3037000500", 9.22337203700025e18)
        self.val("SELECT 9223372036854775807*9223372036854775807",
                 8.507059173023462e37)
        self.val("SELECT -(0-9223372036854775807-1)", 9.223372036854776e18)

    def test_division_by_zero_and_nan_are_null(self):
        self.val("SELECT 1/0", None)
        self.val("SELECT 1%0", None)
        self.val("SELECT 5.0/0", None)
        self.val("SELECT 1/-0.0", None)
        self.val("SELECT 0.0/0.0", None)
        self.val("SELECT 5.0%0.0", None)
        self.val("SELECT 0.0%0.0", None)
        self.val("SELECT typeof(1/0)", "null")
        self.val("SELECT 1e400*0", None)
        self.val("SELECT 1e400-1e400", None)
        self.val("SELECT 1e400/1e400", None)
        self.val("SELECT 1e400*0+1", None)
        self.val("SELECT 5%'0'", None)
        self.val("SELECT 0.5%0.25", None)

    def test_real_arithmetic_is_normal(self):
        self.val("SELECT 5.5+0.5", 6.0)
        self.val("SELECT 7.9-2.5", 5.4)
        self.val("SELECT 2.5*4", 10.0)
        self.val("SELECT 5.5/2", 2.75)
        self.val("SELECT 10/4.0", 2.5)
        self.val("SELECT 7/2.0", 3.5)
        self.val("SELECT 1.0/3*3", 1.0)
        self.val("SELECT 0.1+0.2", 0.1 + 0.2)
        self.val("SELECT 0.0+0.0", 0.0)
        self.val("SELECT -0.0+0.0", 0.0)
        self.val("SELECT 0.0*-1", -0.0)
        self.val("SELECT 1e308*10", float("inf"))
        self.val("SELECT (1e308*10)/1e308", float("inf"))
        self.val("SELECT 2.0*9223372036854775807", 1.8446744073709552e19)
        self.val("SELECT 1e400+1", float("inf"))
        self.val("SELECT 1e400-1", float("inf"))
        self.val("SELECT 1e400+0", float("inf"))

    def test_percent_always_uses_int64(self):
        # Probed: % truncates and saturates its operands (1e400 % 2 is
        # 1.0 because inf saturates to INT64_MAX), and the result is a
        # REAL unless both sides were integers.
        self.val("SELECT 5.5%2", 1.0)
        self.val("SELECT -5.5%2", -1.0)
        self.val("SELECT 7.9%2.5", 1.0)
        self.val("SELECT 5.0%2.5", 1.0)
        self.val("SELECT 5.5%2.5", 1.0)
        self.val("SELECT 9%2.5", 1.0)
        self.val("SELECT 2.5%2.5", 0.0)
        self.val("SELECT -10.5%4", -2.0)
        self.val("SELECT 1e400%2", 1.0)
        self.val("SELECT 2%1e400", 2.0)
        self.val("SELECT -1e400%3", -2.0)
        self.val("SELECT -0.0%2", 0.0)
        self.val("SELECT typeof(5.5%2)", "real")
        self.val("SELECT typeof(5%2)", "integer")
        self.val("SELECT '5'%2", 1)
        self.val("SELECT typeof('5'%2)", "integer")
        self.val("SELECT '5'%'2'", 1)
        self.val("SELECT '5.5'%2", 1.0)
        self.val("SELECT 5%2.0", 1.0)
        self.val("SELECT typeof(5%2.0)", "real")

    def test_null_propagates(self):
        for op in ("+", "-", "*", "/", "%", "||", "&", "|", "<<", ">>"):
            self.val("SELECT NULL %s 1" % op, None)
            self.val("SELECT 1 %s NULL" % op, None)
            self.val("SELECT NULL %s NULL" % op, None)
        self.val("SELECT 1/NULL", None)
        self.val("SELECT NULL/0", None)


# ---------------------------------------------------------------------------
# Text and blob to number, number to text, concatenation
# ---------------------------------------------------------------------------

class TestTextNumbers(Base):
    """The numerify rules, probed: leading spaces, one sign, digits;
    an integer prefix that is not followed by a dot or a real exponent
    stays an INTEGER (even with trailing garbage: '12abc' is 12), a
    dot or exponent makes a REAL, no digits at all is the int 0."""

    def test_integer_prefixes(self):
        for text, want in [("12", 12), ("12abc", 12), (" 12 ", 12),
                           ("+12", 12), ("-5", -5), ("00012", 12),
                           ("\t12", 12), ("  -5 ", -5), ("12 ", 12),
                           ("1 2", 1), ("12e", 12), ("1e", 1),
                           ("0x1a", 0), ("0x", 0), ("07", 7),
                           ("1_2", 1)]:
            with self.subTest(text=text):
                self.val("SELECT '%s'+0" % text, want)

    def test_float_prefixes(self):
        for text, want in [("1e3", 1000.0), ("12.0", 12.0), ("1.5", 1.5),
                           ("1e3abc", 1000.0), ("12.5abc", 12.5),
                           ("1.5e3", 1500.0), (".5", 0.5), ("5.", 5.0),
                           ("1e+3", 1000.0), ("1E3", 1000.0),
                           ("+.5", 0.5), ("0.0", 0.0), ("1.2.3", 1.2),
                           ("1..2", 1.0), ("12.9e3", 12900.0)]:
            with self.subTest(text=text):
                self.val("SELECT '%s'+0" % text, want)

    def test_zero_without_digits(self):
        for text in ("abc", "", ".", ".e5", "+.", "e5", "-", "+", "--1",
                     "\u00a012"):
            with self.subTest(text=text):
                self.val("SELECT '%s'+0" % text, 0)

    def test_out_of_int64_text_is_a_real(self):
        self.val("SELECT '9223372036854775808'+0", 9.223372036854776e18)
        self.val("SELECT '-9223372036854775809'+0", -9.223372036854776e18)
        self.val("SELECT '9223372036854775807'+0", 9223372036854775807)
        self.val("SELECT '-9223372036854775808'+0", -9223372036854775808)
        self.val("SELECT '1e400'+0", float("inf"))

    def test_mixed_type_arithmetic(self):
        self.val("SELECT '12'*'3'", 36)
        self.val("SELECT '12abc'+'1'", 13)
        self.val("SELECT '1'+'12abc'", 13)
        self.val("SELECT 1.0+'1'", 2.0)
        self.val("SELECT '1'+1.0", 2.0)
        self.val("SELECT '1.5'*2", 3.0)
        self.val("SELECT typeof('12'+0)", "integer")
        self.val("SELECT typeof('1e3'+0)", "real")
        self.val("SELECT typeof('5.'+0)", "real")

    def test_blobs_go_through_the_same_scan(self):
        # Probed: a blob converts like its raw bytes as text.
        for blob, want in [(b"A", 0), (b"1", 1), (b"01", 1), (b"12", 12),
                           (b" 12", 12), (b"+1", 1), (b"900", 900),
                           (b"\xff", 0), (b"\x80", 0), (b"\x01", 0),
                           (b"", 0), (b"1a", 1)]:
            with self.subTest(blob=blob):
                self.val("SELECT x'%s'+0" % blob.hex(), want)
        self.val("SELECT typeof(x'41'+0)", "integer")
        self.val("SELECT x'31'+x'32'", 3)

    def test_float_to_text(self):
        # SQLite renders a REAL with 15 significant digits, a '.0'
        # when the mantissa has no dot, Inf/-Inf, and 0.0 for zero.
        cases = [(0.0, "0.0"), (-0.0, "0.0"), (0.5, "0.5"), (-0.5, "-0.5"),
                 (2.0, "2.0"), (1.5, "1.5"), (1000000.0, "1000000.0"),
                 (1e16, "1.0e+16"), (1e15, "1.0e+15"), (1e-5, "1.0e-05"),
                 (1e-4, "0.0001"), (3.0e-5, "3.0e-05"),
                 (0.1 + 0.2, "0.3"), (1.0 / 3.0, "0.333333333333333"),
                 (2.0 / 3.0, "0.666666666666667"),
                 (float("inf"), "Inf"), (float("-inf"), "-Inf"),
                 (5e-324, "4.94065645841247e-324"),
                 (1.7976931348623157e308, "1.79769313486232e+308"),
                 (2.2250738585072014e-308, "2.2250738585072e-308"),
                 (12345.6789, "12345.6789"), (1.5e-10, "1.5e-10"),
                 (1e100, "1.0e+100"), (1e-100, "1.0e-100"),
                 (999999999999999.0, "999999999999999.0"),
                 (1234567890123456.0, "1.23456789012346e+15"),
                 (1234567890123456789.0, "1.23456789012346e+18"),
                 (9223372036854775808.0, "9.22337203685478e+18")]
        for r, want in cases:
            with self.subTest(r=r):
                self.val("SELECT cast(%s as text)" % _sql_float(r), want)

    def test_int_to_text(self):
        self.val("SELECT ''||12", "12")
        self.val("SELECT ''||-9223372036854775808", "-9223372036854775808")
        self.val("SELECT cast(1 as text)", "1")

    def test_concatenation(self):
        self.val("SELECT '5'||'6'", "56")
        self.val("SELECT 'a'||1", "a1")
        self.val("SELECT 1||'a'", "1a")
        self.val("SELECT 1.5||'x'", "1.5x")
        self.val("SELECT 1||2||3", "123")
        self.val("SELECT typeof(1||1)", "text")
        self.val("SELECT x'41'||1", "A1")
        self.val("SELECT ''||(1.0/3.0)", "0.333333333333333")
        self.val("SELECT ''||(0.1+0.2)", "0.3")
        self.val("SELECT ''||1e400", "Inf")
        self.val("SELECT ''||(9223372036854775807+1)", "9.22337203685478e+18")
        self.val("SELECT ''||(1/3)", "0")
        self.val("SELECT NULL||1", None)
        self.val("SELECT 1||NULL", None)

    def test_blob_concatenation_keeps_raw_bytes(self):
        # Undecodable bytes survive through surrogateescape; length
        # and typeof still see the right things.
        r = _DB.execute("SELECT x'41'||x'42'")
        self.assertEqual(r.rows, [("AB",)])
        self.assertEqual(_DB.execute("SELECT length(x'ff')").rows, [(1,)])
        self.assertEqual(_DB.execute("SELECT typeof(cast(x'ff' as text))")
                         .rows, [("text",)])
        self.assertEqual(_DB.execute("SELECT length(cast(x'ff' as text))")
                         .rows, [(1,)])


def _sql_float(r):
    if r != r:
        return "NULL"
    if r == math.inf:
        return "1e400"
    if r == -math.inf:
        return "-1e400"
    return repr(r)


# ---------------------------------------------------------------------------
# Comparisons
# ---------------------------------------------------------------------------

class TestComparisons(Base):
    def test_type_order(self):
        self.val("SELECT 1<'a'", 1)
        self.val("SELECT 'a'<1", 0)
        self.val("SELECT x''<1", 0)
        self.val("SELECT 1=x''", 0)
        self.val("SELECT x'41'='a'", 0)
        self.val("SELECT 'a'=x'61'", 0)
        self.val("SELECT 1<2.5", 1)
        self.val("SELECT 1.0=1", 1)
        self.val("SELECT '1'=1", 0)
        self.val("SELECT x'01'=1", 0)

    def test_int_and_real_compare_exactly(self):
        # Probed: an int64 next to a real compares exactly, not via
        # its double.
        self.val("SELECT 9223372036854775807=9.223372036854776e18", 0)
        self.val("SELECT 9223372036854775807<9.223372036854776e18", 1)
        self.val("SELECT 9007199254740993=9007199254740993.0", 0)
        self.val("SELECT 9007199254740992=9007199254740993.0", 1)
        self.val("SELECT -9223372036854775808=-9.223372036854776e18", 1)
        self.val("SELECT 2147483647=2147483647.5", 0)
        self.val("SELECT 0.1+0.2=0.3", 0)
        self.val("SELECT -0.0=0.0", 1)
        self.val("SELECT -0.0<0.0", 0)
        self.val("SELECT 1e400>1e308", 1)
        self.val("SELECT 1e400=1e400", 1)
        self.val("SELECT 1e400<0", 0)

    def test_null_comparisons_are_null(self):
        for op in ("=", "==", "!=", "<>", "<", "<=", ">", ">="):
            self.val("SELECT NULL %s 1" % op, None)
            self.val("SELECT 1 %s NULL" % op, None)
        self.val("SELECT NULL=NULL", None)

    def test_relational_operators(self):
        self.val("SELECT 1<2", 1)
        self.val("SELECT 2<=2", 1)
        self.val("SELECT 3>2", 1)
        self.val("SELECT 3>=4", 0)
        self.val("SELECT 'a'<'B'", 0)
        self.val("SELECT 'a'='A'", 0)
        self.val("SELECT 1==1", 1)
        self.val("SELECT 1!=1", 0)
        self.val("SELECT 1<>2", 1)

    def test_is_forms(self):
        self.val("SELECT NULL IS NULL", 1)
        self.val("SELECT 1 IS 1", 1)
        self.val("SELECT 1 IS NOT 2", 1)
        self.val("SELECT 1 IS DISTINCT FROM 2", 1)
        self.val("SELECT NULL IS DISTINCT FROM NULL", 0)
        self.val("SELECT 1 IS DISTINCT FROM NULL", 1)
        self.val("SELECT NULL IS NOT DISTINCT FROM NULL", 1)
        self.val("SELECT 1 IS NOT DISTINCT FROM NULL", 0)
        self.val("SELECT 1 IS NOT DISTINCT FROM 1", 1)

    def test_is_distinct_from_bool_keyword(self):
        # The probed quirk: with the bare TRUE/FALSE keyword on the
        # RIGHT, the IS forms compare truth values, not values.
        self.val("SELECT 256 IS NOT DISTINCT FROM TRUE", 1)
        self.val("SELECT 2 IS NOT DISTINCT FROM TRUE", 1)
        self.val("SELECT 0.5 IS NOT DISTINCT FROM TRUE", 1)
        self.val("SELECT -1 IS NOT DISTINCT FROM TRUE", 1)
        self.val("SELECT '256' IS NOT DISTINCT FROM TRUE", 1)
        self.val("SELECT '1' IS NOT DISTINCT FROM TRUE", 1)
        self.val("SELECT 256.0 IS NOT DISTINCT FROM TRUE", 1)
        self.val("SELECT 0 IS NOT DISTINCT FROM TRUE", 0)
        self.val("SELECT 'x' IS NOT DISTINCT FROM TRUE", 0)
        self.val("SELECT 'abc' IS NOT DISTINCT FROM TRUE", 0)
        self.val("SELECT NULL IS NOT DISTINCT FROM TRUE", 0)
        self.val("SELECT 0 IS NOT DISTINCT FROM FALSE", 1)
        self.val("SELECT '0' IS NOT DISTINCT FROM FALSE", 1)
        self.val("SELECT 'a' IS NOT DISTINCT FROM FALSE", 1)
        self.val("SELECT 0.0 IS NOT DISTINCT FROM FALSE", 1)
        self.val("SELECT 1 IS NOT DISTINCT FROM FALSE", 0)
        self.val("SELECT 256 IS NOT DISTINCT FROM FALSE", 0)
        self.val("SELECT NULL IS NOT DISTINCT FROM FALSE", 0)
        self.val("SELECT 256 IS DISTINCT FROM TRUE", 0)
        self.val("SELECT 0 IS DISTINCT FROM TRUE", 1)
        # Only the bare keyword on the right: an expression that
        # yields 1, or the keyword on the left, is a plain comparison.
        self.val("SELECT 256 IS NOT DISTINCT FROM TRUE+0", 0)
        self.val("SELECT 256 IS NOT DISTINCT FROM FALSE+0", 0)
        self.val("SELECT 256 IS NOT DISTINCT FROM -TRUE", 0)
        self.val("SELECT TRUE IS NOT DISTINCT FROM '1'", 0)
        self.val("SELECT TRUE IS NOT DISTINCT FROM 1", 1)
        self.val("SELECT TRUE IS NOT DISTINCT FROM TRUE", 1)
        self.val("SELECT TRUE IS NOT DISTINCT FROM FALSE", 0)
        self.val("SELECT 256 IS NOT DISTINCT FROM (TRUE)", 1)
        self.val("SELECT 256 IS NOT DISTINCT FROM 1=1", 0)
        self.val("SELECT 256 IS NOT DISTINCT FROM NULL", 0)
        self.val("SELECT NULL IS NOT DISTINCT FROM NULL", 1)
        # BETWEEN and IN compare values even with TRUE inside.
        self.val("SELECT 256 BETWEEN TRUE AND TRUE", 0)
        self.val("SELECT 256 IN (TRUE)", 0)
        self.val("SELECT 0 IN (FALSE)", 1)
        self.val("SELECT '1' IS 1", 0)
        self.val("SELECT 1 IS 1.0", 1)
        self.val("SELECT x'01' IS 1", 0)
        self.val("SELECT typeof(1 IS 1)", "integer")

    def test_is_uses_the_collation(self):
        self.val("SELECT 'a' IS 'A' COLLATE NOCASE", 1)
        self.val("SELECT 'a' IS NOT 'A'", 1)

    def test_isnull_forms(self):
        self.val("SELECT NULL ISNULL", 1)
        self.val("SELECT 1 ISNULL", 0)
        self.val("SELECT 1 NOTNULL", 1)
        self.val("SELECT NULL NOTNULL", 0)
        self.val("SELECT NULL NOT NULL", 0)
        self.val("SELECT 1 NOT NULL", 1)
        self.val("SELECT 'a' ISNULL", 0)

    def test_is_bool_forms(self):
        # Probed: NULL is neither true nor false: NULL IS TRUE and
        # NULL IS FALSE are both 0, both negated forms are 1.
        self.val("SELECT 1 IS TRUE", 1)
        self.val("SELECT 0 IS TRUE", 0)
        self.val("SELECT NULL IS TRUE", 0)
        self.val("SELECT NULL IS FALSE", 0)
        self.val("SELECT 0 IS FALSE", 1)
        self.val("SELECT NULL IS NOT TRUE", 1)
        self.val("SELECT NULL IS NOT FALSE", 1)
        self.val("SELECT 1 IS NOT TRUE", 0)
        self.val("SELECT 1 IS NOT FALSE", 1)
        self.val("SELECT '1' IS TRUE", 1)
        self.val("SELECT 'abc' IS TRUE", 0)
        self.val("SELECT '0.0' IS TRUE", 0)
        self.val("SELECT '0.0' IS FALSE", 1)
        self.val("SELECT x'01' IS TRUE", 0)
        self.val("SELECT x'31' IS TRUE", 1)
        self.val("SELECT x'31' IS FALSE", 0)
        self.val("SELECT 2.5 IS TRUE", 1)
        self.val("SELECT -1 IS TRUE", 1)
        self.val("SELECT '' IS TRUE", 0)
        self.val("SELECT '' IS FALSE", 1)
        self.val("SELECT 3 IS NOT FALSE", 1)
        self.val("SELECT 1 IS (TRUE)", 1)
        self.val("SELECT typeof(1 IS TRUE)", "integer")


# ---------------------------------------------------------------------------
# Bitwise operators, shifts, unary operators
# ---------------------------------------------------------------------------

class TestBitwise(Base):
    def test_and_or(self):
        self.val("SELECT 5&3", 1)
        self.val("SELECT -1&255", 255)
        self.val("SELECT 5|3", 7)
        self.val("SELECT 9223372036854775807&1", 1)
        self.val("SELECT typeof(5&3)", "integer")
        self.val("SELECT NULL&1", None)
        self.val("SELECT 1|NULL", None)

    def test_real_and_text_operands_truncate_and_saturate(self):
        self.val("SELECT 3.9&1", 1)
        self.val("SELECT 3.9|1", 3)
        self.val("SELECT '3.9'|0", 3)
        self.val("SELECT '5'&3", 1)
        self.val("SELECT 'abc'&3", 0)
        self.val("SELECT '12abc'&255", 12)
        self.val("SELECT x'ff'&1", 0)
        self.val("SELECT x'31'&3", 1)
        self.val("SELECT 1e300&1", 1)
        self.val("SELECT 1e300|0", 9223372036854775807)
        self.val("SELECT -1e300&1", 0)
        self.val("SELECT typeof(1.0&1)", "integer")
        self.val("SELECT typeof('5'&3)", "integer")

    def test_text_uses_the_prefix_parse_not_numerify(self):
        # The int64 conversion of text stops at the first non-digit
        # (probed): '1e3' is 1 here, not the 1000.0 of numerify.
        self.val("SELECT '1e3'&1", 1)
        self.val("SELECT '12e3'&1", 0)
        self.val("SELECT '1E3'&1", 1)
        self.val("SELECT '1e'&1", 1)
        self.val("SELECT '.5e3'&1", 0)
        self.val("SELECT ' 7 '|0", 7)
        self.val("SELECT x'316533'&1", 1)          # the blob '1e3'
        self.val("SELECT '9223372036854775808'&1", 1)
        self.val("SELECT typeof('1e3'&1)", "integer")
        self.val("SELECT ~'1e3'", -2)
        self.val("SELECT '1e3'<<1", 2)
        self.val("SELECT '1e3'>>0", 1)
        # A real saturates the same way (probed: 1e19 & 1 is 1, so a
        # real past INT64_MAX becomes INT64_MAX, and 1 & 1e19 is 1).
        self.val("SELECT 1e19&1", 1)
        self.val("SELECT 1&1e19", 1)
        self.val("SELECT -1e19&1", 0)
        self.val("SELECT 1e400&1", 1)
        self.val("SELECT -1e400&1", 0)

    def test_percent_of_prefix_parsed_text(self):
        # % takes the same int64 conversion; the result type still
        # follows the numerified sides (probed: '1e3' % 2 is 1.0 -
        # the value 1 % 2, but a REAL because '1e3' is not an integer
        # to numerify).
        self.val("SELECT '1e3'%2", 1.0)
        self.val("SELECT '12e3'%2", 0.0)
        self.val("SELECT '9223372036854775808'%2", 1.0)
        self.val("SELECT typeof('1e3'%2)", "real")
        self.val("SELECT '12'%'2'", 0)
        self.val("SELECT typeof('12'%'2')", "integer")
        self.val("SELECT x'3132'%2", 0)
        self.val("SELECT ' 7 '%2", 1)

    def test_shifts_wrap_and_saturate(self):
        self.val("SELECT 1<<62", 4611686018427387904)
        self.val("SELECT 1<<63", -9223372036854775808)
        self.val("SELECT -1<<63", -9223372036854775808)
        self.val("SELECT 5<<63", -9223372036854775808)
        self.val("SELECT 9223372036854775807<<1", -2)
        self.val("SELECT -9223372036854775808<<1", 0)
        self.val("SELECT 255<<56", -72057594037927936)
        self.val("SELECT 1<<31", 2147483648)
        self.val("SELECT 1<<62|1", 4611686018427387905)
        self.val("SELECT 3.9<<62", -4611686018427387904)
        self.val("SELECT 1e300<<1", -2)

    def test_shifts_of_64_or_more_are_zero(self):
        self.val("SELECT 1<<64", 0)
        self.val("SELECT 1<<65", 0)
        self.val("SELECT 1<<66", 0)
        self.val("SELECT 5<<64", 0)
        self.val("SELECT -1<<64", 0)
        self.val("SELECT 5>>64", 0)
        self.val("SELECT 255>>8", 0)

    def test_negative_shifts_swap_direction(self):
        # Probed: 5 << -1 is 5 >> 1 = 2, 5 >> -1 is 5 << 1 = 10.
        self.val("SELECT 5<<-1", 2)
        self.val("SELECT 5>>-1", 10)
        self.val("SELECT -1<<-1", -1)
        self.val("SELECT 2<<-3", 0)
        self.val("SELECT 7>>-2", 28)
        self.val("SELECT 9>>-2", 36)
        self.val("SELECT 3<<-2", 0)
        self.val("SELECT -1<<-2", -1)
        self.val("SELECT 1<<-63", 0)
        self.val("SELECT 1<<-64", 0)
        self.val("SELECT 1>>-64", 0)
        self.val("SELECT 1<<-65", 0)
        self.val("SELECT 5<<-64", 0)
        self.val("SELECT 0<<-1", 0)
        self.val("SELECT 1<<-9223372036854775808", 0)
        self.val("SELECT typeof(5<<-1)", "integer")

    def test_shift_counts_are_clamped_at_63(self):
        # SQLite clamps a shift count to 63 (probed): a left shift of
        # 64 or more loses every bit (0), a right shift keeps the sign
        # bit - it becomes an arithmetic >> 63, so -1 >> 100 is -1.
        self.val("SELECT -1<<64", 0)
        self.val("SELECT -1<<100", 0)
        self.val("SELECT -7<<100", 0)
        self.val("SELECT -1<<123456789", 0)
        self.val("SELECT 5<<1000", 0)
        self.val("SELECT -12345678901234<<100", 0)
        # A right shift of 64 or more keeps the sign (>> 63).
        self.val("SELECT -1>>64", -1)
        self.val("SELECT -1>>100", -1)
        self.val("SELECT -1>>123456789", -1)
        self.val("SELECT -7>>100", -1)
        self.val("SELECT -7>>1000", -1)
        self.val("SELECT -12345678901234>>64", -1)
        self.val("SELECT -12345678901234>>100", -1)
        # A positive value still clamps to 0 (5 >> 63 is 0).
        self.val("SELECT 5>>64", 0)
        self.val("SELECT 12345678901234>>64", 0)
        # A negative count swaps the direction first, then clamps.
        self.val("SELECT -1<<-64", -1)        # -1 >> 64 -> -1
        self.val("SELECT -1<<-100", -1)
        self.val("SELECT -7<<-100", -1)       # -7 >> 100 -> -1
        self.val("SELECT -1>>-64", 0)         # -1 << 64 -> 0
        self.val("SELECT -1>>-100", 0)
        self.val("SELECT 5<<-64", 0)          # 5 >> 64 -> 0
        self.val("SELECT 5>>-64", 0)          # 5 << 64 -> 0
        # A huge count from a real saturates to INT64_MAX, then clamps.
        self.val("SELECT -1>>1e30", -1)
        self.val("SELECT -1<<1e30", 0)
        self.val("SELECT -1>>63.5", -1)
        self.val("SELECT -1>>1e-2", -1)       # count 0
        self.val("SELECT typeof(-1>>100)", "integer")
        self.val("SELECT typeof(-7>>-100)", "integer")

    def test_shift_operands_convert(self):
        self.val("SELECT '2'<<'3'", 16)
        self.val("SELECT 1.5<<1", 2)
        self.val("SELECT 1<<1.5", 2)
        self.val("SELECT 3.9>>1", 1)
        self.val("SELECT x'31'>>0", 1)
        self.val("SELECT -1.5>>1", -1)

    def test_right_shift_is_arithmetic(self):
        self.val("SELECT -1>>1", -1)
        self.val("SELECT -5>>1", -3)
        self.val("SELECT -9223372036854775808>>1", -4611686018427387904)
        self.val("SELECT -2147483648>>31", -1)
        self.val("SELECT -5<<2", -20)

    def test_unary_operators(self):
        self.val("SELECT -5", -5)
        self.val("SELECT +1.5", 1.5)
        self.val("SELECT ~1", -2)
        self.val("SELECT NOT 1", 0)
        self.val("SELECT NOT 0", 1)
        self.val("SELECT NOT NULL", None)
        self.val("SELECT NOT 'abc'", 1)
        self.val("SELECT NOT 2", 0)
        self.val("SELECT NOT '2abc'", 0)
        self.val("SELECT NOT x'31'", 0)
        self.val("SELECT NOT x'01'", 1)
        self.val("SELECT - -5", 5)
        self.val("SELECT ~~5", 5)
        self.val("SELECT ~1.0", -2)
        self.val("SELECT ~3.9", -4)
        self.val("SELECT ~2.5", -3)
        self.val("SELECT ~2.0", -3)
        self.val("SELECT ~-1.5", 0)
        self.val("SELECT ~1e300", -9223372036854775808)
        self.val("SELECT ~(9223372036854775807)", -9223372036854775808)
        self.val("SELECT ~(-9223372036854775808)", 9223372036854775807)
        self.val("SELECT ~'5'", -6)
        self.val("SELECT ~'abc'", -1)
        self.val("SELECT ~x'41'", -1)
        self.val("SELECT ~NULL", None)
        self.val("SELECT -NULL", None)

    def test_unary_minus_on_text(self):
        self.val("SELECT -'5'", -5)
        self.val("SELECT -'5abc'", -5)
        self.val("SELECT -'abc'", 0)
        self.val("SELECT -x'41'", 0)
        self.val("SELECT -'  -3'", 3)
        self.val("SELECT -'-5'", 5)
        self.val("SELECT -'5.5'", -5.5)
        self.val("SELECT typeof(-'5')", "integer")
        self.val("SELECT -'-9223372036854775808'", 9.223372036854776e18)
        self.val("SELECT -'9223372036854775808'", -9.223372036854776e18)

    def test_unary_plus_converts_nothing(self):
        # Probed: +'2' stays text, +x'41' stays a blob.
        self.val("SELECT +'2'", "2")
        self.val("SELECT typeof(+'2')", "text")
        self.val("SELECT +x'41'", b"A")
        self.val("SELECT typeof(+x'41')", "blob")
        self.val("SELECT +1", 1)
        self.val("SELECT +NULL", None)
        self.val("SELECT -' 5'", -5)
        self.val("SELECT -'  -3'", 3)
        self.val("SELECT -' 5'+'5'", 0)


# ---------------------------------------------------------------------------
# Three-valued logic: AND, OR, BETWEEN, IN
# ---------------------------------------------------------------------------

class TestThreeValued(Base):
    def test_and_or(self):
        self.val("SELECT 1 AND 0", 0)
        self.val("SELECT 1 AND 1", 1)
        self.val("SELECT 1 AND 2", 1)
        self.val("SELECT 3 OR 0", 1)
        self.val("SELECT 0 OR 0", 0)
        self.val("SELECT -1 AND -2", 1)
        self.val("SELECT typeof(1 AND 1)", "integer")
        self.val("SELECT 'abc' AND 1", 0)
        self.val("SELECT '2abc' AND 1", 1)
        self.val("SELECT 0 OR 'abc'", 0)
        self.val("SELECT 1 OR 'abc'", 1)
        self.val("SELECT x'31' AND 1", 1)
        self.val("SELECT x'31' OR 0", 1)
        self.val("SELECT 1e400 AND 1", 1)
        self.val("SELECT 1e400 OR 0", 1)

    def test_three_valued_null(self):
        self.val("SELECT 1 AND NULL", None)
        self.val("SELECT NULL AND 1", None)
        self.val("SELECT 0 AND NULL", 0)
        self.val("SELECT NULL AND 0", 0)
        self.val("SELECT NULL OR 1", 1)
        self.val("SELECT 1 OR NULL", 1)
        self.val("SELECT NULL OR 0", None)
        self.val("SELECT NULL OR NULL", None)
        self.val("SELECT NULL AND NULL", None)

    def test_lazy_evaluation(self):
        # Probed: AND skips its right side when the left is false; OR
        # always evaluates both; an error in an unread side never
        # happens, and an error in a read side always does.
        self.val("SELECT 0 AND abs(-9223372036854775808)", 0)
        self.val("SELECT 0 AND nosuchfunc(1)", 0)
        self.val("SELECT 0 AND nosuchcol", 0)
        self.val("SELECT 1 OR 1/0", 1)
        self.val("SELECT 0 AND 1/0", 0)
        self.val("SELECT 0 AND abs()", 0)
        self.err("SELECT 1 OR abs(-9223372036854775808)")
        self.err("SELECT 1 OR nosuchcol")
        self.err("SELECT 0 OR nosuchfunc(1)")
        self.err("SELECT NULL AND abs(-9223372036854775808)")
        self.err("SELECT 1 AND nosuchcol")

    def test_between(self):
        self.val("SELECT 1 BETWEEN 0 AND 2", 1)
        self.val("SELECT 2 BETWEEN 2 AND 2", 1)
        self.val("SELECT 3 BETWEEN 1 AND 2", 0)
        self.val("SELECT 0 BETWEEN 1 AND 3", 0)
        self.val("SELECT '2' BETWEEN '1' AND '3'", 1)
        self.val("SELECT 1 BETWEEN '0' AND '2'", 0)
        self.val("SELECT '2' BETWEEN 1 AND 3", 0)
        self.val("SELECT 1 NOT BETWEEN 0 AND 2", 0)
        self.val("SELECT 3 NOT BETWEEN 1 AND 2", 1)
        self.val("SELECT NULL BETWEEN 0 AND 2", None)
        self.val("SELECT 1 BETWEEN NULL AND 2", None)
        self.val("SELECT 1 NOT BETWEEN NULL AND 2", None)
        self.val("SELECT NULL BETWEEN NULL AND NULL", None)
        self.val("SELECT typeof(1 BETWEEN 0 AND 2)", "integer")

    def test_between_evaluates_all_operands(self):
        self.err("SELECT 1 BETWEEN 0 AND abs(-9223372036854775808)")
        self.err("SELECT 2 BETWEEN abs(-9223372036854775808) AND 3")
        self.err("SELECT 0 BETWEEN 1 AND abs(-9223372036854775808)")

    def test_between_uses_collations_of_its_parts(self):
        self.val("SELECT 'a' BETWEEN 'A' AND 'Z' COLLATE NOCASE", 1)
        self.val("SELECT 'A' BETWEEN 'a' COLLATE NOCASE AND 'z'", 1)

    def test_in(self):
        self.val("SELECT 1 IN (1)", 1)
        self.val("SELECT 1 IN (2,1)", 1)
        self.val("SELECT 2 IN (1)", 0)
        self.val("SELECT 1 IN (1.0)", 1)
        self.val("SELECT 1.0 IN (1)", 1)
        self.val("SELECT 'a' IN ('a','b')", 1)
        self.val("SELECT x'61' IN ('a')", 0)
        self.val("SELECT 1 IN (x'31')", 0)
        self.val("SELECT 1 IN ()", 0)
        self.val("SELECT NULL IN ()", 0)
        self.val("SELECT NULL NOT IN ()", 1)
        self.val("SELECT typeof(1 IN (1))", "integer")

    def test_in_with_nulls(self):
        self.val("SELECT 1 IN (NULL,2)", None)
        self.val("SELECT NULL IN (NULL)", None)
        self.val("SELECT NULL IN (NULL,NULL)", None)
        self.val("SELECT 1 IN (1,NULL,0)", 1)
        self.val("SELECT 0 IN (NULL,0)", 1)
        self.val("SELECT 1 NOT IN (NULL)", None)
        self.val("SELECT NULL NOT IN (1)", None)
        self.val("SELECT 1 NOT IN (1,2)", 0)
        self.val("SELECT 'a' NOT IN ('a')", 0)
        self.val("SELECT 2 NOT IN (1,3)", 1)

    def test_in_stops_at_the_first_match(self):
        self.val("SELECT 1 IN (1, abs(-9223372036854775808))", 1)
        self.err("SELECT 0 IN (abs(-9223372036854775808), 1)")

    def test_in_uses_collations(self):
        self.val("SELECT 'a' IN ('A' COLLATE NOCASE)", 1)
        self.val("SELECT ('a' COLLATE NOCASE) IN ('A','x')", 1)


# ---------------------------------------------------------------------------
# CASE, COLLATE
# ---------------------------------------------------------------------------

class TestCaseAndCollate(Base):
    def test_case_searched(self):
        self.val("SELECT CASE WHEN 1 THEN 'a' ELSE 'b' END", "a")
        self.val("SELECT CASE WHEN 0 THEN 'a' ELSE 'b' END", "b")
        self.val("SELECT CASE WHEN NULL THEN 'a' ELSE 'b' END", "b")
        self.val("SELECT CASE WHEN 0 THEN 'a' END", None)
        self.val("SELECT CASE WHEN 2 THEN 'a' WHEN 0 THEN 'b' END", "a")
        self.val("SELECT CASE WHEN '2abc' THEN 'a' END", "a")
        self.val("SELECT CASE WHEN 'abc' THEN 'a' END", None)

    def test_case_value_form(self):
        self.val("SELECT CASE 2 WHEN 1 THEN 'a' WHEN 2 THEN 'b' END", "b")
        self.val("SELECT CASE 2 WHEN 1 THEN 'a' ELSE 'e' END", "e")
        self.val("SELECT CASE 'a' WHEN 'A' THEN 1 ELSE 2 END", 2)
        self.val("SELECT CASE NULL WHEN NULL THEN 1 ELSE 2 END", 2)
        self.val("SELECT CASE 'a' COLLATE NOCASE WHEN 'A' THEN 1 ELSE 2 END",
                 1)

    def test_case_is_lazy(self):
        self.val("SELECT CASE WHEN 1 THEN 1 ELSE abs(-9223372036854775808) END",
                 1)
        self.val("SELECT CASE WHEN 0 THEN abs(-9223372036854775808) ELSE 1 END",
                 1)
        self.err("SELECT CASE WHEN 0 THEN 1 ELSE nosuch(1) END")

    def test_case_result_carries_a_collation(self):
        # Probed: the collation of any branch reaches the comparison
        # after the CASE, even a branch that was not taken.
        self.val("SELECT CASE WHEN 1 THEN 'a' ELSE 'A' COLLATE NOCASE END = 'a'",
                 1)
        self.val("SELECT CASE WHEN 0 THEN 'a' ELSE 'A' COLLATE NOCASE END = 'a'",
                 1)
        self.val("SELECT CASE WHEN 0 THEN 'a' COLLATE NOCASE ELSE 'A' END = 'a'",
                 1)

    def test_collate_binary_nocase_rtrim(self):
        self.val("SELECT 'a'='a' COLLATE BINARY", 1)
        self.val("SELECT 'a'='A' COLLATE BINARY", 0)
        self.val("SELECT 'a'='A' COLLATE NOCASE", 1)
        self.val("SELECT 'a'='a' COLLATE nocase", 1)
        self.val("SELECT \"A\"='a' COLLATE 'NOCASE'", 1)
        self.val("SELECT 'a '='a' COLLATE RTRIM", 1)
        self.val("SELECT 'a'='a  ' COLLATE RTRIM", 1)
        self.val("SELECT 'a'>'a ' COLLATE RTRIM", 0)
        self.val("SELECT 'a\t'='a' COLLATE RTRIM", 0)
        self.val("SELECT 1 COLLATE NOCASE=1", 1)
        self.val("SELECT 1 COLLATE RTRIM+1", 2)
        self.val("SELECT 'b'<'A' COLLATE NOCASE", 0)
        self.val("SELECT 'B'<'a' COLLATE NOCASE", 0)
        self.val("SELECT 'a'>'B' COLLATE NOCASE", 0)

    def test_nocase_folds_ascii_only(self):
        self.val("SELECT 'Ä'='ä' COLLATE NOCASE", 0)
        self.val("SELECT 'ä'='A' COLLATE NOCASE", 0)
        self.val("SELECT 'ß'='SS' COLLATE NOCASE", 0)

    def test_collation_propagation(self):
        self.val("SELECT ('a' || 'B') COLLATE NOCASE = 'aB'", 1)
        self.val("SELECT ('a' || 'b') COLLATE NOCASE = 'AB'", 1)
        self.val("SELECT cast('a' COLLATE NOCASE AS TEXT) = 'A'", 1)
        self.val("SELECT 'a' COLLATE NOCASE = 'A' COLLATE RTRIM", 1)

    def test_unknown_collation_is_an_error_where_used(self):
        # Probed: the name is only looked at by a comparison.
        self.val("SELECT 1 COLLATE bogus", 1)
        self.val("SELECT 'a' COLLATE bogus", "a")
        self.val("SELECT 0 AND 1 COLLATE bogus", 0)
        self.err("SELECT 1 COLLATE bogus = 1")
        self.err("SELECT 1 COLLATE bogus IS 1")
        self.err("SELECT 'a' IN ('a' COLLATE bogus)")
        # On its own an unknown collation name is never looked at.
        self.val("SELECT 'a' COLLATE nosuchcollation", "a")


# ---------------------------------------------------------------------------
# CAST
# ---------------------------------------------------------------------------

class TestCast(Base):
    def test_to_text(self):
        self.val("SELECT cast(1 as text)", "1")
        self.val("SELECT cast(1.5 as text)", "1.5")
        self.val("SELECT cast(-0.0 as text)", "0.0")
        self.val("SELECT cast(1e16 as text)", "1.0e+16")
        self.val("SELECT cast(x'41' as text)", "A")
        self.val("SELECT cast('ab' as text)", "ab")
        self.val("SELECT cast(NULL as text)", None)

    def test_to_int(self):
        self.val("SELECT cast(1.5 as int)", 1)
        self.val("SELECT cast(2.5 as int)", 2)
        self.val("SELECT cast(-2.5 as int)", -2)
        self.val("SELECT cast('2.9' as int)", 2)
        self.val("SELECT cast('-2.9' as int)", -2)
        self.val("SELECT cast('12abc' as int)", 12)
        self.val("SELECT cast('  12' as int)", 12)
        self.val("SELECT cast('  -12.7 ' as int)", -12)
        self.val("SELECT cast('\t12' as int)", 12)
        self.val("SELECT cast('1 2' as int)", 1)
        self.val("SELECT cast('0012' as int)", 12)
        self.val("SELECT cast('12.9e3' as int)", 12)
        self.val("SELECT cast('' as int)", 0)
        self.val("SELECT cast('abc' as int)", 0)
        self.val("SELECT cast('0x1a' as int)", 0)
        self.val("SELECT cast('+-12' as int)", 0)
        self.val("SELECT cast('-+12' as int)", 0)
        self.val("SELECT cast(' + 12' as int)", 0)
        self.val("SELECT cast(9223372036854775808 as int)",
                 9223372036854775807)
        self.val("SELECT cast(1e19 as integer)", 9223372036854775807)
        self.val("SELECT cast(-1e19 as integer)", -9223372036854775808)
        self.val("SELECT cast(1e300 as integer)", 9223372036854775807)
        self.val("SELECT cast(-1e300 as integer)", -9223372036854775808)
        self.val("SELECT cast('9223372036854775807' as int)",
                 9223372036854775807)
        self.val("SELECT cast('-9223372036854775808' as int)",
                 -9223372036854775808)
        self.val("SELECT cast('-9223372036854775809' as int)",
                 -9223372036854775808)
        self.val("SELECT cast('99999999999999999999' as int)",
                 9223372036854775807)
        self.val("SELECT cast(x'31' as integer)", 1)
        self.val("SELECT cast(x'3132' as integer)", 12)
        self.val("SELECT cast(x'41' as integer)", 0)
        self.val("SELECT cast(x'392E35' as int)", 9)
        self.val("SELECT typeof(cast(2.0 as int))", "integer")
        self.val("SELECT cast(2.0 as int)+0", 2)

    def test_to_real(self):
        self.val("SELECT cast(1 as real)", 1.0)
        self.val("SELECT cast('2' as real)", 2.0)
        self.val("SELECT cast('2.9' as real)", 2.9)
        self.val("SELECT cast('abc' as real)", 0.0)
        self.val("SELECT cast('12abc' as real)", 12.0)
        self.val("SELECT cast(' 2 ' as real)", 2.0)
        self.val("SELECT cast('+2' as real)", 2.0)
        self.val("SELECT cast('1e3' as real)", 1000.0)
        self.val("SELECT cast('.5' as real)", 0.5)
        self.val("SELECT cast('5.' as real)", 5.0)
        self.val("SELECT cast('  1e3  ' as real)", 1000.0)
        self.val("SELECT cast('inf' as real)", 0.0)
        self.val("SELECT cast('1e400' as real)", float("inf"))
        self.val("SELECT cast('-1e400' as real)", float("-inf"))
        self.val("SELECT cast(x'31' as real)", 1.0)
        self.val("SELECT cast(9223372036854775807 as real)",
                 9.223372036854776e18)
        # A leading '-' makes a zero result negative zero (probed):
        # the sign applies even when no digits follow it.
        self.val("SELECT cast('-0' as real)", -0.0)
        self.val("SELECT cast('-' as real)", -0.0)
        self.val("SELECT cast('-0.0' as real)", -0.0)
        self.val("SELECT cast(' - 3' as real)", -0.0)
        self.val("SELECT cast('-x' as real)", -0.0)
        self.val("SELECT cast(x'2D' as real)", -0.0)      # the blob '-'
        self.val("SELECT cast('+0' as real)", 0.0)
        self.val("SELECT cast('0' as real)", 0.0)
        self.val("SELECT cast('-1e-400' as real)", -0.0)  # underflow keeps sign
        self.val("SELECT typeof(cast('-0' as real))", "real")

    def test_to_blob(self):
        # Probed: a number becomes the bytes of its text.
        self.val("SELECT cast(1 as blob)", b"1")
        self.val("SELECT cast(1.5 as blob)", b"1.5")
        self.val("SELECT cast(2.0 as blob)", b"2.0")
        self.val("SELECT cast(-0.5 as blob)", b"-0.5")
        self.val("SELECT cast('ab' as blob)", b"ab")
        self.val("SELECT cast('ä' as blob)", "ä".encode("utf-8"))
        self.val("SELECT cast(x'41' as blob)", b"A")
        self.val("SELECT typeof(cast(1 as blob))", "blob")

    def test_affinities(self):
        # INT anywhere in the name; CHAR/CLOB/TEXT; BLOB; REAL/FLOAT/
        # DOUBLE; everything else (NUMERIC, DATE, BOOLEAN, unknown,
        # empty) keeps numbers and numerifies text.
        self.val("SELECT cast(1.9 as int8)", 1)
        self.val("SELECT cast(1.5 as int2)", 1)
        self.val("SELECT cast(1 as unsigned big int)", 1)
        self.val("SELECT cast(1.5 as DOUBLE)", 1.5)
        self.val("SELECT cast(1.5 as double precision)", 1.5)
        self.val("SELECT cast(1 as FLOAT)", 1.0)
        self.val("SELECT cast(1 as char)", "1")
        self.val("SELECT cast(1 as clob)", "1")
        self.val("SELECT cast(1.5 as VARCHAR)", "1.5")
        self.val("SELECT cast(1 as VARCHAR(255))", "1")
        self.val("SELECT cast(1 as text(10))", "1")
        self.val("SELECT cast(1 as nvarchar(10))", "1")
        self.val("SELECT cast(1 as varying character)", "1")
        self.val("SELECT cast(1 as native character)", "1")
        self.val("SELECT cast(1.5 as numeric)", 1.5)
        self.val("SELECT cast('1.5' as numeric)", 1.5)
        self.val("SELECT cast(2 as numeric)", 2)
        self.val("SELECT cast('12' as numeric)", 12)
        self.val("SELECT cast(5 as DECIMAL(10,5))", 5)
        self.val("SELECT cast(1 as date)", 1)
        self.val("SELECT cast(1.5 as date)", 1.5)
        self.val("SELECT cast('2024-01-01' as date)", 2024)
        self.val("SELECT cast('abc' as date)", 0)
        self.val("SELECT cast('1.7' as date)", 1.7)
        self.val("SELECT cast(1 as datetime)", 1)
        self.val("SELECT cast(1 as time)", 1)
        self.val("SELECT cast(1.5 as timestamp)", 1.5)
        self.val("SELECT cast(1 as INTERVAL)", 1)
        self.val("SELECT cast(1 as BOOLEAN)", 1)
        self.val("SELECT cast(0 as boolean)", 0)
        self.val("SELECT cast(1.5 as boolean)", 1.5)
        self.val("SELECT cast('t' as boolean)", 0)
        self.val("SELECT cast('abc' as boolean)", 0)
        self.val("SELECT cast(1 as STRING)", 1)
        self.val("SELECT cast(1.5 as STRING)", 1.5)
        self.val("SELECT cast('abc' as STRING)", 0)
        self.val("SELECT cast('1.7' as STRING)", 1.7)
        self.val("SELECT cast(1 as NOTE)", 1)
        self.val("SELECT cast('12' as NOTE)", 12)
        self.val("SELECT cast(1 as INT)", 1)
        self.val("SELECT cast(1 as Int)", 1)
        self.val("SELECT cast(1 as REAL)", 1.0)
        self.val("SELECT cast(1 as Float)", 1.0)
        self.val("SELECT cast(1 as 'integer')", 1)
        self.val("SELECT cast(1 as \"integer\")", 1)

    def test_cast_of_null_and_empty_type(self):
        self.val("SELECT cast(NULL as int)", None)
        self.val("SELECT cast(NULL as blob)", None)
        self.val("SELECT cast(1 as)", 1)
        self.val("SELECT cast(1.5 as)", 1.5)
        self.val("SELECT cast('ab' as)", 0)
        self.val("SELECT cast(x'41' as)", 0)

    def test_numeric_affinity_of_blobs(self):
        self.val("SELECT cast(x'31' as numeric)", 1)
        self.val("SELECT cast(x'ff' as numeric)", 0)
        self.val("SELECT cast(x'392E35' as numeric)", 9.5)
        self.val("SELECT cast('12abc' as numeric)", 12)

    def test_numeric_promotion_of_whole_text(self):
        # A numerified REAL that is a whole number inside the promotion
        # window [-2^51, 2^51) becomes an INTEGER (probed); outside the
        # window, a REAL input, or an infinity it stays a REAL.
        # Exponent and decimal texts promote.
        self.val("SELECT cast('1e2' as numeric)", 100)
        self.val("SELECT cast('1e3' as numeric)", 1000)
        self.val("SELECT cast('3.0' as numeric)", 3)
        self.val("SELECT cast('12.5e2' as numeric)", 1250)
        self.val("SELECT cast('5.e3' as numeric)", 5000)
        self.val("SELECT cast('-1.5e2' as numeric)", -150)
        self.val("SELECT cast('8.000' as numeric)", 8)
        self.val("SELECT cast('  12.5e2' as numeric)", 1250)
        self.val("SELECT cast('1e2abc' as numeric)", 100)
        self.val("SELECT cast('-0.0' as numeric)", 0)
        self.val("SELECT typeof(cast('1e2' as numeric))", "integer")
        self.val("SELECT typeof(cast('3.0' as numeric))", "integer")
        # The promotion window: whole numbers inside [-2^51, 2^51)
        # promote, at or past it they stay real; -2^51 itself promotes.
        self.val("SELECT cast('2251799813685247.0' as numeric)",
                 2251799813685247)
        self.val("SELECT cast('-2251799813685248.0' as numeric)",
                 -2251799813685248)
        self.val("SELECT cast('2251799813685248.0' as numeric)",
                 2251799813685248.0)
        self.val("SELECT cast('-2251799813685249.0' as numeric)",
                 -2251799813685249.0)
        self.val("SELECT typeof(cast('2251799813685248.0' as numeric))",
                 "real")
        # Whole texts outside the window stay real.
        self.val("SELECT cast('1e16' as numeric)", 1e16)
        self.val("SELECT cast('1e19' as numeric)", 1e19)
        self.val("SELECT cast('9223372036854775808' as numeric)",
                 9.223372036854776e18)
        self.val("SELECT cast('4503599627370496.0' as numeric)",
                 4503599627370496.0)
        self.val("SELECT typeof(cast('1e16' as numeric))", "real")
        # Non-whole and infinite texts stay real.
        self.val("SELECT cast('3.5' as numeric)", 3.5)
        self.val("SELECT cast('1e-2' as numeric)", 0.01)
        self.val("SELECT cast('1e400' as numeric)", float("inf"))
        # A REAL input never promotes.
        self.val("SELECT cast(3.0 as numeric)", 3.0)
        self.val("SELECT cast(-0.0 as numeric)", -0.0)
        self.val("SELECT cast(1e2 as numeric)", 100.0)
        self.val("SELECT typeof(cast(3.0 as numeric))", "real")
        # Blobs promote like text.
        self.val("SELECT cast(x'31322E30' as numeric)", 12)   # '12.0'
        self.val("SELECT cast(x'316532' as numeric)", 100)    # '1e2'
        self.val("SELECT cast(x'312E35' as numeric)", 1.5)    # '1.5'
        # Other numeric-affinity type names promote the same way.
        self.val("SELECT cast('1e2' as date)", 100)
        self.val("SELECT cast('3.0' as boolean)", 3)
        self.val("SELECT cast('1e2' as decimal(10,5))", 100)
        self.val("SELECT cast('3.0' as)", 3)


# ---------------------------------------------------------------------------
# Functions
# ---------------------------------------------------------------------------

class TestFunctions(Base):
    def test_names_are_case_insensitive(self):
        self.val("SELECT ABS(-1)", 1)
        self.val("SELECT Abs(-1)", 1)
        self.val("SELECT abs(-1)", 1)
        self.val("SELECT LENGTH('ab')", 2)
        self.val("SELECT TYPEOF(1)", "integer")
        self.val('SELECT "abs"(-1)', 1)

    def test_abs(self):
        self.val("SELECT abs(-5)", 5)
        self.val("SELECT abs(5)", 5)
        self.val("SELECT abs(0)", 0)
        self.val("SELECT abs(-0)", 0)
        self.val("SELECT abs(-2147483648)", 2147483648)
        self.val("SELECT typeof(abs(1))", "integer")
        self.val("SELECT typeof(abs(1.0))", "real")
        self.val("SELECT abs(5.5)", 5.5)
        self.val("SELECT abs(-5.5)", 5.5)
        self.val("SELECT abs(-9223372036854775807)", 9223372036854775807)
        self.val("SELECT abs(-0.0)", -0.0)
        self.val("SELECT abs(1e400)", float("inf"))
        self.val("SELECT abs(-1e400)", float("inf"))
        # Text and blob take the real path: never an int result, and
        # INT64_MIN through text is not an error.
        self.val("SELECT abs('-5')", 5.0)
        self.val("SELECT abs('-5.5')", 5.5)
        self.val("SELECT abs('abc')", 0.0)
        self.val("SELECT abs(x'31')", 1.0)
        self.val("SELECT abs(x'392E35')", 9.5)
        self.val("SELECT abs('-9223372036854775808')", 9.223372036854776e18)
        self.val("SELECT abs('-9223372036854775807')", 9.223372036854776e18)
        self.val("SELECT abs(NULL)", None)

    def test_abs_of_int64_min_is_an_error(self):
        self.err("SELECT abs(-9223372036854775808)")
        self.val("SELECT 0 AND abs(-9223372036854775808)", 0)

    def test_length(self):
        self.val("SELECT length('abc')", 3)
        self.val("SELECT length('älä')", 3)
        self.val("SELECT length('')", 0)
        self.val("SELECT length(12)", 2)
        self.val("SELECT length(-12)", 3)
        self.val("SELECT length(1.5)", 3)
        self.val("SELECT length(0.0)", 3)
        self.val("SELECT length(-0.0)", 3)
        self.val("SELECT length(1e16)", 7)          # '1.0e+16'
        self.val("SELECT length(cast(1e16 as text))", 7)
        self.val("SELECT length(x'0102')", 2)
        self.val("SELECT length(x'ff')", 1)
        self.val("SELECT length(''||1e400)", 3)     # 'Inf'
        self.val("SELECT length(NULL)", None)
        self.val("SELECT typeof(length(1))", "integer")

    def test_coalesce(self):
        self.val("SELECT coalesce(NULL, NULL, 3)", 3)
        self.val("SELECT coalesce(1, 2, 3)", 1)
        self.val("SELECT coalesce(NULL, NULL)", None)
        self.val("SELECT coalesce(NULL, 'a')", "a")
        # Probed: coalesce needs at least two arguments.
        self.err("SELECT coalesce()")
        self.err("SELECT coalesce(1)")
        # Lazy: the rest is not read once one is non-NULL.
        self.val("SELECT coalesce(1, abs(-9223372036854775808))", 1)
        self.err("SELECT coalesce(NULL, abs(-9223372036854775808))")

    def test_ifnull(self):
        self.val("SELECT ifnull(1,2)", 1)
        self.val("SELECT ifnull(NULL,2)", 2)
        self.val("SELECT ifnull(NULL,NULL)", None)
        self.err("SELECT ifnull(1)")
        self.err("SELECT ifnull(1,2,3)")
        self.val("SELECT ifnull(NULL, abs(-1))", 1)
        self.err("SELECT ifnull(NULL, abs(-9223372036854775808))")

    def test_nullif(self):
        self.val("SELECT nullif(1,1)", None)
        self.val("SELECT nullif(1,2)", 1)
        self.val("SELECT nullif(NULL,1)", None)
        self.val("SELECT nullif(1,NULL)", 1)
        self.val("SELECT nullif(NULL,NULL)", None)
        self.val("SELECT nullif(1,1.0)", None)
        self.val("SELECT nullif('a','a')", None)
        self.val("SELECT nullif('a','A')", "a")
        self.val("SELECT nullif(1,2.0)", 1)
        # nullif evaluates BOTH arguments (probed: nullif(NULL,
        # abs(INT64_MIN)) is the "integer overflow" error).
        self.err("SELECT nullif(NULL,abs(-9223372036854775808))")
        self.err("SELECT nullif(1,abs(-9223372036854775808))")
        self.err("SELECT nullif(1)")
        self.err("SELECT nullif(1,2,3)")

    def test_iif(self):
        self.val("SELECT iif(1,'a','b')", "a")
        self.val("SELECT iif(0,'a','b')", "b")
        self.val("SELECT iif(NULL,'a','b')", "b")
        self.val("SELECT iif(2.5,'a','b')", "a")
        self.val("SELECT iif('abc','a','b')", "b")
        # Probed: two arguments are fine (the missing else is NULL)
        # and extra ones are ignored.
        self.val("SELECT iif(1,2)", 2)
        self.val("SELECT iif(0,2)", None)
        self.val("SELECT iif(NULL,2)", None)
        self.val("SELECT iif(1,2,3,4)", 2)
        # The false branch with extras (probed): the 3rd argument with
        # three, the 4th with four or more.
        self.val("SELECT iif(0,2,3,4)", 4)
        self.val("SELECT iif(0,2,3,4,5)", 4)
        self.val("SELECT iif(0,2,3,4,5,6)", 4)
        self.val("SELECT iif(NULL,2,3,4)", 4)
        self.val("SELECT iif('x',2,3,4)", 4)
        self.err("SELECT iif()")
        self.err("SELECT iif(1)")
        # Lazy branches.
        self.val("SELECT iif(1,1,abs(-9223372036854775808))", 1)
        self.val("SELECT iif(0,abs(-9223372036854775808),1)", 1)

    def test_unknown_functions(self):
        self.err("SELECT nosuchfunc(1)")
        self.err("SELECT TRUE(1)")
        self.err("SELECT FALSE(1)")
        self.err("SELECT count(*)")
        self.err("SELECT typeof()")
        self.err("SELECT length()")
        self.err("SELECT abs()")
        self.err("SELECT abs(1,2)")
        # max, upper, round and the other names of task 1.3c exist
        # now; tests/test_functions.py covers them. count(*) stays
        # unknown: the aggregate forms are a later task.

    def test_like_and_glob(self):
        # Task 1.3c implemented LIKE and GLOB; the full coverage is
        # in tests/test_functions.py.
        self.val("SELECT 1 LIKE '1'", 1)
        self.val("SELECT 'a' NOT LIKE 'a'", 0)
        self.val("SELECT 1 GLOB '1'", 1)


# ---------------------------------------------------------------------------
# WHERE, LIMIT, OFFSET, DISTINCT
# ---------------------------------------------------------------------------

class TestStatement(Base):
    def test_where_filters_the_row(self):
        self.val("SELECT 1 WHERE 1", 1)
        self.assertEqual(_DB.execute("SELECT 1 WHERE 0").rows, [])
        self.assertEqual(_DB.execute("SELECT 1 WHERE NULL").rows, [])
        self.assertEqual(_DB.execute("SELECT 1 WHERE 'abc'").rows, [])
        self.assertEqual(_DB.execute("SELECT 1 WHERE ''").rows, [])
        self.val("SELECT 1 WHERE '2abc'", 1)
        self.val("SELECT 1 WHERE 2.5", 1)
        self.val("SELECT 1 WHERE -1", 1)
        self.val("SELECT 1 WHERE 1e400", 1)
        self.assertEqual(_DB.execute("SELECT 1 WHERE x'00'").rows, [])
        self.assertEqual(_DB.execute("SELECT 1 WHERE x'01'").rows, [])
        self.assertEqual(_DB.execute("SELECT 1 WHERE x'31'").rows, [(1,)])

    def test_result_items_are_evaluated_even_when_where_filters(self):
        # Probed: `SELECT nosuchcol WHERE 0` is an error (the item is
        # read), `SELECT 1 WHERE 0 AND nosuchfunc(1)` is not (the AND
        # never reads its right side).
        self.err("SELECT nosuchcol WHERE 0")
        self.err("SELECT 1, nosuchcol WHERE 0")
        self.assertEqual(_DB.execute("SELECT 1 WHERE 0 AND nosuchfunc(1)").rows, [])
        self.assertEqual(
            _DB.execute("SELECT 1 WHERE 0 AND abs(-9223372036854775808)").rows,
            [])
        self.assertEqual(_DB.execute("SELECT abs(-1) WHERE 0").rows, [])

    def test_limit(self):
        self.val("SELECT 1 LIMIT 1", 1)
        self.assertEqual(_DB.execute("SELECT 1 LIMIT 0").rows, [])
        self.val("SELECT 1 LIMIT -1", 1)
        self.val("SELECT 1 LIMIT 5", 1)
        self.val("SELECT 1 LIMIT 9223372036854775807", 1)
        self.val("SELECT 1 LIMIT 3<<2", 1)
        self.val("SELECT 1 LIMIT '2'", 1)
        self.val("SELECT 1 LIMIT ' 2 '", 1)
        self.val("SELECT 1 LIMIT '+2'", 1)
        self.val("SELECT 1 LIMIT '-1'", 1)
        self.val("SELECT 1 LIMIT '2.0'", 1)
        self.val("SELECT 1 LIMIT '1e2'", 1)
        self.val("SELECT 1 LIMIT '  -3'", 1)
        self.val("SELECT 1 LIMIT 2.0", 1)
        self.val("SELECT 1 LIMIT -2.0", 1)
        self.val("SELECT 1 LIMIT 1e18", 1)

    def test_limit_errors(self):
        # Probed: the LIMIT value must be an exact integer; NULL, a
        # real with a fraction, an infinity, text with trailing
        # garbage and a blob are all "datatype mismatch" errors.
        self.err("SELECT 1 LIMIT NULL")
        self.err("SELECT 1 LIMIT 2.7")
        self.err("SELECT 1 LIMIT 1e400")
        self.err("SELECT 1 LIMIT 'abc'")
        self.err("SELECT 1 LIMIT '12abc'")
        self.err("SELECT 1 LIMIT '0x2'")
        self.err("SELECT 1 LIMIT '1.9'")
        self.err("SELECT 1 LIMIT '9223372036854775808'")
        self.err("SELECT 1 LIMIT 99999999999999999999")
        self.err("SELECT 1 LIMIT x'31'")
        self.err("SELECT 1 WHERE 0 LIMIT NULL")
        self.err("SELECT 1 LIMIT 5 OFFSET NULL")

    def test_offset(self):
        self.val("SELECT 1 LIMIT 5 OFFSET 0", 1)
        self.assertEqual(_DB.execute("SELECT 1 LIMIT 5 OFFSET 2").rows, [])
        self.assertEqual(_DB.execute("SELECT 1 LIMIT 0 OFFSET 5").rows, [])
        self.assertEqual(_DB.execute("SELECT 1 LIMIT 2 OFFSET 1").rows, [])
        self.val("SELECT 1 LIMIT 5 OFFSET -1", 1)
        self.assertEqual(_DB.execute("SELECT 1 LIMIT 5 OFFSET '2'").rows, [])
        self.assertEqual(_DB.execute("SELECT 1 LIMIT 5 OFFSET 2.0").rows, [])

    def test_distinct_and_all(self):
        self.val("SELECT DISTINCT 1", 1)
        self.val("SELECT ALL 1", 1)
        self.val("SELECT DISTINCT 1, 2", 1)
        self.assertEqual(_DB.execute("SELECT DISTINCT 1 WHERE 0").rows, [])

    def test_multiple_items(self):
        r = _DB.execute("SELECT 1, 2, 3")
        self.assertEqual(r.rows, [(1, 2, 3)])
        self.assertEqual(r.columns, ["1", "2", "3"])
        r = _DB.execute("SELECT 1,1")
        self.assertEqual(r.rows, [(1, 1)])
        self.assertEqual(r.columns, ["1", "1"])


# ---------------------------------------------------------------------------
# Column names
# ---------------------------------------------------------------------------

class TestColumnNames(Base):
    def names(self, sql):
        return _DB.execute(sql).columns

    def test_source_text_is_the_name(self):
        self.assertEqual(self.names("SELECT 1+1"), ["1+1"])
        self.assertEqual(self.names("SELECT 1 + 1"), ["1 + 1"])
        self.assertEqual(self.names("SELECT 'a'||'b'"), ["'a'||'b'"])
        self.assertEqual(self.names("SELECT abs(1)"), ["abs(1)"])
        self.assertEqual(self.names("SELECT -5"), ["-5"])
        self.assertEqual(self.names("SELECT ~1"), ["~1"])
        self.assertEqual(self.names("SELECT NULL"), ["NULL"])
        self.assertEqual(self.names("SELECT 2.50"), ["2.50"])
        self.assertEqual(self.names("SELECT 1_0"), ["1_0"])
        self.assertEqual(self.names("SELECT 0x10"), ["0x10"])

    def test_aliases(self):
        self.assertEqual(self.names("SELECT 1 AS x, 2"), ["x", "2"])
        self.assertEqual(self.names("SELECT 1 x"), ["x"])
        self.assertEqual(self.names("SELECT 1 AS 'b c'"), ["b c"])
        self.assertEqual(self.names("SELECT 1 AS [x]"), ["x"])
        self.assertEqual(self.names("SELECT 1 AS `x`"), ["x"])
        self.assertEqual(self.names("SELECT 'a' AS x, 'b' AS x"), ["x", "x"])

    def test_comments_join_the_name(self):
        # SQLite's rule: the raw text up to the token that ends the
        # item, trailing whitespace cut - so trailing comments are
        # part of the name.
        self.assertEqual(self.names("SELECT 1 -- end"), ["1 -- end"])
        self.assertEqual(self.names("SELECT 1 /* c */"), ["1 /* c */"])
        self.assertEqual(self.names("SELECT 1 -- end\n"), ["1 -- end"])
        self.assertEqual(self.names("SELECT 1 + 2 -- c"), ["1 + 2 -- c"])
        self.assertEqual(self.names("SELECT 1,2 -- c"), ["1", "2 -- c"])
        self.assertEqual(self.names("SELECT 1 -- c\n, 2"), ["1 -- c", "2"])
        self.assertEqual(self.names("SELECT 1 LIMIT 2 -- c"), ["1"])
        self.assertEqual(self.names("SELECT 1 WHERE 0 -- c"), ["1"])
        self.assertEqual(self.names("SELECT 1 -- c\n-- more"),
                         ["1 -- c\n-- more"])
        self.assertEqual(self.names("SELECT 1  "), ["1"])
        self.assertEqual(self.names("SELECT 1\t"), ["1"])
        self.assertEqual(self.names("SELECT /*a*/1"), ["1"])
        self.assertEqual(self.names("SELECT 1 /*a*/ /*b*/ + 2"),
                         ["1 /*a*/ /*b*/ + 2"])
        self.assertEqual(self.names("SELECT 2 ; -- c"), ["2"])

    def test_current_words(self):
        r = _DB.execute("SELECT CURRENT_DATE, CURRENT_TIME, "
                        "CURRENT_TIMESTAMP")
        today = datetime.datetime.now(datetime.timezone.utc)
        self.assertRegex(r.rows[0][0], r"^\d{4}-\d{2}-\d{2}$")
        self.assertRegex(r.rows[0][1], r"^\d{2}:\d{2}:\d{2}$")
        self.assertRegex(r.rows[0][2], r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
        self.assertEqual(r.rows[0][0], today.strftime("%Y-%m-%d"))
        self.assertEqual(r.columns,
                         ["CURRENT_DATE", "CURRENT_TIME", "CURRENT_TIMESTAMP"])
        self.assertEqual(_DB.execute("SELECT typeof(CURRENT_DATE)").rows,
                         [("text",)])

    def test_double_quoted_string_misfeature(self):
        # Probed: a single double-quoted name that resolves to no
        # table or column is the text inside the quotes - and the
        # column name stays the source text.
        self.val('SELECT "abc"', "abc")
        self.val('SELECT ""', "")
        self.val('SELECT "  "', "  ")
        self.val('SELECT typeof("abc")', "text")
        self.val('SELECT "12abc"+0', 12)
        self.val('SELECT "2.5"+0', 2.5)
        self.val('SELECT abs("abc")', 0.0)
        self.val('SELECT "abc"||"def"', "abcdef")
        self.val('SELECT "A"=\'a\' COLLATE \'NOCASE\'', 1)
        self.assertEqual(self.names('SELECT "A"'), ['"A"'])
        self.assertEqual(self.names('SELECT "A" "B"'), ["B"])
        # The other quoting styles are plain identifiers, and every
        # multi-part name is one.
        self.err("SELECT [abc]")
        self.err("SELECT `abc`")
        self.err('SELECT "a"."b"')
        self.err('SELECT x."abc"')
        self.err("SELECT nosuchcol")
        self.err('SELECT "a".b')
        # A quoted name may still name a function.
        self.err('SELECT "abc"(1)')
        self.val('SELECT "abs"(1)', 1)
        self.val('SELECT [abs](1)', 1)


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

class TestParams(Base):
    def test_qmark_sequence(self):
        self.val("SELECT ?", 5, (5,))
        self.val("SELECT ? + ?", 3, (1, 2))
        self.val("SELECT ? || ?", "ab", ("a", "b"))
        self.val("SELECT ?", None, (None,))
        self.val("SELECT ?", 1.5, (1.5,))
        self.val("SELECT ?", "x", ("x",))
        self.val("SELECT ?", b"x", (b"x",))
        self.val("SELECT typeof(?)", "integer", (True,))
        self.val("SELECT ?", 1, (True,))

    def test_qmark_count_must_match(self):
        # A wrong number of params is an error, in both directions.
        self.err("SELECT ?", (1, 2))
        self.err("SELECT ? + ?", (1,))
        self.err("SELECT ? + ?", ())
        self.err("SELECT 1", (1,))
        self.err("SELECT ?", "ab")        # a string is a sequence

    def test_numbered_params(self):
        self.val("SELECT ?1 + ?2", 3, (1, 2))
        self.val("SELECT ?2 + ?1", 3, (1, 2))
        self.val("SELECT ?1 + ?2 + ?1", 4, (1, 2))
        self.val("SELECT ?1", 9, (9,))
        self.err("SELECT ?3", (1, 2))
        self.err("SELECT ?1", (1, 2))
        self.err("SELECT ?1 + ?2", (1,))
        self.err("SELECT ?1", ())
        self.err("SELECT ?0", (1,))
        self.err("SELECT ? + ?2", (1, 2))   # mixing ? and ?N is refused

    def test_named_params(self):
        self.val("SELECT :a", 1, {"a": 1})
        self.val("SELECT :a + :b", 3, {"a": 1, "b": 2})
        self.val("SELECT @a", 1, {"a": 1})
        self.val("SELECT $a", 1, {"a": 1})
        self.val("SELECT :a + @a", 2, {"a": 1})   # :a, @a and $a are one
        self.val("SELECT :a", 1, {"a": 1, "b": 2})  # extra keys ignored
        self.val("SELECT :name", "x", {"name": "x"})
        self.val("SELECT :a", b"x", {"a": b"x"})
        self.val("SELECT :a", None, {"a": None})
        self.err("SELECT :a", {"b": 2})
        self.err("SELECT :a", {"A": 1})       # names are case-sensitive
        self.err("SELECT :a", ())
        self.err("SELECT :a", (5,))
        self.err("SELECT :a", 5)

    def test_mixed_named_and_positional(self):
        self.err("SELECT ? + :a", (1,))
        self.err("SELECT ? + :a", {"a": 1})

    def test_value_types(self):
        # A NaN binds as NULL; infinities stay; a bool is an integer;
        # an int beyond int64 and an unsupported type are errors.
        self.val("SELECT ?", None, (float("nan"),))
        self.val("SELECT typeof(?)", "null", (float("nan"),))
        self.val("SELECT ? IS NULL", 1, (float("nan"),))
        self.val("SELECT ?", float("inf"), (float("inf"),))
        self.val("SELECT typeof(?)", "integer", (True,))
        self.val("SELECT ?", 2**63 - 1, (2**63 - 1,))
        self.val("SELECT ?", -2**63, (-2**63,))
        self.err("SELECT ?", (2**63,))
        self.err("SELECT ?", (-2**63 - 1,))
        self.err("SELECT ?", (1 + 2j,))
        self.err("SELECT ?", ([1],))
        self.err("SELECT ?", ({},))
        self.err("SELECT ?", (object(),))
        self.err("SELECT ?", 5)
        self.err("SELECT ?", {1: "x"})
        self.err("SELECT ?", (1, object()))

    def test_params_in_everywhere(self):
        self.val("SELECT 1 + ?", 2, (1,))
        self.val("SELECT ? LIMIT ?", 1, (1, 1))
        self.val("SELECT 1 LIMIT ?", 1, ("2",))
        self.val("SELECT 1 LIMIT ?", 1, (2.0,))
        self.err("SELECT 1 LIMIT ?", (None,))
        self.err("SELECT 1 LIMIT ?", (2.7,))
        self.val("SELECT ? WHERE ?", 1, (1, 1))
        self.assertEqual(_DB.execute("SELECT ? WHERE ?", (1, 0)).rows, [])
        self.val("SELECT abs(?)", 5.0, ("-5",))
        self.val("SELECT typeof(? || ?)", "text", (1, 2))
        self.val("SELECT cast(? as int)", 7, ("7abc",))


# ---------------------------------------------------------------------------
# The error contract
# ---------------------------------------------------------------------------

class TestErrorContract(Base):
    def test_only_sqlerror_ever_escapes(self):
        junk = [None, 5, 5.5, b"SELECT 1", ["SELECT 1"], {}, object(),
                "SELECT", "SELECTT 1", "SEL*ECT 1", "SELECT 'unterminated",
                "SELECT [unterminated", "SELECT 1 FROM", "SELECT !",
                "SELECT 1 WHERE", "SELECT CASE", "SELECT CAST(1 AS",
                "SELECT (((1", "SELECT 1) ", "SELECT ,", "SELECT 1 2 3",
                "SELECT ? ?", (1,), "SELECT x'", "SELECT 0x", "SELECT 1e",
                "SELECT :a", "SELECT 1 LIMIT", "SELECT 1 LIMIT ,",
                "SELECT 1 COLLATE", "SELECT abs(", "SELECT (1",
                "SELECT 1 GROUP BY 1", "SELECT *", "SELECT 1 UNION SELECT 2",
                "INSERT INTO t VALUES (1)", "CREATE TABLE t (a)",
                "SELECT 1 AS", "SELECT AS x", "SELECT 1 AS AS"]
        for sql in junk:
            try:
                _DB.execute(sql)
            except SQLError:
                pass
            except Exception as exc:
                self.fail("leaked %s for %r: %s"
                          % (type(exc).__name__, sql, exc))

    def test_unknown_column_and_function(self):
        self.err("SELECT nosuchcol")
        self.err("SELECT a.b")
        self.err("SELECT a.b.c")
        self.err("SELECT nosuchfunc(1)")
        self.assertEqual(_DB.execute("SELECT 0 AND nosuchfunc(1)").rows,
                         [(0,)])

    def test_unsupported_statement_types(self):
        self.err("SELECT 1 UNION SELECT 2")
        self.err("INSERT INTO t VALUES (1)")
        self.err("CREATE TABLE t (a)")
        self.err("SELECT *")

    def test_deeply_nested_input_is_an_error_not_a_crash(self):
        self.err("SELECT " + "(" * 100000 + "1" + ")" * 100000)


# ---------------------------------------------------------------------------
# Deep input
# ---------------------------------------------------------------------------

class TestDeepChains(Base):
    # SQLite 3.49 itself refuses expression trees deeper than 1000
    # ("Expression tree is too large"), so the brief's 2000-term chains
    # are checked against exact expected values in minidb only; the
    # differential comparisons stay at or below 1000 terms.

    def test_plus_chain_of_2000(self):
        sql = "SELECT " + "+".join(["1"] * 2000)
        self.assertEqual(_DB.execute(sql).rows, [(2000,)])
        # 2000 * INT64_MAX overflows int64, so the exact sum becomes
        # a float.
        sql = "SELECT " + "+".join(["9223372036854775807"] * 2000)
        want = float(2000 * 9223372036854775807)
        self.val(sql, want)

    def test_and_chain_of_2000(self):
        sql = "SELECT " + " AND ".join(["1"] * 2000)
        self.assertEqual(_DB.execute(sql).rows, [(1,)])
        # One NULL anywhere makes the whole chain NULL.
        sql = "SELECT " + " AND ".join(["NULL"] + ["1"] * 1999)
        self.assertEqual(_DB.execute(sql).rows, [(None,)])
        sql = "SELECT " + " AND ".join(["1"] * 1999 + ["NULL"])
        self.assertEqual(_DB.execute(sql).rows, [(None,)])
        # A zero on the left stops the chain before a NULL on the right.
        sql = "SELECT " + " AND ".join(["0"] + ["NULL"] * 1999)
        self.assertEqual(_DB.execute(sql).rows, [(0,)])

    def test_deep_chains_agree_with_sqlite_up_to_its_limit(self):
        for n in (500, 999):
            sql = "SELECT " + "+".join(["1"] * n)
            self.assertEqual(_DB.execute(sql).rows,
                             _REF.execute(sql).fetchall())
            sql = "SELECT " + " AND ".join(["NULL"] + ["1"] * (n - 1))
            self.assertEqual(_DB.execute(sql).rows,
                             _REF.execute(sql).fetchall())
        # SQLite refuses 1001 terms; minidb still evaluates them.
        sql = "SELECT " + "+".join(["1"] * 1001)
        self.assertEqual(_DB.execute(sql).rows, [(1001,)])

    def test_nested_parentheses_100_deep(self):
        sql = "SELECT " + "(" * 100 + "1+2*3" + ")" * 100
        self.assertEqual(_DB.execute(sql).rows, _REF.execute(sql).fetchall())
        sql = "SELECT " + "(" * 100 + "1" + ")" * 100
        self.assertEqual(_DB.execute(sql).rows, [(1,)])

    def test_long_chain_in_a_statement(self):
        items = ", ".join(str(i) for i in range(200))
        sql = "SELECT %s WHERE %s" % (items, " AND ".join(["1"] * 200))
        self.assertEqual(_DB.execute(sql).rows, _REF.execute(sql).fetchall())


# ---------------------------------------------------------------------------
# The prepare-time checks: SQLite compiles the whole statement before
# it runs one row, and the compile is what reports unknown functions,
# unknown columns and wrong argument counts - in every branch. The
# constant-0 AND fold is the one place a side escapes the compile.
# ---------------------------------------------------------------------------

class TestPrepareTime(Base):
    def test_folded_and_is_not_compiled(self):
        # Probed: an AND with the literal integer 0 on either side is
        # the constant 0 and its other side is never compiled - not
        # even a nested one.
        self.assertEqual(_DB.execute("SELECT 0 AND nosuchcol").rows,
                         [(0,)])
        self.assertEqual(_DB.execute("SELECT nosuchcol AND 0").rows,
                         [(0,)])
        self.assertEqual(_DB.execute("SELECT 1 AND 0 AND nosuchcol").rows,
                         [(0,)])
        self.assertEqual(_DB.execute("SELECT 0 AND (1 AND nosuchcol)").rows,
                         [(0,)])
        self.assertEqual(_DB.execute("SELECT (1 AND 0) AND nosuchcol").rows,
                         [(0,)])
        self.assertEqual(_DB.execute("SELECT 0 AND nosuchfunc2()").rows,
                         [(0,)])
        self.assertEqual(_DB.execute("SELECT 0 AND nullif()").rows,
                         [(0,)])
        self.assertEqual(
            _DB.execute("SELECT 0 AND CASE WHEN 1 THEN nullif() "
                        "ELSE 2 END").rows, [(0,)])
        self.assertEqual(_DB.execute("SELECT 0 AND iif(1,1,nullif())").rows,
                         [(0,)])
        self.assertEqual(_DB.execute("SELECT 1 WHERE 0 AND nosuchcol").rows,
                         [])
        self.assertEqual(
            _DB.execute("SELECT 1 WHERE 0 AND abs(-9223372036854775808)").rows,
            [])

    def test_only_a_literal_integer_0_folds(self):
        # Probed: FALSE, NULL, -0, 0.0, '' and '0' are not compile-
        # time constants, and OR never folds.
        self.err("SELECT FALSE AND nosuchcol")
        self.err("SELECT TRUE AND nosuchcol")
        self.err("SELECT NULL AND nosuchcol")
        self.err("SELECT -0 AND nosuchcol")
        self.err("SELECT 0.0 AND nosuchcol")
        self.err("SELECT '' AND nosuchcol")
        self.err("SELECT '0' AND nosuchcol")
        self.err("SELECT (0+0) AND nosuchcol")
        self.err("SELECT (2>1) AND nosuchcol")
        self.err("SELECT 0 OR nosuchcol")
        self.err("SELECT 1 OR nosuchcol")
        self.err("SELECT 0 AND 1 OR nosuchcol")
        # A parameter is not a compile-time constant either.
        self.err("SELECT ? AND nosuchcol", (0,))
        self.err("SELECT ? AND nullif()", (0,))

    def test_every_branch_is_checked(self):
        # Probed: CASE and iif check every branch and argument when
        # the statement is prepared, even the ones a run never takes.
        self.err("SELECT CASE WHEN 0 THEN nullif() ELSE 1 END")
        self.err("SELECT CASE WHEN 0 THEN 1 ELSE nullif() END")
        self.err("SELECT CASE 1 WHEN 2 THEN nullif() ELSE 1 END")
        self.err("SELECT CASE WHEN 0 THEN CASE WHEN 0 THEN nullif() "
                 "ELSE 1 END ELSE 2 END")
        self.err("SELECT CASE WHEN 0 THEN nosuchfunc2() ELSE 1 END")
        self.err("SELECT CASE WHEN 1 THEN 1 ELSE nosuchcol END")
        self.err("SELECT iif(1,1,nullif())")
        self.err("SELECT iif(1,1,nosuchcol)")
        self.err("SELECT ifnull(1,nosuchcol)")
        self.err("SELECT coalesce(1,nosuchcol)")
        self.err("SELECT nullif(1,nosuchcol)")
        self.err("SELECT 1 LIMIT nosuchcol")
        self.err("SELECT 1 WHERE nosuchcol")
        self.err("SELECT 1 LIMIT 2 OFFSET nosuchcol")
        # ... but the RUN stays lazy: a runtime error in a branch
        # that is not taken still does not happen.
        self.val("SELECT CASE WHEN 0 THEN abs(-9223372036854775808) "
                 "ELSE 1 END", 1)
        self.val("SELECT CASE 1 WHEN 2 THEN abs(-9223372036854775808) "
                 "ELSE 1 END", 1)
        self.val("SELECT iif(1,1,abs(-9223372036854775808))", 1)

    def test_argument_counts(self):
        # The probed counts: typeof, abs and length take one; ifnull
        # and nullif take two; coalesce and iif take two or more.
        self.err("SELECT abs()")
        self.err("SELECT abs(1,2)")
        self.err("SELECT length()")
        self.err("SELECT length(1,2)")
        self.err("SELECT typeof()")
        self.err("SELECT typeof(1,2)")
        self.err("SELECT ifnull(1)")
        self.err("SELECT ifnull(1,2,3)")
        self.err("SELECT nullif(1)")
        self.err("SELECT nullif(1,2,3)")
        self.err("SELECT coalesce()")
        self.err("SELECT coalesce(1)")
        self.err("SELECT iif()")
        self.err("SELECT iif(1)")
        self.val("SELECT coalesce(1,2,3,4)", 1)
        self.val("SELECT iif(1,2,3,4,5,6)", 2)
        self.val("SELECT abs(-1)", 1)
        self.val("SELECT length('abc')", 3)


# ---------------------------------------------------------------------------
# The differential test: random syntax trees, rendered with to_sql, run
# in both minidb and Python's sqlite3 (SQLite 3.49.1). Fixed seeds, so
# the run is deterministic. Values are compared by type and repr (so
# int is not float and -0.0 is not 0.0), column names are compared,
# and a statement either gives the same result in both or raises in
# both - minidb only ever with SQLError.
# ---------------------------------------------------------------------------

_INTS = [0, 1, -1, 2, -2, 3, 7, -7, 10, -10, 100, -100, 255, 256, 63, 64,
         65, 2147483647, -2147483648, 3037000500, 9007199254740992,
         9007199254740993, 9223372036854775807, -9223372036854775808,
         9223372036854775808, 9223372036854775809, -(2 ** 63) - 1,
         2 ** 64, 2 ** 64 + 1]

# (value, SQL text) pairs; the text round-trips the value.
_FLOATS = [(v, repr(v)) for v in
           (0.0, -0.0, 0.5, -0.5, 0.1, 0.3, 2.5, -2.5, 7.0, -7.0, 100.0,
            2.0, 1.0 / 3.0, 2.0 / 3.0, 3.141592653589793, 12345.6789,
            1e15, 1e16, 1e22, 1e-4, 1e-5, 1e-310, 1e100, 1e-100, 1e308,
            4.9e-324, 5e-324, 2.2250738585072014e-308,
            1.7976931348623157e308, 1234567890123456.0,
            9223372036854775808.0, -9223372036854775808.0,
            9.223372036854776e18, 0.6666666666666666)]
_FLOATS += [(float("inf"), "1e400"), (float("-inf"), "-1e400")]

_STRINGS = ["", "a", "A", "abc", "ab", "AB", "12", "12abc", " 3 ", "1e3",
            ".5", "5.", "0x1", "0x1a", "abc", "1.5", "-0", "0012",
            "9223372036854775808", "-5", "+12", "2abc", "0.0", "-5",
            "+.5", "1e400", "TRUE", "a ", " a", "a\t", "\t12", "ä", "Ä",
            "ß", "SS", "a b", "1 ", "e", "-", "+", ".", "--1", "1_2",
            "12.9", "1e-2", " 12 ", "  -3", "\u00a012", "1.5e3", "12e",
            "9223372036854775807", "-9223372036854775808"]

# Blobs stay in ASCII: a blob that reached a text context would come
# back undecodable from the reference module.
_BLOBS = [b"", b"A", b"a", b"1", b"01", b"12", b"\x00", b"\x01", b"\x09",
          b"\x20", b"ab", b"abc", b"0", b"9", b" 12", b"+1", b"1a",
          b"9.5", b"1e3"]

_TYPE_NAMES = [[("int", False, False)], [("integer", False, False)],
               [("INT", False, False)], [("int8", False, False)],
               [("bigint", False, False)], [("varchar", False, False)],
               [("char", False, False)], [("text", False, False)],
               [("clob", False, False)], [("character", False, False)],
               [("nchar", False, False)], [("nvarchar", False, False)],
               [("blob", False, False)], [("real", False, False)],
               [("float", False, False)], [("double", False, False)],
               [("numeric", False, False)], [("decimal", False, False)],
               [("date", False, False)], [("datetime", False, False)],
               [("boolean", False, False)], [("string", False, False)],
               [("note", False, False)], [("interval", False, False)],
               [("timestamp", False, False)],
               [("double", False, False), ("precision", False, False)],
               [("unsigned", False, False), ("big", False, False),
                ("int", False, False)],
               [("varying", False, False), ("character", False, False)],
               [],
               [("integer", False, True)], [("varchar", False, True)]]

_TYPE_SIZES = [None, None, None, (255,), (10,), (10, 5), (2,)]

_COLLATIONS = [("BINARY", False, False), ("NOCASE", False, False),
               ("RTRIM", False, False), ("nocase", False, False),
               ("binary", False, False), ("rtrim", False, False),
               ("Bogus", False, False), ("nosuch", False, False),
               ("NOCASE", True, False), ("RTRIM", False, True),
               ("BINARY", True, True)]

_ARITH_OPS = ["+", "-", "*", "/", "%"]
_BIT_OPS = ["&", "|", "<<", ">>"]
_CMP_OPS = ["<", "<=", ">", ">=", "=", "==", "!=", "<>"]
_LOGIC_OPS = ["AND", "OR"]
_IS_OPS = ["IS", "IS NOT", "IS DISTINCT FROM", "IS NOT DISTINCT FROM"]
_ALL_OPS = _ARITH_OPS + ["||"] + _BIT_OPS + _CMP_OPS + _LOGIC_OPS + _IS_OPS
_UNARY_OPS = ["-", "+", "~", "NOT"]
_BOOL_FORMS = ["IS TRUE", "IS NOT TRUE", "IS FALSE", "IS NOT FALSE"]
_ISNULL_WORDS = ["ISNULL", "NOTNULL", "NOT NULL"]
_SAFE_ALIASES = ["x", "y", "z", "a1", "col", "Q"]
_LIMIT_TEXTS = ["2", " 2 ", "+2", "-1", "2.0", "1e2", "abc", "12abc",
                "0x2", "1.9", "", " ", "9223372036854775808"]
_LIMIT_FLOATS = [(2.0, "2.0"), (2.7, "2.7"), (-2.0, "-2.0"),
                 (1e18, "1e18"), (1e400, "1e400"), (0.0, "0.0")]


def _norm(v):
    return (type(v).__name__, repr(v))


class _Gen:
    """Builds random syntax trees; the caller renders them with to_sql
    and runs the text in both engines, so the tree itself only has to
    render to SQL both accept."""

    def __init__(self, rng):
        self.rng = rng

    def leaf(self):
        rng = self.rng
        r = rng.random()
        if r < 0.28:
            return IntegerLiteral(rng.choice(_INTS))
        if r < 0.46:
            v, text = rng.choice(_FLOATS)
            return FloatLiteral(v, text)
        if r < 0.62:
            return StringLiteral(rng.choice(_STRINGS))
        if r < 0.70:
            return BlobLiteral(rng.choice(_BLOBS))
        if r < 0.82:
            return NullLiteral()
        return BoolLiteral(rng.random() < 0.5)

    def expr(self, depth):
        rng = self.rng
        if depth <= 0 or rng.random() < 0.30:
            return self.leaf()
        kind = rng.randrange(11)
        if kind == 0:
            return UnaryOp(rng.choice(_UNARY_OPS), self.expr(depth - 1))
        if kind == 1:
            return BinaryOp(rng.choice(_ARITH_OPS + ["||"]),
                            self.expr(depth - 1), self.expr(depth - 1))
        if kind == 2:
            return BinaryOp(rng.choice(_BIT_OPS),
                            self.expr(depth - 1), self.expr(depth - 1))
        if kind == 3:
            return BinaryOp(rng.choice(_CMP_OPS),
                            self.expr(depth - 1), self.expr(depth - 1))
        if kind == 4:
            return BinaryOp(rng.choice(_IS_OPS),
                            self.expr(depth - 1), self.expr(depth - 1))
        if kind == 5:
            return BinaryOp(rng.choice(_LOGIC_OPS),
                            self.expr(depth - 1), self.expr(depth - 1))
        if kind == 6:
            return IsNull(self.expr(depth - 1),
                          rng.choice(_ISNULL_WORDS))
        if kind == 7:
            return IsBool(self.expr(depth - 1), rng.choice(_BOOL_FORMS))
        if kind == 8:
            return Between(self.expr(depth - 1), self.expr(depth - 1),
                           self.expr(depth - 1), rng.random() < 0.3)
        if kind == 9:
            items = [self.expr(depth - 1)
                     for _ in range(rng.randint(0, 4))]
            return InList(self.expr(depth - 1), items, rng.random() < 0.3)
        return rng.choice((self.case, self.cast, self.collate,
                           self.func))(depth)

    def case(self, depth):
        rng = self.rng
        operand = self.expr(depth - 1) if rng.random() < 0.3 else None
        clauses = [(self.expr(depth - 1), self.expr(depth - 1))
                   for _ in range(rng.randint(1, 3))]
        else_result = self.expr(depth - 1) if rng.random() < 0.5 else None
        return Case(operand, clauses, else_result)

    def cast(self, depth):
        rng = self.rng
        parts = list(rng.choice(_TYPE_NAMES))
        sizes = rng.choice(_TYPE_SIZES)
        if sizes is not None and not parts:
            parts = [("int", False, False)]
        return Cast(self.expr(depth - 1), parts, sizes)

    def collate(self, depth):
        rng = self.rng
        name, quoted, is_string = rng.choice(_COLLATIONS)
        return Collate(self.expr(depth - 1), name, quoted, is_string)

    def func(self, depth):
        rng = self.rng
        pick = rng.random()
        if pick < 0.10:
            # Unknown names and wrong argument counts: both engines
            # must refuse (probed: TRUE(1), abs(), ifnull(1) and
            # friends are errors, and so is a missing name).
            if rng.random() < 0.5:
                return FuncCall(rng.choice(["nosuchfunc", "TRUE",
                                            "FALSE"]),
                                [self.expr(depth - 1)])
            name = rng.choice(["typeof", "abs", "length", "ifnull",
                               "nullif", "iif", "coalesce"])
            return FuncCall(name, [self.expr(depth - 1)
                                   for _ in range(rng.randint(0, 4))])
        name = rng.choice(["typeof", "coalesce", "ifnull", "nullif",
                           "iif", "abs", "length"])
        if name == "typeof" or name == "abs" or name == "length":
            args = [self.expr(depth - 1)]
        elif name == "coalesce":
            args = [self.expr(depth - 1) for _ in range(rng.randint(2, 4))]
        elif name == "ifnull" or name == "nullif":
            args = [self.expr(depth - 1) for _ in range(2)]
        else:
            args = [self.expr(depth - 1) for _ in range(rng.randint(2, 3))]
        if rng.random() < 0.06:
            args = args[:rng.randint(0, len(args))]
        return FuncCall(name, args)

    def limit_expr(self):
        rng = self.rng
        pick = rng.random()
        if pick < 0.45:
            return IntegerLiteral(rng.choice([0, 1, 2, 3, 5, -1, -2,
                                              9223372036854775807]))
        if pick < 0.60:
            return NullLiteral()
        if pick < 0.75:
            return StringLiteral(rng.choice(_LIMIT_TEXTS))
        if pick < 0.85:
            v, text = rng.choice(_LIMIT_FLOATS)
            return FloatLiteral(v, text)
        return self.expr(1)

    def statement(self):
        rng = self.rng
        items = []
        for _ in range(rng.randint(1, 3)):
            alias = None
            quoted = False
            if rng.random() < 0.35:
                if rng.random() < 0.5:
                    alias = rng.choice(_SAFE_ALIASES)
                else:
                    alias = rng.choice(["x y", "b c"])
                    quoted = True
            items.append(ResultItem(self.expr(rng.randint(0, 3)), alias,
                                    quoted))
        where = self.expr(rng.randint(0, 2)) if rng.random() < 0.4 else None
        limit = offset = None
        if rng.random() < 0.5:
            limit = self.limit_expr()
            if rng.random() < 0.4:
                offset = self.limit_expr()
        modifier = rng.choice([None, None, None, "DISTINCT", "ALL"])
        return Select(modifier, items, where, limit, offset)


def _run_ref(sql, params):
    try:
        cur = _REF.execute(sql, params)
        return ("ok", [d[0] for d in cur.description],
                [tuple(_norm(v) for v in row) for row in cur.fetchall()])
    except Exception:
        return ("err",)


def _run_mine(test, sql, params):
    try:
        r = _DB.execute(sql, params)
    except SQLError:
        return ("err",)
    except Exception as exc:
        test.fail("minidb leaked %s for %r: %s"
                  % (type(exc).__name__, sql, exc))
    return ("ok", r.columns,
            [tuple(_norm(v) for v in row) for row in r.rows],
            r.rowcount)


def check_agreement(test, sql, params=()):
    ref = _run_ref(sql, params)
    mine = _run_mine(test, sql, params)
    if ref[0] == "err":
        test.assertEqual(mine[0], "err",
                         "sqlite3 refused %r but minidb gave %r"
                         % (sql, mine[1:]))
        return
    test.assertEqual(mine[0], "ok",
                     "sqlite3 gave %r for %r but minidb refused"
                     % (ref[1:], sql))
    test.assertEqual(mine[1], ref[1], "columns differ for %r" % sql)
    test.assertEqual(mine[2], ref[2], "rows differ for %r" % sql)
    test.assertEqual(mine[3], len(ref[2]), "rowcount differs for %r" % sql)


class TestRandomExpressions(unittest.TestCase):
    def fuzz(self, sql_list, params_list):
        for i, sql in enumerate(sql_list):
            with self.subTest(i=i, sql=sql[:120]):
                check_agreement(self, sql,
                                params_list[i] if params_list else ())

    def test_random_expressions(self):
        rng = random.Random(20261224)
        gen = _Gen(rng)
        sqls = []
        while len(sqls) < 2500:
            node = gen.expr(rng.randint(0, 3))
            sqls.append(to_sql(node))
        self.fuzz(sqls, None)

    def test_random_statements(self):
        rng = random.Random(31337)
        gen = _Gen(rng)
        sqls = []
        while len(sqls) < 1200:
            sqls.append(to_sql(gen.statement()))
        self.fuzz(sqls, None)

    def test_random_params(self):
        rng = random.Random(4242)
        values = [None, True, False, 0, 1, -5, 2 ** 62, 2.5, -0.0,
                  float("inf"), float("nan"), "x", "12", "12abc", "",
                  b"A", b"", 2 ** 70, -(2 ** 70), 1 + 2j, [1], {},
                  object()]
        templates = [
            ("SELECT ?", 1),
            ("SELECT ? + ?", 2),
            ("SELECT ? || ?", 2),
            ("SELECT ?1 + ?2", 2),
            ("SELECT ?2 + ?1", 2),
            ("SELECT ? + ? + ?", 3),
            ("SELECT 1 + ? * ?", 2),
            ("SELECT ? WHERE ?", 2),
            ("SELECT 1 LIMIT ?", 1),
            ("SELECT ? IS NULL", 1),
            ("SELECT typeof(?)", 1),
            ("SELECT abs(?)", 1),
            ("SELECT ? BETWEEN ? AND ?", 3),
            ("SELECT ? IN (?, ?)", 3),
        ]
        sqls = []
        params = []
        for _ in range(400):
            sql, n = rng.choice(templates)
            sqls.append(sql)
            params.append(tuple(rng.choice(values) for _ in range(n)))
        self.fuzz(sqls, params)

    def test_random_named_params(self):
        rng = random.Random(99)
        names = ["a", "b", "name", "A"]
        values = [None, 1, "x", 2.5, b"y", True]
        sqls = []
        params = []
        for _ in range(200):
            used = rng.sample(names, rng.randint(1, 2))
            prefix = rng.choice([":", "@", "$"])
            sql = "SELECT " + " + ".join(
                "%s%s" % (prefix, n) for n in used)
            given = {n: rng.choice(values) for n in used}
            if rng.random() < 0.25:
                given.pop(rng.choice(used))       # a missing name
            if rng.random() < 0.25:
                given["extra"] = 1                # an unused key
            sqls.append(sql)
            params.append(given)
        self.fuzz(sqls, params)

    def test_random_shift_and_cast_forms(self):
        # Focused differential fuzz for the two behaviours the general
        # pools did not reach: a shift count of any size or sign (the
        # count is clamped at 63 - a left shift then gives 0, a right
        # shift keeps the sign), and CAST of whole / exponent / boundary
        # number texts to every target (the NUMERIC promotion window).
        # The SQL is built directly, not through _Gen, so it stays clear
        # of unrelated constructs; every form below was probed to agree.
        rng = random.Random(8675309)
        lefts = ["-1", "-7", "5", "0", "1", "12345678901234",
                 "-12345678901234", "255", "63", "64",
                 "9223372036854775807", "-9223372036854775808",
                 "2147483647", "-2147483648", "'5'", "'-3'", "'1e3'",
                 "3.9", "-3.7", "1e19", "1e300", "x'0102'", "2.5",
                 "0.5", "-0.5"]
        counts = ["0", "1", "5", "30", "62", "63", "64", "65", "100",
                  "1000", "123456789", "-1", "-2", "-63", "-64", "-100",
                  "-123456789", "'5'", "'1'", "1e30", "5.9", "63.5",
                  "1e-2", "9223372036854775808", "-9223372036854775808",
                  "2.5", "'1e3'", "0.5", "1e-30"]
        texts = ["'1e2'", "'3.0'", "'12.5e2'", "'5.e3'", "'-1.5e2'",
                 "'8.000'", "'  12.5e2'", "'1e2abc'", "'1e16'", "'1e19'",
                 "'3.5'", "'1e-2'", "'1e400'", "'0.0'", "'-0.0'", "'0'",
                 "'-0'", "'2251799813685247.0'", "'2251799813685248.0'",
                 "'-2251799813685248.0'", "'-2251799813685249.0'",
                 "'9223372036854775808'", "'12.9'", "'1.5'", "'.5'", "'5.'",
                 "'1e-400'", "'0012.50'", "'-1e400'",
                 "'123456789012345678901234567890'", "'1e3'", "' 7 '",
                 "'+5'", "'0x10'", "x'31322E30'", "x'316532'", "x'312E35'",
                 "x'41'", "x'31'", "1e2", "3.0", "-0.0", "100", "1.5",
                 "9223372036854775807", "-1", "0"]
        targets = ["NUMERIC", "INT", "INTEGER", "REAL", "FLOAT", "DOUBLE",
                   "TEXT", "BLOB", "VARCHAR(255)", "DECIMAL(10,5)", "DATE",
                   "BOOLEAN", "CHAR", "STRING", "NOTE", "time", "numeric",
                   "Int", "DATETIME", ""]
        sqls = []
        for _ in range(700):                       # plain shifts
            sqls.append("SELECT %s %s %s"
                        % (rng.choice(lefts), rng.choice(["<<", ">>"]),
                           rng.choice(counts)))
        for _ in range(700):                       # plain CASTs
            t, tgt = rng.choice(texts), rng.choice(targets)
            sqls.append("SELECT CAST(%s AS)" % t if not tgt
                        else "SELECT CAST(%s AS %s)" % (t, tgt))
        for _ in range(300):                       # CAST of a shift
            inner = "%s %s %s" % (rng.choice(lefts), rng.choice(["<<", ">>"]),
                                  rng.choice(counts))
            tgt = rng.choice(targets)
            sqls.append("SELECT CAST(%s AS)" % inner if not tgt
                        else "SELECT CAST(%s AS %s)" % (inner, tgt))
        for _ in range(300):                       # a shift of a CAST
            sqls.append("SELECT CAST(%s AS %s) %s %s"
                        % (rng.choice(texts), rng.choice(["NUMERIC", "INT",
                                                          "REAL", "TEXT"]),
                           rng.choice(["<<", ">>"]), rng.choice(counts)))
        self.fuzz(sqls, None)


if __name__ == "__main__":
    unittest.main()