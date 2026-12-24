"""Tests for task 1.3a: the SQL tokenizer and the expression parser.

The heart of it: thousands of random expressions are rendered as bare
SQLite text (no extra parentheses, so the text depends on the operator
precedence being right), parsed with minidb.parser, rendered back with
to_sql, and both texts are run in Python's sqlite3 - the results must be
identical, value and type, every time. Fixed seed, so the run is
deterministic.
"""

import random
import sqlite3
import string
import unittest

from minidb import SQLError
from minidb.parser import (BlobLiteral, BoolLiteral, Between, BinaryOp,
                           Case, Cast, Collate, ColumnRef, Current,
                           FloatLiteral, FuncCall, InList, IntegerLiteral,
                           IsBool, IsNull, Like, NullLiteral, Param,
                           ResultItem, Select, StringLiteral, UnaryOp,
                           parse, to_sql)
from minidb.tokenizer import (BLOB, EOF, FLOAT, INT, NAME, PARAM, PUNCT,
                              QNAME, STRING, tokenize)


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

class TestTokenizer(unittest.TestCase):
    def kinds(self, sql):
        return [(t.kind, t.value) for t in tokenize(sql) if t.kind != EOF]

    def test_simple_statement(self):
        self.assertEqual(
            self.kinds("SELECT 1+2*3 AS a"),
            [(NAME, "SELECT"), (INT, 1), (PUNCT, "+"), (INT, 2),
             (PUNCT, "*"), (INT, 3), (NAME, "AS"), (NAME, "a")])

    def test_numbers(self):
        self.assertEqual(self.kinds("1 0x1F 0X1f 1. .5 1e-3 1_000 1E2 1.e5"),
                         [(INT, 1), (INT, 31), (INT, 31), (FLOAT, 1.0),
                          (FLOAT, 0.5), (FLOAT, 0.001), (INT, 1000),
                          (FLOAT, 100.0), (FLOAT, 100000.0)])

    def test_big_integer_is_exact(self):
        toks = tokenize("9223372036854775808")
        self.assertEqual(toks[0].value, 9223372036854775808)

    def test_strings_and_blobs(self):
        self.assertEqual(self.kinds("'it''s' '' x'00ff' X'AB'"),
                         [(STRING, "it's"), (STRING, ""), (BLOB, b"\x00\xff"),
                          (BLOB, b"\xab")])

    def test_triple_quotes_need_no_special_case(self):
        # '''x''' is just ' with an escaped ' on each side, as in SQLite.
        self.assertEqual(self.kinds("'''x'''"), [(STRING, "'x'")])
        self.assertEqual(self.kinds("''''''"), [(STRING, "''")])

    def test_comments_are_skipped(self):
        self.assertEqual(self.kinds("SELECT 1 /* mid */ + 2 -- end\n"),
                         [(NAME, "SELECT"), (INT, 1), (PUNCT, "+"), (INT, 2)])

    def test_unterminated_comment_runs_to_the_end(self):
        # SQLite accepts this; so do we.
        self.assertEqual(self.kinds("SELECT 1 /* x"),
                         [(NAME, "SELECT"), (INT, 1)])

    def test_quoted_names(self):
        self.assertEqual(self.kinds('"a b" [c d] `e f`'),
                         [(QNAME, "a b"), (QNAME, "c d"), (QNAME, "e f")])

    def test_params(self):
        self.assertEqual(self.kinds("? ?12 :n @n $n :N1"),
                         [(PARAM, "?"), (PARAM, "?12"), (PARAM, ":n"),
                          (PARAM, "@n"), (PARAM, "$n"), (PARAM, ":N1")])

    def test_operators(self):
        self.assertEqual(
            self.kinds("1 || 2 << 3 >> 4 <= 5 >= 6 <> 7 != 8 == 9 & 0 | ~1"),
            [(INT, 1), (PUNCT, "||"), (INT, 2), (PUNCT, "<<"), (INT, 3),
             (PUNCT, ">>"), (INT, 4), (PUNCT, "<="), (INT, 5),
             (PUNCT, ">="), (INT, 6), (PUNCT, "<>"), (INT, 7),
             (PUNCT, "!="), (INT, 8), (PUNCT, "=="), (INT, 9),
             (PUNCT, "&"), (INT, 0), (PUNCT, "|"), (PUNCT, "~"), (INT, 1)])

    def test_positions_and_words(self):
        toks = tokenize("SELECT 123")
        self.assertEqual((toks[1].start, toks[1].end, toks[1].text),
                         (7, 10, "123"))

    def test_bad_text_raises_sqlerror(self):
        for bad, word in [("!", "!"), ("1e", "1e"), ("123abc", "123abc"),
                          ("0x", "0x"), ("'", "'"), ("'abc", "'abc"),
                          ("[abc", "[abc"), (":", ":"), ("#", "#")]:
            with self.subTest(bad=bad):
                try:
                    tokenize(bad)
                except SQLError as exc:
                    self.assertIsInstance(exc.position, int)
                    self.assertEqual(exc.word, word)
                else:
                    self.fail("no SQLError for " + repr(bad))

    def test_odd_and_bad_blob(self):
        for bad in ["x'0'", "x'0g'", "x'zz'"]:
            with self.subTest(bad=bad):
                with self.assertRaises(SQLError):
                    tokenize(bad)

    def test_non_string_input(self):
        with self.assertRaises(SQLError):
            tokenize(b"SELECT 1")


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

class TestParseBasics(unittest.TestCase):
    def expr(self, sql):
        stmt = parse("SELECT " + sql)
        self.assertIsInstance(stmt, Select)
        return stmt.items[0].expr

    def test_no_statement_gives_none(self):
        for text in ["", "   ", "\t\r\n", "-- only a comment", "/* c */",
                     ";", " ; ; ", "--x\n;\n/*y*/\n"]:
            with self.subTest(text=text):
                self.assertIsNone(parse(text))

    def test_trailing_semicolon(self):
        self.assertIsInstance(parse("SELECT 1;"), Select)
        self.assertIsInstance(parse("SELECT 1 ; "), Select)

    def test_two_statements_is_an_error(self):
        with self.assertRaises(SQLError) as ctx:
            parse("SELECT 1; SELECT 2")
        self.assertIn("more than one statement", str(ctx.exception))

    def test_modifiers(self):
        self.assertIsNone(parse("SELECT 1").modifier)
        self.assertEqual(parse("SELECT DISTINCT 1").modifier, "DISTINCT")
        self.assertEqual(parse("select all 1").modifier, "ALL")

    def test_where_and_limit(self):
        stmt = parse("SELECT 1 WHERE 2 LIMIT 3 OFFSET 4")
        self.assertEqual(to_sql(stmt), "SELECT 1 WHERE 2 LIMIT 3 OFFSET 4")
        stmt = parse("SELECT 1 LIMIT 3")
        self.assertIsNone(stmt.limit_offset)
        # LIMIT a, b reads offset=a, limit=b, as SQLite does.
        stmt = parse("SELECT 1 LIMIT 2, 3")
        self.assertEqual(to_sql(stmt), "SELECT 1 LIMIT 3 OFFSET 2")

    def test_case_insensitive_keywords(self):
        self.assertEqual(to_sql(parse("select distinct 1 as a where 2 limit 3")),
                         "SELECT DISTINCT 1 AS a WHERE 2 LIMIT 3")

    def test_source_text_is_kept(self):
        # The source spans up to the token that ends the item, so the
        # trailing comment is part of it, as in SQLite's column names.
        stmt = parse("SELECT 1 + 2 /*x*/, 3 AS b")
        self.assertEqual([it.source for it in stmt.items],
                         ["1 + 2 /*x*/", "3"])
        self.assertEqual(stmt.items[1].alias, "b")
        stmt = parse("SELECT 1 -- end")
        self.assertEqual(stmt.items[0].source, "1 -- end")
        stmt = parse("SELECT 1 LIMIT 2")
        self.assertEqual(stmt.items[0].source, "1")

    def test_aliases(self):
        self.assertEqual(to_sql(parse("SELECT 1 AS a, 2 b, 3 AS \"c d\"")),
                         "SELECT 1 AS a, 2 AS b, 3 AS \"c d\"")
        self.assertEqual(parse("SELECT 1 AS a").items[0].alias, "a")

    def test_literals(self):
        self.assertEqual(self.expr("1_000").value, 1000)
        self.assertEqual(self.expr("0x1F").value, 31)
        self.assertEqual(self.expr("9223372036854775808").value,
                         9223372036854775808)
        self.assertIsInstance(self.expr("1."), FloatLiteral)
        self.assertEqual(self.expr("1.").value, 1.0)
        self.assertEqual(self.expr(".5").value, 0.5)
        self.assertEqual(self.expr("1e-3").value, 0.001)
        self.assertEqual(self.expr("'a''b'").value, "a'b")
        self.assertEqual(self.expr("x'00ff'").value, b"\x00\xff")
        self.assertIsInstance(self.expr("NULL"), NullLiteral)
        self.assertIs(self.expr("TRUE").value, True)
        self.assertIs(self.expr("false").value, False)

    def test_column_refs(self):
        ref = self.expr("t.a")
        self.assertIsInstance(ref, ColumnRef)
        self.assertEqual(ref.parts, [("t", False), ("a", False)])
        ref = self.expr('t."a b"')
        self.assertEqual(ref.parts, [("t", False), ("a b", True)])
        self.assertEqual(to_sql(parse("SELECT [c d].e")), 'SELECT "c d".e')

    def test_params(self):
        for text in ["?", "?1", ":n", "@n", "$n", ":N1"]:
            with self.subTest(text=text):
                self.assertEqual(self.expr(text).text, text)

    def test_binary_ops_and_precedence(self):
        e = self.expr("1+2*3")
        self.assertEqual((e.op, e.left.value, e.right.op),
                         ("+", 1, "*"))
        self.assertEqual(e.right.right.value, 3)
        # || binds tighter than * (SQLite precedence table).
        e = self.expr("1 || 2 * 3")
        self.assertEqual(e.op, "*")
        self.assertEqual(e.left.op, "||")
        # relational binds tighter than equality.
        e = self.expr("1 < 2 = 0")
        self.assertEqual((e.op, e.left.op), ("=", "<"))
        # shift/bitwise level, left associative.
        e = self.expr("1 << 2 & 3")
        self.assertEqual((e.op, e.left.op), ("&", "<<"))
        e = self.expr("1 | 3 << 1")
        self.assertEqual((e.op, e.left.op), ("<<", "|"))
        # unary binds tighter than ||.
        e = self.expr("-1 || 'a'")
        self.assertIsInstance(e.left, UnaryOp)
        # NOT is looser than the comparisons but tighter than AND.
        e = self.expr("NOT 1 = 2")
        self.assertEqual((e.op, e.operand.op), ("NOT", "="))
        e = self.expr("NOT 1 AND 0")
        self.assertEqual(e.op, "AND")
        self.assertEqual(e.left.op, "NOT")
        e = self.expr("1 AND NOT 0")
        self.assertEqual(e.right.op, "NOT")
        # OR is looser than AND.
        e = self.expr("1 OR 0 AND 0")
        self.assertEqual((e.op, e.right.op), ("OR", "AND"))

    def test_not_in_operand_positions(self):
        # Prefix NOT is allowed wherever an expression may start.
        e = self.expr("2 + NOT -1")
        self.assertEqual((e.op, e.right.op), ("+", "NOT"))
        e = self.expr("7 GLOB NOT NULL")
        self.assertIsInstance(e, Like)
        self.assertIsInstance(e.pattern, UnaryOp)
        e = self.expr("0 IS NOT NOT TRUE")
        self.assertEqual(e.op, "IS NOT")
        self.assertIsInstance(e.right, UnaryOp)
        e = self.expr("~NOT 1")
        self.assertEqual((e.op, e.operand.op), ("~", "NOT"))
        # The NOT operand reads at its own level: comparisons and the
        # postfix forms go inside, AND/OR do not.
        e = self.expr("NOT 1 IS NULL")
        self.assertEqual((e.op, e.operand.op), ("NOT", "IS"))
        e = self.expr("NOT 1 NOT NULL")
        self.assertEqual((e.op, type(e.operand).__name__),
                         ("NOT", "IsNull"))
        e = self.expr("NOT 1 AND 0")
        self.assertEqual(e.op, "AND")
        # SQLite reads these the same way; the values agree:
        # 2 + NOT -1 = 2, 3 & NOT 1 = 0, 7 GLOB NOT NULL = NULL.

    def test_is_right_side_level(self):
        # The right side of IS is read above the equality level, so
        # tighter operators go inside (SQLite: 1 IS NOT NULL + 1 = 1,
        # 7 IS TRUE * TRUE = 0, 3 IS TRUE AND 1 = 1).
        e = self.expr("1 IS NOT NULL + 1")
        self.assertEqual((e.op, e.right.op), ("IS NOT", "+"))
        e = self.expr("7 IS TRUE * TRUE")
        self.assertEqual((e.op, e.right.op), ("IS", "*"))
        e = self.expr("3 IS TRUE AND 1")
        self.assertEqual((e.op, type(e.left).__name__), ("AND", "IsBool"))
        e = self.expr("2 IS DISTINCT FROM 1 * 2")
        self.assertEqual((e.op, e.right.op), ("IS DISTINCT FROM", "*"))

    def test_infix_operators(self):
        e = self.expr("x BETWEEN 1 AND 2")
        self.assertIsInstance(e, Between)
        self.assertFalse(e.negated)
        e = self.expr("x NOT BETWEEN 1 AND 2")
        self.assertTrue(e.negated)
        e = self.expr("x IN (1, 2)")
        self.assertIsInstance(e, InList)
        self.assertEqual(len(e.items), 2)
        e = self.expr("x NOT IN ()")
        self.assertTrue(e.negated)
        self.assertEqual(e.items, [])
        e = self.expr("x LIKE 'a' ESCAPE '#'")
        self.assertIsInstance(e, Like)
        self.assertEqual(e.escape.value, "#")
        e = self.expr("x NOT GLOB 'a'")
        self.assertIsInstance(e, Like)
        self.assertEqual(e.kind, "GLOB")
        self.assertTrue(e.negated)

    def test_is_forms(self):
        e = self.expr("x IS NULL")
        self.assertEqual((e.op, type(e.right).__name__),
                         ("IS", "NullLiteral"))
        e = self.expr("x IS NOT DISTINCT FROM y")
        self.assertEqual(e.op, "IS NOT DISTINCT FROM")
        e = self.expr("x IS DISTINCT FROM y")
        self.assertEqual(e.op, "IS DISTINCT FROM")
        e = self.expr("x IS TRUE")
        self.assertIsInstance(e, IsBool)
        self.assertEqual(e.form, "IS TRUE")
        e = self.expr("x IS NOT FALSE")
        self.assertEqual((type(e).__name__, e.form), ("IsBool", "IS NOT FALSE"))
        # A bare TRUE/FALSE on the right makes a truth test; any other
        # expression stays a comparison.
        e = self.expr("x IS (TRUE)")
        self.assertIsInstance(e, IsBool)
        e = self.expr("x IS TRUE * TRUE")
        self.assertEqual((type(e).__name__, e.op), ("BinaryOp", "IS"))
        e = self.expr("x ISNULL")
        self.assertIsInstance(e, IsNull)
        self.assertEqual(e.keyword, "ISNULL")
        e = self.expr("x NOTNULL")
        self.assertEqual(e.keyword, "NOTNULL")
        e = self.expr("x NOT NULL")
        self.assertEqual(e.keyword, "NOT NULL")

    def test_between_bounds_levels(self):
        # lo is read at the equality level, hi at the relational level.
        e = self.expr("0 BETWEEN 0 = 1 AND 1")
        self.assertIsInstance(e.low, BinaryOp)
        e = self.expr("1 BETWEEN 0 AND 1 IS NULL")
        self.assertIsInstance(e, BinaryOp)  # (1 BETWEEN 0 AND 1) IS NULL
        self.assertEqual(e.op, "IS")

    def test_like_pattern_level(self):
        # The pattern is read at the relational level, so < goes inside.
        e = self.expr("'a' LIKE 'a' < 2")
        self.assertIsInstance(e, Like)
        self.assertIsInstance(e.pattern, BinaryOp)
        # ... but = does not.
        e = self.expr("'a' LIKE 'a' = 1")
        self.assertIsInstance(e, BinaryOp)
        self.assertEqual(e.op, "=")

    def test_case(self):
        e = self.expr("CASE WHEN 1 THEN 2 ELSE 3 END")
        self.assertIsInstance(e, Case)
        self.assertIsNone(e.operand)
        self.assertEqual(len(e.clauses), 1)
        self.assertEqual(e.else_result.value, 3)
        e = self.expr("CASE 1+1 WHEN 2 THEN 3 END")
        self.assertIsInstance(e.operand, BinaryOp)

    def test_cast_and_functions(self):
        e = self.expr("CAST(1.7 AS DECIMAL(4, 2))")
        self.assertIsInstance(e, Cast)
        self.assertEqual(e.size_args, (4, 2))
        e = self.expr("CAST(1 AS \"INT\")")
        self.assertEqual(e.type_parts, [("INT", True, False)])
        # SQLite accepts an empty type name and string type names.
        e = self.expr("CAST(1 AS)")
        self.assertIsInstance(e, Cast)
        self.assertEqual(e.type_parts, [])
        self.assertEqual(to_sql(parse("SELECT CAST(1 AS)")),
                         "SELECT CAST(1 AS )")
        e = self.expr("CAST(1 AS 'x y')")
        self.assertEqual(e.type_parts, [("x y", False, True)])
        self.assertEqual(to_sql(parse("SELECT CAST(1 AS 'x y')")),
                         "SELECT CAST(1 AS 'x y')")
        e = self.expr("count(*)")
        self.assertIsInstance(e, FuncCall)
        self.assertTrue(e.star)
        e = self.expr("abs(DISTINCT -2)")
        self.assertTrue(e.distinct)
        self.assertEqual(len(e.args), 1)
        # SQLite parses TRUE(1)/FALSE(1) as calls of those names.
        e = self.expr("TRUE(1)")
        self.assertIsInstance(e, FuncCall)
        self.assertEqual(e.name, "TRUE")
        # The clock words work bare, never with parentheses.
        e = self.expr("current_date")
        self.assertIsInstance(e, Current)
        self.assertEqual(e.word, "current_date")
        self.assertEqual(to_sql(parse("SELECT CURRENT_TIMESTAMP")),
                         "SELECT CURRENT_TIMESTAMP")

    def test_current_words_and_clock(self):
        # The whole language: keyword words SQLite refuses as names.
        for bad in ["SELECT IN", "SELECT AS", "SELECT WHERE", "SELECT select",
                    "SELECT BETWEEN", "SELECT CAST x", "SELECT 3 NULL",
                    "SELECT 1 CASE", "SELECT AND 1", "SELECT 1 + AND",
                    "SELECT 1 LEFT", "SELECT 1 AS NULL", "SELECT 1 COLLATE AND",
                    "SELECT CAST(1 AS AND)", "SELECT current_date(1)",
                    "SELECT NULL(1)", "SELECT 1 IS NOT", "SELECT 1 LIKE",
                    "SELECT a.b.c.d", 'SELECT "a"."b"."c"."d"',
                    "SELECT CAST(1 AS (4))"]:
            with self.subTest(bad=bad):
                with self.assertRaises(SQLError):
                    parse(bad)
        # And the words SQLite does accept in those places.
        for good in ["SELECT 1 key", "SELECT 1 AS key", "SELECT 1 AS 'x y'",
                     "SELECT 1 'x'", "SELECT 'a' 'b'", "SELECT 1 END",
                     "SELECT 1 cast", "SELECT end", "SELECT key(1)",
                     "SELECT 1 COLLATE 'x'", "SELECT 1 COLLATE CAST",
                     "SELECT CAST(1 AS)", "SELECT CAST(1 AS my type)",
                     "SELECT current_time", "SELECT 1 AS RAISE",
                     "SELECT 1 REGEXP 2", "SELECT 1 NOT MATCH 2",
                     "SELECT regexp"]:
            with self.subTest(good=good):
                self.assertIsNotNone(parse(good))
        # A dotted name has at most three parts.
        self.assertIsInstance(self.expr("a.b.c"), ColumnRef)

    def test_collate(self):
        e = self.expr("x COLLATE nocase")
        self.assertIsInstance(e, Collate)
        self.assertEqual(e.name, "nocase")
        e = self.expr("x COLLATE \"R TRIM\"")
        self.assertTrue(e.quoted)

    def test_bad_text_raises_sqlerror(self):
        for bad in ["SELECT", "SELECT 1 +", "SELECT (1", "SELECT 1)",
                    "SELECT ,", "SELECT 1,,2", "SELECT 1 foo bar",
                    "SELECT CASE END", "SELECT CASE WHEN 1 END",
                    "SELECT CAST(", "SELECT 1 AS",
                    "SELECT 1 LIMIT", "SELECT 1 WHERE", "SELECT 1 BETWEEN 1",
                    "SELECT x IS", "SELECT 1 COLLATE", "SELCT 1",
                    "SELECT 'abc", "SELECT [abc", "SELECT 1 #", "SELECT !",
                    "SELECT 1 ESCAPE 2", "SELECT f(1", "SELECT (SELECT 1)",
                    "SELECT IN", "SELECT 3 NULL", "SELECT 1 CASE",
                    "SELECT 1 NOT", "SELECT 1 NOT NOT 1", "SELECT 1 FROM t",
                    "SELECT *", "SELECT 1 x y", "SELECT 1 AS a.b",
                    "SELECT 1 LIMIT 2, 3 OFFSET 4", "SELECT 1 OFFSET 2"]:
            with self.subTest(bad=bad):
                try:
                    parse(bad)
                except SQLError as exc:
                    self.assertTrue(exc.position is not None
                                    or exc.word is not None,
                                    "no position or word in: " + str(exc))
                else:
                    self.fail("no SQLError for " + repr(bad))

    def test_only_sqlerror_escapes(self):
        # Random junk of every kind: SQLError or a tree, never anything else.
        rng = random.Random(4242)
        pieces = ["SELECT", "select", "1", "0x", "1e", "+", "-", "*", "||",
                  "'", '"', "[", "]", "`", "(", ")", ",", ";", "--", "/*",
                  "*/", "?", ":", "@", "$", "!", "#", "~", "a b", "NULL",
                  "CASE", "END", "CAST", "AS", "collate", "is", "not",
                  "and", "or", "like", "between", "in", "x'0'", "'a''b'",
                  "9223372036854775808", " ", "\t", "\n", "\x00", "\u00e9"]
        alphabet = string.printable
        for i in range(600):
            n = rng.randint(1, 12)
            text = "".join(rng.choice(pieces) for _ in range(n))
            if i % 3 == 0:
                text = "".join(rng.choice(alphabet)
                               for _ in range(rng.randint(0, 30)))
            with self.subTest(i=i, text=text):
                try:
                    r = parse(text)
                    if r is not None:
                        to_sql(r)
                except SQLError:
                    pass

    def test_deep_nesting_and_chains(self):
        text = "SELECT " + "("*100 + "1" + ")"*100
        self.assertEqual(to_sql(parse(text)), "SELECT 1")
        text = "SELECT " + "+".join(["1"] * 2000)
        node = to_sql(parse(text))
        self.assertEqual(node.count("+"), 1999)
        text = "SELECT " + " AND ".join(["1"] * 2000)
        node = to_sql(parse(text))
        self.assertEqual(node.count("AND"), 1999)
        # Right-nested and prefix chains as well.
        text = "SELECT " + "1-(1-" * 500 + "0" + ")" * 500
        self.assertTrue(to_sql(parse(text)))
        text = "SELECT " + "NOT " * 2000 + "1"
        self.assertTrue(to_sql(parse(text)))

    def test_to_sql_example_from_the_brief(self):
        self.assertEqual(to_sql(parse("SELECT 1+2*3 AS a")),
                         "SELECT (1 + (2 * 3)) AS a")


class TestToSql(unittest.TestCase):
    def test_operators_are_parenthesized(self):
        cases = [
            ("SELECT 1+2*3", "SELECT (1 + (2 * 3))"),
            ("SELECT 1*2+3", "SELECT ((1 * 2) + 3)"),
            ("SELECT -1", "SELECT (- 1)"),
            ("SELECT NOT 1", "SELECT (NOT 1)"),
            ("SELECT 1 AND 0 OR 1", "SELECT ((1 AND 0) OR 1)"),
            ("SELECT 1 IS NULL", "SELECT (1 IS NULL)"),
            ("SELECT 1 ISNULL", "SELECT (1 ISNULL)"),
            ("SELECT 1 NOT NULL", "SELECT (1 NOT NULL)"),
            ("SELECT 1 BETWEEN 0 AND 2", "SELECT (1 BETWEEN 0 AND 2)"),
            ("SELECT 1 NOT IN (2, 3)", "SELECT (1 NOT IN (2, 3))"),
            ("SELECT 1 IN ()", "SELECT (1 IN ())"),
            ("SELECT 'a' LIKE 'b' ESCAPE '#'",
             "SELECT ('a' LIKE 'b' ESCAPE '#')"),
            ("SELECT 1 COLLATE nocase", "SELECT (1 COLLATE nocase)"),
            ("SELECT a || b", "SELECT (a || b)"),
            ("SELECT x IS NOT DISTINCT FROM y",
             "SELECT (x IS NOT DISTINCT FROM y)"),
        ]
        for text, want in cases:
            with self.subTest(text=text):
                self.assertEqual(to_sql(parse(text)), want)

    def test_literals_are_normalized_but_equal(self):
        cases = [
            ("SELECT 1_000", "SELECT 1000"),
            ("SELECT 0x1F", "SELECT 31"),
            ("SELECT 1.", "SELECT 1.0"),
            ("SELECT .5", "SELECT 0.5"),
            ("SELECT 1e-3", "SELECT 0.001"),
            ("SELECT 'it''s'", "SELECT 'it''s'"),
            ("SELECT x'00FF'", "SELECT x'00ff'"),
            ("SELECT NULL", "SELECT NULL"),
            ("SELECT TRUE", "SELECT TRUE"),
            ("SELECT 9223372036854775808", "SELECT 9223372036854775808"),
        ]
        for text, want in cases:
            with self.subTest(text=text):
                self.assertEqual(to_sql(parse(text)), want)

    def test_case_and_cast_rendering(self):
        # Branches render like any other operand: operators in
        # parentheses, atoms bare.
        self.assertEqual(
            to_sql(parse("SELECT CASE WHEN a THEN b ELSE c END")),
            "SELECT CASE WHEN a THEN b ELSE c END")
        self.assertEqual(
            to_sql(parse("SELECT CASE WHEN a+b THEN 1+2 END")),
            "SELECT CASE WHEN (a + b) THEN (1 + 2) END")
        self.assertEqual(
            to_sql(parse("SELECT CASE x WHEN 1 THEN 2 END")),
            "SELECT CASE x WHEN 1 THEN 2 END")
        self.assertEqual(to_sql(parse("SELECT CAST(1 AS INT)")),
                         "SELECT CAST(1 AS INT)")
        self.assertEqual(to_sql(parse("SELECT CAST(1+1 AS INT)")),
                         "SELECT CAST((1 + 1) AS INT)")

    def test_functions(self):
        self.assertEqual(to_sql(parse("SELECT count(*), f(DISTINCT 1)")),
                         "SELECT count(*), f(DISTINCT 1)")

    def test_built_from_the_tree_only(self):
        # Comments and the original spacing are gone; only the tree remains.
        self.assertEqual(to_sql(parse("SELECT 1  /* c */ +\n 2  AS  a  ")),
                         "SELECT (1 + 2) AS a")

    def test_none_and_junk_raise_sqlerror(self):
        with self.assertRaises(SQLError):
            to_sql(None)
        with self.assertRaises(SQLError):
            to_sql(42)

    def test_alias_requoting(self):
        self.assertEqual(to_sql(parse("SELECT 1 AS \"a b\"")),
                         "SELECT 1 AS \"a b\"")
        self.assertEqual(to_sql(parse("SELECT 1 AS [c d]")),
                         "SELECT 1 AS \"c d\"")


# ---------------------------------------------------------------------------
# Equivalence with SQLite on random expressions
# ---------------------------------------------------------------------------

_BIN_PREC = {"OR": 1, "AND": 2, "=": 4, "==": 4, "!=": 4, "<>": 4,
             "<": 5, "<=": 5, ">": 5, ">=": 5, "&": 6, "|": 6, "<<": 6,
             ">>": 6, "+": 7, "-": 7, "*": 8, "/": 8, "%": 8, "||": 9}

# Nodes that sit at the equality level and are not plain binary operators.
_EQ_NODES = ("between", "in", "like", "glob", "isnull", "is")

_STRINGS = ["'a'", "'abc'", "''", "'a''b'", "'xyz'", "'A'", "'ab'"]
_FLOATS = ["0.5", "1.25", "3.75", "100.0", "0.001", "12345.678", "2.0"]
_INTS = ["0", "1", "2", "3", "7", "10", "100", "1000"]
_ODD_LITERALS = ["1_000", "0x1F", "0X1f", "1.", ".5", "1e-3", "1E2", "0x0"]
# Literals only the spelling test uses: abs(-9223372036854775808) is a
# run-time integer overflow in SQLite, so huge ints stay out of the random
# expression pool (the spelling test only compares typeof and IS).
_BIG_INTS = ["9223372036854775807", "9223372036854775808"]
_BLOBS = ["x''", "x'00ff'", "x'616263'"]
_KEYWORD_LITS = ["NULL", "TRUE", "FALSE"]
_GLOB_CHARS = ["'a'", "'b'", "'*'", "'?'"]
_LIKE_CHARS = ["'a'", "'b'", "'%'", "'_'"]
_ESCAPE_CHARS = ["'#'", "'!'", "'~'"]
_COLLATIONS = ["nocase", "binary", "RTRIM"]
_CAST_TYPES = ["INTEGER", "TEXT", "REAL", "NUMERIC", "BLOB", "INT",
               "VARCHAR(8)", "DECIMAL(4, 2)", "DOUBLE"]
# Functions that are safe on any value in SQLite (no errors, no randomness,
# no dates) so every generated expression evaluates.
_FUNCS1 = ["abs", "length", "lower", "upper", "typeof", "hex", "quote"]
_FUNCSN = [("coalesce", 2, 3), ("ifnull", 2, 2), ("nullif", 2, 2),
           ("max", 2, 3), ("min", 2, 3), ("replace", 3, 3),
           ("instr", 2, 2), ("ltrim", 1, 2), ("rtrim", 1, 2),
           ("trim", 1, 2), ("round", 1, 2), ("substr", 2, 3)]


class _Gen:
    """Builds random expression trees whose bare rendering (no extra
    parentheses) reads back in SQLite as exactly the same tree. Every
    child slot uses the minimum precedence the SQLite grammar reads there,
    so the rendered text can never regroup."""

    def __init__(self, rng):
        self.rng = rng

    def leaf(self):
        rng = self.rng
        kind = rng.random()
        if kind < 0.30:
            return ("lit", rng.choice(_INTS))
        if kind < 0.40:
            return ("lit", rng.choice(_FLOATS))
        if kind < 0.50:
            return ("lit", rng.choice(_ODD_LITERALS))
        if kind < 0.60:
            return ("lit", rng.choice(_STRINGS))
        if kind < 0.65:
            return ("lit", rng.choice(_BLOBS))
        if kind < 0.70:
            return ("lit", rng.choice(_KEYWORD_LITS))
        return ("lit", rng.choice(_INTS))

    def expr(self, min_prec, depth):
        rng = self.rng
        opts = ["leaf"]
        if depth > 0:
            opts += ["case", "cast", "func", "func"]
            if min_prec <= 11:
                opts.append("unary")
            if min_prec <= 10:
                opts.append("collate")
            binops = [op for op, p in _BIN_PREC.items() if p >= min_prec]
            if binops:
                opts.append("bin")
            if min_prec <= 4:
                opts += list(_EQ_NODES)
            if min_prec <= 3:
                opts.append("not")
        kind = rng.choice(opts)
        d = depth - 1
        if kind == "leaf":
            return self.leaf()
        if kind == "unary":
            return ("unary", rng.choice(["-", "+", "~"]),
                    self.expr(11, d))
        if kind == "collate":
            return ("collate", self.expr(10, d), rng.choice(_COLLATIONS))
        if kind == "bin":
            binops = [op for op, p in _BIN_PREC.items() if p >= min_prec]
            op = rng.choice(binops)
            p = _BIN_PREC[op]
            return ("bin", op, self.expr(p, d), self.expr(p + 1, d))
        if kind == "not":
            return ("not", self.expr(3, d))
        if kind == "between":
            return ("between", rng.random() < 0.3, self.expr(4, d),
                    self.expr(4, d), self.expr(5, d))
        if kind == "in":
            n = rng.randint(0, 3)
            return ("in", rng.random() < 0.3, self.expr(4, d),
                    [self.expr(1, d) for _ in range(n)])
        if kind == "like":
            escape = rng.choice(_ESCAPE_CHARS) if rng.random() < 0.5 else None
            return ("like", rng.random() < 0.3, self.expr(4, d),
                    self.expr(5, d), escape)
        if kind == "glob":
            return ("glob", rng.random() < 0.3, self.expr(4, d),
                    self.expr(5, d))
        if kind == "isnull":
            return ("isnull", self.expr(4, d),
                    rng.choice(["ISNULL", "NOTNULL", "NOT NULL"]))
        if kind == "is":
            op = rng.choice(["IS", "IS NOT", "IS DISTINCT FROM",
                             "IS NOT DISTINCT FROM"])
            if rng.random() < 0.4:
                right = ("lit", rng.choice(["NULL", "TRUE", "FALSE"]))
            else:
                right = self.expr(5, d)
            return ("is", self.expr(4, d), op, right)
        if kind == "case":
            n = rng.randint(1, 3)
            clauses = [(self.expr(1, d), self.expr(1, d)) for _ in range(n)]
            operand = self.expr(1, d) if rng.random() < 0.3 else None
            else_res = self.expr(1, d) if rng.random() < 0.5 else None
            return ("case", operand, clauses, else_res)
        if kind == "cast":
            return ("cast", self.expr(1, d), rng.choice(_CAST_TYPES))
        # func
        if rng.random() < 0.15:
            return ("func", "count", [], False, True)
        name = rng.choice(_FUNCS1 + [f[0] for f in _FUNCSN])
        lo_hi = None
        for f in _FUNCSN:
            if f[0] == name:
                lo_hi = f
        if name in _FUNCS1:
            nargs = 1
        else:
            lo, hi = lo_hi[1], lo_hi[2]
            nargs = rng.randint(lo, hi)
        # DISTINCT needs one argument, and only the one-argument functions
        # take it without a run-time arity error.
        distinct = rng.random() < 0.15 and name in _FUNCS1
        args = [self.expr(1, d) for _ in range(nargs)]
        if name == "round" and nargs == 2:
            args[1] = ("lit", rng.choice(["0", "1", "2"]))
        if name == "substr" and nargs >= 2:
            args[1] = ("lit", rng.choice(["1", "2"]))
            if nargs == 3:
                args[2] = ("lit", rng.choice(["1", "2", "3"]))
        star = False
        return ("func", name, args, distinct, star)

    def render(self, node):
        kind = node[0]
        if kind == "lit":
            return node[1]
        if kind == "bin":
            # node = ("bin", op, left, right)
            return "%s %s %s" % (self.render(node[2]), node[1],
                                 self.render(node[3]))
        if kind == "unary":
            return "%s %s" % (node[1], self.render(node[2]))
        if kind == "collate":
            return "%s COLLATE %s" % (self.render(node[1]), node[2])
        if kind == "not":
            return "NOT %s" % self.render(node[1])
        if kind == "between":
            # node = ("between", negated, operand, low, high)
            return "%s %sBETWEEN %s AND %s" % (
                self.render(node[2]), "NOT " if node[1] else "",
                self.render(node[3]), self.render(node[4]))
        if kind == "in":
            # node = ("in", negated, operand, items)
            items = ", ".join(self.render(i) for i in node[3])
            return "%s %sIN (%s)" % (
                self.render(node[2]), "NOT " if node[1] else "", items)
        if kind == "like":
            # node = ("like", negated, operand, pattern, escape)
            text = "%s %sLIKE %s" % (
                self.render(node[2]), "NOT " if node[1] else "",
                self.render(node[3]))
            if node[4] is not None:
                text += " ESCAPE " + node[4]
            return text
        if kind == "glob":
            # node = ("glob", negated, operand, pattern)
            return "%s %sGLOB %s" % (
                self.render(node[2]), "NOT " if node[1] else "",
                self.render(node[3]))
        if kind == "isnull":
            return "%s %s" % (self.render(node[1]), node[2])
        if kind == "is":
            return "%s %s %s" % (self.render(node[1]), node[2],
                                 self.render(node[3]))
        if kind == "case":
            parts = ["CASE"]
            if node[1] is not None:
                parts.append(self.render(node[1]))
            for cond, result in node[2]:
                parts.append("WHEN %s THEN %s" % (self.render(cond),
                                                  self.render(result)))
            if node[3] is not None:
                parts.append("ELSE " + self.render(node[3]))
            parts.append("END")
            return " ".join(parts)
        if kind == "cast":
            return "CAST(%s AS %s)" % (self.render(node[1]), node[2])
        # func
        if node[4]:  # star
            return node[1] + "(*)"
        inner = ", ".join(self.render(a) for a in node[2])
        if node[3]:
            inner = "DISTINCT " + inner
        return node[1] + "(" + inner + ")"


class TestSqliteEquivalence(unittest.TestCase):
    """The original bare text and the fully parenthesized to_sql text must
    give the same result in SQLite, always. `x IS y` compares value and
    type in one step (1 IS 1.0 is 0, NULL IS NULL is 1)."""

    N_EXPR = 2000

    def test_random_expressions(self):
        rng = random.Random(20261224)
        gen = _Gen(rng)
        conn = sqlite3.connect(":memory:")
        try:
            for i in range(self.N_EXPR):
                depth = rng.choice([1, 2, 2, 3, 3, 4])
                node = gen.expr(1, depth)
                text = gen.render(node)
                original = "SELECT (" + text + ")"
                stmt = parse("SELECT " + text)
                self.assertIsNotNone(stmt, text)
                rendered = to_sql(stmt)
                with self.subTest(i=i, text=text, rendered=rendered):
                    want = conn.execute(original + " IS (" + _strip_select(
                        rendered) + ")").fetchone()[0]
                    self.assertEqual(want, 1)
        finally:
            conn.close()

    def test_random_literal_spellings(self):
        # Every literal spelling must survive to_sql with the same value
        # and type in SQLite.
        rng = random.Random(777)
        pool = _INTS + _FLOATS + _ODD_LITERALS + _STRINGS + _BLOBS \
            + _KEYWORD_LITS + _BIG_INTS
        conn = sqlite3.connect(":memory:")
        try:
            for i in range(500):
                text = rng.choice(pool)
                stmt = parse("SELECT " + text)
                rendered = to_sql(stmt)
                literal = _strip_select(rendered)
                with self.subTest(i=i, text=text, rendered=rendered):
                    a = conn.execute("SELECT typeof(" + text + ")").fetchone()[0]
                    b = conn.execute("SELECT typeof(" + literal + ")").fetchone()[0]
                    self.assertEqual(a, b)
                    same = conn.execute(
                        "SELECT (" + text + ") IS (" + literal + ")").fetchone()[0]
                    self.assertEqual(same, 1)
        finally:
            conn.close()

    def test_deep_text_still_parses_and_renders(self):
        # SQLite itself refuses expression trees deeper than 1000, so the
        # comparison stops there; the parse and the rendering must work.
        text = "SELECT " + "+".join(["1"] * 900)
        rendered = to_sql(parse(text))
        conn = sqlite3.connect(":memory:")
        try:
            self.assertEqual(conn.execute(rendered).fetchone()[0], 900)
        finally:
            conn.close()
        text = "SELECT " + "+".join(["1"] * 2000)
        self.assertTrue(to_sql(parse(text)))

    def test_big_integer_rules(self):
        # 9223372036854775808 is a real, -9223372036854775808 an integer,
        # in the original text and in the to_sql text alike.
        conn = sqlite3.connect(":memory:")
        try:
            for text, want_type in [("9223372036854775808", "real"),
                                    ("-9223372036854775808", "integer"),
                                    ("- 9223372036854775808", "integer")]:
                rendered = to_sql(parse("SELECT " + text))
                with self.subTest(text=text):
                    got = conn.execute(
                        "SELECT typeof(" + rendered[len("SELECT "):] + ")"
                    ).fetchone()[0]
                    self.assertEqual(got, want_type)
        finally:
            conn.close()


def _strip_select(rendered):
    # to_sql renders the whole statement; the tests compare expressions.
    prefix = "SELECT "
    assert rendered.startswith(prefix)
    return rendered[len(prefix):]


# ---------------------------------------------------------------------------
# Hex literals: signed 64-bit, "too big" past 64 bits, minus folding
# ---------------------------------------------------------------------------

class TestHexLiterals(unittest.TestCase):
    """SQLite 3.49 reads a hex literal as a signed 64-bit integer: the
    value must fit in 64 bits (else "hex literal too big") and is then
    taken as two's complement, so 0xFFFFFFFFFFFFFFFF is -1 and
    0x8000000000000000 is -9223372036854775808. A unary minus folds into
    the literal, so -0x8000000000000000 (negating INT64_MIN) overflows and
    is refused, while every other -0x... whose value fits is fine."""

    def _sqlite(self, conn, text):
        """('ok', value) when text runs in sqlite3, else ('err',)."""
        try:
            return ("ok", conn.execute(text).fetchone()[0])
        except sqlite3.Error:
            return ("err",)

    def test_hex_token_values(self):
        def val(text):
            return [t.value for t in tokenize(text) if t.kind == INT][0]
        self.assertEqual(val("0x0"), 0)
        self.assertEqual(val("0x1F"), 31)
        self.assertEqual(val("0X1f"), 31)
        self.assertEqual(val("0x7FFFFFFFFFFFFFFF"), 9223372036854775807)
        self.assertEqual(val("0x8000000000000000"), -9223372036854775808)
        self.assertEqual(val("0x8000_0000_0000_0000"), -9223372036854775808)
        self.assertEqual(val("0xFFFFFFFFFFFFFFFF"), -1)
        # leading zeros do not change the value
        self.assertEqual(val("0x0000000000000000FFFFFFFFFFFFFFFF"), -1)

    def test_known_signed_values(self):
        conn = sqlite3.connect(":memory:")
        try:
            cases = [("SELECT 0x0", 0), ("SELECT 0x1F", 31),
                     ("SELECT 0x7FFFFFFFFFFFFFFF", 9223372036854775807),
                     ("SELECT 0x8000000000000000", -9223372036854775808),
                     ("SELECT 0x8000000000000001", -9223372036854775807),
                     ("SELECT 0xFFFFFFFFFFFFFFFF", -1),
                     ("SELECT 0xC000000000000000", -4611686018427387904),
                     ("SELECT 0xFFFF000000000000", -281474976710656)]
            for text, want in cases:
                with self.subTest(text=text):
                    self.assertEqual(self._sqlite(conn, text), ("ok", want))
                    # ... and the rendered text reads back the same value.
                    self.assertEqual(self._sqlite(conn, to_sql(parse(text))),
                                     ("ok", want))
        finally:
            conn.close()

    def test_to_sql_renders_signed(self):
        self.assertEqual(to_sql(parse("SELECT 0xFFFFFFFFFFFFFFFF")),
                         "SELECT -1")
        self.assertEqual(to_sql(parse("SELECT 0x8000000000000000")),
                         "SELECT -9223372036854775808")
        self.assertEqual(to_sql(parse("SELECT 0x1F")), "SELECT 31")

    def test_minus_folding(self):
        conn = sqlite3.connect(":memory:")
        try:
            # -0x8000000000000000 negates INT64_MIN: SQLite refuses it and
            # so do we.
            self.assertEqual(
                self._sqlite(conn, "SELECT -0x8000000000000000"), ("err",))
            with self.assertRaises(SQLError):
                parse("SELECT -0x8000000000000000")
            # ... but the minus folds fine for every other magnitude.
            for m in ["0x8000000000000001", "0xFFFFFFFFFFFFFFFF",
                      "0x7FFFFFFFFFFFFFFF", "0xC000000000000000",
                      "0x800000000000000", "0x1", "0x0"]:
                text = "SELECT -" + m
                with self.subTest(text=text):
                    s = self._sqlite(conn, text)
                    self.assertEqual(s[0], "ok")
                    self.assertEqual(self._sqlite(conn, to_sql(parse(text))), s)
        finally:
            conn.close()

    def test_too_big(self):
        conn = sqlite3.connect(":memory:")
        try:
            for text in ["SELECT 0x10000000000000000",    # 2^64
                         "SELECT 0x1FFFFFFFFFFFFFFFF",     # 17 sig digits
                         "SELECT 0xDEADBEEFDEADBEEFDEADBEEF",
                         "SELECT -0x10000000000000000"]:
                with self.subTest(text=text):
                    self.assertEqual(self._sqlite(conn, text), ("err",))
                    with self.assertRaises(SQLError):
                        parse(text)
        finally:
            conn.close()

    def test_random_hex_agrees_with_sqlite(self):
        # Hex literals of any length, with and without a minus sign, must
        # be accepted (or refused) and valued exactly as sqlite3 does.
        rng = random.Random(20261225)
        hexd = "0123456789abcdefABCDEF"
        conn = sqlite3.connect(":memory:")
        try:
            for i in range(500):
                ndig = rng.randint(1, 20)
                digits = "".join(rng.choice(hexd) for _ in range(ndig))
                if rng.random() < 0.3:                 # leading zeros
                    digits = "0" * rng.randint(1, 4) + digits
                if rng.random() < 0.2:                 # digit separators
                    digits = "_".join(digits[j:j + 2]
                                      for j in range(0, len(digits), 2))
                lit = "0x" + digits
                for text in ("SELECT " + lit, "SELECT -" + lit):
                    with self.subTest(i=i, text=text):
                        s = self._sqlite(conn, text)
                        try:
                            rendered = to_sql(parse(text))
                            ours_ok = True
                        except SQLError:
                            rendered = None
                            ours_ok = False
                        self.assertEqual(s[0] == "ok", ours_ok, text)
                        if s[0] == "ok":
                            self.assertEqual(self._sqlite(conn, rendered), s,
                                             text)
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Keyword placement: after a dot, and ESCAPE after GLOB / MATCH / REGEXP
# ---------------------------------------------------------------------------

class TestKeywordPlacement(unittest.TestCase):
    def _expr(self, sql):
        return parse("SELECT " + sql).items[0].expr

    def test_keywords_after_a_dot(self):
        # After the dot the rules are those of a name after AS: CAST and
        # RAISE are fine, NULL and every hard keyword are syntax errors,
        # and the soft join/operator words are ordinary names.
        for good in ["t.cast", "t.raise", "t.a", "t.left", "t.glob",
                     "t.true", "t.key", "t.end", "t.regexp", "t.match",
                     "t.like", "t.natural", "t.indexed"]:
            with self.subTest(good=good):
                ref = self._expr(good)
                self.assertIsInstance(ref, ColumnRef)
                self.assertEqual(len(ref.parts), 2)
        for bad in ["t.and", "t.null", "t.select", "t.is", "t.not", "t.or",
                    "t.where", "t.from", "t.between", "t.case", "t.when",
                    "t.then", "t.else", "t.all", "t.distinct", "t.using",
                    "t.join", "t.index", "t.check", "t.default", "t.collate",
                    "t.escape", "t.isnull"]:
            with self.subTest(bad=bad):
                with self.assertRaises(SQLError):
                    parse("SELECT " + bad)
        # three parts are the maximum; four is a syntax error
        self.assertIsInstance(self._expr("a.b.c"), ColumnRef)
        with self.assertRaises(SQLError):
            parse("SELECT a.b.c.d")

    def test_keywords_after_dot_match_sqlite(self):
        # Cross-check: a hard keyword after the dot is a syntax error in
        # sqlite3 too; CAST / RAISE / soft words parse there and fail only
        # on name resolution, which is not this parser's job.
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE t(a)")
        try:
            for word, want_syntax_err in [("and", True), ("null", True),
                                          ("select", True), ("is", True),
                                          ("not", True),
                                          ("cast", False), ("raise", False),
                                          ("left", False), ("glob", False),
                                          ("true", False)]:
                with self.subTest(word=word):
                    try:
                        conn.execute("SELECT t." + word + " FROM t")
                        msg = None
                    except sqlite3.Error as exc:
                        msg = str(exc)
                    is_syntax = msg is not None and "syntax error" in msg
                    self.assertEqual(is_syntax, want_syntax_err)
        finally:
            conn.close()

    def test_escape_after_glob_match_regexp(self):
        # SQLite's grammar reads ESCAPE for GLOB, MATCH and REGEXP too (it
        # only fails later, when the function is resolved with the wrong
        # number of arguments), and refuses a second ESCAPE.
        for kind in ["LIKE", "GLOB", "MATCH", "REGEXP"]:
            e = self._expr("1 " + kind + " 'a' ESCAPE '#'")
            with self.subTest(kind=kind):
                self.assertIsInstance(e, Like)
                self.assertEqual(e.kind, kind)
                self.assertIsNotNone(e.escape)
                self.assertEqual(e.escape.value, "#")
            n = self._expr("1 NOT " + kind + " 'a' ESCAPE '#'")
            with self.subTest(kind=kind, negated=True):
                self.assertIsInstance(n, Like)
                self.assertTrue(n.negated)
                self.assertIsNotNone(n.escape)
            text = "SELECT 1 " + kind + " 'a' ESCAPE '#'"
            self.assertEqual(to_sql(parse(text)),
                             "SELECT (1 " + kind + " 'a' ESCAPE '#')")
        # a second ESCAPE is a syntax error
        for kind in ["LIKE", "GLOB", "MATCH", "REGEXP"]:
            with self.subTest(kind=kind):
                with self.assertRaises(SQLError):
                    parse("SELECT 1 " + kind + " 'a' ESCAPE '#' ESCAPE '#'")

    def test_escape_glob_match_match_sqlite(self):
        conn = sqlite3.connect(":memory:")
        try:
            for kind in ["GLOB", "MATCH"]:
                # one ESCAPE: sqlite3 parses it (the failure, if any, is a
                # function-arity one, not a syntax one)
                try:
                    conn.execute("SELECT 1 " + kind + " 'a' ESCAPE '#'")
                    msg = None
                except sqlite3.Error as exc:
                    msg = str(exc)
                with self.subTest(kind=kind, doubled=False):
                    self.assertTrue(msg is None or "syntax error" not in msg)
                # a second ESCAPE is a syntax error
                try:
                    conn.execute(
                        "SELECT 1 " + kind + " 'a' ESCAPE '#' ESCAPE '#'")
                    msg2 = None
                except sqlite3.Error as exc:
                    msg2 = str(exc)
                with self.subTest(kind=kind, doubled=True):
                    self.assertIsNotNone(msg2)
                    self.assertIn("syntax error", msg2)
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Differential agreement with sqlite3 on random, mutated and junk text
# ---------------------------------------------------------------------------

# sqlite3 error messages that mean the SYNTAX was fine but something later
# failed: name resolution (this parser does none), function arity, or run
# time. Everything else sqlite3 rejects is a syntax rejection.
_SYNTAX_PATTERNS = ("syntax error", "incomplete input", "unrecognized token",
                    "hex literal too big")


def _is_syntax_error(msg):
    m = msg.lower()
    return any(p in m for p in _SYNTAX_PATTERNS)


# Valid texts to mutate. Kept inside task 1.3a's language: no bare column
# names, no function calls, and no IN / GLOB whose mutated forms sqlite3
# reads as a table or subquery reference (a later task's feature).
_MUTATION_POOL = [
    "SELECT 1", "SELECT 1 + 2", "SELECT 1 - 3", "SELECT 2 / 4",
    "SELECT 'a' || 'b'", "SELECT 1 < 2", "SELECT 1 = 1", "SELECT 1 <> 2",
    "SELECT 1 <= 2", "SELECT 1 >> 1", "SELECT NOT 1", "SELECT 1 AND 0",
    "SELECT 1 OR 0", "SELECT 1 IS NULL", "SELECT 1 IS NOT NULL",
    "SELECT 1 BETWEEN 0 AND 2", "SELECT 'a' LIKE 'b' ESCAPE '#'",
    "SELECT 'abc' LIKE 'a%'", "SELECT CASE WHEN 1 THEN 2 ELSE 3 END",
    "SELECT CASE 1 WHEN 1 THEN 2 END", "SELECT -1", "SELECT +1",
    "SELECT ~1", "SELECT TRUE", "SELECT FALSE", "SELECT NULL", "SELECT 0x1F",
    "SELECT x'00ff'", "SELECT 1.5", "SELECT 1e3", "SELECT 1 COLLATE nocase",
    "SELECT CAST(1 AS INTEGER)", "SELECT DISTINCT 1", "SELECT 1 LIMIT 2",
    "SELECT 1 WHERE 1",
]

# Letters, digits and spaces only: a mutation can then never build a new
# operator adjacency (sqlite3's JSON "->"), a star-select, a ";" statement
# separator or a "#" parameter, so every disagreement is a real one.
_MUTATION_ALPHA = string.digits + string.ascii_letters + " "

# Random words of the language. No "*" (star-select) and no "IN" (sqlite3
# reads "IN <string>" as a table reference); both are later tasks' features.
_WORD_VOCAB = [
    "+", "-", "/", "%", "||", "&", "|", "<<", ">>", "~", "=", "==", "!=",
    "<>", "<", "<=", ">", ">=", "(", ")", ",", "AND", "OR", "NOT", "IS",
    "NULL", "BETWEEN", "LIKE", "ESCAPE", "CASE", "WHEN", "THEN", "ELSE",
    "END", "DISTINCT", "ALL", "COLLATE", "ISNULL", "NOTNULL", "TRUE",
    "FALSE", "0", "1", "2", "3", "7", "'a'", "'b'", "''", "x'00ff'",
    "0x1F", "1.5", "1e3",
]


def _mutate(text, rng):
    """Perturb text with 1-3 random edits: replace, delete, insert or swap
    a character."""
    c = text
    for _ in range(rng.randint(1, 3)):
        if not c:
            break
        i = rng.randrange(len(c))
        op = rng.random()
        if op < 0.4:
            c = c[:i] + rng.choice(_MUTATION_ALPHA) + c[i + 1:]
        elif op < 0.6:
            c = c[:i] + c[i + 1:]
        elif op < 0.8:
            c = c[:i] + rng.choice(_MUTATION_ALPHA) + c[i:]
        else:
            j = i + 1
            if j < len(c):
                c = c[:i] + c[j] + c[i] + c[j + 1:]
    return c


class TestRandomAgreement(unittest.TestCase):
    """A fixed-seed differential test: about 4000 texts from three sources
    - random expressions rendered without extra parentheses, mutated valid
    texts, and random words of the language - are checked against sqlite3
    for whether each is accepted, and for the result it gives."""

    N_EXPR = 1500
    N_MUTATE = 1500
    N_WORDS = 1000

    def _check(self, conn, text, mismatches):
        # our parser: accepted (a tree) or refused (SQLError)?
        try:
            node = parse(text)
            ours_ok = True
        except SQLError:
            ours_ok = False
            node = None
        rendered = to_sql(node) if node is not None else None
        # sqlite3: did it get past the syntax, and what did it return?
        sql_row = None
        ran = False
        try:
            sql_row = conn.execute(text).fetchone()
            ran = True
        except sqlite3.Error as exc:
            sql_syn_ok = not _is_syntax_error(str(exc))
        else:
            sql_syn_ok = True
        if ours_ok != sql_syn_ok:
            mismatches.append(("accept", text, ours_ok, sql_syn_ok))
            return
        # when sqlite3 truly ran it and we accepted, the rendered text must
        # give the same row.
        if ran and ours_ok and rendered is not None:
            try:
                r_row = conn.execute(rendered).fetchone()
            except sqlite3.Error as exc:
                mismatches.append(("render", text, str(exc), rendered))
                return
            if sql_row != r_row:
                mismatches.append(("value", text, sql_row, r_row))

    def test_agreement_with_sqlite3(self):
        rng = random.Random(20261226)          # fixed seed
        conn = sqlite3.connect(":memory:")
        mismatches = []
        try:
            gen = _Gen(rng)
            for _ in range(self.N_EXPR):
                text = "SELECT " + gen.render(
                    gen.expr(1, rng.choice([1, 2, 2, 3, 3, 4])))
                self._check(conn, text, mismatches)
            for _ in range(self.N_MUTATE):
                self._check(conn,
                            _mutate(rng.choice(_MUTATION_POOL), rng),
                            mismatches)
            for _ in range(self.N_WORDS):
                text = "SELECT " + " ".join(
                    rng.choice(_WORD_VOCAB) for _ in range(rng.randint(1, 10)))
                self._check(conn, text, mismatches)
        finally:
            conn.close()
        self.assertEqual(
            mismatches[:10], [],
            "%d disagreements with sqlite3; first 10: %r"
            % (len(mismatches), mismatches[:10]))


if __name__ == "__main__":
    unittest.main()