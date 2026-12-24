"""The SQL parser: text in, a syntax tree out, and back to SQL text.

`parse(sql)` reads one statement (an optional `;` at the end) and returns
its tree, or None for text that holds no statement (empty, only comments,
only `;`). More than one statement is an error. Every bad text raises
SQLError with the position or the word it is about; no other exception
type escapes for any text.

`to_sql(node)` renders the tree as SQL in which every operator with its
operands is in parentheses, built from the tree only, never from the
original text. Running that text in SQLite gives the same result as the
original text, always: the tree records the exact grouping, and every
literal is rendered so SQLite reads back the same value (ints as exact
decimal, reals by their shortest round-trip form, blobs as even hex,
strings with '' escaping).

Grammar (the base for the whole SQL language; joins, subqueries and DDL
come later, so the statement parser is kept separate from the expression
parser and the node types are open):

    SELECT [DISTINCT|ALL] expr [[AS] name], ...
           [WHERE expr] [LIMIT expr [OFFSET expr | , expr]]

Operator precedence follows SQLite 3.49 (sqlite.org/lang_expr.html),
highest first: unary ~ + - and postfix COLLATE; || ; * / % ; + - ;
& | << >> ; < <= > >= ; = == != <> IS [NOT] [DISTINCT FROM] BETWEEN
IN LIKE GLOB ISNULL NOTNULL [NOT NULL] ; NOT ; AND ; OR. LIKE's pattern
is read at the relational level and its ESCAPE operand above it, as in
the SQLite grammar; BETWEEN reads its low bound at the equality level
and its high bound at the relational level.

Deep input works: chains of 2,000 + or AND terms are read by a loop, not
by recursion, and 100 nested parentheses need only a little stack. The
module raises the recursion limit (pure-Python frames cost no C stack in
3.11+) so that to_sql can also render trees a few thousand deep.
"""

import math
import re
import sys

from . import SQLError
from .tokenizer import (BLOB, EOF, FLOAT, INT, NAME, PARAM, PUNCT, QNAME,
                        STRING, tokenize)

# to_sql recurses once or twice per tree level; a 2,000-term chain makes a
# 2,000-deep tree. Python 3.11+ runs pure-Python calls without C stack, so
# a higher limit is safe here.
if sys.getrecursionlimit() < 20000:
    sys.setrecursionlimit(20000)

# Operator precedence (higher binds tighter), from the SQLite docs table.
P_OR = 1
P_AND = 2
P_NOT = 3            # prefix NOT; its operand is read at P_NOT + 1
P_EQUAL = 4          # = == != <> IS BETWEEN IN LIKE GLOB ISNULL NOT NULL
P_RELATIONAL = 5     # < <= > >=
P_BITWISE = 6        # & | << >>
P_ADDITIVE = 7       # + -
P_MULTIPLICATIVE = 8  # * / %
P_CONCAT = 9         # ||
P_COLLATE = 10       # postfix COLLATE
P_UNARY = 11         # prefix ~ + -

_BINPREC = {
    "||": P_CONCAT,
    "*": P_MULTIPLICATIVE, "/": P_MULTIPLICATIVE, "%": P_MULTIPLICATIVE,
    "+": P_ADDITIVE, "-": P_ADDITIVE,
    "&": P_BITWISE, "|": P_BITWISE, "<<": P_BITWISE, ">>": P_BITWISE,
    "<": P_RELATIONAL, "<=": P_RELATIONAL, ">": P_RELATIONAL,
    ">=": P_RELATIONAL,
    "=": P_EQUAL, "==": P_EQUAL, "!=": P_EQUAL, "<>": P_EQUAL,
}

_BARE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*\Z")

# Words that start a clause and are never a bare column alias here.
_NOT_AN_ALIAS = ("where", "limit")


# --------------------------------------------------------------------------
# Tree nodes. Every node renders itself with sql(): operators come out in
# parentheses, everything else bare. Later layers add nodes and clauses
# without changing what is here.
# --------------------------------------------------------------------------

class Node:
    """Base of every syntax tree node."""

    __slots__ = ()

    def sql(self):
        raise NotImplementedError


class IntegerLiteral(Node):
    """An integer or hex literal; the value is exact, of any size. SQLite
    decides at run time whether such a value is an integer or a real."""

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def sql(self):
        return str(self.value)


class FloatLiteral(Node):
    """A real literal. The original text is kept for the rare value that
    has no SQL spelling of its own (infinity from 1e400)."""

    __slots__ = ("value", "text")

    def __init__(self, value, text):
        self.value = value
        self.text = text

    def sql(self):
        if math.isfinite(self.value):
            return repr(self.value)
        return self.text


class StringLiteral(Node):
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def sql(self):
        return "'" + self.value.replace("'", "''") + "'"


class BlobLiteral(Node):
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def sql(self):
        return "x'" + self.value.hex() + "'"


class NullLiteral(Node):
    __slots__ = ()

    def sql(self):
        return "NULL"


class BoolLiteral(Node):
    __slots__ = ("value",)

    def __init__(self, value):
        self.value = bool(value)

    def sql(self):
        return "TRUE" if self.value else "FALSE"


class ColumnRef(Node):
    """A column name: parts is a list of (text, quoted) pairs, as in
    ("t", False), ("a b", True) for t."a b"."""

    __slots__ = ("parts",)

    def __init__(self, parts):
        self.parts = parts

    def sql(self):
        return ".".join(_quote_name(text, quoted) for text, quoted in self.parts)


class Param(Node):
    """A bound parameter: ?, ?1, :name, @name, $name (text as written)."""

    __slots__ = ("text",)

    def __init__(self, text):
        self.text = text

    def sql(self):
        return self.text


class UnaryOp(Node):
    """A prefix operator: op is '-', '+', '~' or 'NOT'."""

    __slots__ = ("op", "operand")

    def __init__(self, op, operand):
        self.op = op
        self.operand = operand

    def sql(self):
        return "(" + self.op + " " + self.operand.sql() + ")"


class BinaryOp(Node):
    """An infix operator: + - * / % || & | << >> < <= > >= = == != <>
    and the IS forms ('IS', 'IS NOT', 'IS DISTINCT FROM',
    'IS NOT DISTINCT FROM'), plus 'AND' and 'OR'."""

    __slots__ = ("op", "left", "right")

    def __init__(self, op, left, right):
        self.op = op
        self.left = left
        self.right = right

    def sql(self):
        return "(" + self.left.sql() + " " + self.op + " " + self.right.sql() + ")"


class Between(Node):
    __slots__ = ("operand", "low", "high", "negated")

    def __init__(self, operand, low, high, negated=False):
        self.operand = operand
        self.low = low
        self.high = high
        self.negated = negated

    def sql(self):
        return "(" + self.operand.sql() + " " + ("NOT " if self.negated else "") \
            + "BETWEEN " + self.low.sql() + " AND " + self.high.sql() + ")"


class InList(Node):
    """x IN (...); items may be empty, as SQLite allows."""

    __slots__ = ("operand", "items", "negated")

    def __init__(self, operand, items, negated=False):
        self.operand = operand
        self.items = items
        self.negated = negated

    def sql(self):
        return "(" + self.operand.sql() + " " + ("NOT " if self.negated else "") \
            + "IN (" + ", ".join(item.sql() for item in self.items) + "))"


class Like(Node):
    """x LIKE y [ESCAPE z], x GLOB y; kind is 'LIKE' or 'GLOB'."""

    __slots__ = ("operand", "pattern", "escape", "negated", "kind")

    def __init__(self, operand, pattern, escape, negated=False, kind="LIKE"):
        self.operand = operand
        self.pattern = pattern
        self.escape = escape
        self.negated = negated
        self.kind = kind

    def sql(self):
        text = "(" + self.operand.sql() + " " + ("NOT " if self.negated else "") \
            + self.kind + " " + self.pattern.sql()
        if self.escape is not None:
            text += " ESCAPE " + self.escape.sql()
        return text + ")"


class IsNull(Node):
    """The postfix forms x ISNULL, x NOTNULL and x NOT NULL; keyword says
    which was written."""

    __slots__ = ("operand", "keyword")

    def __init__(self, operand, keyword):
        self.operand = operand
        self.keyword = keyword

    def sql(self):
        return "(" + self.operand.sql() + " " + self.keyword + ")"


class Collate(Node):
    __slots__ = ("operand", "name", "quoted")

    def __init__(self, operand, name, quoted=False):
        self.operand = operand
        self.name = name
        self.quoted = quoted

    def sql(self):
        return "(" + self.operand.sql() + " COLLATE " \
            + _quote_name(self.name, self.quoted) + ")"


class Case(Node):
    """CASE [operand] WHEN c THEN r ... [ELSE e] END. clauses is a list of
    (condition, result) pairs; operand is None for the searched form."""

    __slots__ = ("operand", "clauses", "else_result")

    def __init__(self, operand, clauses, else_result=None):
        self.operand = operand
        self.clauses = clauses
        self.else_result = else_result

    def sql(self):
        parts = ["CASE"]
        if self.operand is not None:
            parts.append(self.operand.sql())
        for cond, result in self.clauses:
            parts.append("WHEN " + cond.sql() + " THEN " + result.sql())
        if self.else_result is not None:
            parts.append("ELSE " + self.else_result.sql())
        parts.append("END")
        return " ".join(parts)


class Cast(Node):
    """CAST(x AS type name). type_parts is a list of (text, quoted) pairs
    (SQLite type names may be several words, as in DOUBLE PRECISION);
    size_args is None or (n,) or (n, m)."""

    __slots__ = ("operand", "type_parts", "size_args")

    def __init__(self, operand, type_parts, size_args=None):
        self.operand = operand
        self.type_parts = type_parts
        self.size_args = size_args

    def sql(self):
        name = " ".join(_quote_name(t, q) for t, q in self.type_parts)
        if self.size_args:
            name += "(" + ", ".join(str(a) for a in self.size_args) + ")"
        return "CAST(" + self.operand.sql() + " AS " + name + ")"


class FuncCall(Node):
    """A function call: name(args), name(*), name(DISTINCT x)."""

    __slots__ = ("name", "args", "distinct", "star")

    def __init__(self, name, args, distinct=False, star=False):
        self.name = name
        self.args = args
        self.distinct = distinct
        self.star = star

    def sql(self):
        if self.star:
            inner = "*"
        else:
            inner = ", ".join(arg.sql() for arg in self.args)
            if self.distinct:
                inner = "DISTINCT " + inner
        return self.name + "(" + inner + ")"


class ResultItem:
    """One result column: the expression, its optional alias (text and
    whether it was quoted), and source: the original text of the
    expression, which is the column name when there is no AS."""

    __slots__ = ("expr", "alias", "alias_quoted", "source")

    def __init__(self, expr, alias=None, alias_quoted=False, source=""):
        self.expr = expr
        self.alias = alias
        self.alias_quoted = alias_quoted
        self.source = source

    def sql(self):
        text = self.expr.sql()
        if self.alias is not None:
            text += " AS " + _quote_name(self.alias, self.alias_quoted)
        return text


class Select(Node):
    """A SELECT statement: modifier is None, 'DISTINCT' or 'ALL'; limit is
    the row count, limit_offset its offset. The comma form LIMIT a, b
    stores offset=a, limit=b, as SQLite reads it; to_sql always renders
    the equivalent LIMIT ... OFFSET ... form."""

    __slots__ = ("modifier", "items", "where", "limit", "limit_offset")

    def __init__(self, modifier, items, where=None, limit=None,
                 limit_offset=None):
        self.modifier = modifier
        self.items = items
        self.where = where
        self.limit = limit
        self.limit_offset = limit_offset

    def sql(self):
        text = "SELECT"
        if self.modifier is not None:
            text += " " + self.modifier
        text += " " + ", ".join(item.sql() for item in self.items)
        if self.where is not None:
            text += " WHERE " + self.where.sql()
        if self.limit is not None:
            text += " LIMIT " + self.limit.sql()
            if self.limit_offset is not None:
                text += " OFFSET " + self.limit_offset.sql()
        return text


def _quote_name(text, quoted):
    if not quoted and _BARE_NAME.match(text):
        return text
    return '"' + text.replace('"', '""') + '"'


# --------------------------------------------------------------------------
# The parser.
# --------------------------------------------------------------------------

class _Parser:
    def __init__(self, sql, toks):
        self.sql = sql
        self.toks = toks
        self.i = 0

    # -- token helpers ----------------------------------------------------

    def peek(self, k=0):
        idx = self.i + k
        if idx >= len(self.toks):
            idx = len(self.toks) - 1
        return self.toks[idx]

    def advance(self):
        tok = self.peek()
        if tok.kind != EOF:
            self.i += 1
        return tok

    def at_eof(self):
        return self.peek().kind == EOF

    def at_punct(self, *values):
        tok = self.peek()
        return tok.kind == PUNCT and tok.value in values

    def at_kw(self, *words):
        """True when the next token is one of these words, case-insensitive.
        A quoted name is never a keyword."""
        tok = self.peek()
        return tok.kind == NAME and tok.value.lower() in words

    def kw_ahead(self, k, word):
        tok = self.peek(k)
        return tok.kind == NAME and tok.value.lower() == word

    def error(self, message, tok=None, word=None):
        if tok is None:
            tok = self.peek()
        if word is None:
            word = tok.text if tok.kind != EOF else None
        raise SQLError(message, position=tok.start, word=word)

    # -- statement ---------------------------------------------------------

    def parse_statement(self):
        if not self.at_kw("select"):
            self.error("expected SELECT")
        self.advance()
        modifier = None
        if self.at_kw("distinct"):
            modifier = "DISTINCT"
            self.advance()
        elif self.at_kw("all"):
            modifier = "ALL"
            self.advance()
        items = [self.parse_result_item()]
        while self.at_punct(","):
            self.advance()
            items.append(self.parse_result_item())
        where = None
        if self.at_kw("where"):
            self.advance()
            where = self.parse_expr()
        limit = None
        offset = None
        if self.at_kw("limit"):
            self.advance()
            limit = self.parse_expr()
            if self.at_punct(","):
                # LIMIT a, b reads offset=a, limit=b, as SQLite does.
                self.advance()
                offset = limit
                limit = self.parse_expr()
            elif self.at_kw("offset"):
                self.advance()
                offset = self.parse_expr()
        return Select(modifier, items, where, limit, offset)

    def parse_result_item(self):
        start = self.peek().start
        expr = self.parse_expr()
        last = self.toks[self.i - 1]
        source = self.sql[start:last.end]
        alias = None
        quoted = False
        if self.at_kw("as"):
            self.advance()
            tok = self.peek()
            if tok.kind not in (NAME, QNAME):
                self.error("expected a column name after AS", tok)
            alias = tok.value
            quoted = tok.kind == QNAME
            self.advance()
        elif self.peek().kind in (NAME, QNAME) \
                and not self.at_kw(*_NOT_AN_ALIAS):
            # A bare alias: any word that is not a clause start.
            tok = self.advance()
            alias = tok.value
            quoted = tok.kind == QNAME
        return ResultItem(expr, alias, quoted, source)

    # -- expressions -------------------------------------------------------

    def parse_expr(self, min_prec=1):
        left = self.parse_prefix(min_prec)
        while True:
            tok = self.peek()
            if tok.kind == PUNCT:
                prec = _BINPREC.get(tok.value)
                if prec is None or prec < min_prec:
                    break
                self.advance()
                left = BinaryOp(tok.value, left, self.parse_expr(prec + 1))
                continue
            if tok.kind != NAME:
                break
            word = tok.value.lower()
            if word == "collate":
                if P_COLLATE < min_prec:
                    break
                self.advance()
                name_tok = self.peek()
                if name_tok.kind not in (NAME, QNAME):
                    self.error("expected a collation name after COLLATE",
                               name_tok)
                self.advance()
                left = Collate(left, name_tok.value, name_tok.kind == QNAME)
                continue
            if word == "isnull":
                if P_EQUAL < min_prec:
                    break
                self.advance()
                left = IsNull(left, "ISNULL")
                continue
            if word == "notnull":
                if P_EQUAL < min_prec:
                    break
                self.advance()
                left = IsNull(left, "NOTNULL")
                continue
            if word == "not":
                if P_EQUAL < min_prec:
                    break
                nxt = self.peek(1)
                nxt_word = nxt.value.lower() if nxt.kind == NAME else None
                if nxt_word == "null":
                    self.advance()
                    self.advance()
                    left = IsNull(left, "NOT NULL")
                    continue
                if nxt_word in ("between", "in", "like", "glob"):
                    self.advance()
                    self.advance()
                    left = self.parse_infix4(nxt_word, left, True)
                    continue
                break
            if word in ("between", "in", "like", "glob"):
                if P_EQUAL < min_prec:
                    break
                self.advance()
                left = self.parse_infix4(word, left, False)
                continue
            if word == "is":
                if P_EQUAL < min_prec:
                    break
                self.advance()
                left = self.parse_is(left)
                continue
            if word == "and":
                if P_AND < min_prec:
                    break
                self.advance()
                left = BinaryOp("AND", left, self.parse_expr(P_AND + 1))
                continue
            if word == "or":
                if P_OR < min_prec:
                    break
                self.advance()
                left = BinaryOp("OR", left, self.parse_expr(P_OR + 1))
                continue
            break
        return left

    def parse_infix4(self, word, left, negated):
        """BETWEEN / IN / LIKE / GLOB at the equality level."""
        if word == "between":
            low = self.parse_expr(P_EQUAL)
            if not self.at_kw("and"):
                self.error("expected AND in BETWEEN")
            self.advance()
            high = self.parse_expr(P_RELATIONAL)
            return Between(left, low, high, negated)
        if word == "in":
            if not self.at_punct("("):
                self.error("expected ( after IN")
            self.advance()
            items = []
            if not self.at_punct(")"):
                items.append(self.parse_expr())
                while self.at_punct(","):
                    self.advance()
                    items.append(self.parse_expr())
                if not self.at_punct(")"):
                    self.error("expected , or ) in the IN list")
            self.advance()
            return InList(left, items, negated)
        kind = "LIKE" if word == "like" else "GLOB"
        pattern = self.parse_expr(P_RELATIONAL)
        escape = None
        if kind == "LIKE" and self.at_kw("escape"):
            self.advance()
            escape = self.parse_expr(P_BITWISE)
        return Like(left, pattern, escape, negated, kind)

    def parse_is(self, left):
        negated = False
        if self.at_kw("not"):
            self.advance()
            negated = True
        if self.at_kw("distinct") and self.kw_ahead(1, "from"):
            self.advance()
            self.advance()
            op = "IS NOT DISTINCT FROM" if negated else "IS DISTINCT FROM"
            return BinaryOp(op, left, self.parse_expr(P_EQUAL + 1))
        if self.at_kw("null"):
            self.advance()
            right = NullLiteral()
        elif self.at_kw("true"):
            self.advance()
            right = BoolLiteral(True)
        elif self.at_kw("false"):
            self.advance()
            right = BoolLiteral(False)
        else:
            right = self.parse_expr(P_EQUAL + 1)
        return BinaryOp("IS NOT" if negated else "IS", left, right)

    def parse_prefix(self, min_prec):
        tok = self.peek()
        if tok.kind == PUNCT and tok.value in ("-", "+", "~"):
            self.advance()
            return UnaryOp(tok.value, self.parse_prefix(min_prec))
        if tok.kind == NAME and tok.value.lower() == "not" \
                and min_prec <= P_NOT:
            self.advance()
            # The operand may hold another NOT (NOT NOT 1) but no AND/OR.
            return UnaryOp("NOT", self.parse_expr(P_NOT))
        return self.parse_primary()

    def parse_primary(self):
        tok = self.peek()
        if tok.kind == PUNCT:
            if tok.value == "(":
                self.advance()
                expr = self.parse_expr()
                if not self.at_punct(")"):
                    self.error("expected )")
                self.advance()
                return expr
            self.error("unexpected symbol", tok, tok.value)
        if tok.kind == INT:
            self.advance()
            return IntegerLiteral(tok.value)
        if tok.kind == FLOAT:
            self.advance()
            return FloatLiteral(tok.value, tok.text)
        if tok.kind == STRING:
            self.advance()
            return StringLiteral(tok.value)
        if tok.kind == BLOB:
            self.advance()
            return BlobLiteral(tok.value)
        if tok.kind == PARAM:
            self.advance()
            return Param(tok.value)
        if tok.kind == QNAME:
            self.advance()
            return self.dotted_ref([(tok.value, True)])
        if tok.kind == NAME:
            word = tok.value.lower()
            if word == "null":
                self.advance()
                return NullLiteral()
            if word == "true":
                self.advance()
                return BoolLiteral(True)
            if word == "false":
                self.advance()
                return BoolLiteral(False)
            if word == "case":
                return self.parse_case()
            if word == "cast" and self.peek(1).kind == PUNCT \
                    and self.peek(1).value == "(":
                return self.parse_cast()
            if self.peek(1).kind == PUNCT and self.peek(1).value == "(":
                return self.parse_funccall()
            self.advance()
            return self.dotted_ref([(tok.value, False)])
        self.error("unexpected end of input", tok)

    def dotted_ref(self, parts):
        while self.at_punct("."):
            self.advance()
            tok = self.peek()
            if tok.kind not in (NAME, QNAME):
                self.error("expected a name after .", tok)
            self.advance()
            parts.append((tok.value, tok.kind == QNAME))
        return ColumnRef(parts)

    def parse_funccall(self):
        name_tok = self.advance()          # the function name
        self.advance()                     # (
        args = []
        distinct = False
        star = False
        if self.at_punct("*"):
            self.advance()
            star = True
            if not self.at_punct(")"):
                self.error("expected ) after *")
        else:
            if self.at_kw("distinct"):
                self.advance()
                distinct = True
            if not self.at_punct(")"):
                args.append(self.parse_expr())
                while self.at_punct(","):
                    self.advance()
                    args.append(self.parse_expr())
                if not self.at_punct(")"):
                    self.error("expected , or ) in the argument list")
        self.advance()                     # )
        return FuncCall(name_tok.value, args, distinct, star)

    def parse_case(self):
        self.advance()                     # CASE
        operand = None
        if not self.at_kw("when"):
            operand = self.parse_expr()
        clauses = []
        while self.at_kw("when"):
            self.advance()
            cond = self.parse_expr()
            if not self.at_kw("then"):
                self.error("expected THEN in CASE")
            self.advance()
            clauses.append((cond, self.parse_expr()))
        if not clauses:
            self.error("expected WHEN in CASE")
        else_result = None
        if self.at_kw("else"):
            self.advance()
            else_result = self.parse_expr()
        if not self.at_kw("end"):
            self.error("expected END in CASE")
        self.advance()
        return Case(operand, clauses, else_result)

    def parse_cast(self):
        self.advance()                     # CAST
        self.advance()                     # (
        operand = self.parse_expr()
        if not self.at_kw("as"):
            self.error("expected AS in CAST")
        self.advance()
        type_parts = []
        while True:
            tok = self.peek()
            if tok.kind not in (NAME, QNAME):
                self.error("expected a type name in CAST", tok)
            self.advance()
            type_parts.append((tok.value, tok.kind == QNAME))
            # SQLite type names may run to several words (DOUBLE
            # PRECISION); they end at the ( or ) that follows.
            if self.peek().kind not in (NAME, QNAME):
                break
        size_args = None
        if self.at_punct("("):
            self.advance()
            size_args = [self._cast_size()]
            if self.at_punct(","):
                self.advance()
                size_args.append(self._cast_size())
            if not self.at_punct(")"):
                self.error("expected , or ) in the type size")
            self.advance()
        if not self.at_punct(")"):
            self.error("expected ) after the CAST type")
        self.advance()
        return Cast(operand, type_parts, tuple(size_args) if size_args
                    else None)

    def _cast_size(self):
        tok = self.peek()
        if tok.kind != INT:
            self.error("expected a number in the type size", tok)
        self.advance()
        return tok.value


def parse(sql):
    """Parse one SQL statement; None when the text holds no statement.

    Raises SQLError (with position or word) for any bad text, including
    more than one statement; no other exception type escapes.
    """
    try:
        toks = tokenize(sql)
        p = _Parser(sql, toks)
        while p.at_punct(";"):
            p.advance()
        if p.at_eof():
            return None
        stmt = p.parse_statement()
        if p.at_punct(";"):
            p.advance()
        if not p.at_eof():
            tok = p.peek()
            if tok.kind == NAME and tok.value.lower() == "select":
                p.error("more than one statement", tok)
            p.error("unexpected input after the statement", tok)
        return stmt
    except SQLError:
        raise
    except RecursionError:
        raise SQLError("the statement is too deeply nested")
    except Exception as exc:  # the contract: only SQLError ever escapes
        raise SQLError("parse failure: %s: %s" % (type(exc).__name__, exc))


def to_sql(node):
    """The SQL text of a tree: every operator with its operands is in
    parentheses, built from the tree only. Running this text in SQLite
    gives the same result as the text the tree was parsed from."""
    if node is None:
        raise SQLError("to_sql: parse() returned None, there is no tree")
    try:
        return node.sql()
    except SQLError:
        raise
    except RecursionError:
        raise SQLError("the tree is too deep to render")
    except Exception as exc:  # the contract: only SQLError ever escapes
        raise SQLError("to_sql failure: %s: %s" % (type(exc).__name__, exc))