"""The database front door: `minidb.connect(path)` and `db.execute`.

    db = minidb.connect(path)
    r = db.execute("SELECT 1+1 AS x", ())   # Result(columns, rows, rowcount)
    db.close()

This layer runs SELECT statements without tables (task 1.3b); tables
and DML come with the storage layers. A Result holds the column names
(the alias of each item, or its original text when there is none),
the rows (tuples of int, float, str, bytes and None) and the row
count. An empty statement - empty text, only comments, only ';' -
gives an empty Result.

Parameters, per the SQLite conventions: a sequence binds '?' in
order of appearance (every '?' takes one value, and the count must
match exactly), '?N' binds by number (1-based, the highest number
used must equal the count), and ':name', '@name' and '$name' bind
from a dict by the name after the prefix character (case-sensitive;
:a, @a and $a with the same name are one parameter; names missing
from the dict are an error, extra keys are ignored). Mixing '?' with
'?N', or named with positional parameters, is an error. A bound
value must be None, bool (an integer), int (within int64), float (a
NaN binds as NULL), str or bytes; anything else is an error.

Every failure - a syntax error, an unknown function, column or
collation, a wrong argument count, a bad parameter, an integer
overflow - raises minidb.SQLError; no other exception type escapes
for any SQL text or params.
"""

import sys
from collections.abc import Mapping

from . import SQLError
from . import expr
from . import values
from .parser import (Between, BinaryOp, Case, Cast, Collate, FuncCall,
                     InList, IsBool, IsNull, Like, Param, Select,
                     parse, UnaryOp)
from .values import INT64_MAX, INT64_MIN

# The largest parameter number SQLite accepts (its error message names
# 32766 as the bound).
_MAX_PARAM_NO = 32766

if sys.getrecursionlimit() < 20000:
    sys.setrecursionlimit(20000)


class Result:
    """The outcome of one execute(): the column names, the rows and
    the number of rows."""

    __slots__ = ("columns", "rows", "rowcount")

    def __init__(self, columns, rows, rowcount=None):
        self.columns = columns
        self.rows = rows
        self.rowcount = len(rows) if rowcount is None else rowcount


def connect(path):
    """Open (this layer: name) the database at path and give its
    Database object."""
    return Database(path)


class Database:
    """One open database. This layer evaluates SELECT statements
    without tables; the storage layers attach here later."""

    def __init__(self, path):
        self.path = path
        self.closed = False

    def execute(self, sql, params=()):
        """Run one statement and give its Result.

        Raises SQLError for anything wrong - the text, the params or
        the run - and no other exception type, ever.
        """
        try:
            return self._execute(sql, params)
        except SQLError:
            raise
        except RecursionError:
            raise SQLError("the statement is too deeply nested")
        except Exception as exc:  # the contract: only SQLError escapes
            raise SQLError("execute failure: %s: %s"
                           % (type(exc).__name__, exc))

    def close(self):
        """Close the database. This layer holds no files yet; closing
        just marks it closed."""
        self.closed = True

    # -- the run -----------------------------------------------------------

    def _execute(self, sql, params):
        tree = parse(sql)
        if tree is None:
            # Empty text, only comments, only ';' - an empty result.
            return Result([], [])
        if not isinstance(tree, Select):
            raise SQLError("this statement type is not supported yet")
        # The prepare-time checks come first, like SQLite's: unknown
        # functions and columns and wrong argument counts are errors
        # before anything runs or any parameter is read.
        expr.validate_statement(tree)
        env = _bind_params(tree, params)

        # WHERE first, but the result items and the LIMIT/OFFSET
        # expressions are evaluated even when the row is filtered out
        # (probed: `SELECT nosuchcol WHERE 0` is an error, `SELECT 1
        # WHERE 0 LIMIT NULL` is too, and `SELECT 1 WHERE 0 AND
        # nosuchfunc(1)` is not - the AND never reads its right side).
        where_true = True
        if tree.where is not None:
            where_true = values.truth3(expr.eval_node(tree.where, env))

        columns = []
        row = []
        for item in tree.items:
            columns.append(item.alias if item.alias is not None
                           else item.source)
            row.append(expr.eval_node(item.expr, env))

        # The LIMIT expression is always read; the OFFSET expression
        # only when there is something to skip (probed: `SELECT 1
        # LIMIT 0 OFFSET 'abc'` gives no rows and no error, while
        # `LIMIT 5 OFFSET 'abc'` is a datatype mismatch).
        limit = None
        offset = None
        if tree.limit is not None:
            limit = _limit_count(tree.limit, env)
        if tree.limit_offset is not None and limit != 0:
            offset = _limit_count(tree.limit_offset, env)

        rows = []
        if where_true is True:
            # At most one row: a positive offset eats it (a negative
            # offset acts as 0, probed), then a non-negative LIMIT
            # caps the count (a negative LIMIT means "no limit").
            if not (offset is not None and offset > 0):
                rows = [tuple(row)]
                if limit is not None and limit >= 0:
                    rows = rows[:limit]
            if tree.modifier == "DISTINCT":
                rows = _distinct(rows)
        return Result(columns, rows)


def _distinct(rows):
    """DISTINCT over the rows: values of the same storage class and
    value are one row; NULLs are equal to each other. (A table-less
    SELECT has at most one row, so this is a no-op today; it keeps the
    statement semantics.)"""
    seen = []
    out = []
    for row in rows:
        key = tuple(_distinct_key(v) for v in row)
        if key not in seen:
            seen.append(key)
            out.append(row)
    return out


def _distinct_key(v):
    if v is None:
        return ("null",)
    if isinstance(v, int):
        return ("int", v)
    if isinstance(v, float):
        return ("real", v)
    if isinstance(v, str):
        return ("text", v)
    return ("blob", bytes(v))


def _limit_count(node, env):
    """A LIMIT or OFFSET expression to its row count. The value must
    be an exact integer (probed): an INTEGER passes; a REAL passes
    only when it has no fraction and fits in int64; text must be a
    whole number once its surrounding spaces are removed ('2', ' 2 ',
    '+2', '2.0', '1e2' pass; '12abc', 'abc', '0x2', '1.9' and a number
    too big for int64 are "datatype mismatch" errors); a blob and NULL
    are errors. A negative count means "no limit" for LIMIT and 0 for
    OFFSET."""
    v = expr.eval_node(node, env)
    if v is None:
        raise SQLError("datatype mismatch")
    if isinstance(v, int):
        return v
    if isinstance(v, float):
        if v != v or v == float("inf") or v == -float("inf"):
            raise SQLError("datatype mismatch")
        t = int(v)                        # truncates toward zero
        if t != v or not (INT64_MIN <= t <= INT64_MAX):
            raise SQLError("datatype mismatch")
        return t
    if isinstance(v, str):
        s = v.strip(values._WS)
        number, end = values.numerify_scan(s)
        if end != len(s) or end == 0:
            # Trailing text ('12abc', '0x2'), nothing at all ('abc')
            # or nothing but spaces: not a number.
            raise SQLError("datatype mismatch")
        if isinstance(number, int):
            return number
        # '2.0' and '1e2' are whole numbers; '1.9' is not, and a
        # value outside int64 is not an exact integer either.
        t = int(number)
        if t != number or not (INT64_MIN <= t <= INT64_MAX):
            raise SQLError("datatype mismatch")
        return t
    raise SQLError("datatype mismatch")    # a blob is never a count


# --------------------------------------------------------------------------
# Parameter binding
# --------------------------------------------------------------------------

def _iter_nodes(node):
    """Every node of the tree, in the order SQLite reads them."""
    yield node
    if isinstance(node, Select):
        for item in node.items:
            yield from _iter_nodes(item.expr)
        for child in (node.where, node.limit, node.limit_offset):
            if child is not None:
                yield from _iter_nodes(child)
    elif isinstance(node, (UnaryOp, IsBool, IsNull, Collate, Cast)):
        yield from _iter_nodes(node.operand)
    elif isinstance(node, BinaryOp):
        yield from _iter_nodes(node.left)
        yield from _iter_nodes(node.right)
    elif isinstance(node, Between):
        yield from _iter_nodes(node.operand)
        yield from _iter_nodes(node.low)
        yield from _iter_nodes(node.high)
    elif isinstance(node, InList):
        yield from _iter_nodes(node.operand)
        for item in node.items:
            yield from _iter_nodes(item)
    elif isinstance(node, Like):
        yield from _iter_nodes(node.operand)
        yield from _iter_nodes(node.pattern)
        if node.escape is not None:
            yield from _iter_nodes(node.escape)
    elif isinstance(node, Case):
        if node.operand is not None:
            yield from _iter_nodes(node.operand)
        for cond, result in node.clauses:
            yield from _iter_nodes(cond)
            yield from _iter_nodes(result)
        if node.else_result is not None:
            yield from _iter_nodes(node.else_result)
    elif isinstance(node, FuncCall):
        for arg in node.args:
            yield from _iter_nodes(arg)
    # Literals and Param have no children.


def _bind_params(tree, params):
    """Validate params against the statement's parameters and convert
    every bound value; give the environment expr.eval_node reads
    (id of the Param node -> value)."""
    slots = []            # (kind, key, param node) in reading order
    for node in _iter_nodes(tree):
        if isinstance(node, Param):
            text = node.text
            if text == "?":
                slots.append(("qmark", None, node))
            elif text[0] == "?":
                number = int(text[1:])
                if number < 1 or number > _MAX_PARAM_NO:
                    raise SQLError(
                        "variable number must be between ?1 and ?%d"
                        % _MAX_PARAM_NO, word=text)
                slots.append(("number", number, node))
            else:
                slots.append(("name", text[1:], node))

    env = {}
    named = [s for s in slots if s[0] == "name"]
    numbered = [s for s in slots if s[0] == "number"]
    qmarks = [s for s in slots if s[0] == "qmark"]

    if named and (qmarks or numbered):
        raise SQLError("cannot mix named and positional parameters")

    if named:
        if not isinstance(params, Mapping):
            raise SQLError(
                "named parameters need a dict of values, got "
                + type(params).__name__)
        for _kind, name, node in named:
            if name not in params:
                raise SQLError("you did not supply a value for binding "
                               "parameter " + node.text)
            env[id(node)] = _convert_value(params[name], node.text)
        return env

    if isinstance(params, Mapping):
        raise SQLError(
            "binding %d has no name, but you supplied a dictionary "
            "(which has only names)" % (len(qmarks) + len(numbered)))

    try:
        seq = list(params)
    except TypeError:
        raise SQLError("parameters are of unsupported type")

    if numbered:
        need = max(key for _kind, key, _node in numbered)
        if len(seq) != need:
            raise SQLError(_count_error(need, len(seq)))
        for _kind, number, node in numbered:
            env[id(node)] = _convert_value(seq[number - 1], node.text)
    else:
        need = len(qmarks)
        if len(seq) != need:
            raise SQLError(_count_error(need, len(seq)))
        for i, (_kind, _key, node) in enumerate(qmarks):
            env[id(node)] = _convert_value(seq[i], node.text)
    return env


def _count_error(used, supplied):
    return ("incorrect number of bindings supplied: the statement "
            "uses %d, and there are %d supplied" % (used, supplied))


def _convert_value(v, text):
    """One bound value to a database value: None stays NULL, a bool
    is an integer, an int must fit in int64, a NaN float binds as
    NULL, text and blob pass through; anything else is an error."""
    if v is None:
        return None
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, int):
        if INT64_MIN <= v <= INT64_MAX:
            return v
        raise SQLError("integer value too large to bind: " + text)
    if isinstance(v, float):
        if v != v:                    # NaN binds as NULL, as sqlite3 does
            return None
        return v
    if isinstance(v, str):
        return v
    if isinstance(v, (bytes, bytearray)):
        return bytes(v)
    raise SQLError("unsupported type %s for binding %s"
                   % (type(v).__name__, text))