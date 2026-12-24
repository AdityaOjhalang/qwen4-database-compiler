"""The expression evaluator: a syntax tree from parser.py plus the bound
parameters, out a value (or an SQLError).

The evaluation follows SQLite 3.49 exactly, and it is LAZY in the same
places SQLite is (probed):

- AND does not evaluate its right side when the left is false; OR
  always evaluates both sides; IN stops at the first matching item;
  CASE and iif evaluate only the branch they take; BETWEEN evaluates
  all three operands; nullif evaluates both. An error inside a side
  that is never evaluated never happens - `0 AND nosuchfunc(1)` gives
  0, `1 OR nosuchfunc(1)` is an error.
- An AND with the constant 0 on either side is folded to 0 without
  reading anything (probed: `nosuchcol AND 0` gives 0, no error).
- Result items and the LIMIT/OFFSET expressions are evaluated even
  when WHERE excludes the row (`SELECT nosuchcol WHERE 0` is an
  error), so database.py evaluates them in that order.

But SQLite also checks the whole statement when it prepares it
(probed): every function name and argument count, and every column
reference, in every branch of a CASE and every argument of an iif -
even the ones a run would never reach (`CASE WHEN 0 THEN nullif()
ELSE 1 END` is an error). validate_statement() below makes those
checks; the run-time laziness above decides which errors a run can
still raise (like the overflow of abs(INT64_MIN)).

Integer arithmetic is exact and overflows into a REAL; `%` and the
bitwise operators go through int64 conversion (truncating toward zero,
saturating); a negative shift count swaps the direction (probed:
5 << -1 is 2, 5 >> -1 is 10) and a count above 63 is clamped - a left
shift then gives 0, a right shift keeps the sign (probed: -1 << 64 is
0 but -1 >> 64 is -1, -7 >> 100 is -1). Text and blob to number,
float to text, comparisons, the three-valued logic and the collations
all live in values.py.

The functions of this task: typeof, coalesce, ifnull, nullif, iif,
abs, length - matched to SQLite's argument counts (coalesce and iif
take two or more; iif(1,2) is iif(1,2,NULL)) and semantics. The LIKE
and GLOB operators and every other built-in function of task 1.3c
live in functions.py and are merged into the tables below; an unknown
function name, an unknown column and MATCH/REGEXP still raise where
the node is evaluated.
"""

import datetime
import math
import sys

from . import SQLError
from . import functions
from . import values
from .parser import (BinaryOp, BoolLiteral, BlobLiteral, Between, Case,
                     Cast, Collate, ColumnRef, Current, FloatLiteral,
                     FuncCall, InList, IntegerLiteral, IsBool, IsNull,
                     Like, NullLiteral, Param, ResultItem, Select,
                     StringLiteral, UnaryOp)
from .values import (INT64_MAX, INT64_MIN, _WS, check_collation, compare,
                     fits_int64, float_to_text, numerify, to_int64,
                     trunc_div, trunc_mod, truth3, value_text, wrap64)

# A 2,000-term chain makes a tree a few thousand deep; evaluating it
# recurses a couple of frames per level, so the same raised limit the
# parser uses is needed here too.
if sys.getrecursionlimit() < 20000:
    sys.setrecursionlimit(20000)

_NO_FUNCTION = "no such function: %s"
_NO_COLUMN = "no such column: %s"
_NO_COLLATION = "no such collation sequence: %s"

# The CAST promotion window: a numerified REAL becomes an INTEGER only
# while its whole value stays in [-2^51, 2^51) (probed: '2251799813685247.0'
# casts to the int 2251799813685247 but '2251799813685248.0' and '1e16'
# stay reals; '-2251799813685248.0' casts to the int -2251799813685248
# while '-2251799813685249.0' stays a real).
_PROMOTE_LO = -(2 ** 51)
_PROMOTE_HI = 2 ** 51


def _wrong_args(name):
    return SQLError("wrong number of arguments to function %s()" % name)


# --------------------------------------------------------------------------
# Literal and name nodes
# --------------------------------------------------------------------------

def _eval_integer(node, env=None):
    # A decimal literal keeps its exact value; SQLite decides at run
    # time: one that fits in int64 is an INTEGER, a bigger one is a
    # REAL of its true magnitude (probed: 9223372036854775808 is
    # 9.223372036854776e+18, -9223372036854775809 too).
    if fits_int64(node.value):
        return node.value
    return float(node.value)


def _eval_float(node, env=None):
    return node.value


def _eval_string(node, env=None):
    return node.value


def _eval_blob(node, env=None):
    return node.value


def _eval_null(node, env=None):
    return None


def _eval_bool(node, env=None):
    # A bare TRUE / FALSE is the integer 1 or 0.
    return 1 if node.value else 0


def _eval_current(node, env=None):
    # The clock words, in UTC like SQLite: CURRENT_DATE, CURRENT_TIME
    # and CURRENT_TIMESTAMP.
    now = datetime.datetime.now(datetime.timezone.utc)
    word = node.word.lower()
    if word == "current_date":
        return now.strftime("%Y-%m-%d")
    if word == "current_time":
        return now.strftime("%H:%M:%S")
    return now.strftime("%Y-%m-%d %H:%M:%S")


def _eval_column(node, env=None):
    # The double-quoted-string misfeature (probed): a single
    # double-quoted name that no table or column resolves is the text
    # inside the quotes - `SELECT "A"` is the text 'A'. This layer has
    # no tables, so every single-part double-quoted name is one. The
    # other quoting styles are plain identifiers ([abc] and `abc`
    # error), and so does every multi-part name ("a"."b" is "no such
    # column: a.b").
    if (len(node.parts) == 1 and node.quotes
            and node.quotes[0] == '"'):
        return node.parts[0][0]
    # Otherwise: validate_statement() raises this where the node is
    # compiled (so `0 AND nosuchcol` is fine but `SELECT nosuchcol
    # WHERE 0` is not); reaching the raise means the check was
    # skipped.
    raise SQLError(_NO_COLUMN % ".".join(text for text, _ in node.parts))


def _eval_param(node, env):
    # database.py validated and converted every parameter before
    # evaluating; the value is in the environment by node identity.
    try:
        return env[id(node)]
    except KeyError:
        raise SQLError("unbound parameter " + node.text)


# --------------------------------------------------------------------------
# Operators
# --------------------------------------------------------------------------

def _negate_int(v):
    """Negate an integer, overflowing into a REAL (probed: negating
    INT64_MIN gives 9.223372036854776e+18)."""
    r = -v
    if fits_int64(r):
        return r
    return float(r)


def _eval_unary(node, env):
    op = node.op
    if op == "+":
        # Unary plus converts nothing (probed: +'2' stays text,
        # +x'41' stays a blob); NULL stays NULL.
        v = eval_node(node.operand, env)
        return v
    if op == "-":
        # SQLite folds a unary minus into a decimal literal, so
        # -9223372036854775808 is the integer INT64_MIN and
        # -9223372036854775809 a REAL; the fold happens on the exact
        # value, before the literal's own int/real decision.
        if isinstance(node.operand, IntegerLiteral):
            return _negate_int(node.operand.value)
        v = eval_node(node.operand, env)
        if v is None:
            return None
        if isinstance(v, int):
            return _negate_int(v)
        n = numerify(v)
        if isinstance(n, int):
            return _negate_int(n)
        return -n
    if op == "~":
        v = eval_node(node.operand, env)
        if v is None:
            return None
        return ~to_int64(v)
    # op == "NOT": the three-valued negation of the truth.
    v = eval_node(node.operand, env)
    if v is None:
        return None
    return 0 if truth3(v) else 1


def _eval_concat(left, right):
    # || : NULL propagates; every other value becomes text (a blob
    # contributes its raw bytes, undecodable ones through
    # surrogateescape so the bytes survive a round trip).
    a = left
    b = right
    if a is None or b is None:
        return None
    return value_text(a) + value_text(b)


def _arith(op, a, b):
    """+ - * / on two non-NULL values, already numerified."""
    if isinstance(a, int) and isinstance(b, int):
        if op == "+":
            exact = a + b
        elif op == "-":
            exact = a - b
        elif op == "*":
            exact = a * b
        else:
            if b == 0:
                return None
            if a == INT64_MIN and b == -1:
                return float(2 ** 63)     # the one overflow of /
            return trunc_div(a, b)
        if fits_int64(exact):
            return exact
        return float(exact)               # int64 overflow is a REAL
    # At least one side is a real: the real rules, and a NaN result is
    # NULL (probed: 1e400 * 0, 1e400 - 1e400 and 1e400 / 1e400 are all
    # NULL; the infinities themselves are values).
    fa = float(a)
    fb = float(b)
    if op == "+":
        r = fa + fb
    elif op == "-":
        r = fa - fb
    elif op == "*":
        r = fa * fb
    else:
        if fb == 0.0:
            return None
        r = fa / fb
    if r != r:
        return None
    return r


def _eval_binary(node, env):
    op = node.op
    if op == "AND" or op == "OR":
        if op == "AND" and (_const_false(node.left)
                            or _const_false(node.right)):
            # The constant 0 on either side makes the whole AND 0,
            # and neither side is read (probed: `nosuchcol AND 0`
            # gives 0 with no error; `1 AND 0 AND nosuchcol` too).
            return 0
        la = truth3(eval_node(node.left, env))
        if op == "AND" and la is False:
            return 0                      # short-circuit: right unread
        rb = truth3(eval_node(node.right, env))
        if op == "AND":
            if rb is False:
                return 0
            if la is None or rb is None:
                return None
            return 1
        # OR evaluates its right side even when the left is true (the
        # error of `1 OR abs(INT64_MIN)` proves it).
        if la is True or rb is True:
            return 1
        if la is False and rb is False:
            return 0
        return None

    if op == "IS" or op == "IS NOT":
        a = eval_node(node.left, env)
        b = eval_node(node.right, env)
        coll = _comparison_collation(node.left, node.right)
        eq = _null_safe_eq(node.left, node.right, a, b, coll)
        if op == "IS NOT":
            eq = not eq
        return 1 if eq else 0

    if op == "IS DISTINCT FROM" or op == "IS NOT DISTINCT FROM":
        a = eval_node(node.left, env)
        b = eval_node(node.right, env)
        coll = _comparison_collation(node.left, node.right)
        eq = _null_safe_eq(node.left, node.right, a, b, coll)
        if op == "IS DISTINCT FROM":
            eq = not eq
        return 1 if eq else 0

    if op in ("<<", ">>"):
        a = eval_node(node.left, env)
        b = eval_node(node.right, env)
        if a is None or b is None:
            return None
        i1 = to_int64(a)
        k = to_int64(b)
        shift_left = op == "<<"
        if k < 0:
            # A negative count swaps the direction (probed: 5 << -1 is
            # 5 >> 1 = 2, 5 >> -1 is 5 << 1 = 10, 7 >> -2 is 28).
            shift_left = not shift_left
            k = -k
        if k > 63:
            # SQLite clamps the count to 63: a left shift of 64 or more
            # loses every bit, a right shift keeps the sign bit (probed:
            # -1 << 64 is 0 but -1 >> 64 is -1, -7 >> 100 is -1,
            # 5 << -64 is 0, -12345678901234 >> 64 is -1).
            return 0 if shift_left else i1 >> 63
        if shift_left:
            return wrap64(i1 << k)
        return i1 >> k                    # Python's >> is arithmetic

    if op == "%" or op == "&" or op == "|":
        a = eval_node(node.left, env)
        b = eval_node(node.right, env)
        if a is None or b is None:
            return None
        na = numerify(a)
        nb = numerify(b)
        if op == "%":
            # % always works on int64 values (probed: 5.5 % 2 is 1.0,
            # 0.5 % 0.25 is NULL because 0.25 truncates to 0, and
            # 1e400 % 2 is 1.0 because inf saturates to INT64_MAX);
            # the result is an INTEGER only when both sides were
            # integers to begin with.
            i1 = to_int64(a)
            i2 = to_int64(b)
            if i2 == 0:
                return None
            r = trunc_mod(i1, i2)
            if isinstance(na, int) and isinstance(nb, int):
                return r
            return float(r)
        i1 = to_int64(a)
        i2 = to_int64(b)
        return i1 & i2 if op == "&" else i1 | i2

    # Arithmetic, || and the comparisons evaluate both sides.
    if op == "||":
        return _eval_concat(eval_node(node.left, env),
                            eval_node(node.right, env))

    a = eval_node(node.left, env)
    b = eval_node(node.right, env)
    if a is None or b is None:
        return None

    if op in ("+", "-", "*", "/"):
        return _arith(op, numerify(a), numerify(b))

    coll = _comparison_collation(node.left, node.right)
    c = _compare_affine(node.left, node.right, a, b, coll)
    if op == "<":
        return 1 if c < 0 else 0
    if op == "<=":
        return 1 if c <= 0 else 0
    if op == ">":
        return 1 if c > 0 else 0
    if op == ">=":
        return 1 if c >= 0 else 0
    eq = c == 0
    if op == "=" or op == "==":
        return 1 if eq else 0
    return 0 if eq else 1                 # != and <>


def _null_safe_eq(left_node, right_node, a, b, coll):
    """IS / IS NOT / IS [NOT] DISTINCT FROM equality: NULL is a value
    here, the collation applies to text (probed: 'a' IS 'A' COLLATE
    NOCASE is 1) and the CAST affinity converts as in any comparison
    (probed: CAST(9 AS int) IS '9' is 1). One probed exception: when
    the RIGHT operand is the bare TRUE/FALSE keyword, the comparison
    is between the truth values instead - 256 IS NOT DISTINCT FROM
    TRUE is 1 (truth3(256) is True), 0 ... TRUE is 0, '1' ... TRUE is
    1, 0.0 ... FALSE is 1, but 256 ... TRUE+0 is 0 (only the keyword
    itself does this, and only on the right: TRUE IS NOT DISTINCT
    FROM '1' is 0)."""
    if isinstance(right_node, BoolLiteral):
        return truth3(a) == truth3(b)
    if a is None or b is None:
        return a is None and b is None
    return _compare_affine(left_node, right_node, a, b, coll) == 0


def _resolve_collation(node):
    """The collation a value carries into a comparison: an explicit
    COLLATE name, or the one propagated through || (its left side),
    CAST (its operand) and CASE (its first branch that has one) - the
    propagation probed against SQLite. None means "no explicit
    collation"."""
    if isinstance(node, Collate):
        return node.name
    if isinstance(node, Cast):
        return _resolve_collation(node.operand)
    if isinstance(node, BinaryOp):
        if node.op == "||":
            return _resolve_collation(node.left)
        return None
    if isinstance(node, Case):
        if node.operand is not None:
            coll = _resolve_collation(node.operand)
            if coll is not None:
                return coll
        for cond, result in node.clauses:
            coll = _resolve_collation(cond)
            if coll is not None:
                return coll
            coll = _resolve_collation(result)
            if coll is not None:
                return coll
        if node.else_result is not None:
            return _resolve_collation(node.else_result)
        return None
    return None


def _comparison_collation(left, right):
    """The collation of one comparison: the left operand's explicit
    collation, else the right's, else BINARY. The name is validated
    here - `1 COLLATE bogus = 1` is an error even though numbers never
    use a collation, while `1 COLLATE bogus` alone is not."""
    coll = _resolve_collation(left)
    if coll is None:
        coll = _resolve_collation(right)
    if coll is None:
        return "binary"
    try:
        return check_collation(coll)
    except ValueError:
        raise SQLError(_NO_COLLATION % coll)


# --------------------------------------------------------------------------
# The affinity of a CAST result in comparisons
#
# Probed against SQLite: a comparison operand that is a CAST (or a
# COLLATE on one) carries the affinity of its type name, and that
# affinity converts the other side before comparing:
# - a numeric affinity (INT/REAL/NUMERIC names) turns a whole number
#   in text on the other side into that number ('5' < CAST(9 AS int)
#   is 1, ' 7 ' converts too, '12abc' and 'x' do not convert);
# - a TEXT affinity turns numbers on the other side into text
#   (5.5 < CAST('5' AS text) is 0: '5.5' < '5' is false);
# - a BLOB affinity converts nothing;
# - when both sides carry one, numeric beats text, text beats blob
#   (CAST(15 AS text) < CAST('9' AS int) is 0: the right side's
#   INTEGER affinity wins and '15' becomes 15).
# IN takes its affinity from the operand only - the items never do
# (probed: '5' IN (CAST(5 AS int)) is 0 but CAST('5' AS int) IN
# ('5') is 1) - and BETWEEN applies it per comparison.
# --------------------------------------------------------------------------

_AFF_RANK = {"int": 3, "real": 3, "numeric": 3, "text": 2, "blob": 1}


def _node_affinity(node):
    """The affinity an operand carries into a comparison: that of a
    CAST node, propagated through a COLLATE on it; None otherwise
    (nothing carries affinity through ||, arithmetic, CASE, ... -
    probed)."""
    if isinstance(node, Cast):
        return _cast_affinity(node.type_parts)
    if isinstance(node, Collate):
        return _node_affinity(node.operand)
    return None


def _whole_number(s):
    """The number a text holds when it is one whole number - spaces
    around it do not count as text (' 7 ' is 7, '5 ' is 5, but '12abc',
    'x', '', '0x5' and '.' are not whole numbers). None otherwise."""
    t = s.strip(values._WS)
    if not t:
        return None
    v, end = values.numerify_scan(t)
    if end == 0 or end != len(t):
        return None
    return v


def _compare_affine(left_node, right_node, a, b, collation,
                    items_affine=True):
    """compare() with the CAST-affinity conversion applied first.
    items_affine is False for IN, where only the operand's affinity
    counts."""
    aff_l = _node_affinity(left_node)
    aff_r = _node_affinity(right_node) if items_affine else None
    eff = None
    for aff in (aff_l, aff_r):
        if aff is not None and (eff is None
                                or _AFF_RANK[aff] > _AFF_RANK[eff]):
            eff = aff
    if eff is not None:
        if _AFF_RANK[eff] == 3:
            # A numeric affinity: a whole number in text on the other
            # side becomes that number. (A numeric-affinity CAST never
            # produces text itself, so at most one side converts.)
            if isinstance(a, str):
                n = _whole_number(a)
                if n is not None:
                    a = n
            if isinstance(b, str):
                n = _whole_number(b)
                if n is not None:
                    b = n
        elif eff == "text":
            # A TEXT affinity: numbers on the other side become text.
            if isinstance(a, (int, float)):
                a = value_text(a)
            if isinstance(b, (int, float)):
                b = value_text(b)
        # A blob affinity converts nothing; the type order decides.
    return compare(a, b, collation)


# --------------------------------------------------------------------------
# The compound nodes
# --------------------------------------------------------------------------

def _eval_isnull(node, env):
    # The three postfix forms answer "is it NULL?": 1 or 0, never NULL.
    v = eval_node(node.operand, env)
    if node.keyword == "ISNULL":
        return 1 if v is None else 0
    return 0 if v is None else 1          # NOTNULL and NOT NULL


def _eval_isbool(node, env):
    # x IS TRUE / IS FALSE and their negations test the truth of x;
    # NULL is neither true nor false, so `NULL IS TRUE` and
    # `NULL IS FALSE` are both 0 while `NULL IS NOT TRUE` and
    # `NULL IS NOT FALSE` are both 1 (probed).
    t = truth3(eval_node(node.operand, env))
    form = node.form
    if form == "IS TRUE":
        return 1 if t is True else 0
    if form == "IS NOT TRUE":
        return 1 if t is not True else 0
    if form == "IS FALSE":
        return 1 if t is False else 0
    return 1 if t is not False else 0    # "IS NOT FALSE"


def _eval_between(node, env):
    # All three operands are evaluated even when the first comparison
    # already decides (probed), then the two comparisons combine with
    # three-valued AND; NOT negates, and NULL stays NULL.
    x = eval_node(node.operand, env)
    lo = eval_node(node.low, env)
    hi = eval_node(node.high, env)
    # x >= low AND x <= high, with three-valued AND; a NULL bound (or
    # operand) makes the comparison NULL, and NOT keeps NULL NULL.
    # Each comparison carries the CAST affinity of its own two
    # operands (probed: '7' BETWEEN CAST(3 AS int) AND 9 is 0 - the
    # second comparison has no CAST and keeps the type order).
    if x is None or lo is None:
        t1 = None
    else:
        t1 = _compare_affine(node.operand, node.low, x, lo,
                             _comparison_collation(node.operand,
                                                   node.low)) >= 0
    if x is None or hi is None:
        t2 = None
    else:
        t2 = _compare_affine(node.operand, node.high, x, hi,
                             _comparison_collation(node.operand,
                                                   node.high)) <= 0
    if t1 is False or t2 is False:
        r = 0
    elif t1 is None or t2 is None:
        r = None
    else:
        r = 1
    if node.negated and r is not None:
        r = 1 - r
    return r


def _eval_in(node, env):
    # The items are compared in order and stop at the first match
    # (probed: 1 IN (1, abs(INT64_MIN)) is 1); a NULL item makes the
    # answer NULL when nothing matched. An empty list is 0 - even for
    # a NULL operand - and NOT only flips 0 and 1.
    x = eval_node(node.operand, env)
    # IN takes the affinity of the operand only (probed). Collation:
    # a single-item list applies the item's collation; a longer list
    # IGNORES the items' collations entirely - the operand's own
    # collation is the only one that counts, and an item's bogus name
    # is never validated (probed: 'a' IN ('a' COLLATE bogus, 'b')
    # is 1, no error).
    def item_coll(item):
        if len(node.items) == 1:
            return _comparison_collation(node.operand, item)
        coll = _resolve_collation(node.operand)
        if coll is None:
            return "binary"
        try:
            return check_collation(coll)
        except ValueError:
            raise SQLError(_NO_COLLATION % coll)
    null_seen = False
    for item in node.items:
        v = eval_node(item, env)
        if x is None or v is None:
            null_seen = True
            continue
        coll = item_coll(item)
        if _compare_affine(node.operand, item, x, v, coll,
                           items_affine=False) == 0:
            return 0 if node.negated else 1
    r = None if null_seen else 0
    if node.negated and r is not None:
        r = 1 - r
    return r


def _eval_like(node, env):
    # LIKE and GLOB are task 1.3c: the matchers live in functions.py.
    # MATCH and REGEXP still belong to a later task.
    if node.kind not in ("LIKE", "GLOB"):
        raise SQLError("the %s operator is not supported yet" % node.kind)
    operand = eval_node(node.operand, env)
    pattern = eval_node(node.pattern, env)
    escape = (eval_node(node.escape, env) if node.escape is not None
              else functions._NO_ESCAPE)
    return functions.eval_like(node.kind, node.negated,
                               operand, pattern, escape)


def _eval_case(node, env):
    if node.operand is not None:
        # The value form compares with equality; NULL never matches
        # (CASE NULL WHEN NULL ... takes the ELSE). The comparison
        # carries the CAST affinity of the operand and the condition
        # (probed: CASE '5' WHEN CAST(5 AS int) THEN 1 ELSE 2 END is 1).
        x = eval_node(node.operand, env)
        for cond, result in node.clauses:
            c = eval_node(cond, env)
            if x is None or c is None:
                continue
            coll = _comparison_collation(node.operand, cond)
            if _compare_affine(node.operand, cond, x, c, coll) == 0:
                return eval_node(result, env)
    else:
        for cond, result in node.clauses:
            if truth3(eval_node(cond, env)) is True:
                return eval_node(result, env)
    if node.else_result is not None:
        return eval_node(node.else_result, env)
    return None


# --------------------------------------------------------------------------
# CAST
# --------------------------------------------------------------------------

# The affinity of a type name, from the SQLite rules in order: the name
# (all its words, lower-cased) containing INT is INTEGER affinity; then
# CHAR, CLOB or TEXT is TEXT; then BLOB is BLOB; then REAL, FLOAT or
# DOUBLE is REAL; everything else - 'NUMERIC', 'DATE', 'BOOLEAN', an
# unknown word, an empty name - is NUMERIC affinity (probed: cast(1.5
# as date) is 1.5, cast('abc' as date) is 0, cast(1 as date) is 1).
def _cast_affinity(type_parts):
    name = " ".join(text for text, _quoted, _is_string in type_parts).lower()
    if "int" in name:
        return "int"
    if "char" in name or "clob" in name or "text" in name:
        return "text"
    if "blob" in name:
        return "blob"
    if "real" in name or "float" in name or "double" in name:
        return "real"
    return "numeric"


def _text_to_int(s):
    """The INTEGER-affinity cast of text (or blob bytes): the same
    prefix parse values.prefix_int does (the bitwise operators, % and
    the CAST all agree on it - probed)."""
    return values.prefix_int(s)


def _real_to_int(r):
    """A REAL to the INTEGER affinity: truncate toward zero, saturate
    at the int64 bounds (probed: cast(1e19 as int) is INT64_MAX,
    cast(-1e19 as int) is INT64_MIN, cast(2.5 as int) is 2)."""
    if r != r:
        return 0
    if r == math.inf:
        return INT64_MAX
    if r == -math.inf:
        return INT64_MIN
    t = int(r)
    if t > INT64_MAX:
        return INT64_MAX
    if t < INT64_MIN:
        return INT64_MIN
    return t


def _eval_cast(node, env):
    v = eval_node(node.operand, env)
    if v is None:
        return None
    affinity = _cast_affinity(node.type_parts)
    if affinity == "int":
        if isinstance(v, int):
            return v
        if isinstance(v, float):
            return _real_to_int(v)
        if isinstance(v, str):
            return _text_to_int(v)
        return _text_to_int(bytes(v).decode("latin-1"))
    if affinity == "real":
        if isinstance(v, int):
            return float(v)
        if isinstance(v, float):
            return v
        if isinstance(v, str):
            text = v
        else:
            text = bytes(v).decode("latin-1")
        n = numerify(text)
        # The sign applies even when no digits follow it (probed:
        # CAST('-' AS REAL), CAST('-0' AS REAL), CAST('- 3' AS REAL),
        # CAST(x'2D' AS REAL) are all -0.0, CAST('+0' AS REAL) is
        # 0.0); numerify gives the int 0 for those, so the sign has
        # to be read back from the text.
        if n == 0 and text.lstrip(_WS).startswith("-"):
            return -0.0
        return float(n)
    if affinity == "text":
        if isinstance(v, (bytes, bytearray)):
            return bytes(v).decode("utf-8", "surrogateescape")
        return value_text(v)
    if affinity == "blob":
        # Probed: cast(1 as blob) is the bytes of its text, cast(1.5
        # as blob) is b'1.5' - numbers go through their text.
        if isinstance(v, (bytes, bytearray)):
            return bytes(v)
        return value_text(v).encode("utf-8", "surrogateescape")
    # NUMERIC affinity: numbers stay, text and blob go through
    # numerify - and a numerified REAL that is a whole number inside
    # the promotion window becomes an INTEGER (probed: CAST('3.0' AS
    # NUMERIC) is the int 3, CAST('1e2' AS NUMERIC) is the int 100,
    # CAST('-0.0' AS NUMERIC) is the int 0). A REAL input never
    # promotes (CAST(3.0 AS NUMERIC) stays the real 3.0, CAST(-0.0 AS
    # NUMERIC) stays -0.0), and neither does a whole real outside the
    # window or an infinity (CAST('1e16' AS NUMERIC), CAST('1e19' AS
    # NUMERIC) and CAST('1e400' AS NUMERIC) stay reals). The
    # promotion belongs to the CAST only - the arithmetic and % keep
    # the numerified REAL ('3.0' + 0 is 3.0, probed).
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, str):
        n = numerify(v)
    else:
        n = numerify(bytes(v).decode("latin-1"))
    if isinstance(n, float) and math.isfinite(n) and n == int(n):
        whole = int(n)
        if _PROMOTE_LO <= whole < _PROMOTE_HI:
            return whole
    return n


# --------------------------------------------------------------------------
# Functions
#
# Each function takes the original name (for error messages), the call
# node and the environment, checks the argument count first, and
# evaluates the arguments it needs - coalesce, ifnull and iif are lazy
# like SQLite (probed: iif(1,1,abs(INT64_MIN)) is 1 with no error, so
# the branch not taken is never evaluated); nullif evaluates both
# (probed: nullif(NULL,abs(INT64_MIN)) is the overflow error).
# --------------------------------------------------------------------------

def _func_typeof(name, node, env):
    if len(node.args) != 1:
        raise _wrong_args(name)
    v = eval_node(node.args[0], env)
    if v is None:
        return "null"
    if isinstance(v, int):
        return "integer"
    if isinstance(v, float):
        return "real"
    if isinstance(v, str):
        return "text"
    return "blob"


def _func_coalesce(name, node, env):
    if len(node.args) < 2:
        # Probed: coalesce(1) is a "wrong number of arguments" error;
        # coalesce needs at least two.
        raise _wrong_args(name)
    for arg in node.args:
        v = eval_node(arg, env)
        if v is not None:
            return v
    return None


def _func_ifnull(name, node, env):
    if len(node.args) != 2:
        raise _wrong_args(name)
    a = eval_node(node.args[0], env)
    if a is not None:
        return a
    return eval_node(node.args[1], env)


def _func_nullif(name, node, env):
    if len(node.args) != 2:
        raise _wrong_args(name)
    # Both arguments are always evaluated (probed: nullif(NULL,
    # abs(INT64_MIN)) is the "integer overflow" error, and so is
    # nullif(1, abs(INT64_MIN))).
    a = eval_node(node.args[0], env)
    b = eval_node(node.args[1], env)
    if a is None:
        return None
    if b is None:
        return a
    # The two arguments are values by now; the comparison is the plain
    # one (probed: nullif(1,1) is NULL, nullif(NULL,1) is NULL,
    # nullif(1,NULL) is 1).
    if compare(a, b, "binary") == 0:
        return None
    return a


def _func_iif(name, node, env):
    # iif takes at least two arguments (probed: iif(1) is a "wrong
    # number of arguments" error) and evaluates only the branch it
    # takes (probed: iif(1,1,abs(INT64_MIN)) is 1). Extras are not
    # simply ignored on the false side (probed): the true branch is
    # the 2nd argument, but the false branch is the 3rd when there
    # are three and the 4th when there are four or more - iif(0,2)
    # is NULL, iif(0,2,3) is 3, iif(0,2,3,4) is 4, iif(0,2,3,4,5)
    # is 4.
    if len(node.args) < 2:
        raise _wrong_args(name)
    if truth3(eval_node(node.args[0], env)) is True:
        return eval_node(node.args[1], env)
    if len(node.args) == 2:
        return None
    index = 3 if len(node.args) >= 4 else 2
    return eval_node(node.args[index], env)


def _func_abs(name, node, env):
    if len(node.args) != 1:
        raise _wrong_args(name)
    v = eval_node(node.args[0], env)
    if v is None:
        return None
    if isinstance(v, int):
        if v == INT64_MIN:
            # The one function that errors on overflow (probed:
            # abs(-9223372036854775808) is "integer overflow").
            raise SQLError("integer overflow")
        return -v if v < 0 else v
    if isinstance(v, float):
        return -v if v < 0 else v         # abs(-0.0) stays -0.0
    # Everything else goes through the real value (probed: abs('-5')
    # is 5.0, a real, and abs('-9223372036854775808') is
    # 9.223372036854776e+18, not an error: the text never took the
    # integer path).
    r = float(numerify(v))
    return -r if r < 0 else r


def _func_length(name, node, env):
    if len(node.args) != 1:
        raise _wrong_args(name)
    v = eval_node(node.args[0], env)
    if v is None:
        return None
    if isinstance(v, str):
        return len(v)                     # characters, not bytes
    if isinstance(v, (bytes, bytearray)):
        return len(v)
    return len(value_text(v))             # a number goes through its text


# The functions of this task, by lower-cased name. Each takes the
# original name (for error messages), the evaluated arguments and the
# environment.
_FUNCTIONS = {
    "typeof": _func_typeof,
    "coalesce": _func_coalesce,
    "ifnull": _func_ifnull,
    "nullif": _func_nullif,
    "iif": _func_iif,
    "abs": _func_abs,
    "length": _func_length,
}


def _eval_func(node, env):
    name = node.name
    func = _FUNCTIONS.get(name.lower())
    if func is None:
        # validate_statement() rejects unknown names before the run,
        # except inside a folded `constant AND` - reaching here means
        # the name was never checked (probed: `0 AND nosuchfunc(1)`
        # gives 0). TRUE(1) and FALSE(1) are calls of unknown
        # functions.
        raise SQLError(_NO_FUNCTION % name)
    if node.star:
        raise _wrong_args(name)
    return func(name, node, env)


# --------------------------------------------------------------------------
# The prepare-time checks
#
# SQLite checks the whole statement when it prepares it, before any
# row is produced (probed): every function name exists and every call
# has the right number of arguments, and every column reference
# resolves - in the result items, the WHERE, the LIMIT and the
# OFFSET, in every branch of a CASE and every argument of an iif,
# even the ones a run would never reach (`CASE WHEN 0 THEN nullif()
# ELSE 1 END` is the argument-count error; `iif(1,1,nosuchcol)` is
# "no such column"; `? AND nosuchcol` with a 0 bound is an error
# too, because a parameter is not a compile-time constant).
#
# The one exception: an AND with the constant 0 on either side folds
# to 0 and its other side is never compiled (probed: `0 AND
# nosuchcol`, `nosuchcol AND 0`, `1 AND 0 AND nosuchcol` and
# `0 AND CASE WHEN 1 THEN nullif() ELSE 2 END` are all fine, while
# `0 OR nosuchcol`, `FALSE AND nosuchcol`, `-0 AND nosuchcol`,
# `(0+0) AND nosuchcol` and `0.0 AND nosuchcol` all error - only a
# literal integer 0, or an AND chain containing one, folds).
#
# The argument counts are the probed ones: typeof, abs and length
# take exactly one; ifnull and nullif exactly two; coalesce and iif
# two or more. The task 1.3c functions and their counts live in
# functions.py and are merged into both tables below.
# --------------------------------------------------------------------------

_FUNC_ARITY = {
    "typeof": (1, 1),
    "coalesce": (2, None),
    "ifnull": (2, 2),
    "nullif": (2, 2),
    "iif": (2, None),
    "abs": (1, 1),
    "length": (1, 1),
}


def _value_func(fn):
    """Wrap one functions.py entry point (name, evaluated arguments)
    as an expr.py function (name, node, env). Every task 1.3c function
    evaluates its arguments eagerly, in order."""
    def run(name, node, env):
        low, high = functions.ARITY[name.lower()]
        count = len(node.args)
        if count < low or (high is not None and count > high):
            raise _wrong_args(name)
        return fn(name, [eval_node(a, env) for a in node.args])
    return run


for _fname, _ffunc in functions.FUNCTIONS.items():
    _FUNCTIONS[_fname] = _value_func(_ffunc)
_FUNC_ARITY.update(functions.ARITY)


def _const_false(node):
    """The compile-time constant 0: an integer literal 0, or an AND
    with one on either side (the fold reaches through nested ANDs:
    `(1 AND 0) AND nosuchcol` is fine)."""
    if isinstance(node, IntegerLiteral):
        return node.value == 0
    if isinstance(node, BinaryOp) and node.op == "AND":
        return _const_false(node.left) or _const_false(node.right)
    return False


def _validate(node):
    if isinstance(node, ColumnRef):
        if (len(node.parts) == 1 and node.quotes
                and node.quotes[0] == '"'):
            return        # the misfeature: it is a string literal
        raise SQLError(_NO_COLUMN
                       % ".".join(text for text, _ in node.parts))
    if isinstance(node, FuncCall):
        name = node.name
        if name.lower() not in _FUNCTIONS:
            raise SQLError(_NO_FUNCTION % name)
        if node.star:
            raise _wrong_args(name)
        low, high = _FUNC_ARITY[name.lower()]
        count = len(node.args)
        if count < low or (high is not None and count > high):
            raise _wrong_args(name)
        for arg in node.args:
            _validate(arg)
        return
    if isinstance(node, ResultItem):
        _validate(node.expr)
        return
    if isinstance(node, BinaryOp):
        if node.op == "AND" and (_const_false(node.left)
                                 or _const_false(node.right)):
            return                    # folded to 0: neither side read
        _validate(node.left)
        _validate(node.right)
        return
    if isinstance(node, (UnaryOp, IsBool, IsNull, Collate, Cast, Like)):
        _validate(node.operand)
        if isinstance(node, Like):
            _validate(node.pattern)
            if node.escape is not None:
                _validate(node.escape)
        return
    if isinstance(node, Between):
        _validate(node.operand)
        _validate(node.low)
        _validate(node.high)
        return
    if isinstance(node, InList):
        _validate(node.operand)
        for item in node.items:
            _validate(item)
        return
    if isinstance(node, Case):
        if node.operand is not None:
            _validate(node.operand)
        for cond, result in node.clauses:
            _validate(cond)
            _validate(result)
        if node.else_result is not None:
            _validate(node.else_result)
        return
    # Literals, Current and Param have nothing to check.


def validate_statement(tree):
    """The prepare-time checks of one parsed SELECT statement; raises
    SQLError for the first problem, in reading order."""
    for item in tree.items:
        _validate(item)
    for child in (tree.where, tree.limit, tree.limit_offset):
        if child is not None:
            _validate(child)


# --------------------------------------------------------------------------
# Dispatch
# --------------------------------------------------------------------------

_HANDLERS = {
    IntegerLiteral: _eval_integer,
    FloatLiteral: _eval_float,
    StringLiteral: _eval_string,
    BlobLiteral: _eval_blob,
    NullLiteral: _eval_null,
    BoolLiteral: _eval_bool,
    Current: _eval_current,
    ColumnRef: _eval_column,
    Param: _eval_param,
    UnaryOp: _eval_unary,
    BinaryOp: _eval_binary,
    IsBool: _eval_isbool,
    IsNull: _eval_isnull,
    Between: _eval_between,
    InList: _eval_in,
    Like: _eval_like,
    Case: _eval_case,
    Cast: _eval_cast,
    FuncCall: _eval_func,
    Collate: None,          # handled below: the value passes through
}


def eval_node(node, env):
    """Evaluate one syntax tree node to a value (int, float, str,
    bytes or None). env maps id(param node) to the bound value.

    Raises SQLError for anything SQLite would refuse at run time: an
    unknown function or column or collation, a wrong argument count,
    an integer overflow in abs, a bad ESCAPE, an oversized zeroblob.
    database.py wraps this so that no other exception type ever
    escapes.
    """
    handler = _HANDLERS.get(type(node))
    if handler is None:
        if isinstance(node, Collate):
            # COLLATE passes its value through; the name is only
            # looked at by a comparison (`1 COLLATE bogus` alone is
            # not an error, `1 COLLATE bogus = 1` is).
            return eval_node(node.operand, env)
        raise SQLError("cannot evaluate a %s node" % type(node).__name__)
    return handler(node, env)