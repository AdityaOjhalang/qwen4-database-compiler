"""Task 1.3c: the LIKE and GLOB pattern matchers and the SQL functions
that live outside the evaluator's own seven.

Everything here was probed against SQLite 3.49.1 value by value (NULL,
integers, reals, texts, blobs, wrong argument counts). The rules, with
the probes that settled them:

- LIKE/GLOB (eval_like): the operands go through value_text; LIKE
  folds ASCII letters only ('Ä' LIKE 'ä' is 0), GLOB is case
  sensitive. ESCAPE is validated first (not exactly one character is
  "ESCAPE expression must be a single character", even when the
  operand or pattern is NULL); a NULL escape makes the result NULL;
  a trailing escape never matches. An ESCAPEd character is literal
  ('a\\Xb' matches 'aXb'); in GLOB a ']' right after '[' (or after
  '^'/'!') is a literal member, '-' next to '[' or ']' is literal, a
  reversed range [z-a] keeps only its first character, and an
  unterminated '[' makes the pattern never match.

- printf/format: the format string may be any value (value_text).
  A missing or extra argument never errors: a missing one converts as
  NULL. '%' followed by nothing is a literal '%'; a trailing bare '%'
  is literal too; an unknown conversion character makes the WHOLE
  result NULL. Float conversions (%f %e %g) render a 16-significant
  digit TRUNCATED core of the exact double, then round that core for
  display half away from zero - that is what SQLite 3.49 does ('%.1f'
  of 0.44999999999999996 is '0.4', '%.15f' of 2/3 is
  '0.666666666666667'). Width and precision are wrapped to int32 like
  C does; widths and precisions beyond int32 are undefined behaviour
  in SQLite itself (it emitted gigabyte strings in probing) - see
  NOTES.md.

- round and the float paths use Python's decimal on the EXACT value
  of the double (never the 15-digit text): that is what SQLite's round
  does (round(0.1234567890123456789,16) keeps the 17th digit).

Known deviations (all documented in NOTES.md):
- quote() of a REAL whose 15-digit text does not round-trips falls
  back to a 19-significant-digit truncation; SQLite's own fallback
  drifts from exact truncation on a few values (0.1+0.2, DBL_MAX,
  0.9999999999999999, 1.5e-300, ...), and its fast/fallback choice
  depends on its text-to-real parser ('1.0e-300' does not round-trip
  through SQLite's parser although it does through Python's).
- char() of a surrogate code point keeps the lone surrogate in the
  TEXT where SQLite stores WTF-8 bytes; hex() matches because it
  re-encodes with surrogatepass.
- printf('%s') and friends cut at BYTES like SQLite; cutting inside a
  multibyte character yields an undecodable string where SQLite errors
  when the result is fetched.
"""

import math
from decimal import Decimal, ROUND_DOWN, ROUND_HALF_UP, localcontext

from . import SQLError
from . import values
from .values import (_WS, float_to_text, numerify, numerify_scan, to_int64,
                     value_text)

# The SQLITE_MAX_LENGTH default: the length SQLite treats an absent
# substr() third argument as (probed: substr('hello',-1000000001) is
# 'hell' - the end lands exactly at start + 10^9).
_MAXLEN = 1000000000

# The two runtime errors this layer can raise.
_ESCAPE_ERROR = "ESCAPE expression must be a single character"
_TOO_BIG = "string or blob too big"

_U64 = 0xFFFFFFFFFFFFFFFF

# A-Z to a-z, the only folding SQLite's LIKE and NOCASE do.
_LOWER_MAP = values._NOCASE_FOLD
_UPPER_MAP = {ord(c): ord(c) - 32 for c in "abcdefghijklmnopqrstuvwxyz"}

_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")

# The marker for "no ESCAPE clause at all": an explicit ESCAPE NULL
# propagates NULL (probed: 'a' LIKE 'a' ESCAPE NULL is NULL) but the
# absence of ESCAPE is not NULL (probed: 'abc' LIKE 'a%' is 1).
_NO_ESCAPE = object()


# --------------------------------------------------------------------------
# LIKE and GLOB
# --------------------------------------------------------------------------

def _like_tokens(pattern, esc):
    """The LIKE pattern as tokens: ("lit", ch), ("pct", "") or
    ("any", ""). None means the pattern never matches (a trailing
    escape character)."""
    tokens = []
    j = 0
    n = len(pattern)
    while j < n:
        c = pattern[j]
        if esc is not None and c == esc:
            j += 1
            if j >= n:
                return None
            tokens.append(("lit", pattern[j]))
            j += 1
            continue
        if c == "%":
            tokens.append(("pct", ""))
        elif c == "_":
            tokens.append(("any", ""))
        else:
            tokens.append(("lit", c))
        j += 1
    return tokens


def _glob_tokens(pattern):
    """The GLOB pattern as tokens: ("lit", ch), ("star",), ("any",)
    or ("class", negate, members). None means the pattern never
    matches (an unterminated '['). members are ("c", lo) single
    characters and ("r", lo, hi) ranges of code points."""
    tokens = []
    j = 0
    n = len(pattern)
    while j < n:
        c = pattern[j]
        if c == "*":
            tokens.append(("star",))
            j += 1
        elif c == "?":
            tokens.append(("any",))
            j += 1
        elif c == "[":
            j += 1
            negate = False
            if j < n and (pattern[j] == "^" or pattern[j] == "!"):
                negate = True
                j += 1
            members = []
            first = True
            closed = False
            while j < n:
                if pattern[j] == "]" and not first:
                    j += 1
                    closed = True
                    break
                c1 = pattern[j]
                j += 1
                first = False
                if j < n and pattern[j] == "-" and j + 1 < n \
                        and pattern[j + 1] != "]":
                    c2 = pattern[j + 1]
                    j += 2
                    if ord(c2) >= ord(c1):
                        members.append(("r", c1, c2))
                    else:
                        members.append(("c", c1))
                else:
                    members.append(("c", c1))
            if not closed:
                return None
            tokens.append(("class", negate, tuple(members)))
        else:
            tokens.append(("lit", c))
            j += 1
    return tokens


def _class_hit(members, ch):
    o = ord(ch)
    for m in members:
        if m[0] == "c":
            if o == ord(m[1]):
                return True
        elif ord(m[1]) <= o <= ord(m[2]):
            return True
    return False


def _match_tokens(s, tokens):
    """Does s match the token list? Backtracking over the
    sequence wildcards, the same shape SQLite's pattern engine uses."""
    i = 0
    t = 0
    star_t = -1
    star_i = 0
    n = len(s)
    m = len(tokens)
    while True:
        if t < m:
            kind = tokens[t][0]
            if kind == "pct" or kind == "star":
                star_t = t
                star_i = i
                t += 1
                continue
            if kind == "any":
                if i < n:
                    i += 1
                    t += 1
                    continue
            elif kind == "lit":
                if i < n and s[i] == tokens[t][1]:
                    i += 1
                    t += 1
                    continue
            elif kind == "class":
                if i < n and _class_hit(tokens[t][2], s[i]) != tokens[t][1]:
                    i += 1
                    t += 1
                    continue
        else:
            if i >= n:
                return True
        if star_t >= 0:
            star_i += 1
            if star_i > n:
                # the string is used up; retrying the last wildcard
                # from beyond its end can never match (probed: this
                # is where SQLite stops, 'a_b' LIKE '%bA' is 0).
                return False
            i = star_i
            t = star_t + 1
            continue
        return False


def eval_like(kind, negated, operand, pattern, escape):
    """One LIKE/GLOB (or NOT LIKE/NOT GLOB) with evaluated operands.
    escape is a value or the _NO_ESCAPE marker (no ESCAPE clause).
    Returns 1, 0 or None. Raises SQLError for a bad ESCAPE."""
    if escape is _NO_ESCAPE:
        esc = None
    else:
        if escape is None:
            esc = None
        else:
            text = value_text(escape)
            if len(text) != 1:
                raise SQLError(_ESCAPE_ERROR)
            esc = text
        # The escape is validated before anything else (probed:
        # 'a' LIKE NULL ESCAPE 'xy' is the error, not NULL).
    if operand is None or pattern is None or escape is None:
        return None
    s = value_text(operand)
    p = value_text(pattern)
    if kind == "LIKE":
        s = s.translate(_LOWER_MAP)
        p = p.translate(_LOWER_MAP)
        tokens = _like_tokens(p, esc)
    else:
        tokens = _glob_tokens(p)
    if tokens is None:
        result = False
    else:
        result = _match_tokens(s, tokens)
    if negated:
        result = not result
    return 1 if result else 0


def _f_like(name, args):
    # like(A, B[, C]) is "B LIKE A [ESCAPE C]" - the arguments are
    # swapped relative to the operator (probed: like('%','a') is 1).
    if len(args) == 3:
        return eval_like("LIKE", False, args[1], args[0], args[2])
    return eval_like("LIKE", False, args[1], args[0], _NO_ESCAPE)


def _f_glob(name, args):
    # glob(A, B) is "B GLOB A" (probed: glob('*','abc') is 1).
    return eval_like("GLOB", False, args[1], args[0], _NO_ESCAPE)


# --------------------------------------------------------------------------
# printf / format
# --------------------------------------------------------------------------

# Every conversion character SQLite 3.49 knows. Anything else makes the
# whole result NULL (probed: %a %A %C %D %F %I %J %k %L %M %m %N %O %P
# %R %S %t %T %U %v %V %W %y %Y %Z %h all give NULL).
_CONVS = frozenset("diuxXocsfeEgGqQwznrp")


def _wrap32(v):
    """The C int wrap of a parsed width or precision."""
    v &= 0xFFFFFFFF
    if v >= 0x80000000:
        v -= 0x100000000
    return v


def _group(digits):
    """Thousands separators: '1234567' -> '1,234,567'."""
    if len(digits) <= 3:
        return digits
    parts = []
    i = len(digits)
    while i > 3:
        parts.append(digits[i - 3:i])
        i -= 3
    parts.append(digits[:i])
    return ",".join(reversed(parts))


def _to_bytes(s):
    try:
        return s.encode("utf-8", "surrogateescape")
    except UnicodeEncodeError:
        return s.encode("utf-8", "surrogatepass")


def _core16(a):
    """The 16-significant-digit TRUNCATED core of the exact value of
    the non-negative finite double a: what SQLite's printf renders
    from (probed: '%.17f' of 1e300 is zeros after the 1, '%.1f' of
    0.44999999999999996 is '0.4')."""
    if a == 0.0:
        return Decimal(0)
    with localcontext() as ctx:
        ctx.prec = 40
        d = Decimal(a)
        e = d.adjusted()
        return d.quantize(Decimal(1).scaleb(e - 15), rounding=ROUND_DOWN)


def _fmt_f(core, prec, comma, alt):
    """%f: prec decimals (default 6), the core rounded half away from
    zero, thousands groups with the ',' flag, '.' kept with '#'."""
    p = 6 if prec is None else prec
    with localcontext() as ctx:
        # the headroom covers the 1000-digit core of the 9e+999 that
        # the zero flag renders for an infinity (see _float_field).
        ctx.prec = p + 1100
        q = core.quantize(Decimal(1).scaleb(-p), rounding=ROUND_HALF_UP)
    s = format(q, "f")
    if comma:
        whole, dot, frac = s.partition(".")
        s = _group(whole) + ("." + frac if dot else "")
    if alt and "." not in s:
        s += "."
    return s


def _fmt_e(core, prec, upper, alt):
    """%e/%E: prec decimals (default 6), exponent at least two
    digits; '#' keeps a '.' even when the precision is 0 (probed:
    '%#.0e' of 2.5 is '3.e+00')."""
    p = 6 if prec is None else prec
    if core == 0:
        mant = Decimal(0)
        e = 0
    else:
        e = core.adjusted()
        with localcontext() as ctx:
            ctx.prec = p + 40
            mant = core.scaleb(-e).quantize(
                Decimal(1).scaleb(-p), rounding=ROUND_HALF_UP)
        if abs(mant) >= 10:
            mant = mant.scaleb(-1)
            e += 1
    s = format(mant, ".%df" % p)
    if alt and "." not in s:
        s += "."
    exp = ("-" if e < 0 else "+") + str(abs(e)).rjust(2, "0")
    return s + ("E" if upper else "e") + exp


def _fmt_g(core, prec, upper, alt, comma):
    """%g/%G: prec significant digits (default 6, 0 means 1); e style
    when the exponent is below -4 or at least prec, trailing zeros
    stripped unless '#' (a '.' is then kept, probed: '%#.0g' of 2.0
    is '2.'); the whole-number part gets thousands groups with ','
    in the f style (probed: '%,.4g' of 1234.5 is '1,235')."""
    p = 6 if prec is None else prec
    if p == 0:
        p = 1
    if core == 0:
        if alt:
            return "0." + "0" * (p - 1)
        return "0"
    e0 = core.adjusted()
    with localcontext() as ctx:
        ctx.prec = p + 40
        q = core.quantize(Decimal(1).scaleb(e0 - (p - 1)),
                          rounding=ROUND_HALF_UP)
    e = q.adjusted()
    if e < -4 or e >= p:
        mant = q.scaleb(-e)
        s = format(mant, ".%df" % (p - 1))
        if alt and "." not in s:
            s += "."
        exp = ("-" if e < 0 else "+") + str(abs(e)).rjust(2, "0")
        s += ("E" if upper else "e") + exp
    else:
        s = format(q, ".%df" % (p - 1 - e))
        if comma:
            whole, dot, frac = s.partition(".")
            s = _group(whole) + ("." + frac if dot else "")
    if not alt:
        # only digits AFTER a dot are stripped (probed: '%.2g' of 10
        # keeps the significant trailing zero of the whole part)
        if "." in s:
            s = s.rstrip("0")
            if s.endswith("."):
                s = s[:-1]
    return s


def _pad_field(body, width, left, zero):
    """The shared width padding: zeros after any sign (zero flag only,
    not for %c), spaces otherwise."""
    if zero and not left and width > len(body):
        return "0" * (width - len(body)) + body
    pad = width - len(body)
    if pad > 0:
        if left:
            return body + " " * pad
        return " " * pad + body
    return body


def _render_float(core, prec, conv, comma, alt):
    """The body of one %f/%e/%E/%g/%G field from a 16-digit core."""
    if conv == "f":
        return _fmt_f(core, prec, comma, alt)
    if conv == "e" or conv == "E":
        return _fmt_e(core, prec, conv == "E", alt)
    return _fmt_g(core, prec, conv == "G", alt, comma)


# The precision a float conversion renders is clamped to 10^8 (probed:
# '%.2000000000f' of 0.5 gives 10^8 decimals, not 2*10^9).
_FLOAT_PREC_MAX = 100000000


def _float_field(arg, width, prec, left, zero, conv, comma, alt, sign):
    """One %f/%e/%E/%g/%G field: numerify the argument, render the
    16-digit core, pad to the width. sign is '' / '+' / ' ' (the last
    sign flag); a negative value overrides it with '-'."""
    if arg is None:
        r = 0.0
    else:
        r = numerify(arg)
        if isinstance(r, int):
            r = float(r)
    if prec is not None and prec > _FLOAT_PREC_MAX:
        prec = _FLOAT_PREC_MAX
    if r == math.inf or r == -math.inf:
        if r == -math.inf:
            sgn = "-"
        else:
            sgn = sign
        if zero:
            # the zero flag renders an infinity as 9e+999 in the
            # conversion's own style (probed: '%05f' of inf is '9'
            # followed by 999 zeros and '.000000', '%05e' is
            # '9.000000e+999', '%05g' is '9e+999')
            body = _render_float(Decimal(9).scaleb(999), prec, conv,
                                 comma, alt)
        else:
            body = "Inf"
    else:
        neg = r < 0.0
        sgn = "-" if neg else sign
        core = _core16(-r if neg else r)
        body = _render_float(core, prec, conv, comma, alt)
    if zero and not left and width > len(sgn) + len(body):
        return sgn + "0" * (width - len(sgn) - len(body)) + body
    pad = width - len(sgn) - len(body)
    if pad > 0:
        full = sgn + body
        if left:
            return full + " " * pad
        return " " * pad + full
    return sgn + body


def _int_field(arg, conv, width, prec, left, zero, alt, comma, sign):
    """One %d/%i/%u/%x/%X/%o/%p field. sign is '' / '+' / ' ' (the
    last sign flag) and applies to %d/%i only; a negative value
    overrides it with '-'."""
    n = 0 if arg is None else to_int64(arg)
    if conv == "d" or conv == "i":
        neg = n < 0
        digits = str(-n if neg else n)
        if prec is not None and len(digits) < prec:
            digits = "0" * (prec - len(digits)) + digits
        if comma:
            digits = _group(digits)
        sgn = "-" if neg else sign
        prefix = ""          # '#' has no effect on %d/%i
    else:
        u = n & _U64
        if conv == "u":
            digits = str(u)
            if comma:
                digits = _group(digits)
        elif conv == "o":
            digits = format(u, "o")
        else:
            digits = format(u, "x" if conv == "x" else "X")
        if prec is not None and len(digits) < prec:
            digits = "0" * (prec - len(digits)) + digits
        sgn = ""
        # '#' prefixes only a NON-ZERO value (probed: '%#x' of 0 is
        # '0', '%#o' of 0 is '0', '%#p' of 0 is '0'); %p prefixes
        # '0x' (probed: '%#p' of 42 is '0x2A').
        if alt and u != 0:
            if conv == "x":
                prefix = "0x"
            elif conv == "X":
                prefix = "0X"
            elif conv == "o":
                prefix = "0"
            elif conv == "p":
                prefix = "0x"
            else:
                prefix = ""
        else:
            prefix = ""
    field = sgn + prefix + digits
    if zero and width > len(field):
        # the zeros go between the sign/prefix and the digits; for
        # integers the zero flag beats the left flag (probed:
        # '%-05d' of 5 is '00005')
        return sgn + prefix + "0" * (width - len(field)) + digits
    pad = width - len(field)
    if pad > 0:
        if left:
            return field + " " * pad
        return " " * pad + field
    return field


# The result-length ceiling: a printf result of 10^9 or more
# characters is NULL (probed: '%999999999d' builds, '%1000000000d'
# and '%d%999999999d' are NULL), and a width or a precision that
# would need 10^9 or more characters is NULL without building.
_LIMIT = 1000000000


def _printf(name, args):
    """printf(format, ...) and format(format, ...): both take any
    number of arguments (printf() is NULL); a missing argument
    converts as NULL; an unparseable or unknown-conv spec makes the
    whole result NULL."""
    if not args:
        return None
    fmt = args[0]
    if fmt is None:
        return None
    if not isinstance(fmt, str):
        fmt = value_text(fmt)
    out = []
    total = 0
    i = 0
    n = len(fmt)
    ai = 1
    nargs = len(args)
    while i < n:
        c = fmt[i]
        if c != "%":
            out.append(c)
            total += 1
            i += 1
            continue
        i += 1
        if i >= n:
            out.append("%")
            total += 1
            break
        left = zero = alt = comma = False
        sign = ""               # the LAST of '+'/' ' wins (probed:
                                # '%+ d' is ' 5', '% +d' is '+5')
        while i < n and fmt[i] in "-+ #0,":
            ch = fmt[i]
            if ch == "-":
                left = True
            elif ch == "+":
                sign = "+"
            elif ch == " ":
                sign = " "
            elif ch == "0":
                zero = True
            elif ch == "#":
                alt = True
            else:
                comma = True
            i += 1
        # A literal width/precision wraps mod 2^31 (probed: '%3000000000d'
        # pads to 852516352, '%2147483648d' to nothing); a '*' width or
        # precision wraps like a C int and a negative one is negated
        # again in int32 (so INT_MIN stays negative and pads nothing).
        width = 0
        if i < n and fmt[i] == "*":
            i += 1
            wa = args[ai] if ai < nargs else None
            ai += 1
            w = _wrap32(0 if wa is None else to_int64(wa))
            if w < 0:
                left = True
                w = _wrap32(-w)
            width = w if w > 0 else 0
        else:
            while i < n and "0" <= fmt[i] <= "9":
                width = (width * 10 + (ord(fmt[i]) - 48)) & 0x7FFFFFFF
                i += 1
        prec = None
        if i < n and fmt[i] == ".":
            i += 1
            if i < n and fmt[i] == "*":
                i += 1
                pa = args[ai] if ai < nargs else None
                ai += 1
                p = _wrap32(0 if pa is None else to_int64(pa))
                if p < 0:
                    p = _wrap32(-p)
                prec = p if p >= 0 else None
            else:
                p = 0
                while i < n and "0" <= fmt[i] <= "9":
                    p = (p * 10 + (ord(fmt[i]) - 48)) & 0x7FFFFFFF
                    i += 1
                prec = p
        while i < n and fmt[i] == "l":
            i += 1
        if i >= n:
            return None          # a spec with no conversion at all
        conv = fmt[i]
        i += 1
        if conv == "n":
            continue             # %n prints nothing, consumes nothing
        if width >= _LIMIT:
            # the field would be at least this long: NULL without
            # building (probed: '%2000000000d' is instant NULL)
            return None
        if prec is not None and prec >= _LIMIT and conv in "diuxXocp":
            return None          # the padded digits alone would be
                                 # 10^9 or more characters
        if conv == "%":
            piece = _pad_field("%", width, left, False)
        else:
            if conv not in _CONVS:
                return None
            arg = args[ai] if ai < nargs else None
            ai += 1
            if conv in "diuxXo" or conv == "p":
                piece = _int_field(arg, conv, width, prec, left, zero,
                                   alt, comma, sign)
            elif conv == "c":
                # the FIRST character of the value's text, repeated
                # max(prec,1) times (probed: '%.2c' of 65 is '66',
                # '%.0c' is '6', of NULL is '\x00')
                t = "" if arg is None else value_text(arg)
                ch = t[:1] if t else "\x00"
                count = prec if prec else 1
                body = ch * count
                piece = _pad_field(body, width, left, False)
            elif conv in "szw":
                if arg is None:
                    t = "(NULL)" if conv == "w" else ""
                else:
                    t = value_text(arg)
                b = _to_bytes(t)
                if prec is not None:
                    b = b[:prec]
                if width > len(b):
                    if total + width >= _LIMIT:
                        return None
                    pad = b" " * (width - len(b))
                    b = b + pad if left else pad + b
                piece = b.decode("utf-8", "surrogateescape")
            elif conv == "q":
                if arg is None:
                    piece = "(NULL)"
                    if prec is not None:
                        piece = piece[:prec]
                else:
                    t = value_text(arg)
                    if prec is not None:
                        t = t[:prec]
                    piece = t.replace("'", "''")
                piece = _pad_field(piece, width, left, False)
            elif conv == "Q":
                # NULL keeps the bare truncated 'NULL' (probed:
                # '%.2Q' is 'NU'); a value is quoted AFTER the
                # truncation (probed: '%.2Q' of 'abc' is "'ab'")
                if arg is None:
                    piece = "NULL"
                    if prec is not None:
                        piece = piece[:prec]
                else:
                    t = value_text(arg)
                    if prec is not None:
                        t = t[:prec]
                    piece = "'" + t.replace("'", "''") + "'"
                piece = _pad_field(piece, width, left, False)
            elif conv in "fegG":
                piece = _float_field(arg, width, prec, left, zero, conv,
                                     comma, alt, sign)
            else:                # conv == "r"
                r = 0 if arg is None else to_int64(arg)
                a = -r if r < 0 else r
                if a % 100 in (11, 12, 13):
                    suf = "th"
                elif a % 10 == 1:
                    suf = "st"
                elif a % 10 == 2:
                    suf = "nd"
                elif a % 10 == 3:
                    suf = "rd"
                else:
                    suf = "th"
                sgn = "-" if r < 0 else sign
                body = str(a) + suf
                if zero and width > len(sgn) + len(body):
                    piece = (sgn + "0" * (width - len(sgn) - len(body))
                             + body)
                else:
                    piece = _pad_field(sgn + body, width, left, False)
        if total + len(piece) >= _LIMIT:
            # this field would take the result to 10^9 or more
            return None
        out.append(piece)
        total += len(piece)
    return "".join(out)


# --------------------------------------------------------------------------
# The functions
# --------------------------------------------------------------------------

def _f_char(name, args):
    # char(NULL) is '\x00' (the NULL becomes 0); out of range becomes
    # U+FFFD (probed: char(0x110000) and char(-1) are both '\ufffd').
    out = []
    for a in args:
        n = 0 if a is None else to_int64(a)
        if 0 <= n <= 0x10FFFF:
            out.append(chr(n))
        else:
            out.append("\ufffd")
    return "".join(out)


def _f_concat(name, args):
    # NULL pieces are skipped; concat(NULL) is ''.
    return "".join(value_text(a) for a in args if a is not None)


def _f_concat_ws(name, args):
    # A NULL separator is NULL; NULL pieces are skipped WITHOUT a
    # separator (probed: concat_ws('a',NULL,'b',NULL,'c') is 'bac').
    sep = args[0]
    if sep is None:
        return None
    s = value_text(sep)
    return s.join(value_text(a) for a in args[1:] if a is not None)


def _f_replace(name, args):
    x = args[0]
    if x is None or args[1] is None or args[2] is None:
        return None
    s = value_text(x)
    old = value_text(args[1])
    new = value_text(args[2])
    if old == "":
        return s                # probed: replace('abc','','X') is 'abc'
    return s.replace(old, new)


def _f_hex(name, args):
    if args[0] is None:
        return ""
    v = args[0]
    if isinstance(v, bytes):
        return bytes(v).hex().upper()
    return value_text(v).encode("utf-8", "surrogatepass").hex().upper()


def _f_instr(name, args):
    a = args[0]
    b = args[1]
    if a is None or b is None:
        return None
    if isinstance(a, bytes) or isinstance(b, bytes):
        # a blob on either side makes it a byte search (probed:
        # instr('abc',x'62') is 2, instr(x'00410042',x'4100') is 2).
        ba = a if isinstance(a, bytes) else _to_bytes(value_text(a))
        bb = b if isinstance(b, bytes) else _to_bytes(value_text(b))
        idx = bytes(ba).find(bb)
    else:
        idx = value_text(a).find(value_text(b))
    if idx < 0:
        return 0
    return idx + 1


def _f_lower(name, args):
    v = args[0]
    if v is None:
        return None
    return value_text(v).translate(_LOWER_MAP)


def _f_upper(name, args):
    v = args[0]
    if v is None:
        return None
    return value_text(v).translate(_UPPER_MAP)


def _f_trim(name, args):
    x = args[0]
    if x is None:
        return None
    if len(args) > 1 and args[1] is None:
        return None
    t = value_text(x)
    if len(args) > 1:
        chars = value_text(args[1])
        if chars == "":
            return t
    else:
        chars = " "            # the default set is the space only
    low = name.lower()
    if low == "ltrim":
        return t.lstrip(chars)
    if low == "rtrim":
        return t.rstrip(chars)
    return t.strip(chars)


def _f_sign(name, args):
    v = args[0]
    if v is None:
        return None
    if isinstance(v, int):
        return (v > 0) - (v < 0)
    if isinstance(v, float):
        if v == 0.0:
            return 0
        return 1 if v > 0 else -1
    if isinstance(v, bytes):
        return None            # probed: sign(x'31') is NULL
    # Text must FULLY parse as a float: the numerify_scan grammar plus
    # trailing spaces only (probed: 'inf', '0x10', '12abc', '5.5.5',
    # '.e5', '1e', 'e1', '.' and '  ' are all NULL; '5 ', ' +.5 ' and
    # '1E2' are fine; '1e999' overflows to +/-1).
    value, end = numerify_scan(v)
    if end == 0:
        return None
    if v[end:].strip(_WS) != "":
        return None
    if value == 0:
        return 0
    return 1 if value > 0 else -1


def _f_substr(name, args):
    x = args[0]
    y = args[1]
    if x is None or y is None or (len(args) > 2 and args[2] is None):
        return None
    if isinstance(x, bytes):
        if len(x) == 0:
            return None        # probed: substr(x'',1) is NULL
        units = x
    elif isinstance(x, str):
        units = x
    else:
        units = value_text(x)
    n = len(units)
    yi = to_int64(y)
    if yi < 0:
        idx = n + yi
    else:
        idx = yi - 1
    if len(args) > 2:
        zi = to_int64(args[2])
        if zi < 0:
            idx += zi
            zi = -zi
    else:
        zi = _MAXLEN
    start = idx if idx > 0 else 0
    end = n if zi >= n - idx else idx + zi
    if start >= end:
        return units[0:0]
    return units[start:end]


def _f_quote(name, args):
    v = args[0]
    if v is None:
        return "NULL"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, bytes):
        return "X'" + bytes(v).hex().upper() + "'"
    if isinstance(v, str):
        return "'" + v.replace("'", "''") + "'"
    r = v
    if r == math.inf:
        return "9.0e+999"
    if r == -math.inf:
        return "-9.0e+999"
    s = float_to_text(r)
    try:
        if float(s) == r:
            return s
    except ValueError:
        pass
    return _quote_fallback(r)


def _quote_fallback(r):
    """The 19-significant-digit truncation quote() falls back to when
    the 15-digit text does not round-trip: 'd.dddddde+XX' with the
    exponent at least two digits and trailing zeros stripped (but
    always one digit after the dot)."""
    with localcontext() as ctx:
        ctx.prec = 40
        d = Decimal(r)
        e = d.adjusted()
        q = d.quantize(Decimal(1).scaleb(e - 18), rounding=ROUND_DOWN)
    digits = str(abs(int(q.scaleb(18 - e))))
    digits = digits.rstrip("0") or "0"
    if len(digits) == 1:
        mant = digits + ".0"
    else:
        mant = digits[0] + "." + digits[1:]
    sign = "-" if r < 0 else ""
    exp = ("-" if e < 0 else "+") + str(abs(e)).rjust(2, "0")
    return sign + mant + "e" + exp


def _f_round(name, args):
    x = args[0]
    if x is None:
        return None
    if len(args) > 1 and args[1] is None:
        return None
    r = numerify(x)
    if isinstance(r, int):
        r = float(r)
    if r == math.inf or r == -math.inf:
        return r                # probed: round(1e400,2) is inf
    i = 0
    if len(args) > 1:
        i = to_int64(args[1])
        if i < 0:
            i = 0
        elif i > 30:
            i = 30
    if i == 0:
        # Probed: an integral value comes back unchanged (the round of
        # 4503599627370497.0 is itself); -0.0 comes back as 0.0;
        # otherwise r +/- 0.5 in double arithmetic, truncated (the
        # round of 0.49999999999999994 is 1.0 because 0.5-2^-54+0.5
        # ties to even and lands on 1.0).
        if r != 0.0 and r.is_integer():
            return r
        if r >= 0.0:
            return float(int(r + 0.5))
        return float(int(r - 0.5))
    with localcontext() as ctx:
        ctx.prec = 400
        q = Decimal(r).quantize(Decimal(1).scaleb(-i),
                                rounding=ROUND_HALF_UP)
    return float(q)


def _f_unicode(name, args):
    v = args[0]
    if v is None:
        return None
    if isinstance(v, bytes):
        if len(v) == 0:
            return None
        return ord(bytes(v).decode("utf-8", "replace")[0])
    t = value_text(v)
    if t == "":
        return None
    return ord(t[0])


def _f_unhex(name, args):
    # unhex(X) and unhex(X, Y) (both take 1 or 2 arguments; a second
    # argument that is not exactly one character of TEXT is ignored,
    # probed: unhex('4142','42') is x'4142' decoded). Any value goes
    # through its text: unhex(10) is x'10' (probed), unhex(5) is NULL
    # (odd length). A one-character separator Y that is not itself a
    # hex digit may sit between hex-digit PAIRS: the digits so far
    # must be an even count when it appears (probed: unhex('4 4',' ')
    # is NULL, unhex('41  42',' ') is x'4142', unhex('00','0') is
    # x'00' because '0' is a hex digit and digits win). Anything
    # else that is not a hex digit makes the result NULL.
    v = args[0]
    if v is None:
        return None
    sep = None
    if len(args) > 1:
        if args[1] is None:
            return None            # probed: unhex('4142',NULL) is NULL
        sep = value_text(args[1])
        if len(sep) != 1:
            sep = None             # ignored, not an error (probed)
    s = value_text(v)
    digits = []
    count = 0
    for c in s:
        if c in _HEX_DIGITS:
            digits.append(c)
            count += 1
        elif sep is not None and c == sep and count % 2 == 0:
            continue               # a separator between pairs
        else:
            return None
    if count % 2 != 0:
        return None
    return bytes.fromhex("".join(digits))


def _f_zeroblob(name, args):
    n = 0 if args[0] is None else to_int64(args[0])
    if n < 0:
        return b""
    if n > 1000000000:
        raise SQLError(_TOO_BIG)
    return b"\x00" * n


def _f_max(name, args):
    # Scalar max/min: ANY NULL makes the result NULL; on equal values
    # max keeps the FIRST argument and min keeps the LAST (probed:
    # max(1.0,1) is 1.0 but min(1.0,1) is 1; max(-0.0,0.0) is -0.0).
    for v in args:
        if v is None:
            return None
    best = args[0]
    for v in args[1:]:
        if values.compare(v, best) > 0:
            best = v
    return best


def _f_min(name, args):
    for v in args:
        if v is None:
            return None
    best = args[0]
    for v in args[1:]:
        if values.compare(v, best) <= 0:
            best = v
    return best


# The functions of task 1.3c, by lower-cased name. Each takes the
# original name (for error messages) and the EVALUATED arguments.
FUNCTIONS = {
    "char": _f_char,
    "concat": _f_concat,
    "concat_ws": _f_concat_ws,
    "format": _printf,
    "printf": _printf,
    "glob": _f_glob,
    "hex": _f_hex,
    "instr": _f_instr,
    "lower": _f_lower,
    "ltrim": _f_trim,
    "max": _f_max,
    "min": _f_min,
    "quote": _f_quote,
    "replace": _f_replace,
    "round": _f_round,
    "rtrim": _f_trim,
    "sign": _f_sign,
    "substr": _f_substr,
    "substring": _f_substr,
    "trim": _f_trim,
    "unicode": _f_unicode,
    "unhex": _f_unhex,
    "upper": _f_upper,
    "zeroblob": _f_zeroblob,
    "like": _f_like,
}

ARITY = {
    "char": (0, None),
    "concat": (1, None),
    "concat_ws": (2, None),
    "format": (0, None),
    "printf": (0, None),
    "glob": (2, 2),
    "hex": (1, 1),
    "instr": (2, 2),
    "lower": (1, 1),
    "ltrim": (1, 2),
    "max": (2, None),
    "min": (2, None),
    "quote": (1, 1),
    "replace": (3, 3),
    "round": (1, 2),
    "rtrim": (1, 2),
    "sign": (1, 1),
    "substr": (2, 3),
    "substring": (2, 3),
    "trim": (1, 2),
    "unicode": (1, 1),
    "unhex": (1, 2),
    "upper": (1, 1),
    "zeroblob": (1, 1),
    "like": (2, 3),
}