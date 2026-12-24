# NOTES: minidb design (layers 1-3)

## Pager file format (`minidb/pager.py`)

The file is a sequence of fixed-size pages (512..65536, power of two). Page 0
starts with a 36-byte header block: magic `MINIDB\0\1` (8 B), page_size,
page_count, free_head, free_count, area_crc, ckpt_seq (u32 each) and a CRC32
over the bytes before it. magic and page_size never change, so a torn header
write can not corrupt them; the CRC catches every other torn or mixed field.
Pages 1..page_count-1 are user pages. All disk access goes through the vfs
object; an LRU cache of at most `cache_pages` page images is the only place
page contents live.

Freed pages stay in the file and go on a free list, reused before the file
grows. The list lives in memory as a LIFO stack of page numbers (free and
allocate are O(1), double-free detected in O(1)); a checkpoint persists it
as u32 arrays spread over the free pages themselves (first free page in the
header, bytes 0..4 of each area page = next area page, the rest = numbers).
Opening reads and verifies the whole base list (range, duplicates, count,
loops); a broken list raises DatabaseError and never hangs. `allocate()`
zero-fills the page in the log, so it reads as zeros from the moment it is
handed out.

## Write-ahead log and transactions (`minidb/wal.py`)

Every change runs in a transaction; the log file `<path>-wal` is the only
place uncommitted (and not-yet-checkpointed) state lives. Between
checkpoints the main file is not changed at all. The database is the
main file and the log - no sidecar file holds data.

Log format: a sequence of records, each a 12-byte header (type u32,
payload length u32, CRC32 over header+payload) plus the payload.
- PAGE: u32 page number + the page image. A page appears at most once per
  transaction - a later change updates the record IN PLACE (header CRC
  refreshed), so repeated writes never grow the log.
- META: u32 page_count + u32 n_ops + n_ops x (u32 page, u32 kind) with
  kind = free / alloc-pop / alloc-grow: the free-list delta of the
  transaction, in order. Only the operations of THIS transaction are
  logged, never the whole list, so a small transaction stays cheap even
  with 50,000 free pages in the file. Then u32 n_img + n_img x
  (u32 page, u32 image CRC32): the CRC of the image every page of the
  transaction was logged with. At its COMMIT the scan checks that the
  newest PAGE record of every page holds exactly the image the META
  names (a page may be logged twice - freed and reallocated again in
  the same transaction - then the newest record counts). Bytes that
  merely parse as records - an older version of a page, a piece glued
  from another generation - fail this check and the transaction counts
  as damaged. The pairs cost 8 bytes per logged page, so a small
  transaction stays small.
- COMMIT: u32 sequence number. Ends a transaction.
- FREE: u32 page_count + u32 n + n x u32 page numbers - the whole LIFO
  free stack. A checkpoint appends one at its start (step [0] below) and
  syncs it BEFORE it touches the main file; it is the base the log's
  transactions replay onto when a crash tore the main file. It is cut
  away when the checkpoint finishes, so between checkpoints the log
  holds transactions only and a small commit stays small. It is never a
  transaction.

Pager: a change without `begin()` starts an implicit transaction (older
tests keep working); `commit()` ends it, too; `close()` commits an
implicit and rolls back an explicit transaction. A dirty page is logged
where it is: cache eviction spills it into its log record, `commit()`
flushes the rest, then writes META + COMMIT and syncs the log - unless
an automatic checkpoint is due, whose step [0] syncs the log anyway (so
a commit costs one sync, or three with a checkpoint: [0], the main sync,
the cut sync). A transaction may be far bigger than the cache; only a
page-number -> log-position index lives in memory. `rollback()` cuts the
log back to its savepoint and undoes the free-list operations in memory
(newest first), so trees that existed before `begin()` keep working.
Reads go cache -> this transaction's record -> newest committed record
-> main file.

Checkpoint (`checkpoint()`, automatically after a commit when the log
holds at least `wal_autocheckpoint` pages - 0 = never - and at
`close()`), in this order:
- [0] read the base (page count + the whole free stack) from the main
  file - unchanged since the last checkpoint, so its header and
  free-list area hold exactly the base the log's transactions depend on
  (after a lenient recovery the base is the FREECOPY record recovery
  used) - append it as a FREE record and sync the log;
- [1] copy every logged page into the main file, extend it to the
  committed page count, rewrite the free-list area (with its CRC) and
  the header (with area_crc, ckpt_seq = the next commit sequence, and
  the block CRC), and sync the main file;
- [3] cut the log to zero and sync the log. The sync matters: the next
  transaction appends at offset 0, and a cut a crash lost would leave
  old records behind that new bytes could glue onto.
This is what keeps the log from growing for ever with many small
transactions.

Opening replays the log: a transaction is applied only when its COMMIT
record is intact; an incomplete transaction (records without a COMMIT) or
any damaged tail (bad CRC, short read, impossible length) ends the
replay and is cut away, so recovery never hangs and never trusts a torn
record. The free-list ops replay onto the base list with a running page
count (growths are consecutive from there), which re-verifies every
operation. A commit whose sequence is below the threshold is already in
the main file and is cut away without being replayed.

## Crash safety (task 1.2b, reworked for the two-file rule)

Power-loss model: every write or truncate since the last sync of that
file may be lost, kept, kept in part (torn) and in any order - during
commit, checkpoint, close, recovery, anywhere. After a crash, opening
gives exactly the state after the last completed commit (or, for a crash
inside commit(), before or after that one - never a mix).

The base state (page count + free list) lives in the main file's header
and free-list area, rewritten at every checkpoint. A crash mid-checkpoint
can tear them write by write - and a valid, NEW header block does not
prove the pages are in the file either (every write may be kept or lost
on its own). So the log carries its own base: step [0] syncs a FREE
record with the whole free stack before the main file is touched. While
that record is in the log, the main file's metadata is never trusted.

Opening decides by what the log scan found:
- a FREE record in the trusted part of the log (lenient): the base is
  that record; every complete commit of the log is replayed onto it
  (threshold 0). The log is kept (only the untrusted tail after the last
  needed record is cut), because it holds the only copy of the base
  until the next checkpoint repairs the main file - that checkpoint
  copies the logged pages, rewrites area and header, and cuts the log.
- no FREE record (strict): the main file was not torn by an unfinished
  checkpoint ([1] only runs after [0] synced, and the FREE record only
  leaves the log at [3], after the main sync), so the main file is the
  base. Its header block CRC, the area CRC over the free-list pages and
  the file size matching page_count must verify; with an empty log
  anything else raises DatabaseError (a cleanly closed file has no log
  content, so a damaged main file is real damage, not a crash). The
  header's ckpt_seq is the replay threshold: commits below it are
  already in the main file and are cut away without being replayed.
  Pages the log does not carry are read from the main file; a live page
  the file does not reach and the log does not hold raises
  DatabaseError.

Why every crash window is safe:
- mid-commit: the COMMIT record is the commit point. Torn or lost
  records mean the transaction is incomplete and is cut away; in-place
  page updates only ever touch records of the CURRENT transaction, so a
  torn update can at worst invalidate uncommitted data - and a LOST
  update cannot commit an intermediate version either: the META image
  CRCs reject the record (see below).
- mid-checkpoint before the main sync ([0] and [1]): the main file may
  be torn or stale, but the log still holds every transaction and -
  because [0] synced it before the main file was touched - the FREE
  record with the base they replay onto. A FREE record lost or torn in
  [0] itself means [1] never ran, so the main file is untouched and the
  strict base is sound.
- mid-checkpoint after the main sync ([3]): the main file is whole; the
  log may still hold the checkpointed transactions, and the header's
  ckpt_seq says so - recovery skips them instead of replaying them
  twice. The cut is synced before the next append; a lost cut before
  the sync is idempotent (the next open cuts again).
- mid-recovery: the recovery cut is synced before the session appends,
  and it is idempotent - a lost cut just means the next open cuts
  again; the damaged tail was never trusted. In lenient mode the log
  is not cut past the FREE record.

Why old and new log bytes can never mix (the bug this rework fixed):
about 1 in 5000 random crash runs used to end unopenable ("damaged
database: the file header and the free list are unusable ..."). The
disk history: an earlier crash had left the tail of an unfinished
transaction in the log; the next open cut the log to the end of the
last commit WITHOUT a sync yet, appended a new transaction over the
same offsets and died before the checkpoint's [0] sync. The lost cut
left the OLD tail bytes in the real file, and the crash kept, lost and
tore the new writes independently - old bytes were still behind or
between the new ones. Intact OLD records (their CRCs are still valid)
glued onto the new bytes could parse as a transaction that never
existed: it committed the old transaction's free-list ops onto the new
transaction's pages (wrong data, no error), or it failed the semantic
checks and the open died with the misleading "damaged database" error.
The same mixing inside ONE session commits an intermediate page
version: the record's original append kept, its in-place update lost,
the COMMIT kept - a state that is neither the one before nor the one
after the commit.

Two rules make both impossible:
- the recovery cut (strict and lenient alike) is SYNCED before the
  session appends anything. A synced truncate is never lost by power
  loss, so at every moment of a session the real log file ends exactly
  at the last synced image of that file - and every synced log image
  is a prefix of records the scan trusts (complete transactions, plus
  at most one FREE record in its legal place: commit syncs only after
  its COMMIT, [0] syncs the FREE record, [3] and the recovery cut sync
  after truncating). Every unsynced operation of a session - appends,
  in-place updates, the rollback truncate - acts at offsets at or
  beyond that image (a transaction's first record is appended at or
  after the savepoint, and no sync runs inside a transaction). So a
  crash can only lose, shorten or tear THIS session's records: old
  bytes cannot sit behind or between them, and no record of one
  generation can complete a transaction of another. (The rollback
  truncate needs no sync of its own for the same reason: at every
  begin() the real log file ends exactly at the savepoint, so the
  truncate is a no-op on the real file - the rolled-back records were
  never synced and die with the session.)
- a transaction verifies against its META: at the COMMIT the scan
  checks that the newest PAGE record of every page holds exactly the
  image the META names, and that page records only exist together with
  their META. A lost in-place update leaves the older version in the
  record, glued bytes hold another generation's image - both fail the
  check, the transaction counts as damaged, the scan stops there and
  the open gives the state before it.

So after any crash the open finds: the trusted prefix of complete,
self-verifying transactions, then - at most - records of the session
that died, which can only be whole (a completed commit: allowed
"after") or incomplete/torn (cut away: allowed "before"). Never a
mix, never a bogus commit.

Locking: `Pager.__init__` takes the exclusive vfs lock on the database
file (sidecar `<path>.minidb.lock`, released when the owner closes or
dies; the lock file holds no data); a second open in this process or
another raises `DatabaseLocked` (a `DatabaseError`).

Bug fixed in the earlier layer: `close()` used to cut the log to zero
even when committing or checkpointing had just failed, which could
destroy committed transactions. It now only cuts the log after a clean
finish; on failure the log is left alone for the next open to replay.

## B+tree file format (`minidb/btree.py`)

Keys and values are bytes, sorted by byte order. Values live only in
leaves; leaves are linked (nxt/prev) for scans. Every page: a 12-byte header
(type, count, then next/prev for leaves or child0 for internal pages), then
entries packed from offset 12. Internal convention: header.child0 = C_0,
entry i = (K_i, C_{i+1}); C_0 covers (-inf, K_0), C_i covers [K_{i-1}, K_i).
Descent: the first separator K_i > key goes to child i.

Keys/values from 0 to 1,000,000 bytes work on every page size: an inline
entry is bounded by usable//2 (so a two-way split always exists); anything
longer is stored as an overflow chain of pages (4-byte next pointer + data).
The page keeps a 16-byte prefix plus the chain pointer, and overflow keys
are ordered by their FULL content: when the prefixes do not decide, chains
are read and compared. A separator pushed up to a parent never shares its
overflow chain with the page that keeps the entry (`_dup_sep` copies it);
internal splits may reuse a consumed entry's chain.

The root page number never changes: when the root splits, the tree grows a
new level *below* it. Page accounting: tree pages + free pages + header =
page_count at all times; deleting everything leaves one empty root.

`get`/`scan` descend from the root (O(height) pages, binary search at each
internal page); scans are lazy and bounded by lo/hi; reverse scans start
from the rightmost leaf.

## Splits

Split: `_split_index` balances the two sides by used bytes (each side must
fit on a page). Leaf split: the right page is linked in, the separator is a
copy of the right page's first key (own chain via `_dup_sep`). Internal
split: the middle entry is consumed - its key becomes the separator, its
child the right page's child0. Root split: two fresh pages, the root page is
rewritten as an internal page pointing at them.

A split shrinks the page it splits, so a neighbour that was compliant
against the bigger page may now be able to absorb it (and a half itself
may be below the quarter). `put` therefore records every non-root split
(`_op_splits`, deepest first - the recursion records them as it unwinds)
and repairs them after the structural insert is complete: shallowest
first, so a repair (which touches its own level and above) never frees a
half recorded deeper down. `_repair_split` finds the halves' parent by
descending to the left half's first key (a fresh descent, so an earlier
repair that re-parented pages is handled), runs the level repair for both
halves (page + its siblings, and the cascade above when a merge consumed
a parent entry), and skips the right half when the left half's repair
absorbed it - the survivor was validated by the merge loops, and the
absorbed merge already raised the cascade flag. The root split needs no
repair: its two fresh halves are siblings whose sizes sum to more than a
page, so neither can absorb the other.

## Delete/put repair (merge-only)

`delete`, and a `put` replacement that shrinks its page, run `_fixup`: it
cascades from the leaf up to (but not through) the root. A shrinking
replacement repairs even while the page stays acceptable: a smaller page
can make a below-quarter neighbour newly absorbable (its exemption was
only against the bigger page). At every level `_repair_page` does two
things: (1) it repairs the descent-path page - while the page is empty or
below the fill rule, it merges the page into a sibling that can absorb its
whole content; an empty internal page that no sibling can absorb borrows
ONE separator entry from a sibling (`_borrow_one`: the bytes only rotate
between the three pages, the fit of every page is unchanged, and the leaf
depth is untouched - bypassing the page instead would lift its child one
level up and break the uniform leaf depth); the borrow then re-repairs the
sibling, whose own other neighbour may now be absorbable into it. (2) it
merges the page's direct siblings that now violate the rule because the
page shrank (the delete target, a merge at the level below consumed one of
their separators, or a junction merge under them).

An internal merge re-parents the freed page's children under the
survivor: the survivor's last old child and the freed page's child0 form
ONE new sibling pair (the junction, at the level below). `_repair_junction`
repairs it at once, depth-first: if the pair fits and one side is below
the quarter, the left page absorbs the right one (a leaf pair drops the
separator, an internal pair moves it down - the same arithmetic as
check()). The merge shrinks the junction's parent (its loops re-check it)
and the survivor gained a new right neighbour (it gets the loops at its
own level; an internal survivor re-parents again, which is the same
junction problem one level down).

A merge consumes one entry of the parent page; it never splits an ancestor
and never renumbers a page, so every descent-path link stays valid all the
way up - the cascade never searches the tree for a page. If the parent
itself then violates the rule, the cascade continues upward; when the root
ends up with a single child it collapses into the root page (the root page
number never changes).

Why the loops terminate and stay correct: merging a violating page into a
sibling that can absorb it always fits; the survivor can itself end up
below the quarter (atomic variable-size entries), so the repair merges it
again - every merge frees a page, and every worklist entry exists only
because a merge happened, so the whole repair terminates. Merging an empty
page, or a sibling that violates only because its sibling shrank, always
leaves an acceptable survivor: the merged page only grows, and every other
sibling of it could not fit with one of the parts before the merge.

## Fill rule (check + repair)

A non-root page is acceptable when it is at least a quarter full
(`used >= usable//4`), OR no direct sibling (same parent) could hold its
whole content: the sibling's used bytes plus, for an internal page, the
separator entry a merge moves down, at most one page. A page below the
quarter whose content WOULD fit into a sibling is a violation: check()
raises, and put and delete never leave one behind. An empty non-root page
always violates (an empty internal page merges or borrows, an empty leaf
merges into a sibling, a single empty leaf under the root collapses into
it).

The sibling escape hatch is what makes the rule maintainable: atomic
variable-size entries mean a tiny page cannot always be split or drained
into two acceptable halves, but a page NO sibling can absorb is allowed to
stay small. And a violating page always HAS an absorbing sibling, so the
merge repair always fits. check() applies the same arithmetic as the
repair, separator entry included.

## Read budget

get/put/delete descend with binary search (a linear scan would compare
against every separator, and comparing two overflow keys reads whole
chains). Every operation memoizes the parsed pages and the overflow-chain
contents it read (operation-scoped dicts, dropped when the operation ends):
the memo holds no more pages than the operation itself read and is not a
cache around the pager's limit - without it, a chain longer than the cache
(e.g. a 5000-byte value on 512-byte pages) would be re-read from disk on
every comparison. One put or delete therefore reads about the tree height
plus the direct neighbours on each level plus the overflow pages it
compares against - well under 100 pages in the tests, with a cache of 8.

## SQL front end: tokenizer and parser (`minidb/tokenizer.py`, `minidb/parser.py`)

The tokenizer turns text into tokens (name/quoted-name/int/float/string/
blob/param/punct/eof) with offsets; keywords are not recognised there -
every bare word is a name token and the parser matches them
case-insensitively, so quoted names are never keywords. It follows the
SQLite 3.49 tokenizer: underscores inside numbers, `1.` and `.5` and
`1e-3` reals, hex literals (read as a signed 64-bit integer, so
`0xFFFFFFFFFFFFFFFF` is -1; a value that needs more than 64 bits is a
"hex literal too big" error, as in SQLite), `''` string escaping (which
makes `'''x'''`
fall out as `'x'` with no special case), blob `x'00ff'` (odd or
non-hex digits are one bad token, as in SQLite), `?`/`?N`/`:n`/`@n`/`$n`
parameters, `--` and `/* */` comments (an unterminated block comment runs
to the end, as SQLite does), and the same "unrecognized token" error
spans. Every bad text raises `minidb.SQLError` (a DatabaseError) carrying
the offset and the word; `parse`/`to_sql`/`tokenize` convert anything
else (including RecursionError) to SQLError, so no other exception type
escapes for any text.

The parser is precedence climbing over the SQLite 3.49 operator table
(highest first): unary `~ + -` and postfix COLLATE; `||`; `* / %`; `+ -`;
`& | << >>`; `< <= > >=`; then the equality level `= == != <> IS [NOT]
[DISTINCT FROM] BETWEEN IN LIKE GLOB ISNULL NOTNULL [NOT NULL]`; then
prefix NOT; AND; OR. The grammar's odd corners are matched to what
SQLite does, probed against sqlite3: LIKE's pattern is read at the
relational level but BETWEEN's low bound at the equality level and its
high bound at the relational level; `LIMIT a, b` reads offset=a, limit=b.
Binary chains are read by a loop, so 2,000-term `+`/AND chains cost no
stack (the module raises the recursion limit - pure-Python frames use no
C stack in 3.11+ - and to_sql renders trees a few thousand deep).

The tree keeps, per result item, the original text of the expression (the
column name when there is no AS), the alias and whether it was quoted,
and the statement keeps DISTINCT/ALL, WHERE and both LIMIT forms.
Exactness rules for `to_sql`: a decimal integer literal keeps its exact
value (any size - SQLite itself decides real vs integer at run time, so
`9223372036854775808` stays a real and `- 9223372036854775808` an
integer), while a hex literal is already signed 64-bit and renders as
that decimal (so `0xFFFFFFFFFFFFFFFF` renders `-1`); a real is rendered
by Python's shortest round-trip repr (its
original text, when the value has no SQL spelling, e.g. infinity from
`1e400`); blobs as even lowercase hex; strings re-escaped with `''`;
quoted names re-quoted only when needed. A unary minus folds into a hex
literal, and SQLite refuses `-0x8000000000000000` (negating INT64_MIN
overflows), so the parser refuses it too. `to_sql` is built from the tree
only, and every operator comes out in parentheses, so running its text
in SQLite gives the same value and type as the original - the test suite
checks that on 2,000 random bare expressions (fixed seed) with no extra
parentheses, comparing with `x IS y`, which compares value and type, and
on ~4,000 random, mutated and junk texts whose acceptance and result are
compared against sqlite3.

Crash durability (WAL) and the query planner are later layers; this file
will be extended by them.

## Values, expressions and the database (`minidb/values.py`, `minidb/expr.py`, `minidb/database.py`)

Task 1.3b: `SELECT` without tables gives exactly what SQLite 3.49 gives.
Everything below was probed against the sqlite3 module of this Python
(SQLite 3.49.1) - hundreds of targeted probes plus the differential suite
in tests/test_expr.py (2,500 random expressions, 1,200 random statements,
600 random param bindings, fixed seeds; values compared by type and repr).

`values.py` holds the storage classes and their conversions: the
numerify grammar (leading `\t\n\v\f\r ` only, one sign, digits; a dot or
a real exponent makes it a REAL, trailing garbage does not), `float_to_text`
('%.15g' with the '.0' rule, 'Inf', '0.0' for zero), the comparison type
order (numbers < text < blob), the three collations (BINARY, ASCII-only
NOCASE, RTRIM of spaces only) and `truth3`. The int64 conversion of text
and blob (`prefix_int`) is NOT numerify: the first non-digit stops it
('1e3' & 1 is 1, ~'1e3' is -2, '1e3' % 2 is 1.0), while a REAL truncates
toward zero and saturates (1e19 & 1 is 1, so past INT64_MAX a real becomes
INT64_MAX). `%` takes that conversion for its value but keeps the
numerified types for its result: INTEGER only when both sides numerify to
integers, else REAL.

`expr.py` evaluates the tree lazily exactly where SQLite is: AND skips
its right side on a false left but ALWAYS reads it on a NULL left; OR
always reads both; IN stops at the first match; CASE/iif/ifnull/coalesce
evaluate only the taken branch; nullif evaluates both; BETWEEN evaluates
all three. The one compile-time exception: an AND with the literal
integer 0 on either side (reached through nested ANDs) folds to 0 without
reading anything - `nosuchcol AND 0` gives 0, while `0 OR nosuchcol`,
`FALSE AND nosuchcol` or `? AND nosuchcol` (a bound 0) are errors.

SQLite also checks the whole statement when it prepares it, before any
row runs: every function name and argument count (typeof/abs/length take
one, ifnull/nullif two, coalesce/iif two or more), and every column
reference - in every CASE branch and iif argument, even untaken ones
(`CASE WHEN 0 THEN nullif() ELSE 1 END` is the argument-count error).
`validate_statement` makes those checks; the run-time laziness still
decides which errors a run raises (the overflow of abs(INT64_MIN) in an
untaken branch never happens). iif's probed extra-argument rule: the true
branch is the 2nd argument, the false branch is the 3rd with three
arguments and the 4th with four or more, and iif(0,2) is NULL.

Quoted names carry the double-quoted-string misfeature: a single
double-quoted name that resolves to no table or column is the text inside
the quotes (`SELECT "A"` is 'A', `""` is ''), while [x], `x` and every
multi-part name still error. The parser therefore records the quoting
character of each part (`ColumnRef.quotes`, a parallel list - the (text,
quoted) pairs are unchanged); with no tables in this layer, every
single-part double-quoted name takes the misfeature. With the bare
TRUE/FALSE keyword on the RIGHT of an IS form, the comparison is between
truth values (256 IS NOT DISTINCT FROM TRUE is 1, 0 ... TRUE is 0, '1' ...
TRUE is 1) - only the keyword itself and only on the right; BETWEEN and
IN compare values even with TRUE inside.

CAST results carry their type-name affinity into comparisons (a numeric
affinity converts whole-number text on the other side, a TEXT affinity
converts numbers to text, numeric beats text; IN takes the affinity of
the operand only, and a multi-item IN ignores the items' collations
entirely while a single-item list applies them). Collation names are
validated where a comparison uses them, so `1 COLLATE bogus` alone is
fine but `1 COLLATE bogus = 1` is an error.

A shift clamps its count to 63 after a negative count swaps the
direction (probed): `-1 << 64` is 0 but `-1 >> 64` is -1 - a right
shift keeps the sign, becoming an arithmetic `>> 63` - and `-7 >> 100`
is -1, `5 << -64` is 0. A CAST to a NUMERIC affinity promotes a
numerified REAL to INTEGER only while its whole value stays in
`[-2^51, 2^51)` (probed): `CAST('1e2' AS NUMERIC)` and `CAST('3.0' AS
NUMERIC)` are integers, but `CAST('1e16' AS NUMERIC)`,
`CAST('2251799813685248.0' AS NUMERIC)` (2^51) and `CAST('1e400' AS
NUMERIC)` (inf) stay REAL, and a REAL input never promotes
(`CAST(3.0 AS NUMERIC)` is 3.0). The promotion is the CAST's alone -
`'3.0' + 0` stays 3.0. A CAST to REAL gives a leading '-' its zero the
negative sign (the sign applies even with no digits after it):
`CAST('-0' AS REAL)`, `CAST('-' AS REAL)` and `CAST(x'2D' AS REAL)` are
-0.0, while `CAST('+0' AS REAL)` is 0.0.

`database.py` runs the statement: prepare checks, then parameter binding
(a sequence binds `?`/`?N`, a dict the named forms; a wrong count, a
mixed style or an unbindable value is an SQLError - Python's sqlite3
binds a sequence to named params with a DeprecationWarning, minidb does
not), then WHERE, result items, LIMIT and OFFSET. Result items and
LIMIT/OFFSET are evaluated even when WHERE filters the row; OFFSET is
only read when LIMIT is not 0 (`LIMIT 0 OFFSET 'abc'` gives no rows and
no error). A LIMIT/OFFSET value must be an exact integer (a whole REAL
in range passes, whole-number text passes, '12abc' is a datatype
mismatch). `Result.rowcount` is the number of rows returned (Python's
sqlite3 reports -1 for SELECT, but a Result here is a finished snapshot).
`Database.close()` just marks the database closed - this layer holds no
files. LIKE, GLOB and every function outside the seven of this task
(including count) are SQLError until the later function task; the module
raises the recursion limit as the parser does, and 2,000-term `+`/AND
chains and 100 nested parentheses evaluate (SQLite itself refuses trees
deeper than 1000, so the differential tests stay at or below that).

One deliberate deviation: SQLite's own literal parser (sqlite3AtoF) is
not correctly rounded - 71 of 600 scanned random decimal literals with
exponents in [-330, 308] came out 1 ULP off Python's float() (smallest
|exponent| among them: 109; '1e-300' parses to 9.999999999999999e-301
in SQLite). minidb converts decimal literals with Python's correctly-
rounded float() and does not replicate the bug; the differential float
pool avoids literals where SQLite's parser deviates (1e-310 in place of
1e-300 - every other pool literal was checked to match). An earlier-layer fix in this task: the
parser's result-item source text now runs to the token that ENDS the
item (right-trimmed), so `SELECT 1 -- end` names its column "1 -- end"
as SQLite does (test_parser.py updated).