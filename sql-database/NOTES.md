# NOTES: minidb design (layers 1-3)

## Pager file format (`minidb/pager.py`)

The file is a sequence of fixed-size pages (512..65536, power of two). Page 0
is the header: magic `MINIDB\0\1` (8 B), page_size, page_count, free_head,
free_count (u32 each). Pages 1..page_count-1 are user pages. All disk access
goes through the vfs object; an LRU cache of at most `cache_pages` page
images is the only place page contents live.

Freed pages stay in the file and go on a free list, reused before the file
grows. The list lives in memory as a LIFO stack of page numbers (free and
allocate are O(1), double-free detected in O(1)); `close()` persists it as
u32 arrays spread over the free pages themselves (first free page in the
header, bytes 0..4 of each area page = next area page, the rest = numbers).
Opening reads and verifies the whole list (range, duplicates, count, loops);
a broken list raises DatabaseError and never hangs. `allocate()` zero-fills
the page in the file, so short reads cannot happen before close().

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
against the bigger page may now be able to absorb it. When a split's
separator is inserted into the parent, `_repair_child_split` re-checks both
halves with the level repair below (their outer siblings and the halves
themselves). Redistributing children between the halves of a further split
cannot create new sibling pairs (all of them were siblings before), so a
split of the parent needs no repair of its own.

## Delete/put repair (merge-only)

`_fixup` cascades from the leaf up to (but not through) the root. At every
level it does two things: (1) it repairs the descent-path page - while the
page is empty or below the fill rule, it merges the page into a sibling
that can absorb its whole content; an empty internal page that no sibling
can absorb borrows ONE separator entry from a sibling (`_borrow_one`: the
bytes only rotate between the three pages, the fit of every page is
unchanged, the sibling was nearly full and stays acceptable, and the leaf
depth is untouched - bypassing the page instead would lift its child one
level up and break the uniform leaf depth); (2) it merges the page's direct
siblings that now violate the rule because the page shrank (the delete
target, or a merge at the level below consumed one of their separators).

A merge consumes one entry of the parent page; it never splits an ancestor
and never renumbers a page, so every descent-path link stays valid all the
way up - the cascade never searches the tree for a page. If the parent
itself then violates the rule, the cascade continues upward; when the root
ends up with a single child it collapses into the root page (the root page
number never changes).

Why the loops terminate and stay correct: merging a violating page into a
sibling that can absorb it always fits; the survivor can itself end up
below the quarter (atomic variable-size entries), so the repair merges it
again - every merge frees a page. Merging an empty page, or a sibling that
violates only because its sibling shrank, always leaves an acceptable
survivor: the merged page only grows, and every other sibling of it could
not fit with one of the parts before the merge.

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

Crash durability (WAL) and the query planner are later layers; this file
will be extended by them.