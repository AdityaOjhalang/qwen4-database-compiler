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

`get`/`scan` descend from the root (O(height) pages); scans are lazy and
bounded by lo/hi; reverse scans start from the rightmost leaf.

## Splits, merges, borrows, give-backs

Split: `_split_index` balances the two sides by used bytes (each side must
fit on a page). Leaf split: the right page is linked in, the separator is a
copy of the right page's first key (own chain via `_dup_sep`). Internal
split: the middle entry is consumed - its key becomes the separator, its
child the right page's child0. Root split: two fresh pages, the root page is
rewritten as an internal page pointing at them.

Delete cascades (`_fixup`) from the leaf up: a page below half full merges
with a sibling if the merged page fits AND the merged page still satisfies
the fill rule (otherwise the merge only makes things worse and is refused);
else it borrows entries (each move must leave the sibling acceptable);
else - when the sibling is too small to spare anything and too full to
merge with - the page GIVES its own boundary entries back to the sibling
until it holds at most K_FILL entries. Merges/borrows rotate the parent
separator through `_dup_sep`; a rotation can overflow the parent, which is
split and pushed up (`_finish_parent`/`_push_up`). A repair that leaves a
sibling unacceptable hands the shared ancestor path to a nested `_fixup`,
which takes over the rest of the cascade (its merges may free pages on the
old descent path). Ancestors can be restructured mid-cascade, so before
using a descent-path link the parent-child relationship is verified and
re-searched (`_path_to`) on a miss.

Fill rule (check + repair): a non-root page is acceptable when
`used >= half OR count <= K_FILL OR used >= usable//4`, with
K_FILL = usable//64 + 1. The count exemption must scale with the page:
atomic variable-size entries make an exact 50% guarantee impossible, and
even "quarter full or at most 2 entries" has reachable states no repair
can fix - with 8-byte minimum entries, 2K+1 tiny entries totalling below a
quarter cannot be split into two pages that each hold <= 2 entries, and
adjacent pages are all a repair may move between. With K_FILL entries the
bound flips: a violating page holds >= K_FILL+1 entries, i.e. >= usable/8+16
bytes, so merging with any sibling of K_FILL+1+ entries reaches a quarter,
and a smaller sibling can always be drained by borrow/give while staying
acceptable. A non-root page with zero entries always merges into a sibling
(empty non-root pages fail check()); a single-child chain collapses at the
root, which is exempt.

Crash durability (WAL) and the query planner are later layers; this file
will be extended by them.