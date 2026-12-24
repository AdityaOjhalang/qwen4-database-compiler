"""Layer 3: a real B+tree. Keys and values are `bytes`, sorted by byte order.

Design summary (full details in NOTES.md):
- Values live only in leaves; leaves are linked (next/prev) for scans.
- Internal pages hold separator keys + child page numbers.
- Internal page convention: header.child0 = C_0, entry i = (K_i, C_{i+1}).
  Child C_0 covers (-inf, K_0); child C_i (i >= 1) covers [K_{i-1}, K_i).
  Descent: first i with key < K_i goes to child i.
- Keys/values of any length (0..1_000_000) work on every page size: entries
  whose key or value is longer than the inline limit are stored as an
  overflow chain of pages. The page keeps a 16-byte prefix plus the chain
  pointer; overflow keys are ordered by their FULL content (when the prefix
  does not decide, the chains are read and compared).
- The root page number never changes: when the root splits, the tree grows a
  new level *below* the root page (the root page is rewritten as an internal
  page pointing at two fresh pages).
- Minimum fill: a non-root page is acceptable when it is at least a quarter
  full OR no direct sibling could hold its whole content. put/delete repair
  a violating page by merging it into a sibling that can absorb it; the
  repair is merge-only, so it never invalidates the descent path and never
  searches the tree. A get/put/delete reads about as many pages as the tree
  is high plus its direct neighbours and the overflow pages it compares
  against (see NOTES.md).
- Page accounting: pages of all trees + free pages + header == page_count.
"""

import struct

from . import DatabaseError

# ---------------------------------------------------------------- page header
# 12 bytes: type(1) spare(1) count(2), then next(4)/prev(4) for leaves,
# child0(4) for internal pages. Entries follow, packed from offset 12.
HDR_SIZE = 12
OFF_TYPE = 0
OFF_COUNT = 2
OFF_NEXT = 4
OFF_PREV = 8
OFF_CHILD0 = 8  # internal pages only

TYPE_LEAF = 0
TYPE_INTERNAL = 1

FLAG_OVERFLOW = 0x80000000  # high bit of a length field: data is on a chain
PREFIX_BYTES = 16           # bytes of an overflow key kept inline

# Minimum-fill rule verified by check(): a non-root page is acceptable when
# it is at least a quarter full, OR no direct sibling (same parent) could
# hold its whole content. A page below a quarter full whose content WOULD
# fit into a sibling (the sibling's used bytes plus, for an internal page,
# the separator entry a merge moves down, at most one page) is a violation:
# put and delete repair it by merging the page into such a sibling. Atomic
# variable-size entries make an exact 50% guarantee impossible, and the
# sibling escape hatch is what keeps the rule repairable: a page no sibling
# can absorb is allowed to stay small (see NOTES.md).
QUARTER_DIV = 4


def _u16(b, off):
    return int.from_bytes(b[off:off + 2], "little")


def _u32(b, off):
    return int.from_bytes(b[off:off + 4], "little")


def _p32(v):
    return int.to_bytes(v, 4, "little")


# hot-path helpers: one C-level call each, no slicing, no int.from_bytes
_U32 = struct.Struct("<I").unpack_from
_U32P = struct.Struct("<I").pack_into


class _Page:
    __slots__ = ("type", "count", "nxt", "prev", "child0", "entries", "used")

    def __init__(self, ptype, entries, nxt=0, prev=0, child0=0):
        self.type = ptype
        self.count = len(entries)
        if ptype == TYPE_LEAF:
            self.nxt = nxt
            self.prev = prev
        else:
            self.child0 = child0
        self.entries = entries
        self.used = 0


class BTree:
    def __init__(self, pager, root):
        if not isinstance(root, int) or isinstance(root, bool) or root < 1:
            raise DatabaseError("root must be a page number >= 1")
        self._pager = pager
        self._root = root
        self._usable = pager.page_size - HDR_SIZE
        # An inline entry may be at most usable//2 bytes. That bound makes a
        # valid two-way split (both sides <= usable) always exist: prefix
        # sums then always have a step inside the window [total-usable,
        # usable]. Bigger keys/values go to overflow chains.
        budget = self._usable // 2 - 8
        kmax = budget // 2                        # max inline key length
        self._kmax = kmax
        self._vmax = budget - kmax                 # max inline value length
        # minimum-fill rule: a non-root page below this many used bytes is
        # a violation when a direct sibling could hold its whole content
        # (see QUARTER_DIV above)
        self._quarter = self._usable // QUARTER_DIV
        # operation memo: set by get/put/delete for the duration of one
        # operation (see _begin_op); None outside operations
        self._memo_pages = None    # page_no -> parsed _Page
        self._memo_chains = None   # chain head page -> full bytes
        # put only: (left_no, right_no) of every split of this operation,
        # in bubbling order (deepest split first); repaired after the
        # tree structure is complete (see put)
        self._op_splits = None

    # ------------------------------------------------------------- creation
    @property
    def root(self):
        return self._root

    @classmethod
    def create(cls, pager):
        """Create a new empty tree. The root page is fresh; its page number
        never changes for the life of the tree."""
        root = pager.allocate()
        t = cls(pager, root)
        t._write(t._root, _Page(TYPE_LEAF, []))
        return t

    @staticmethod
    def _check_bytes(v, what):
        if not isinstance(v, (bytes, bytearray, memoryview)):
            raise DatabaseError("%s must be bytes, got %s" % (what, type(v).__name__))
        return bytes(v)

    # ------------------------------------------------------ operation memo
    def _begin_op(self):
        """Start an operation that reads a bounded number of pages. The
        memo caches the parsed pages and the overflow-chain contents this
        one operation reads, so a cascade never reads the same page twice
        from the pager (whose cache may hold far fewer pages than the
        operation touches). The memo dies with the operation: it holds no
        more pages than the operation itself read, and it is not a cache
        around the pager's limit."""
        self._memo_pages = {}
        self._memo_chains = {}

    def _end_op(self):
        self._memo_pages = None
        self._memo_chains = None

    def _pop_memo(self, *pnos):
        mp = self._memo_pages
        if mp is not None:
            for p in pnos:
                mp.pop(p, None)

    # ---------------------------------------------------------- page (de)code
    def _entry_size(self, ptype, e):
        kenc, rest = e
        klen, prefix, chain, inline = kenc
        s = 4 + (klen if inline is not None else 2 + len(prefix) + 4)
        if ptype == TYPE_LEAF:
            vlen, vchain, vinline = rest
            s += 4 + (vlen if vinline is not None else 4)
        else:
            s += 4  # child page number
        return s

    def _serialize(self, page):
        buf = bytearray(self._pager.page_size)
        buf[OFF_TYPE] = page.type
        buf[OFF_COUNT:OFF_COUNT + 2] = int.to_bytes(page.count, 2, "little")
        pack = _U32P
        if page.type == TYPE_LEAF:
            pack(buf, OFF_NEXT, page.nxt)
            pack(buf, OFF_PREV, page.prev)
        else:
            pack(buf, OFF_CHILD0, page.child0)
        off = HDR_SIZE
        for e in page.entries:
            if page.type == TYPE_LEAF:
                kenc, venc = e
            else:
                kenc, child = e
            klen, prefix, chain, inline = kenc
            if inline is not None:
                pack(buf, off, klen)
                off += 4
                buf[off:off + klen] = inline
                off += klen
            else:
                pack(buf, off, klen | FLAG_OVERFLOW)
                off += 4
                buf[off:off + 2] = int.to_bytes(len(prefix), 2, "little")
                off += 2
                buf[off:off + len(prefix)] = prefix
                off += len(prefix)
                pack(buf, off, chain)
                off += 4
            if page.type == TYPE_LEAF:
                vlen, vchain, vinline = venc
                if vinline is not None:
                    pack(buf, off, vlen)
                    off += 4
                    buf[off:off + vlen] = vinline
                    off += vlen
                else:
                    pack(buf, off, vlen | FLAG_OVERFLOW)
                    off += 4
                    pack(buf, off, vchain)
                    off += 4
            else:
                pack(buf, off, child)
                off += 4
        if off > self._pager.page_size:
            raise DatabaseError("internal error: entry does not fit on a page")
        page.used = off - HDR_SIZE
        return bytes(buf)

    def _parse(self, data):
        n = len(data)
        if n != self._pager.page_size:
            raise DatabaseError("page data has the wrong size")
        ptype = data[OFF_TYPE]
        if ptype not in (TYPE_LEAF, TYPE_INTERNAL):
            raise DatabaseError("bad page type %d" % ptype)
        count = _u16(data, OFF_COUNT)
        nxt = _u32(data, OFF_NEXT)
        prev = _u32(data, OFF_PREV)
        child0 = _u32(data, OFF_CHILD0)
        limit = self._pager.page_count
        entries = []
        unpack = _U32
        off = HDR_SIZE
        for _ in range(count):
            if off + 4 > n:
                raise DatabaseError("corrupt page: key length runs past page end")
            kraw = unpack(data, off)[0]
            off += 4
            if kraw & FLAG_OVERFLOW:
                klen = kraw & ~FLAG_OVERFLOW
                if off + 2 > n:
                    raise DatabaseError("corrupt page: prefix length runs past page end")
                plen = _u16(data, off)
                off += 2
                if off + plen + 4 > n:
                    raise DatabaseError("corrupt page: key runs past page end")
                prefix = bytes(data[off:off + plen])
                off += plen
                chain = unpack(data, off)[0]
                off += 4
                if not 1 <= chain < limit:
                    raise DatabaseError("corrupt page: key chain pointer out of range")
                kenc = (klen, prefix, chain, None)
            else:
                klen = kraw
                if off + klen > n:
                    raise DatabaseError("corrupt page: key runs past page end")
                kenc = (klen, None, None, bytes(data[off:off + klen]))
                off += klen
            if ptype == TYPE_LEAF:
                if off + 4 > n:
                    raise DatabaseError("corrupt page: value length runs past page end")
                vraw = unpack(data, off)[0]
                off += 4
                if vraw & FLAG_OVERFLOW:
                    vlen = vraw & ~FLAG_OVERFLOW
                    if off + 4 > n:
                        raise DatabaseError("corrupt page: value chain runs past page end")
                    vchain = unpack(data, off)[0]
                    off += 4
                    if not 1 <= vchain < limit:
                        raise DatabaseError("corrupt page: value chain pointer out of range")
                    venc = (vlen, vchain, None)
                else:
                    vlen = vraw
                    if off + vlen > n:
                        raise DatabaseError("corrupt page: value runs past page end")
                    venc = (vlen, None, bytes(data[off:off + vlen]))
                    off += vlen
                entries.append((kenc, venc))
            else:
                if off + 4 > n:
                    raise DatabaseError("corrupt page: child pointer runs past page end")
                child = unpack(data, off)[0]
                off += 4
                if not 1 <= child < limit:
                    raise DatabaseError("corrupt page: child pointer out of range")
                entries.append((kenc, child))
        page = (_Page(TYPE_LEAF, entries, nxt=nxt, prev=prev) if ptype == TYPE_LEAF
                else _Page(TYPE_INTERNAL, entries, child0=child0))
        page.used = off - HDR_SIZE
        return page

    def _read(self, page_no):
        """Read and parse one page. During get/put/delete the parsed page
        is cached in the operation memo (see _begin_op): a delete cascade
        reads the same page several times (descent, fixup levels, merge
        siblings) and the bytes of an unchanged page parse to the same
        result. Outside an operation every read goes to the pager."""
        mp = self._memo_pages
        if mp is not None:
            page = mp.get(page_no)
            if page is not None:
                return page
            page = self._parse(self._pager.read(page_no))
            mp[page_no] = page
            return page
        return self._parse(self._pager.read(page_no))

    def _write(self, page_no, page):
        self._pager.write(page_no, self._serialize(page))

    # ------------------------------------------------------------ fill rule
    def _sep_size(self, kenc):
        """The size of an internal-page entry holding this key plus a child
        pointer: the separator entry a merge moves down into the merged
        page (key bytes + the 4-byte length + the 4-byte child)."""
        klen, prefix, _chain, inline = kenc
        if inline is not None:
            return 8 + klen
        return 14 + len(prefix)

    # ------------------------------------------------------------ comparison
    def _load_key(self, kenc):
        inline = kenc[3]
        if inline is not None:
            return inline
        return self._read_chain(kenc[2], kenc[0])

    def _cmp_plain(self, kenc, key):
        """cmp(stored key, plain bytes key). The inline prefix decides first;
        the overflow chain is read only when the prefix does not decide."""
        klen, prefix, chain, inline = kenc
        if inline is not None:
            if inline == key:
                return 0
            return -1 if inline < key else 1
        np_ = len(prefix)
        cp = key[:np_]
        # cmp(stored, key): stored prefix < query prefix -> stored < key
        if prefix < cp:
            return -1
        if prefix > cp:
            return 1
        if len(key) <= np_:
            # cp == prefix and the query is no longer than the prefix:
            # the stored key is prefix + more bytes, so it is LONGER than
            # key: cmp(stored, key) = +1
            return 1
        full = self._read_chain(chain, klen)
        if full == key:
            return 0
        return -1 if full < key else 1

    def _cmp_kenc(self, a, b):
        """cmp between two stored keys (each inline or overflow)."""
        ia, ib = a[3], b[3]
        if ia is not None and ib is not None:
            if ia == ib:
                return 0
            return -1 if ia < ib else 1
        if ia is None and ib is None:
            pa, pb = a[1], b[1]
            if pa < pb:
                return -1
            if pa > pb:
                return 1
            # prefixes equal: only possible when both are shorter than the
            # full key (or equal to it); compare the full keys
            fa, fb = self._load_key(a), self._load_key(b)
            if fa == fb:
                return 0
            return -1 if fa < fb else 1
        ov, other = (a, b) if ia is None else (b, a)
        c = self._cmp_plain(ov, other[3])
        return c if ia is None else -c

    def _read_chain(self, first, length):
        """Read an overflow chain. During get/put/delete the content is
        cached in the operation memo (keyed by the chain head): a descent
        or a split compares against the same long key several times, and
        a chain longer than the pager cache would otherwise be re-read
        from disk on every comparison. The cache dies with the operation
        and holds only chains this operation read."""
        mc = self._memo_chains
        if mc is not None:
            hit = mc.get(first)
            if hit is not None:
                if len(hit) != length:
                    raise DatabaseError("corrupt overflow chain (wrong length)")
                return hit
        out = bytearray()
        cap = self._pager.page_size - 4  # data bytes per chain page
        pno = first
        steps = 0
        max_steps = length // cap + 1
        while pno:
            data = self._pager.read(pno)
            take = min(cap, length - len(out))
            out += data[4:4 + take]
            pno = _u32(data, 0)
            steps += 1
            if steps > max_steps:
                raise DatabaseError("corrupt overflow chain (cycle?)")
        if len(out) != length:
            raise DatabaseError("corrupt overflow chain (wrong length)")
        out = bytes(out)
        if mc is not None:
            mc[first] = out
        return out

    def _alloc_chain(self, data):
        cap = self._pager.page_size - 4
        npages = (len(data) + cap - 1) // cap
        pages = [self._pager.allocate() for _ in range(npages)]
        for i, pno in enumerate(pages):
            chunk = data[i * cap:(i + 1) * cap]
            buf = bytearray(self._pager.page_size)
            buf[0:4] = _p32(pages[i + 1] if i + 1 < len(pages) else 0)
            buf[4:4 + len(chunk)] = chunk
            self._pager.write(pno, bytes(buf))
        return pages[0]

    def _free_chain(self, chain):
        mp = self._memo_pages
        mc = self._memo_chains
        pno = chain
        steps = 0
        while pno:
            data = self._pager.read(pno)
            nxt = _u32(data, 0)
            self._pager.free(pno)
            if mp is not None or mc is not None:
                # a freed page must never come back out of the memos: its
                # number may be reallocated (e.g. as an overflow page)
                # within the same operation
                if mp is not None:
                    mp.pop(pno, None)
                if mc is not None:
                    mc.pop(pno, None)
            pno = nxt
            steps += 1
            if steps > self._pager.page_count:
                raise DatabaseError("corrupt overflow chain (cycle?)")

    def _dup_sep(self, kenc):
        """A separator pushed up to a parent must not share its overflow
        chain with the child page that keeps the entry (single-owner rule)."""
        if kenc[2] is not None:
            full = self._load_key(kenc)
            return (kenc[0], kenc[1], self._alloc_chain(full), None)
        return kenc

    # --------------------------------------------------------------- descent
    def _descend(self, page, key):
        if page.count == 0:
            return page.child0  # internal root with a single child
        # binary search: first index whose separator is > key. A linear
        # scan would compare against every separator - each comparison of
        # a long shared-start key reads its whole overflow chain.
        lo, hi = 0, page.count
        while lo < hi:
            mid = (lo + hi) // 2
            if self._cmp_plain(page.entries[mid][0], key) > 0:
                hi = mid
            else:
                lo = mid + 1
        return page.child0 if lo == 0 else page.entries[lo - 1][1]

    def _descend_leaf(self, key):
        page_no = self._root
        while True:
            page = self._read(page_no)
            if page.type == TYPE_LEAF:
                return page_no, page
            page_no = self._descend(page, key)

    def _leaf_pos(self, page, key):
        """(index, found) of a plain key in a leaf page (binary search)."""
        lo, hi = 0, page.count
        while lo < hi:
            mid = (lo + hi) // 2
            c = self._cmp_plain(page.entries[mid][0], key)
            if c < 0:
                lo = mid + 1
            elif c > 0:
                hi = mid
            else:
                return mid, True
        return lo, False

    def _leftmost_leaf(self):
        page_no = self._root
        while True:
            page = self._read(page_no)
            if page.type == TYPE_LEAF:
                return page_no
            page_no = page.child0

    def _rightmost_leaf(self):
        page_no = self._root
        while True:
            page = self._read(page_no)
            if page.type == TYPE_LEAF:
                return page_no
            page_no = page.child0 if page.count == 0 else page.entries[-1][1]

    def _materialize(self, kenc, venc):
        key = self._load_key(kenc)
        vlen, vchain, vinline = venc
        value = vinline if vchain is None else self._read_chain(vchain, vlen)
        return (key, value)

    # ---------------------------------------------------------------- public
    def get(self, key):
        key = self._check_bytes(key, "key")
        self._begin_op()
        try:
            pno = self._root
            while True:
                page = self._read(pno)
                if page.type == TYPE_LEAF:
                    pos, found = self._leaf_pos(page, key)
                    if not found:
                        return None
                    return self._materialize(page.entries[pos][0],
                                             page.entries[pos][1])[1]
                pno = self._descend(page, key)
        finally:
            self._end_op()

    def put(self, key, value):
        key = self._check_bytes(key, "key")
        value = self._check_bytes(value, "value")
        self._begin_op()
        try:
            self._op_splits = []
            kenc, venc = self._encode(key, value)
            # the recursion is purely structural: a repair may merge a
            # page an outer frame still works with, so no repair runs
            # inside it. Splits are recorded and repaired after the
            # tree is consistent again.
            self._insert(self._root, key, kenc, venc)
            # A split shrinks the page it splits: a sibling of one of
            # the halves (or a half itself) may now violate the fill
            # rule. Repair shallowest split first: a repair touches its
            # own level and above, so every recorded half is still
            # alive when its turn comes (deepest splits are recorded
            # first, hence reversed).
            for l_no, r_no in reversed(self._op_splits):
                self._repair_split(l_no, r_no)
        finally:
            self._op_splits = None
            self._end_op()

    def delete(self, key):
        key = self._check_bytes(key, "key")
        self._begin_op()
        try:
            path = []
            pno = self._root
            while True:
                page = self._read(pno)
                if page.type == TYPE_LEAF:
                    break
                path.append(pno)
                pno = self._descend(page, key)
            page = self._read(pno)
            pos, found = self._leaf_pos(page, key)
            if not found:
                return False
            old_k, old_v = page.entries[pos]
            del page.entries[pos]
            page.count = len(page.entries)
            self._write(pno, page)
            # the entry (and its chains) is gone; free them after the write
            if old_k[2] is not None:
                self._free_chain(old_k[2])
            if old_v[1] is not None:
                self._free_chain(old_v[1])
            if pno != self._root:
                self._fixup(pno, path)
            return True
        finally:
            self._end_op()

    def scan(self, lo=None, hi=None, reverse=False):
        if lo is not None:
            lo = self._check_bytes(lo, "lo")
        if hi is not None:
            hi = self._check_bytes(hi, "hi")
        return self._scan_gen(lo, hi, bool(reverse))

    def _scan_gen(self, lo, hi, reverse):
        if not reverse:
            if lo is not None:
                pno, page = self._descend_leaf(lo)
                pos, _found = self._leaf_pos(page, lo)
                if pos >= page.count:
                    if page.nxt == 0:
                        return
                    page = self._read(page.nxt)
                    pos = 0
            else:
                page = self._read(self._leftmost_leaf())
                pos = 0
            while True:
                if pos >= page.count:
                    if page.nxt == 0:
                        return
                    page = self._read(page.nxt)
                    pos = 0
                kenc, venc = page.entries[pos]
                if hi is not None and self._cmp_plain(kenc, hi) >= 0:
                    return
                pos += 1
                yield self._materialize(kenc, venc)
        else:
            if hi is not None:
                pno, page = self._descend_leaf(hi)
                pos, _found = self._leaf_pos(page, hi)
                pos -= 1
                while pos < 0:
                    if page.prev == 0:
                        return
                    page = self._read(page.prev)
                    pos = page.count - 1
            else:
                page = self._read(self._rightmost_leaf())
                pos = page.count - 1
                while pos < 0:
                    if page.prev == 0:
                        return
                    page = self._read(page.prev)
                    pos = page.count - 1
            while True:
                if pos < 0:
                    if page.prev == 0:
                        return
                    page = self._read(page.prev)
                    pos = page.count - 1
                kenc, venc = page.entries[pos]
                key = self._load_key(kenc)
                if lo is not None and key < lo:
                    return
                pos -= 1
                value = venc[2] if venc[1] is None else self._read_chain(venc[1], venc[0])
                yield (key, value)

    def drop(self):
        """Free every page of the tree, the root included."""
        for pno in self.pages():
            self._pager.free(pno)

    def pages(self):
        """Every page this tree uses (tree pages and overflow chains)."""
        out = []
        seen = set()

        def walk(pno):
            if pno in seen:
                raise DatabaseError("page %d is used twice inside one tree" % pno)
            seen.add(pno)
            out.append(pno)
            page = self._read(pno)
            if page.type == TYPE_LEAF:
                for kenc, venc in page.entries:
                    if kenc[2] is not None:
                        collect_chain(kenc[2])
                    if venc[1] is not None:
                        collect_chain(venc[1])
            else:
                if page.child0:
                    walk(page.child0)
                for kenc, child in page.entries:
                    if kenc[2] is not None:
                        collect_chain(kenc[2])
                    walk(child)

        def collect_chain(first):
            pno = first
            steps = 0
            while pno:
                if pno in seen:
                    raise DatabaseError("page %d is used twice inside one tree" % pno)
                seen.add(pno)
                out.append(pno)
                data = self._pager.read(pno)
                pno = _u32(data, 0)
                steps += 1
                if steps > self._pager.page_count:
                    raise DatabaseError("corrupt overflow chain (cycle?)")

        walk(self._root)
        return out

    # ----------------------------------------------------------------- split
    def _encode(self, key, value):
        klen = len(key)
        if klen <= self._kmax:
            kenc = (klen, None, None, key)
        else:
            kenc = (klen, key[:PREFIX_BYTES], self._alloc_chain(key), None)
        vlen = len(value)
        if vlen <= self._vmax:
            venc = (vlen, None, value)
        else:
            venc = (vlen, self._alloc_chain(value), None)
        return kenc, venc

    def _insert(self, page_no, key, kenc, venc, path=None):
        """Insert into the subtree at page_no. Returns None, or
        (separator_kenc, new_page_no) when a split pushes a new page up.
        `path` holds the internal page numbers from the root down to the
        current page's parent (for the delete-style fixup below)."""
        if path is None:
            path = []
        page = self._read(page_no)
        if page.type == TYPE_LEAF:
            pos, found = self._leaf_pos(page, key)
            old = page.entries[pos] if found else None
            esz_new = self._entry_size(TYPE_LEAF, (kenc, venc))
            if found:
                esz_old = self._entry_size(TYPE_LEAF, old)
                used_before = page.used
                page.entries[pos] = (kenc, venc)
                page.used += esz_new - esz_old
            else:
                page.entries.insert(pos, (kenc, venc))
                page.used += esz_new
            page.count = len(page.entries)
            if page.used > self._usable:
                if page_no == self._root:
                    self._split_root(page)
                    self._free_entry_chains(old)
                    return None
                sep, right_no = self._split_leaf(page_no, page)
                self._free_entry_chains(old)
                return sep, right_no
            self._write(page_no, page)
            self._free_entry_chains(old)
            if found and page_no != self._root and page.used < used_before:
                # a replace can shrink the page. Below the quarter it must
                # merge like a delete would; but even while the page stays
                # acceptable, a smaller page can make a below-quarter
                # neighbour newly absorbable (its exemption was only
                # against the bigger page), so run the same repair: the
                # level machinery merges such a neighbour into this page.
                self._fixup(page_no, path)
            return None
        child = self._descend(page, key)
        path.append(page_no)
        try:
            res = self._insert(child, key, kenc, venc, path)
        finally:
            # the descent path ends at this page again: the frames above
            # must not see this page's entry (the repair below uses it)
            path.pop()
        if res is None:
            return None
        sep, new_child = res
        # binary search: first position whose separator compares > sep
        # (separators are sorted; the same position a linear scan finds)
        lo, hi = 0, page.count
        while lo < hi:
            mid = (lo + hi) // 2
            if self._cmp_kenc(page.entries[mid][0], sep) > 0:
                hi = mid
            else:
                lo = mid + 1
        pos = lo
        esz = self._entry_size(TYPE_INTERNAL, (sep, new_child))
        page.entries.insert(pos, (sep, new_child))
        page.count = len(page.entries)
        page.used += esz
        if page.used > self._usable:
            if page_no == self._root:
                self._split_root(page)
                return None
            return self._split_internal(page_no, page)
        self._write(page_no, page)
        return None

    def _repair_split(self, l_no, r_no):
        """A split produced the left half `l_no` (the page that split,
        keeping its page number) and the right half `r_no`. The halves
        are smaller than the page was, so a sibling of a half may now
        violate the fill rule, and a half itself may. Find their parent
        by descending to the left half's first key (the descent passes
        through the left half, or lands on it), repair both halves with
        the level machinery, and - where a merge consumed an entry of
        the parent - cascade the repair up from the parent."""
        first = self._load_key(self._read(l_no).entries[0][0])
        path = []
        pno = self._root
        while True:
            page = self._read(pno)
            if page.type == TYPE_LEAF:
                break
            path.append(pno)
            pno = self._descend(page, first)
        if l_no in path:
            # the left half is internal: the descent passed through it
            ppath = path[:path.index(l_no)]
        else:
            # the left half is the leaf the descent landed on
            ppath = path
        if not ppath:
            return  # the left half is the root: never recorded
        parent_no = ppath[-1]
        chain_l = ppath + [l_no]
        up = self._repair_level(chain_l, len(chain_l) - 1)
        # the left-half repair may have absorbed r_no into the survivor
        # (loop 2 merges a violating sibling of l_no, and r_no is one):
        # then r_no is gone and its content sits in a page the loops
        # already validated. The merge set `up`, so the parent still
        # cascades.
        if self._find_child(self._read(parent_no), r_no) is not None:
            chain_r = ppath + [r_no]
            up = self._repair_level(chain_r, len(chain_r) - 1) or up
        if up:
            self._fixup(parent_no, ppath[:-1])

    def _free_entry_chains(self, entry):
        if entry is None:
            return
        kenc, venc = entry
        if kenc[2] is not None:
            self._free_chain(kenc[2])
        if venc[1] is not None:
            self._free_chain(venc[1])

    def _split_index(self, ptype, entries):
        """Split point that balances the two sides by used bytes, subject to
        both sides fitting on a page (each side <= usable) and, for internal
        pages, the right side keeping at least one entry. With every entry
        at most usable//2 bytes a valid point always exists."""
        n = len(entries)
        sizes = [self._entry_size(ptype, e) for e in entries]
        total = sum(sizes)
        kmax_split = n - 1 if ptype == TYPE_LEAF else n - 2
        acc = 0
        best_k, best_score = None, None
        for k in range(1, kmax_split + 1):
            acc += sizes[k - 1]
            left = acc
            # for internal splits the entry at k leaves both pages: its key
            # becomes the separator pushed up to the parent
            right = total - left - (sizes[k] if ptype == TYPE_INTERNAL else 0)
            if left > self._usable or right > self._usable:
                continue
            score = -abs(left - right)
            if best_score is None or score > best_score:
                best_score, best_k = score, k
        if best_k is None:
            raise DatabaseError("internal error: no valid split point")
        return best_k

    def _split_leaf(self, page_no, page):
        k = self._split_index(TYPE_LEAF, page.entries)
        left_entries = page.entries[:k]
        right_entries = page.entries[k:]
        right_no = self._pager.allocate()
        left = _Page(TYPE_LEAF, left_entries, nxt=right_no, prev=page.prev)
        right = _Page(TYPE_LEAF, right_entries, nxt=page.nxt, prev=page_no)
        if right.nxt:
            npage = self._read(right.nxt)
            npage.prev = right_no
            self._write(right.nxt, npage)
        self._write(page_no, left)
        self._write(right_no, right)
        # both pages hold different content now: a memo entry would be stale
        self._pop_memo(page_no, right_no)
        if self._op_splits is not None:
            # deepest split first: put repairs the recorded splits in
            # reverse (shallowest first)
            self._op_splits.append((page_no, right_no))
        sep = self._dup_sep(right_entries[0][0])
        return sep, right_no

    def _split_internal(self, page_no, page):
        # a keeps entries[:k]; the separator pushed up is entries[k][0];
        # b gets entries[k+1:] and its child0 is entries[k][1].
        k = self._split_index(TYPE_INTERNAL, page.entries)
        left_entries = page.entries[:k]
        right_entries = page.entries[k + 1:]
        right_no = self._pager.allocate()
        left = _Page(TYPE_INTERNAL, left_entries, child0=page.child0)
        right = _Page(TYPE_INTERNAL, right_entries, child0=page.entries[k][1])
        self._write(page_no, left)
        self._write(right_no, right)
        self._pop_memo(page_no, right_no)
        if self._op_splits is not None:
            self._op_splits.append((page_no, right_no))
        # entries[k] is consumed by the split (its key becomes the
        # separator, its child becomes the right page's child0), so the
        # separator may reuse the key's overflow chain: nobody else
        # references it any more.
        sep = page.entries[k][0]
        return sep, right_no

    def _split_root(self, page):
        """The root page number never changes: grow a new level below it."""
        k = self._split_index(page.type, page.entries)
        if page.type == TYPE_LEAF:
            n1 = self._pager.allocate()
            n2 = self._pager.allocate()
            left_entries = page.entries[:k]
            right_entries = page.entries[k:]
            self._write(n1, _Page(TYPE_LEAF, left_entries, nxt=n2, prev=0))
            self._write(n2, _Page(TYPE_LEAF, right_entries, nxt=0, prev=n1))
            sep = self._dup_sep(right_entries[0][0])
            self._write(self._root, _Page(TYPE_INTERNAL, [(sep, n2)], child0=n1))
            self._pop_memo(self._root, n1, n2)
        else:
            a_no = self._pager.allocate()
            b_no = self._pager.allocate()
            left_entries = page.entries[:k]
            right_entries = page.entries[k + 1:]
            self._write(a_no, _Page(TYPE_INTERNAL, left_entries, child0=page.child0))
            self._write(b_no, _Page(TYPE_INTERNAL, right_entries,
                                    child0=page.entries[k][1]))
            # entries[k] is consumed by the split: the separator reuses
            # its key (and its overflow chain, if any)
            sep = page.entries[k][0]
            self._write(self._root, _Page(TYPE_INTERNAL, [(sep, b_no)], child0=a_no))
            self._pop_memo(self._root, a_no, b_no)

    # ------------------------------------------------------- delete fixup
    def _fixup(self, leaf_no, path):
        """path = [root, ..., parent-of-leaf]. Repair pages from the leaf
        level up to (but not through) the root.

        At every level the repair does two things: it repairs the page on
        the descent path (a page below the fill rule merges into a
        sibling that can absorb its whole content; an empty page merges,
        borrows or collapses), and then the page's direct siblings, which
        may now violate the fill rule because their sibling shrank. An
        internal merge re-parents the freed page's children under the
        survivor and so forms one new sibling pair at the level below
        (the junction); _repair_page repairs that pair at once.

        The repair is merge-only. A merge removes one entry from the
        parent page; it never splits an ancestor and never renumbers a
        page, so every page number on the descent path stays a valid
        child link all the way up - the cascade never has to search the
        tree for a page again."""
        chain = path + [leaf_no]
        i = len(chain) - 1
        while i > 0:
            if not self._repair_level(chain, i):
                # nothing changed at this level: the parent page and
                # everything above it are exactly as they were at the
                # start of the operation, hence acceptable
                return
            i -= 1
        self._collapse_root()

    def _siblings(self, parent, idx):
        """(sib_no, sep_kenc, side) for every direct sibling of the child
        at position idx. sep_kenc is the parent separator between the two
        pages - the entry a merge moves down into the merged page."""
        out = []
        if idx >= 1:
            out.append((self._child_no(parent, idx - 1),
                        parent.entries[idx - 1][0], "L"))
        if idx + 1 <= parent.count:
            out.append((self._child_no(parent, idx + 1),
                        parent.entries[idx][0], "R"))
        return out

    def _repair_level(self, chain, i):
        """Repair level i: the page chain[i] (a child of chain[i-1]) and
        its direct siblings, plus every junction an internal merge forms
        at the level below (see _repair_page). Returns True when the
        cascade must continue upward (a merge consumed a parent entry, or
        an empty page under the root must collapse into it); False when
        nothing above this level changed."""
        return self._repair_page(chain[i], chain[i - 1])

    def _repair_page(self, p_no, parent_no):
        """Repair one page and its direct siblings under parent_no.

        Loop 1 repairs the page itself: while it violates the fill rule,
        merge it into a sibling that can absorb its whole content; an
        empty internal page without an absorbing sibling borrows one
        separator entry from a sibling. Loop 2 merges the siblings that
        now violate because the page shrank (the delete target, a merge
        at the level below consumed one of their separators, or a
        junction merge under them).

        An internal merge frees a page whose children are re-parented
        under the survivor: the survivor's last old child and the freed
        page's child0 form ONE new sibling pair (the junction, at the
        level below). _repair_junction repairs it at once - depth-first,
        before anything else touches the tree, so no queued page can go
        stale. A pair merge shrinks the junction's parent, so the loops
        re-check it; the pair survivor grew and gained a new right
        neighbour, so it gets the loops at its own level. Every step
        frees a page, so the repair terminates."""
        changed = False
        pno = p_no
        while True:
            # 1. the page itself: while it violates the fill rule, merge
            #    it into a sibling that can absorb its whole content; an
            #    empty internal page without an absorbing sibling
            #    borrows one separator entry from a sibling (its single
            #    child takes the page's place in the key range).
            while True:
                page = self._read(pno)
                if page.count > 0 and page.used >= self._quarter:
                    break
                parent = self._read(parent_no)
                idx = self._find_child(parent, pno)
                if idx is None:
                    raise DatabaseError(
                        "internal error: page %d is not a child of page %d"
                        % (pno, parent_no))
                is_leaf = page.type == TYPE_LEAF
                target = None
                for sib_no, sep, side in self._siblings(parent, idx):
                    sib = self._read(sib_no)
                    extra = 0 if is_leaf else self._sep_size(sep)
                    if page.used + sib.used + extra <= self._usable:
                        target = (sib_no, side)
                        break
                if target is not None:
                    pno, junc = self._merge(pno, parent_no, parent, idx,
                                            target[0], target[1])
                    changed = True
                    if junc is not None:
                        # the merge re-parented children under the
                        # survivor: repair the new pair at once (it may
                        # shrink the survivor; loop 1 re-checks it)
                        self._repair_junction(pno, junc)
                    continue
                # no sibling can absorb the page: below the quarter it is
                # then acceptable (the fill rule exempts it) - unless it is
                # empty, which must not stay
                if page.count == 0:
                    if is_leaf:
                        # an empty leaf always fits into a sibling (it adds
                        # no bytes), so "no target" here means "no sibling":
                        # put/delete cannot reach that state (a non-root
                        # parent with a single child already violates the
                        # rules). Under the root the collapse handles it.
                        if parent_no == self._root:
                            return True
                        raise DatabaseError(
                            "internal error: empty leaf %d has no sibling"
                            % pno)
                    sibs = self._siblings(parent, idx)
                    if not sibs:
                        if parent_no == self._root:
                            return True
                        raise DatabaseError(
                            "internal error: empty internal page %d has no "
                            "sibling" % pno)
                    # An empty internal page that no sibling can absorb:
                    # every sibling is then nearly full (it could not take
                    # the separator entry), so every sibling holds enough
                    # entries to spare one. Rotate one separator entry from
                    # a sibling down into the page: the bytes only move
                    # between the three pages, the fit of every page is
                    # unchanged (the page was unabsorbable before and stays
                    # unabsorbable), and the leaf depth is untouched.
                    sib_no, _sep, side = sibs[0]
                    self._borrow_one(pno, parent_no, parent, idx, sib_no, side)
                    changed = True
                    # the borrow shrank the sibling by one entry: its own
                    # other neighbour may now be absorbable into it, so
                    # repair the sibling at its level (the sibling is not
                    # a sibling of the empty page, loop 2 would not see it)
                    self._repair_page(sib_no, parent_no)
                    continue
                break
            # 2. the direct siblings of the (surviving) page: their sibling
            #    shrank during this operation, so a sibling below the
            #    quarter may now fit into it. Merge such a sibling into
            #    the survivor until none is left.
            shrunk = False
            while True:
                page = self._read(pno)
                parent = self._read(parent_no)
                idx = self._find_child(parent, pno)
                if idx is None:
                    raise DatabaseError(
                        "internal error: page %d is not a child of page %d"
                        % (pno, parent_no))
                is_leaf = page.type == TYPE_LEAF
                victim = None
                for sib_no, sep, side in self._siblings(parent, idx):
                    sib = self._read(sib_no)
                    if sib.count > 0 and sib.used >= self._quarter:
                        continue  # acceptable, cannot be a violation
                    extra = 0 if is_leaf else self._sep_size(sep)
                    if page.used + sib.used + extra <= self._usable:
                        victim = (sib_no, side)
                        break
                if victim is None:
                    break
                pno, junc = self._merge(pno, parent_no, parent, idx,
                                        victim[0], victim[1])
                changed = True
                if junc is not None:
                    shrunk = self._repair_junction(pno, junc) or shrunk
            if not shrunk:
                return changed
            # a junction merge under pno shrank it below the rule after
            # loop 1 passed: repair the page again
    def _repair_junction(self, s_no, pos):
        """An internal merge freed a page whose children are now children
        of the survivor s_no: the child pair at positions pos-1 and pos
        of s_no - the survivor's last old child and the freed page's
        child0, separated by the entry the merge moved down - became
        direct siblings. If the pair fits on one page and one side is
        below the quarter, merge them: the left page survives (like
        every _merge), which shrinks s_no. The survivor grew at the
        junction and its right neighbour is new, so repair it at its own
        level - the junction under it first, because its own level
        repair may free it. Returns True when s_no lost entries (it may
        violate now and its loops must re-check it)."""
        s = self._read(s_no)
        a_no = self._child_no(s, pos - 1)
        b_no = self._child_no(s, pos)
        a = self._read(a_no)
        b = self._read(b_no)
        # a leaf pair merge drops the separator (like every leaf merge);
        # an internal pair merge moves it down into the merged page
        extra = 0 if a.type == TYPE_LEAF else self._sep_size(s.entries[pos - 1][0])
        shrunk = False
        if (a.used + b.used + extra <= self._usable
                and (a.used < self._quarter or b.used < self._quarter)):
            n_old_a = len(a.entries)
            a_internal = a.type == TYPE_INTERNAL
            idx = self._find_child(s, a_no)
            if idx is None or idx != pos - 1:
                raise DatabaseError(
                    "internal error: junction child %d is not at position "
                    "%d of page %d" % (a_no, pos - 1, s_no))
            self._merge(a_no, s_no, s, idx, b_no, "R")
            shrunk = True
            if a_internal:
                # the survivor re-parented the freed page's children:
                # the same junction problem one level down
                self._repair_junction(a_no, n_old_a + 1)
            # the survivor grew and gained a new right neighbour (and may
            # still be below the quarter): repair it at its own level
            if self._repair_page(a_no, s_no):
                shrunk = True
        return shrunk

    def _collapse_root(self):
        """The root has a single child left: collapse that child into the
        root page. The root page number never changes, so the child's
        structure is copied into the root page. A child that is itself a
        single-child internal page is skipped as well (the chain below it
        keeps covering the same key range)."""
        while True:
            page = self._read(self._root)
            if not (page.type == TYPE_INTERNAL and page.count == 0):
                return
            child_no = page.child0
            cpage = self._read(child_no)
            if cpage.type == TYPE_LEAF:
                self._write(self._root,
                            _Page(TYPE_LEAF, list(cpage.entries),
                                  nxt=cpage.nxt, prev=cpage.prev))
            elif cpage.count == 0:
                self._write(self._root,
                            _Page(TYPE_INTERNAL, [],
                                  child0=cpage.child0))
                self._pager.free(child_no)
                self._pop_memo(self._root, child_no)
                continue
            else:
                self._write(self._root,
                            _Page(TYPE_INTERNAL, list(cpage.entries),
                                  child0=cpage.child0))
            self._pager.free(child_no)
            self._pop_memo(self._root, child_no)
            return

    def _find_child(self, parent, pno):
        """Index of `pno` among parent's children (0 = child0), or None."""
        if parent.child0 == pno:
            return 0
        for j, (_k, c) in enumerate(parent.entries):
            if c == pno:
                return j + 1
        return None

    def _child_no(self, parent, idx):
        if idx == 0:
            return parent.child0
        return parent.entries[idx - 1][1]

    def _merge(self, pno, parent_no, parent, idx, sib_no, side):
        """Merge page `pno` with its sibling `sib_no`: the left page
        survives, the right page is freed, the parent separator between
        them is consumed (a leaf merge drops it; an internal merge moves
        it down into the merged page). Returns (survivor_no, junction):
        junction is the position, among the survivor's children, of the
        freed page's child0 - the freed page's children are re-parented
        under the survivor and form one new sibling pair with the
        survivor's last old child (None for a leaf merge). The caller
        verified that the merged content fits on one page."""
        if side == "R":
            left_no, right_no, left_idx = pno, sib_no, idx
        else:
            left_no, right_no, left_idx = sib_no, pno, idx - 1
        left = self._read(left_no)
        right = self._read(right_no)
        if left.type != right.type:
            raise DatabaseError("internal error: merging different page types")
        sep_entry = parent.entries[left_idx]
        if sep_entry[1] != right_no:
            raise DatabaseError("internal error: merge sibling mismatch")
        if left.type == TYPE_LEAF:
            extra = 0
            new_entries = left.entries + right.entries
        else:
            # the separator between the two pages moves down into the
            # merged page and pairs with the right page's child0
            new_entries = left.entries + [(sep_entry[0], right.child0)] + right.entries
            extra = self._entry_size(TYPE_INTERNAL, (sep_entry[0], right.child0))
        merged_used = left.used + right.used + extra
        if merged_used > self._usable:
            raise DatabaseError("internal error: merge does not fit on a page")
        n_old = len(left.entries)
        left.used = merged_used
        left.entries = new_entries
        left.count = len(new_entries)
        if left.type == TYPE_LEAF:
            left.nxt = right.nxt
            if right.nxt:
                npage = self._read(right.nxt)
                npage.prev = left_no
                self._write(right.nxt, npage)
        self._write(left_no, left)
        self._pager.free(right_no)
        self._pop_memo(right_no)
        parent.used -= self._entry_size(TYPE_INTERNAL, sep_entry)
        del parent.entries[left_idx]
        parent.count = len(parent.entries)
        if left.type == TYPE_LEAF and sep_entry[0][2] is not None:
            # the separator dies with the merge (internal merges reuse it
            # inside the merged page); free its overflow chain
            self._free_chain(sep_entry[0][2])
        self._write(parent_no, parent)
        if left.type == TYPE_LEAF:
            return left_no, None
        # the moved entry (index n_old) pairs with the freed page's
        # child0: that child sits at position n_old + 1 among the
        # survivor's children, next to the survivor's last old child
        return left_no, n_old + 1

    def _borrow_one(self, pno, parent_no, parent, idx, sib_no, side):
        """Move ONE separator entry from the sibling `sib_no` into the
        empty internal page `pno`: the parent separator between the two
        pages rotates down into pno (paired with the sibling's old child0
        / the page's old child0), and the moved entry's key becomes the
        new parent separator. Ownership: the old separator key transfers
        down into pno, the moved key transfers up into the parent - the
        same objects, nothing is freed or duplicated. The sibling must
        hold at least two entries (the caller's situation guarantees it:
        a sibling that could not absorb the empty page is nearly full
        and holds enough entries to spare one) and stays acceptable
        afterwards (it was at least a quarter full and gives away at
        most one entry, while the page it gives to could not absorb it)."""
        pos = idx if side == "R" else idx - 1
        old_sep = parent.entries[pos]
        sib = self._read(sib_no)
        page = self._read(pno)
        if len(sib.entries) < 2:
            raise DatabaseError(
                "internal error: sibling %d cannot spare an entry" % sib_no)
        if side == "R":
            moved_key, moved_child = sib.entries[0]
            page.entries.append((old_sep[0], sib.child0))
            sib.child0 = moved_child
            sib.entries = sib.entries[1:]
        else:
            moved_key, moved_child = sib.entries[-1]
            page.entries.insert(0, (old_sep[0], page.child0))
            sib.entries.pop()
            page.child0 = moved_child
        page.count = len(page.entries)
        esz_moved = self._entry_size(TYPE_INTERNAL, (moved_key, moved_child))
        esz_sep = self._entry_size(TYPE_INTERNAL, old_sep)
        page.used += esz_sep
        sib.count = len(sib.entries)
        sib.used -= esz_moved
        parent.used += esz_moved - esz_sep
        parent.entries[pos] = (moved_key, old_sep[1])
        self._write(pno, page)
        self._write(sib_no, sib)
        self._write(parent_no, parent)

    # ---------------------------------------------------------------- check
    def check(self):
        """Verify every B+tree rule. Raises DatabaseError on any violation."""
        state = {"depth": None, "keys": [], "leaves": [], "leaf_count": 0}
        self._check_visit(self._root, 0, None, None, True, state, [])
        keys = state["keys"]
        for i in range(1, len(keys)):
            if not keys[i - 1] < keys[i]:
                raise DatabaseError("check: global key order violated")
        # the leaf link chain must cover exactly the visited leaves, in order
        if state["leaves"]:
            first = state["leaves"][0]
            cur = first
            count = 1
            prev_no = first
            page = self._read(cur)
            if page.prev != 0:
                raise DatabaseError("check: leftmost leaf has a prev link")
            while page.nxt != 0:
                nxt = self._read(page.nxt)
                if nxt.prev != prev_no:
                    raise DatabaseError("check: leaf links inconsistent after %d" % prev_no)
                if nxt.type != TYPE_LEAF:
                    raise DatabaseError("check: leaf link points to a non-leaf")
                prev_no = page.nxt
                page = nxt
                count += 1
                if count > len(state["leaves"]):
                    raise DatabaseError("check: leaf chain longer than the tree")
            if count != len(state["leaves"]):
                raise DatabaseError("check: leaf chain does not cover all leaves")
            if page.nxt != 0 or prev_no != state["leaves"][-1]:
                raise DatabaseError("check: leaf chain end mismatch")

    def _check_visit(self, pno, level, lower, upper, is_root, state, sibs):
        """`sibs` lists this page's direct siblings (same parent) as
        (sib_pno, sep_kenc): sep_kenc is the parent separator between the
        two pages, the entry a merge moves down into the merged page."""
        page = self._read(pno)
        if page.type == TYPE_LEAF:
            if state["depth"] is None:
                state["depth"] = level
            elif level != state["depth"]:
                raise DatabaseError("check: leaves at different depths (%d, %d)"
                                    % (level, state["depth"]))
            if not is_root:
                if page.count == 0:
                    raise DatabaseError("check: empty non-root leaf %d" % pno)
                self._check_fill(pno, page, sibs)
            state["leaves"].append(pno)
            prev_key = None
            first_key = None
            for kenc, venc in page.entries:
                key, _value = self._materialize(kenc, venc)
                if first_key is None:
                    first_key = key
                if prev_key is not None and not prev_key < key:
                    raise DatabaseError("check: keys out of order in page %d" % pno)
                prev_key = key
                state["keys"].append(key)
            if first_key is not None:
                if lower is not None and not lower <= first_key:
                    raise DatabaseError("check: page %d first key below its separator bound" % pno)
                if upper is not None and not prev_key < upper:
                    raise DatabaseError("check: page %d last key at/above its separator bound" % pno)
            # leaf links
            if page.nxt:
                npage = self._read(page.nxt)
                if npage.type != TYPE_LEAF:
                    raise DatabaseError("check: leaf %d next link points to a non-leaf" % pno)
                if npage.prev != pno:
                    raise DatabaseError("check: leaf %d next/prev links inconsistent" % pno)
            if page.prev:
                ppage = self._read(page.prev)
                if ppage.type != TYPE_LEAF:
                    raise DatabaseError("check: leaf %d prev link points to a non-leaf" % pno)
                if ppage.nxt != pno:
                    raise DatabaseError("check: leaf %d next/prev links inconsistent" % pno)
        else:
            if not is_root:
                if page.count == 0:
                    raise DatabaseError("check: non-root internal page %d has a single child" % pno)
                self._check_fill(pno, page, sibs)
            prev_k = None
            for kenc, child in page.entries:
                k = self._load_key(kenc)
                if prev_k is not None and prev_k > k:
                    raise DatabaseError("check: separators out of order in page %d" % pno)
                prev_k = k
            n = page.count
            if n == 0:
                self._check_visit(page.child0, level + 1, lower, upper,
                                  False, state, [])
            else:
                k0 = self._load_key(page.entries[0][0])
                # child0's siblings: only the right one (position 1)
                self._check_visit(page.child0, level + 1, lower, k0,
                                  False, state,
                                  [(page.entries[0][1], page.entries[0][0])])
                for i in range(n - 1):
                    lo_k = self._load_key(page.entries[i][0])
                    hi_k = self._load_key(page.entries[i + 1][0])
                    # position i+1: left sibling at position i (sep
                    # entries[i][0]), right sibling at position i+2 if
                    # it exists (sep entries[i+1][0])
                    child_sibs = [(self._child_no(page, i),
                                   page.entries[i][0])]
                    if i + 2 <= n:  # the right sibling (position i+2)
                        child_sibs.append((page.entries[i + 1][1],
                                           page.entries[i + 1][0]))
                    self._check_visit(page.entries[i][1], level + 1,
                                      lo_k, hi_k, False, state, child_sibs)
                klast = self._load_key(page.entries[n - 1][0])
                # last child (position n): only the left sibling
                self._check_visit(page.entries[n - 1][1], level + 1,
                                  klast, upper, False, state,
                                  [(self._child_no(page, n - 1),
                                    page.entries[n - 1][0])])

    def _check_fill(self, pno, page, sibs):
        """The minimum-fill rule: a non-root page is acceptable when it
        is at least a quarter full, or no direct sibling could hold its
        whole content (the sibling's used bytes plus, for an internal
        page, the separator entry a merge moves down). A page below the
        quarter whose content WOULD fit into a sibling is a violation."""
        if page.used >= self._quarter or not sibs:
            return
        for sib_no, sep in sibs:
            extra = 0 if page.type == TYPE_LEAF else self._sep_size(sep)
            sib = self._read(sib_no)
            if page.used + sib.used + extra <= self._usable:
                raise DatabaseError(
                    "check: page %d below minimum fill (used %d of %d, "
                    "%d entries): its whole content fits into sibling %d"
                    % (pno, page.used, self._usable, page.count, sib_no))