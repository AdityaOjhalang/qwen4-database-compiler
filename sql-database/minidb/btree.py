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
#   used >= usable//2  OR  count <= K_FILL  OR  used >= usable//4,
# where K_FILL = usable//64 + 1. Atomic variable-size entries make an exact
# 50% guarantee impossible in the worst case, and even a "quarter full or at
# most 2 entries" rule has configurations no repair can reach (proven in
# NOTES.md): with 8-byte minimum entries, 2K+1 tiny entries totalling below
# a quarter cannot be split into two pages that each hold <= 2. The count
# exemption therefore has to grow with the page: with K = usable//64 + 1 a
# violating page always holds at least K+1 entries, i.e. at least usable/8+16
# bytes, so merging with any sibling of K+1+ entries reaches a quarter, and
# a smaller sibling can always be drained by borrow/give. See NOTES.md.
K_FILL_DIV = 64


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
        self._half = self._usable // 2
        # An inline entry may be at most usable//2 bytes. That bound makes a
        # valid two-way split (both sides <= usable) always exist: prefix
        # sums then always have a step inside the window [total-usable,
        # usable]. Bigger keys/values go to overflow chains.
        budget = self._usable // 2 - 8
        kmax = budget // 2                        # max inline key length
        self._kmax = kmax
        self._vmax = budget - kmax                 # max inline value length
        # fill-rule exemption: a page with at most this many entries is
        # acceptable however empty it is in bytes (see K_FILL_DIV above)
        self._kfill = self._usable // K_FILL_DIV + 1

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

    def _read(self, page_no, memo=None):
        """Read and parse one page. `memo`, when given, is a dict that
        caches parsed pages for the current operation only: a delete
        cascade reads the same page several times (descent, fixup levels,
        merge siblings) and the bytes of an unchanged page parse to the
        same result. The memo holds no page copies; the caller drops it
        when the operation ends."""
        if memo is not None and page_no in memo:
            return memo[page_no]
        page = self._parse(self._pager.read(page_no))
        if memo is not None:
            memo[page_no] = page
        return page

    def _write(self, page_no, page):
        self._pager.write(page_no, self._serialize(page))

    # ------------------------------------------------------------ fill rule
    def _fill_ok(self, count, used):
        """The minimum-fill rule of check(), in one place: a page is
        acceptable when it is at least half full in bytes, holds at most
        K_FILL entries, or is at least a quarter full."""
        return (used >= self._half or count <= self._kfill
                or used >= self._usable // 4)

    def _needs_repair(self, page):
        """True when the delete cascade must act on `page`: an empty page
        must merge into a sibling (an empty non-root page fails check()),
        and a page below the fill rule must be rebalanced."""
        if page.count == 0:
            return True
        return not self._fill_ok(page.count, page.used)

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
        return bytes(out)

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

    def _free_chain(self, chain, memo=None):
        pno = chain
        steps = 0
        while pno:
            data = self._pager.read(pno)
            nxt = _u32(data, 0)
            self._pager.free(pno)
            if memo is not None:
                # a freed page must never come back out of the memo: its
                # number may be reallocated (e.g. as an overflow page)
                # within the same operation
                memo.pop(pno, None)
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
        for i, (kenc, _child) in enumerate(page.entries):
            if self._cmp_plain(kenc, key) > 0:
                return page.child0 if i == 0 else page.entries[i - 1][1]
        return page.entries[-1][1]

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
        pno = self._root
        while True:
            page = self._read(pno)
            if page.type == TYPE_LEAF:
                pos, found = self._leaf_pos(page, key)
                if not found:
                    return None
                return self._materialize(page.entries[pos][0], page.entries[pos][1])[1]
            pno = self._descend(page, key)

    def put(self, key, value):
        key = self._check_bytes(key, "key")
        value = self._check_bytes(value, "value")
        kenc, venc = self._encode(key, value)
        self._insert(self._root, key, kenc, venc)

    def delete(self, key):
        key = self._check_bytes(key, "key")
        # `memo` caches parsed pages for this operation only (see _read);
        # a delete cascade reads the same pages several times
        memo = {}
        path = []
        pno = self._root
        while True:
            page = self._read(pno, memo)
            if page.type == TYPE_LEAF:
                break
            path.append(pno)
            pno = self._descend(page, key)
        page = self._read(pno, memo)
        pos, found = self._leaf_pos(page, key)
        if not found:
            return False
        old_k, old_v = page.entries[pos]
        del page.entries[pos]
        page.count = len(page.entries)
        self._write(pno, page)
        # the entry (and its chains) is gone; free them after the write
        if old_k[2] is not None:
            self._free_chain(old_k[2], memo)
        if old_v[1] is not None:
            self._free_chain(old_v[1], memo)
        if pno != self._root:
            self._fixup(pno, path, memo=memo)
        return True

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
            if (found and page_no != self._root
                    and page.used < self._half):
                # a replace with a much smaller value can shrink the page
                # below minimum fill; rebalance it like a delete would
                self._fixup(page_no, path)
            return None
        child = self._descend(page, key)
        path.append(page_no)
        res = self._insert(child, key, kenc, venc, path)
        if res is None:
            return None
        sep, new_child = res
        pos = 0
        while pos < page.count and self._cmp_kenc(page.entries[pos][0], sep) <= 0:
            pos += 1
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

    # ------------------------------------------------------- delete fixup
    def _fixup(self, leaf_no, path, guard=frozenset(), memo=None):
        """path = [root, ..., parent-of-leaf]. Repair underfull pages from
        the leaf level up to (but not through) the root. `guard` holds
        pages already repaired in this cascade, so a borrow that leaves a
        sibling underfull can trigger a repair without ping-ponging.

        A borrow can split an ancestor (the rotated separator may be bigger
        than the old one) and a sibling repair can restructure the levels
        above it, so the descent path is stale from that point on: before
        using chain[i-1] as the parent of chain[i], the parent-child link
        is verified, and on a miss the path to `pno` is searched again."""
        chain = path + [leaf_no]
        i = len(chain) - 1
        while i > 0:
            pno = chain[i]
            page = self._read(pno, memo)
            # every page below half full is a repair candidate, even one
            # the fill rule exempts: merging them away is what makes the
            # tree get lower when it shrinks. The merge gate (a merge
            # whose result would still violate the fill rule is refused)
            # and the give-back step keep the repair from creating
            # violations.
            if page.used >= self._half:
                return
            parent = self._read(chain[i - 1], memo)
            idx = self._find_child(parent, pno)
            if idx is None:
                # stale chain (an ancestor split during a borrow or a
                # sibling repair): search the path to this page again
                chain = self._path_to(pno, memo) + [pno]
                i = len(chain) - 1
                continue
            n_children = parent.count + 1
            right_no = self._child_no(parent, idx + 1) if idx + 1 < n_children else 0
            left_no = self._child_no(parent, idx - 1) if idx >= 1 else 0
            merged = False
            for sib_no, side in ((right_no, "R"), (left_no, "L")):
                if not sib_no:
                    continue
                if self._try_merge(pno, chain[i - 1], parent, idx, sib_no, side,
                                   memo):
                    merged = True
                    break
            if not merged:
                for sib_no, side in ((right_no, "R"), (left_no, "L")):
                    if not sib_no:
                        continue
                    if self._try_borrow(pno, chain, i - 1, idx, sib_no, side,
                                        memo):
                        # the sibling gave entries away; with variable-size
                        # entries that can push it below minimum fill. The
                        # sibling repair runs through the SAME ancestors
                        # (chain[:i] leads to the shared parent) and may
                        # free or split pages on this path, so it takes
                        # over the rest of the cascade: hand it the shared
                        # prefix and stop here. The guard stops cycles.
                        sib = self._read(sib_no, memo)
                        if self._needs_repair(sib) and sib_no not in guard:
                            self._fixup(sib_no, chain[:i], guard | {sib_no},
                                        memo=memo)
                            return
                        break
                # borrow may have moved only what a small sibling could
                # spare: if the page still needs repair, it pushes its own
                # boundary entries back out (give) until it is acceptable
                page = self._read(pno, memo)
                if self._needs_repair(page):
                    for sib_no, side in ((right_no, "R"), (left_no, "L")):
                        if not sib_no:
                            continue
                        if self._try_give(pno, chain, i - 1, idx, sib_no,
                                          side, memo):
                            break
            i -= 1
        # i == 0: root. When it has a single child, collapse that child
        # into the root page. The root page number never changes, so the
        # child's structure is copied into the root page. A child that is
        # itself a single-child internal page is skipped as well (the
        # chain below it keeps covering the same key range).
        while True:
            page = self._read(self._root, memo)
            if not (page.type == TYPE_INTERNAL and page.count == 0):
                return
            child_no = page.child0
            cpage = self._read(child_no, memo)
            if cpage.type == TYPE_LEAF:
                self._write(self._root,
                            _Page(TYPE_LEAF, list(cpage.entries),
                                  nxt=cpage.nxt, prev=cpage.prev))
                self._pager.free(child_no)
                if memo is not None:
                    memo.pop(self._root, None)
                    memo.pop(child_no, None)
                return
            if cpage.count == 0:
                self._write(self._root,
                            _Page(TYPE_INTERNAL, [],
                                  child0=cpage.child0))
                self._pager.free(child_no)
                if memo is not None:
                    memo.pop(self._root, None)
                    memo.pop(child_no, None)
                continue
            self._write(self._root,
                        _Page(TYPE_INTERNAL, list(cpage.entries),
                              child0=cpage.child0))
            self._pager.free(child_no)
            if memo is not None:
                memo.pop(self._root, None)
                memo.pop(child_no, None)
            return

    def _path_to(self, target, memo=None):
        """Page numbers from the root down to `target`'s parent (search)."""
        def dfs(pno, acc):
            if pno == target:
                return list(acc)
            page = self._read(pno, memo)
            if page.type == TYPE_LEAF:
                return None
            acc.append(pno)
            if page.child0 == target:
                return list(acc)
            for _k, c in page.entries:
                if c == target:
                    return list(acc)
            if page.child0:
                r = dfs(page.child0, acc)
                if r is not None:
                    return r
            for _k, c in page.entries:
                r = dfs(c, acc)
                if r is not None:
                    return r
            acc.pop()
            return None

        r = dfs(self._root, [])
        if r is None:
            raise DatabaseError("page %d is not in the tree" % target)
        return r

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

    def _try_merge(self, pno, parent_no, parent, idx, sib_no, side, memo=None):
        """Merge page `pno` with its sibling. The left page survives, the
        right page is freed. Returns True when the merge happened."""
        if side == "R":
            left_no, right_no, left_idx = pno, sib_no, idx
        else:
            left_no, right_no, left_idx = sib_no, pno, idx - 1
        left = self._read(left_no, memo)
        right = self._read(right_no, memo)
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
            return False
        if not self._fill_ok(len(new_entries), merged_used):
            # a merge whose result is still below the fill rule only
            # makes it worse; leave the page to borrow / give instead
            return False
        left.used = merged_used
        left.entries = new_entries
        left.count = len(new_entries)
        if left.type == TYPE_LEAF:
            left.nxt = right.nxt
            if right.nxt:
                npage = self._read(right.nxt, memo)
                npage.prev = left_no
                self._write(right.nxt, npage)
        self._write(left_no, left)
        self._pager.free(right_no)
        if memo is not None:
            memo.pop(right_no, None)
        parent.used -= self._entry_size(TYPE_INTERNAL, sep_entry)
        del parent.entries[left_idx]
        parent.count = len(parent.entries)
        if left.type == TYPE_LEAF and sep_entry[0][2] is not None:
            # the separator dies with the merge (internal merges reuse it
            # inside the merged page); free its overflow chain
            self._free_chain(sep_entry[0][2], memo)
        self._write(parent_no, parent)
        return True

    def _try_borrow(self, pno, chain, level, idx, sib_no, side, memo=None):
        """Borrow entries for page `pno` (a child of chain[level]) from the
        sibling `sib_no` under the same parent. Returns True when it worked."""
        parent_no = chain[level]
        parent = self._read(parent_no, memo)
        page = self._read(pno, memo)
        sib = self._read(sib_no, memo)
        if page.type == TYPE_LEAF:
            moved = self._borrow_leaf(page, sib, side)
            if not moved:
                return False
            page.count = len(page.entries)
            sib.count = len(sib.entries)
            self._write(pno, page)
            self._write(sib_no, sib)
            # the boundary key between the two leaves changed; rotate the
            # new boundary through the parent so descent still finds every
            # key in the right leaf. Borrowing from the right sibling moves
            # its first entries into page: the new boundary is the
            # sibling's NEW first key (the moved keys now live in page).
            # Borrowing from the left sibling moves its last entry into
            # page: the new boundary is that moved key (page's new min).
            if side == "R":
                new_sep = sib.entries[0][0]
                pos = idx
            else:
                new_sep = page.entries[0][0]
                pos = idx - 1
            old_sep = parent.entries[pos]
            new_sep = self._dup_sep(new_sep)  # single-owner rule
            parent.used += (self._entry_size(TYPE_INTERNAL, (new_sep, old_sep[1]))
                            - self._entry_size(TYPE_INTERNAL, old_sep))
            parent.entries[pos] = (new_sep, old_sep[1])
            if old_sep[0][2] is not None:
                # old separator is gone
                self._free_chain(old_sep[0][2], memo)
            self._finish_parent(parent_no, parent, chain, level, memo)
            return True
        return self._borrow_internal(pno, chain, level, parent, idx, sib_no, sib,
                                     side, memo)

    def _finish_parent(self, parent_no, parent, chain, level, memo=None):
        """Write a parent page after a separator rotation. The rotated
        separator can be larger than the old one; when that pushes the
        parent past one page, split it and push the new entry up through
        the chain (chain[level] is `parent`, chain[0] is the root)."""
        if parent.used <= self._usable:
            self._write(parent_no, parent)
            return
        if level == 0:
            self._split_root(parent)
            if memo is not None:
                # the root page now holds a different structure
                memo.pop(self._root, None)
            return
        sep, right_no = self._split_internal(parent_no, parent)
        if memo is not None:
            # parent_no now holds the left half, a fresh page object
            memo.pop(parent_no, None)
        self._push_up(sep, right_no, chain, level - 1, memo)

    def _push_up(self, sep, new_child, chain, level, memo=None):
        """Insert (sep, new_child) into chain[level]; while that page
        overflows, split it and push its own separator one level up."""
        while True:
            page_no = chain[level]
            page = self._read(page_no, memo)
            pos = 0
            while (pos < page.count
                   and self._cmp_kenc(page.entries[pos][0], sep) <= 0):
                pos += 1
            page.entries.insert(pos, (sep, new_child))
            page.count = len(page.entries)
            page.used += self._entry_size(TYPE_INTERNAL, (sep, new_child))
            if page.used <= self._usable:
                self._write(page_no, page)
                return
            if level == 0:
                self._split_root(page)
                if memo is not None:
                    memo.pop(self._root, None)
                return
            sep, new_child = self._split_internal(page_no, page)
            if memo is not None:
                memo.pop(page_no, None)
            level -= 1

    def _borrow_leaf(self, page, sib, side):
        """Move entries between two leaves until `page` reaches half full.
        Only what the sibling can spare is taken: after every move the
        sibling must still satisfy the fill rule. Returns True when at
        least one entry moved."""
        moved = False
        if side == "R":
            while page.used < self._half and len(sib.entries) >= 2:
                e = sib.entries[0]
                esz = self._entry_size(TYPE_LEAF, e)
                if page.used + esz > self._usable:
                    break
                if not self._fill_ok(len(sib.entries) - 1, sib.used - esz):
                    break
                sib.entries.pop(0)
                page.entries.append(e)
                page.used += esz
                sib.used -= esz
                moved = True
        else:
            while page.used < self._half and len(sib.entries) >= 2:
                e = sib.entries[-1]
                esz = self._entry_size(TYPE_LEAF, e)
                if page.used + esz > self._usable:
                    break
                if not self._fill_ok(len(sib.entries) - 1, sib.used - esz):
                    break
                sib.entries.pop()
                page.entries.insert(0, e)
                page.used += esz
                sib.used -= esz
                moved = True
        return moved

    def _borrow_internal(self, pno, chain, level, parent, idx, sib_no, sib, side,
                         memo=None):
        """Move entries from the sibling internal page into `page` until
        page reaches half full (or the sibling is down to one entry). The
        parent separator between the two pages rotates with every move:
        it moves down into page (paired with the sibling's old child0) and
        the moved entry's key becomes the new parent separator. Ownership:
        the moved key transfers to the parent, the old separator transfers
        down into page - neither is ever freed here."""
        parent_no = chain[level]
        if len(sib.entries) < 2:
            return False
        page = self._read(pno, memo)
        pos = idx if side == "R" else idx - 1
        moved_any = False
        while page.used < self._half and len(sib.entries) >= 2:
            prev_sep = parent.entries[pos][0]
            if side == "R":
                moved_key, moved_child = sib.entries[0]
                new_entry = (prev_sep, sib.child0)
            else:
                moved_key, moved_child = sib.entries[-1]
                new_entry = (prev_sep, page.child0)
            esz_new = self._entry_size(TYPE_INTERNAL, new_entry)
            if page.used + esz_new > self._usable:
                break
            # only what the sibling can spare while it stays acceptable
            # (the fill rule after the move)
            esz_moved = self._entry_size(TYPE_INTERNAL, (moved_key, moved_child))
            if not self._fill_ok(len(sib.entries) - 1, sib.used - esz_moved):
                break
            if side == "R":
                page.entries.append(new_entry)
                sib.child0 = moved_child
                sib.entries = sib.entries[1:]
            else:
                page.entries.insert(0, new_entry)
                sib.entries.pop()
                page.child0 = moved_child  # sib keeps its own child0
            page.count = len(page.entries)
            page.used += esz_new
            sib.count = len(sib.entries)
            sib.used -= esz_moved
            parent.used += (esz_moved
                            - self._entry_size(TYPE_INTERNAL,
                                               parent.entries[pos]))
            parent.entries[pos] = (moved_key, parent.entries[pos][1])
            moved_any = True
        if not moved_any:
            return False
        self._write(pno, page)
        self._write(sib_no, sib)
        self._finish_parent(parent_no, parent, chain, level, memo)
        return True

    # ------------------------------------------------------------ give back
    def _try_give(self, pno, chain, level, idx, sib_no, side, memo=None):
        """The page pushes its boundary entries back to the sibling until
        the page is acceptable again (at most K_FILL entries). Used when
        the merge did not fit and the borrow could not fill the page: the
        sibling is small enough that taking from it cannot help, but it
        can take the page's entries while staying acceptable. Returns True
        when at least one entry moved."""
        parent_no = chain[level]
        parent = self._read(parent_no, memo)
        page = self._read(pno, memo)
        sib = self._read(sib_no, memo)
        if page.type == TYPE_LEAF:
            moved = self._give_leaf(page, sib, side)
            if not moved:
                return False
            page.count = len(page.entries)
            sib.count = len(sib.entries)
            self._write(pno, page)
            self._write(sib_no, sib)
            # the boundary key between the two pages changed; rotate the
            # new boundary through the parent. Side R: the moved entries
            # went to the FRONT of the right sibling, the new boundary is
            # their key (the sibling's new first key). Side L: they went
            # to the END of the left sibling, the new boundary is the
            # page's new first key.
            if side == "R":
                new_sep = sib.entries[0][0]
                pos = idx
            else:
                new_sep = page.entries[0][0]
                pos = idx - 1
            old_sep = parent.entries[pos]
            new_sep = self._dup_sep(new_sep)  # single-owner rule
            parent.used += (self._entry_size(TYPE_INTERNAL, (new_sep, old_sep[1]))
                            - self._entry_size(TYPE_INTERNAL, old_sep))
            parent.entries[pos] = (new_sep, old_sep[1])
            if old_sep[0][2] is not None:
                self._free_chain(old_sep[0][2], memo)  # old separator is gone
            self._finish_parent(parent_no, parent, chain, level, memo)
            return True
        return self._give_internal(pno, chain, level, parent, idx, sib_no, sib,
                                   side, memo)

    def _give_leaf(self, page, sib, side):
        """Move the page's boundary entries into the sibling until the
        page holds at most K_FILL entries (then the fill rule exempts it
        however small it is in bytes). Every move keeps the sibling
        within one page and acceptable. Returns True when at least one
        entry moved."""
        moved = False
        if side == "R":
            while len(page.entries) > self._kfill:
                e = page.entries[-1]
                esz = self._entry_size(TYPE_LEAF, e)
                if sib.used + esz > self._usable:
                    break
                if not self._fill_ok(len(sib.entries) + 1, sib.used + esz):
                    break
                page.entries.pop()
                sib.entries.insert(0, e)
                page.used -= esz
                sib.used += esz
                moved = True
        else:
            while len(page.entries) > self._kfill:
                e = page.entries[0]
                esz = self._entry_size(TYPE_LEAF, e)
                if sib.used + esz > self._usable:
                    break
                if not self._fill_ok(len(sib.entries) + 1, sib.used + esz):
                    break
                page.entries.pop(0)
                sib.entries.append(e)
                page.used -= esz
                sib.used += esz
                moved = True
        return moved

    def _give_internal(self, pno, chain, level, parent, idx, sib_no, sib, side,
                       memo=None):
        """Mirror of _borrow_internal, in reverse: the page hands its
        boundary entry to the sibling until the page holds at most
        K_FILL entries. Side R: the page's LAST entry (k, C) moves - C
        becomes the sibling's child0 (it covers the range right below
        the sibling's old start), the sibling's old child0 becomes the
        sibling's new first entry paired with the old parent separator,
        and k becomes the new parent separator. Side L mirrors it with
        the page's FIRST entry. Ownership: the old separator key
        transfers down into the sibling, the moved key transfers up into
        the parent - neither is freed or duplicated. Returns True when
        at least one entry moved."""
        parent_no = chain[level]
        page = self._read(pno, memo)
        pos = idx if side == "R" else idx - 1
        moved_any = False
        while len(page.entries) > self._kfill:
            old_sep = parent.entries[pos]
            if side == "R":
                moved_key, moved_child = page.entries[-1]
                gained = (old_sep[0], sib.child0)
            else:
                moved_key, moved_child = page.entries[0]
                gained = (old_sep[0], page.child0)
            esz_moved = self._entry_size(TYPE_INTERNAL, (moved_key, moved_child))
            esz_gained = self._entry_size(TYPE_INTERNAL, gained)
            if sib.used + esz_gained > self._usable:
                break
            if not self._fill_ok(len(sib.entries) + 1, sib.used + esz_gained):
                break
            if side == "R":
                sib.entries.insert(0, gained)
                sib.child0 = moved_child
                page.entries.pop()
            else:
                sib.entries.append(gained)
                page.entries.pop(0)
                page.child0 = moved_child
            sib.count = len(sib.entries)
            sib.used += esz_gained
            page.count = len(page.entries)
            page.used -= esz_moved
            parent.used += esz_moved - self._entry_size(TYPE_INTERNAL, old_sep)
            parent.entries[pos] = (moved_key, sib_no if side == "R" else pno)
            moved_any = True
        if not moved_any:
            return False
        self._write(pno, page)
        self._write(sib_no, sib)
        self._finish_parent(parent_no, parent, chain, level, memo)
        return True

    # ---------------------------------------------------------------- check
    def check(self):
        """Verify every B+tree rule. Raises DatabaseError on any violation."""
        state = {"depth": None, "keys": [], "leaves": [], "leaf_count": 0}
        self._check_visit(self._root, 0, None, None, True, state)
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

    def _check_visit(self, pno, level, lower, upper, is_root, state):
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
                if not self._fill_ok(page.count, page.used):
                    raise DatabaseError("check: page %d below minimum fill "
                                         "(used %d of %d, %d entries)"
                                         % (pno, page.used, self._usable, page.count))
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
            if not is_root and page.count == 0:
                raise DatabaseError("check: non-root internal page %d has a single child" % pno)
            if not is_root:
                if not self._fill_ok(page.count, page.used):
                    raise DatabaseError("check: internal page %d below minimum fill" % pno)
            prev_k = None
            for kenc, child in page.entries:
                k = self._load_key(kenc)
                if prev_k is not None and prev_k > k:
                    raise DatabaseError("check: separators out of order in page %d" % pno)
                prev_k = k
            n = page.count
            if n == 0:
                self._check_visit(page.child0, level + 1, lower, upper, False, state)
            else:
                k0 = self._load_key(page.entries[0][0])
                self._check_visit(page.child0, level + 1, lower, k0, False, state)
                for i in range(n - 1):
                    lo_k = self._load_key(page.entries[i][0])
                    hi_k = self._load_key(page.entries[i + 1][0])
                    self._check_visit(page.entries[i][1], level + 1, lo_k, hi_k, False, state)
                klast = self._load_key(page.entries[n - 1][0])
                self._check_visit(page.entries[n - 1][1], level + 1, klast, upper, False, state)

    # (fixup helpers continue below)