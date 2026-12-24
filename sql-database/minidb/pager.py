"""Layer 2: the pager.

File format
-----------
The file is a sequence of fixed-size pages. Page 0 is the header page:

    offset  size  field
    0       8     magic b"MINIDB\x00\x01"
    8       4     page_size (u32)
    12      4     page_count (u32)  = number of pages in the file
    16      4     free_head (u32)   = first page of the free list, 0 = empty
    20      4     free_count (u32)

The rest of the header page is reserved for later layers (WAL, catalog).

Pages 1..page_count-1 belong to the user (B+tree pages etc.). A freed page
is *not* removed from the file. Freed pages form a free list; reading or
writing a free page raises DatabaseError, and freeing one twice does too.

The free list lives in memory as a LIFO stack of page numbers plus a set
of the same numbers, so free() and allocate() cost nothing that depends
on how many pages are already free (double-free detection is O(1) too).
Only page numbers are kept in memory, never page contents.

The list reaches the file on close(), in arrays spread over the free pages
themselves:

    - header free_head: the first area page (0 = no free pages);
    - bytes 0..4 of an area page: the next area page (0 = last);
    - bytes 4..page_size: u32 array of free page numbers, up to
      E = (page_size - 4) // 4 of them.

With n free pages the area pages are the first ceil(n / E) entries of the
stack, and area page i holds stack entries i*E .. (i+1)*E. Opening the
file reads the whole list (about n/E page reads) and checks it: page
numbers in range, no page twice, count matching the header, no loop in
the area chain. A broken list raises DatabaseError and never hangs.

`allocate()` pops from the free list first, so freed pages are reused
before the file grows.

Cache
-----
An LRU cache of at most `cache_pages` page images. The count is enforced at
every access, also in the middle of one big B+tree operation: the pager has
no other place to keep pages, and eviction of a dirty page writes it back
through the vfs. All disk access happens here, through the vfs object.
"""

from collections import OrderedDict

from . import DatabaseError

MAGIC = b"MINIDB\x00\x01"  # exactly 8 bytes
HEADER_SIZE = 24
# where the header fields live inside page 0
OFF_PAGE_SIZE = 8
OFF_PAGE_COUNT = 12
OFF_FREE_HEAD = 16
OFF_FREE_COUNT = 20
# a free-list area page stores the next area page in its first 4 bytes,
# then the array of free page numbers
FREE_NEXT_OFF = 0
FREE_DATA_OFF = 4


def _u32(b, off=0):
    return int.from_bytes(b[off:off + 4], "little")


def _p32(v):
    return v.to_bytes(4, "little")


class _Cache:
    """LRU cache of page images, hard-capped at `limit` pages."""

    def __init__(self, limit):
        self._limit = limit
        self._data = OrderedDict()  # page_no -> bytearray, MRU at the end
        self._dirty = set()

    def get(self, page_no):
        if page_no in self._data:
            self._data.move_to_end(page_no)
            return self._data[page_no]
        return None

    def put(self, page_no, data, dirty):
        self._data[page_no] = data
        self._data.move_to_end(page_no)
        if dirty:
            self._dirty.add(page_no)
        else:
            self._dirty.discard(page_no)
        while len(self._data) > self._limit:
            self._evict()

    def touch(self, page_no):
        if page_no in self._data:
            self._data.move_to_end(page_no)

    def discard(self, page_no):
        self._data.pop(page_no, None)
        self._dirty.discard(page_no)

    def pop_dirty(self):
        """Return (page_no, data) of the least-recently-used dirty page."""
        for page_no in self._data:  # OrderedDict iterates LRU -> MRU
            if page_no in self._dirty:
                return page_no
        return None

    def clear_dirty(self, page_no):
        self._dirty.discard(page_no)

    def __len__(self):
        return len(self._data)

    def _evict(self):
        page_no, data = next(iter(self._data.items()))
        if page_no in self._dirty:
            self._write_back(page_no, data)
            self._dirty.discard(page_no)
        del self._data[page_no]

    def _write_back(self, page_no, data):
        raise NotImplementedError  # set by the Pager (needs the vfs)


class Pager:
    def __init__(self, path, page_size=4096, cache_pages=256, vfs=None):
        if not isinstance(page_size, int) or page_size < 512 or page_size > 65536 \
                or page_size & (page_size - 1):
            raise DatabaseError("page_size must be a power of two in [512, 65536]")
        if not isinstance(cache_pages, int) or cache_pages < 1:
            raise DatabaseError("cache_pages must be a positive integer")
        self.path = path
        self._page_size = page_size
        self._cache_limit = cache_pages
        if vfs is None:
            from .vfs import OsVfs
            vfs = OsVfs()
        self._vfs = vfs
        self._stats = {"reads": 0, "writes": 0, "hits": 0}
        self._closed = False
        self._cache = _Cache(cache_pages)
        self._cache._write_back = self._flush_page
        # header state
        self._page_count = 0
        self._free_stack = []   # free page numbers, LIFO (last freed pops first)
        self._free_set = set()  # the same pages, for O(1) checks
        self._header_dirty = False
        self._open_file()

    # -- public properties -------------------------------------------------
    @property
    def page_size(self):
        self._check_open()
        return self._page_size

    @property
    def page_count(self):
        self._check_open()
        return self._page_count

    @property
    def free_count(self):
        self._check_open()
        return len(self._free_stack)

    @property
    def cached_pages(self):
        self._check_open()
        return len(self._cache)

    @property
    def stats(self):
        self._check_open()
        return dict(self._stats)

    # -- opening / closing ---------------------------------------------------
    def _open_file(self):
        self._file = self._vfs.open(self.path)
        size = self._file.size()
        if size == 0:
            # new file: write the header page
            self._page_size = self._page_size
            self._page_count = 1
            hdr = bytearray(self._page_size)
            hdr[0:8] = MAGIC
            hdr[OFF_PAGE_SIZE:OFF_PAGE_SIZE + 4] = _p32(self._page_size)
            hdr[OFF_PAGE_COUNT:OFF_PAGE_COUNT + 4] = _p32(1)
            hdr[OFF_FREE_HEAD:OFF_FREE_HEAD + 4] = _p32(0)
            hdr[OFF_FREE_COUNT:OFF_FREE_COUNT + 4] = _p32(0)
            self._file.write_at(0, bytes(hdr))
            self._file.sync()
            self._stats["writes"] += 1
            self._header_dirty = False
        else:
            head = self._file.read_at(0, HEADER_SIZE)
            if len(head) < HEADER_SIZE or head[0:8] != MAGIC:
                self._file.close()
                raise DatabaseError("not a minidb file: %r" % (self.path,))
            ps = _u32(head, OFF_PAGE_SIZE)
            if ps < 512 or ps > 65536 or ps & (ps - 1):
                self._file.close()
                raise DatabaseError("bad page_size in file header")
            self._page_size = ps  # an existing file keeps its own page size
            self._page_count = _u32(head, OFF_PAGE_COUNT)
            free_head = _u32(head, OFF_FREE_HEAD)
            free_total = _u32(head, OFF_FREE_COUNT)
            if self._page_count < 1:
                self._file.close()
                raise DatabaseError("bad page_count in file header")
            # the file on disk must be a whole number of pages
            if size != self._page_count * self._page_size:
                self._file.close()
                raise DatabaseError(
                    "file size %d is not a multiple of page_size %d"
                    % (size, self._page_size))
            if free_total > self._page_count - 1:
                self._file.close()
                raise DatabaseError(
                    "free_count %d exceeds the number of user pages" % free_total)
            try:
                self._load_free_list(free_head, free_total)
            except DatabaseError:
                self._file.close()
                raise
            self._header_dirty = False

    def close(self):
        """Flush header and every dirty page, then close the file."""
        if self._closed:
            return
        self._closed = True
        try:
            # write back all dirty cached pages first, then the free-list
            # area (its pages hold the persisted list), then the header
            self._flush_all_dirty()
            self._write_free_area()
            if self._header_dirty:
                self._write_header_page()
            self._file.sync()
        finally:
            self._file.close()

    # -- page access ---------------------------------------------------------
    def _check_open(self):
        if self._closed:
            raise DatabaseError("pager is closed")

    def _check_user_page(self, page_no):
        if not isinstance(page_no, int) or page_no < 1 or page_no >= self._page_count:
            raise DatabaseError("page number out of range: %r" % (page_no,))

    def _check_not_free(self, page_no):
        if page_no in self._free_set:
            raise DatabaseError("page %d is free" % page_no)

    def read(self, page_no):
        """Return the page_size bytes of a user page."""
        self._check_open()
        self._check_user_page(page_no)
        self._check_not_free(page_no)
        data = self._cache.get(page_no)
        if data is not None:
            self._stats["hits"] += 1
            return bytes(data)
        self._stats["reads"] += 1
        buf = bytearray(self._page_size)
        off = page_no * self._page_size
        chunk = self._file.read_at(off, self._page_size)
        if len(chunk) < self._page_size:
            raise DatabaseError(
                "short read for page %d (%d of %d bytes)"
                % (page_no, len(chunk), self._page_size))
        buf[:] = chunk
        self._cache.put(page_no, buf, False)
        return bytes(buf)

    def write(self, page_no, data):
        """Write exactly page_size bytes to a user page (marks it dirty)."""
        self._check_open()
        self._check_user_page(page_no)
        self._check_not_free(page_no)
        if len(data) != self._page_size:
            raise DatabaseError(
                "page data must be exactly %d bytes, got %d"
                % (self._page_size, len(data)))
        cached = self._cache.get(page_no)
        if cached is not None:
            cached[:] = data
            self._cache.put(page_no, cached, True)
            return
        buf = bytearray(data)
        self._cache.put(page_no, buf, True)

    def allocate(self):
        """Return a page number: reuse a free page if there is one, else
        grow the file by one page. The returned page reads as all zeros."""
        self._check_open()
        zero = bytes(bytearray(self._page_size))
        if self._free_stack:
            page_no = self._free_stack.pop()
            self._free_set.discard(page_no)
            self._header_dirty = True
            # the page content becomes zeros again
            self._cache.discard(page_no)
            self._write_page_now(page_no, zero)
            self._stats["writes"] += 1
            return page_no
        page_no = self._page_count
        self._page_count += 1
        self._header_dirty = True
        # zero-fill the new page in the file so later short reads cannot
        # happen even before close()
        self._write_page_now(page_no, zero)
        self._stats["writes"] += 1
        return page_no

    def free(self, page_no):
        """Put a user page on the free list. The page stays in the file;
        its content is zero-filled again when it is reallocated. O(1): the
        list lives in memory as a stack of page numbers and reaches the
        file on close()."""
        self._check_open()
        self._check_user_page(page_no)
        if page_no in self._free_set:
            raise DatabaseError("page %d is already free" % page_no)
        # a freed page needs no cache image (and must not be written back)
        self._cache.discard(page_no)
        self._free_stack.append(page_no)
        self._free_set.add(page_no)
        self._header_dirty = True

    # -- free-list persistence ------------------------------------------------
    def _load_free_list(self, free_head, free_total):
        """Read and verify the persisted free list into memory. Raises
        DatabaseError on any broken list; the visited set bounds the walk,
        so a loop can never hang."""
        if free_head == 0:
            if free_total != 0:
                raise DatabaseError(
                    "free_count %d but the free-list head is empty" % free_total)
            return
        if free_head < 1 or free_head >= self._page_count:
            raise DatabaseError("free-list head page %d is out of range" % free_head)
        entries_per_page = (self._page_size - FREE_DATA_OFF) // 4
        stack = []
        seen = set()
        visited = set()
        p = free_head
        while p != 0 and len(stack) < free_total:
            if p in visited:
                raise DatabaseError("loop in the free-list area")
            if p < 1 or p >= self._page_count:
                raise DatabaseError("free-list area page %d is out of range" % p)
            visited.add(p)
            buf = self._file.read_at(p * self._page_size, self._page_size)
            if len(buf) < self._page_size:
                raise DatabaseError(
                    "short read of free-list area page %d" % p)
            nxt = _u32(buf, FREE_NEXT_OFF)
            for i in range(entries_per_page):
                if len(stack) >= free_total:
                    break
                x = _u32(buf, FREE_DATA_OFF + 4 * i)
                if x < 1 or x >= self._page_count:
                    raise DatabaseError("free page %d is out of range" % x)
                if x in seen:
                    raise DatabaseError("page %d is on the free list twice" % x)
                seen.add(x)
                stack.append(x)
            p = nxt
        if len(stack) != free_total:
            raise DatabaseError(
                "free list ends early: %d of %d pages found"
                % (len(stack), free_total))
        if not visited <= seen:
            raise DatabaseError("a free-list area page is not itself free")
        self._free_stack = stack
        self._free_set = seen

    def _write_free_area(self):
        """Persist the free stack as arrays over the free pages themselves."""
        stack = self._free_stack
        if not stack:
            return
        entries_per_page = (self._page_size - FREE_DATA_OFF) // 4
        n_areas = (len(stack) + entries_per_page - 1) // entries_per_page
        for i in range(n_areas):
            buf = bytearray(self._page_size)
            nxt = stack[i + 1] if i + 1 < n_areas else 0
            buf[FREE_NEXT_OFF:FREE_NEXT_OFF + 4] = _p32(nxt)
            chunk = stack[i * entries_per_page:(i + 1) * entries_per_page]
            for j, x in enumerate(chunk):
                off = FREE_DATA_OFF + 4 * j
                buf[off:off + 4] = _p32(x)
            self._write_page_now(stack[i], bytes(buf))
            self._stats["writes"] += 1

    # -- disk access (all through the vfs object) ------------------------------
    def _write_page_now(self, page_no, data):
        self._file.write_at(page_no * self._page_size, data)

    def _flush_page(self, page_no, data):
        self._write_page_now(page_no, data)
        self._stats["writes"] += 1

    def _write_header_page(self):
        head = self._free_stack[0] if self._free_stack else 0
        hdr = bytearray(self._page_size)
        hdr[0:8] = MAGIC
        hdr[OFF_PAGE_SIZE:OFF_PAGE_SIZE + 4] = _p32(self._page_size)
        hdr[OFF_PAGE_COUNT:OFF_PAGE_COUNT + 4] = _p32(self._page_count)
        hdr[OFF_FREE_HEAD:OFF_FREE_HEAD + 4] = _p32(head)
        hdr[OFF_FREE_COUNT:OFF_FREE_COUNT + 4] = _p32(len(self._free_stack))
        self._write_page_now(0, bytes(hdr))
        self._stats["writes"] += 1
        self._header_dirty = False

    # used by close(): flush dirty cached pages
    def _flush_all_dirty(self):
        while True:
            page_no = self._cache.pop_dirty()
            if page_no is None:
                return
            data = self._cache.get(page_no)
            self._flush_page(page_no, data)
            self._cache.clear_dirty(page_no)