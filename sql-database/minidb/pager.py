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
is *not* removed from the file: it goes on a free list stored in the file.
The first 4 bytes of every free page hold the page number of the next free
page (0 = end of list). `allocate()` pops from the free list first, so freed
pages are reused before the file grows.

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
# a freed page stores its free-list successor in its first 4 bytes
FREE_NEXT_OFF = 0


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
        self._free_head = 0
        self._free_count = 0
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
        return self._free_count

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
            self._free_head = 0
            self._free_count = 0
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
            self._free_head = _u32(head, OFF_FREE_HEAD)
            self._free_count = _u32(head, OFF_FREE_COUNT)
            if self._page_count < 1:
                self._file.close()
                raise DatabaseError("bad page_count in file header")
            # the file on disk must be a whole number of pages
            if size != self._page_count * self._page_size:
                self._file.close()
                raise DatabaseError(
                    "file size %d is not a multiple of page_size %d"
                    % (size, self._page_size))
            self._header_dirty = False

    def close(self):
        """Flush header and every dirty page, then close the file."""
        if self._closed:
            return
        self._closed = True
        try:
            # write back all dirty cached pages first (they may extend the
            # free-list chains stored in the file), then the header
            self._flush_all_dirty()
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

    def read(self, page_no):
        """Return the page_size bytes of a user page."""
        self._check_open()
        self._check_user_page(page_no)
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
        if self._free_count > 0:
            page_no = self._free_head
            nxt = self._read_free_next(page_no)
            self._free_head = nxt
            self._free_count -= 1
            self._header_dirty = True
            # the page content becomes zeros again
            self._cache.discard(page_no)
            zero = bytearray(self._page_size)
            self._write_page_now(page_no, bytes(zero))
            self._stats["writes"] += 1
            return page_no
        page_no = self._page_count
        self._page_count += 1
        self._header_dirty = True
        # zero-fill the new page in the file so later short reads cannot
        # happen even before close()
        zero = bytearray(self._page_size)
        self._write_page_now(page_no, bytes(zero))
        self._stats["writes"] += 1
        return page_no

    def free(self, page_no):
        """Put a user page on the free list. The page stays in the file;
        its first 4 bytes now link to the previous free-list head."""
        self._check_open()
        self._check_user_page(page_no)
        # detect double free: walk the free list (bounded by free_count)
        seen = set()
        p = self._free_head
        while p != 0:
            if p == page_no:
                raise DatabaseError("page %d is already free" % page_no)
            seen.add(p)
            p = self._read_free_next(p)
            if len(seen) > self._free_count:
                raise DatabaseError("corrupt free list")
        data = bytearray(self.read(page_no))  # read() also caches the page
        data[FREE_NEXT_OFF:FREE_NEXT_OFF + 4] = _p32(self._free_head)
        self._cache.put(page_no, data, True)
        self._free_head = page_no
        self._free_count += 1
        self._header_dirty = True

    # -- free-list helpers ----------------------------------------------------
    def _read_free_next(self, page_no):
        """Next pointer of a free page: from the cache, or from the file."""
        cached = self._cache.get(page_no)
        if cached is not None:
            self._cache.touch(page_no)
            return _u32(bytes(cached), FREE_NEXT_OFF)
        self._stats["reads"] += 1  # a real disk read
        chunk = self._file.read_at(page_no * self._page_size + FREE_NEXT_OFF, 4)
        if len(chunk) < 4:
            raise DatabaseError("short read of free-list pointer")
        return _u32(chunk)

    # -- disk access (all through the vfs object) ------------------------------
    def _write_page_now(self, page_no, data):
        self._file.write_at(page_no * self._page_size, data)

    def _flush_page(self, page_no, data):
        self._write_page_now(page_no, data)
        self._stats["writes"] += 1

    def _write_header_page(self):
        hdr = bytearray(self._page_size)
        hdr[0:8] = MAGIC
        hdr[OFF_PAGE_SIZE:OFF_PAGE_SIZE + 4] = _p32(self._page_size)
        hdr[OFF_PAGE_COUNT:OFF_PAGE_COUNT + 4] = _p32(self._page_count)
        hdr[OFF_FREE_HEAD:OFF_FREE_HEAD + 4] = _p32(self._free_head)
        hdr[OFF_FREE_COUNT:OFF_FREE_COUNT + 4] = _p32(self._free_count)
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