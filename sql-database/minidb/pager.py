"""Layer 2: the pager, with transactions through a write-ahead log.

File format
-----------
The file is a sequence of fixed-size pages. Page 0 starts with a 36-byte
header block:

    offset  size  field
    0       8     magic b"MINIDB\x00\x01"
    8       4     page_size (u32)
    12      4     page_count (u32)  = number of pages in the file
    16      4     free_head (u32)   = first page of the free list, 0 = empty
    20      4     free_count (u32)
    24      4     area_crc (u32)    = CRC32 over the free-list area pages
    28      4     ckpt_seq (u32)    = every commit below this sequence is
                                      already in the main file
    32      4     CRC32 over the bytes before it

The magic and the page_size never change, so a torn header write can not
corrupt them; the CRC detects every other torn or mixed field. The rest
of the header page is reserved for later layers (catalog).

Pages 1..page_count-1 belong to the user (B+tree pages etc.). A freed page
is *not* removed from the file. Freed pages form a free list; reading or
writing a free page raises DatabaseError, and freeing one twice does too.

The free list lives in memory as a LIFO stack of page numbers plus a set
of the same numbers, so free() and allocate() cost nothing that depends
on how many pages are already free (double-free detection is O(1) too).
Only page numbers are kept in memory, never page contents.

The list reaches the main file at a checkpoint, in arrays spread over the
free pages themselves:

    - header free_head: the first area page (0 = no free pages);
    - bytes 0..4 of an area page: the next area page (0 = last);
    - bytes 4..page_size: u32 array of free page numbers, up to
      E = (page_size - 4) // 4 of them.

With n free pages the area pages are the first ceil(n / E) entries of the
stack, and area page i holds stack entries i*E .. (i+1)*E. Opening the
file reads the whole base list (about n/E page reads) and checks it: page
numbers in range, no page twice, count matching the header, no loop in
the area chain. A broken list raises DatabaseError and never hangs.

`allocate()` pops from the free list first, so freed pages are reused
before the file grows.

Write-ahead log
---------------
Every change of a transaction goes to the log file `<path>-wal` (record
format and recovery: minidb/wal.py); the main file is not changed between
checkpoints.

Crash safety
------------
A checkpoint runs in this order: the logged pages, the file extension, the
free-list area and the header go into the main file; the main file is
synced; then the whole free list (page count, commit sequence, the stack)
is written to a sidecar snapshot file `<path>-free.<slot>` (the slot
alternates, so the previous generation survives a torn write) and synced;
finally the log is cut to zero.

Opening distinguishes two worlds by the log:
- the log is empty: the main file is trusted completely. The header block
  carries a CRC, the free-list area a CRC of its own, and the file size
  must match the page count; anything else raises DatabaseError.
- the log holds records: a crash may have left the main file in any state
  (writes kept, lost or torn, in any order), so nothing in it is trusted
  except the page_size (its bytes never change). The base state comes
  from the newest valid snapshot (or from the state of a brand-new file),
  and every complete commit of the log with a sequence number at or above
  the snapshot's is replayed on top. Commit records below the snapshot's
  sequence are already in the main file and are cut away, never replayed.
  Pages the log does not carry are read from the main file; every page it
  must have but neither the file nor the log holds raises DatabaseError.

- A change (write, allocate, free) without begin() starts an implicit
  transaction; commit() ends it, too. begin() inside a transaction, and
  commit()/rollback() without one, raise DatabaseError.
- A modified page is logged where it is: when the cache evicts a dirty
  page, its bytes go into its log record (appended once per transaction,
  updated in place afterwards), and commit() flushes the rest. A
  transaction may be much bigger than the cache; only a page-number ->
  log-position index lives in memory, never page contents.
- The free list is part of the transaction: commit() logs the page count
  and the transaction's free/allocate operations - never the whole list -
  so a small transaction stays cheap with tens of thousands of free
  pages. rollback() undoes the operations in memory and cuts the log back
  to its savepoint.
- commit() syncs the log once. Afterwards it checkpoints automatically
  when the log holds at least `wal_autocheckpoint` pages (0 = never): the
  log is copied into the main file, the free-list area and the header are
  rewritten, and the log starts over. checkpoint() does the same on
  demand; close() commits an implicit transaction, rolls back an explicit
  one, checkpoints and leaves no log content behind.
- Opening a file replays the log: every complete transaction is applied,
  an incomplete or damaged tail is cut away (see wal.py).

Cache
-----
An LRU cache of at most `cache_pages` page images. The count is enforced
at every access, also in the middle of one big B+tree operation. All disk
access happens here, through the vfs object.
"""

import zlib
from collections import OrderedDict

from . import DatabaseError
from . import DatabaseLocked
from . import wal

MAGIC = b"MINIDB\x00\x01"  # exactly 8 bytes
HEADER_SIZE = 24
HDR_BLOCK = 36             # magic..ckpt_seq + the CRC over them
# where the header fields live inside page 0
OFF_PAGE_SIZE = 8
OFF_PAGE_COUNT = 12
OFF_FREE_HEAD = 16
OFF_FREE_COUNT = 20
OFF_AREA_CRC = 24
OFF_CKPT_SEQ = 28
OFF_HDR_CRC = 32
FREE_SLOTS = 2             # snapshot files `<path>-free.0` and `.1`
# a free-list area page stores the next area page in its first 4 bytes,
# then the array of free page numbers
FREE_NEXT_OFF = 0
FREE_DATA_OFF = 4
# a PAGE record's payload starts with the page number, then the image
REC_PAGE_NO_OFF = 0
REC_PAGE_DATA_OFF = 4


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
        """Return the page_no of the least-recently-used dirty page."""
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
        raise NotImplementedError  # set by the Pager (needs the log)


class Pager:
    def __init__(self, path, page_size=4096, cache_pages=256, vfs=None,
                 wal_autocheckpoint=1000):
        if not isinstance(page_size, int) or page_size < 512 or page_size > 65536 \
                or page_size & (page_size - 1):
            raise DatabaseError("page_size must be a power of two in [512, 65536]")
        if not isinstance(cache_pages, int) or cache_pages < 1:
            raise DatabaseError("cache_pages must be a positive integer")
        if not isinstance(wal_autocheckpoint, int) \
                or isinstance(wal_autocheckpoint, bool) or wal_autocheckpoint < 0:
            raise DatabaseError("wal_autocheckpoint must be >= 0")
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
        self._cache._write_back = self._spill
        # header state
        self._page_count = 0
        self._free_stack = []   # free page numbers, LIFO (last freed pops first)
        self._free_set = set()  # the same pages, for O(1) checks
        self._area_crc = 0      # CRC of the persisted free-list area
        self._ckpt_seq = 0      # commits below this sequence are checkpointed
        # write-ahead log state
        self._wal_autocheckpoint = wal_autocheckpoint
        self._wal_path = wal.wal_path(path)
        self._log_fh = None     # opened on the first log write (or replay)
        self._wal_pos = {}      # page -> offset of its newest COMMITTED record
        self._wal_size = 0      # bytes in the log (next append offset)
        self._wal_page_positions = []  # (offset, page) of every logged page
        self._wal_page_count = 0       # PAGE records in the log
        self._commit_seq = 0
        # recovery state
        self._recovery_lenient = False  # the log decided the base state
        self._replay_threshold = 0      # commits below this are in the file
        self._free_gen = 0              # checkpoint counter (snapshot slots)
        # transaction state
        self._tx_active = None   # None | "implicit" | "explicit"
        self._tx_records = {}    # page -> log offset, this transaction only
        self._tx_ops = []        # [(kind, page)] free-list ops, this transaction
        self._tx_savepoint = 0
        self._tx_saved_positions = 0
        self._tx_saved_page_count = 0
        self._tx_page_count0 = 0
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

    @property
    def in_transaction(self):
        self._check_open()
        return self._tx_active is not None

    # -- opening / closing ---------------------------------------------------
    def _open_file(self):
        self._file = self._vfs.open(self.path)
        if not self._file.lock():
            self._file.close()
            raise DatabaseLocked(
                "the database file is already open: %r" % (self.path,))
        size = self._file.size()
        if size == 0:
            # new file: write the header page. A log that exists next to a
            # brand-new main file is stray content and stays unplayed.
            self._page_count = 1
            self._write_header_page(0)
            self._file.sync()
            self._stats["writes"] += 1
            self._probe_snapshot()
            return
        head = self._file.read_at(0, HDR_BLOCK)
        if len(head) < HDR_BLOCK or head[0:8] != MAGIC:
            self._file.close()
            raise DatabaseError("not a minidb file: %r" % (self.path,))
        ps = _u32(head, OFF_PAGE_SIZE)
        if ps < 512 or ps > 65536 or ps & (ps - 1):
            self._file.close()
            raise DatabaseError("bad page_size in file header")
        self._page_size = ps  # an existing file keeps its own page size
        try:
            self._probe_snapshot()
            if self._log_size() > 0:
                # a crash may have left the main file in any state; the
                # log and the snapshot decide everything (see the module
                # docstring, "Crash safety")
                self._recovery_lenient = True
                self._open_lenient()
            else:
                self._open_strict(head, size)
            self._replay_wal()
        except DatabaseError:
            self._file.close()
            if self._log_fh is not None:
                self._log_fh.close()
                self._log_fh = None
            raise

    def _log_size(self):
        """The size of the log file, 0 when it does not exist. The handle
        stays open for the replay."""
        if not self._vfs.exists(self._wal_path):
            return 0
        self._log_fh = self._vfs.open(self._wal_path)
        return self._log_fh.size()

    def _open_strict(self, head, size):
        """No log content: the main file is trusted and must be whole."""
        if size % self._page_size != 0:
            raise DatabaseError(
                "file size %d is not a multiple of page_size %d"
                % (size, self._page_size))
        crc = int.from_bytes(head[OFF_HDR_CRC:OFF_HDR_CRC + 4], "little")
        if (zlib.crc32(bytes(head[:OFF_HDR_CRC])) & 0xFFFFFFFF) != crc:
            raise DatabaseError("the file header is damaged")
        self._page_count = _u32(head, OFF_PAGE_COUNT)
        free_head = _u32(head, OFF_FREE_HEAD)
        free_total = _u32(head, OFF_FREE_COUNT)
        self._area_crc = _u32(head, OFF_AREA_CRC)
        self._ckpt_seq = _u32(head, OFF_CKPT_SEQ)
        if self._page_count < 1:
            raise DatabaseError("bad page_count in file header")
        if size != self._page_count * self._page_size:
            raise DatabaseError(
                "file size %d does not match page_count %d"
                % (size, self._page_count))
        if free_total > self._page_count - 1:
            raise DatabaseError(
                "free_count %d exceeds the number of user pages" % free_total)
        self._load_free_list(free_head, free_total, self._area_crc)
        self._replay_threshold = 0
        # the log is empty: no commit happened since the last checkpoint,
        # so the commit counter is exactly the snapshot's sequence - the
        # next transaction must not reuse an old sequence number
        self._commit_seq = self._snap_best[1] if self._snap_best else 0

    def _open_lenient(self):
        """The log holds records: rebuild the base state from the newest
        valid snapshot (or from the state of a brand-new file). The header
        fields may be from a checkpoint that never finished, so only the
        page_size - which never changes - is taken from it."""
        snap = self._snap_best
        if snap is not None:
            _gen, seq, count, stack = snap
            self._page_count = count
            self._free_stack = list(stack)
            self._free_set = set(stack)
            self._replay_threshold = seq
            self._commit_seq = seq   # numbering continues across sessions
        else:
            self._page_count = 1
            self._free_stack = []
            self._free_set = set()
            self._replay_threshold = 0
        self._area_crc = 0
        self._ckpt_seq = 0

    def _probe_snapshot(self):
        """The newest valid snapshot, if any: (gen, seq, page_count,
        stack). Its generation continues across sessions (slots never
        repeat a generation) and its sequence number is where a new
        session's commit numbering resumes when the log is empty."""
        best = None
        for slot in range(FREE_SLOTS):
            path = wal.free_path(self.path, slot)
            if not self._vfs.exists(path):
                continue
            fh = self._vfs.open(path)
            try:
                buf = fh.read_at(0, fh.size())
            finally:
                fh.close()
            snap = wal.parse_free_snapshot(buf)
            if snap is not None and (best is None or snap[0] > best[0]):
                best = snap
        self._snap_best = best
        self._free_gen = best[0] if best is not None else 0

    def _write_free_snapshot(self):
        """Persist the whole free list to the next snapshot slot and sync
        it. The other slot keeps the previous generation, so this write
        can be lost or torn without losing the base state."""
        self._free_gen += 1
        rec = wal.free_snapshot_record(self._free_gen, self._commit_seq,
                                       self._page_count, self._free_stack)
        fh = self._vfs.open(wal.free_path(self.path, self._free_gen % FREE_SLOTS))
        try:
            fh.write_at(0, rec)
            fh.sync()
        finally:
            fh.close()

    def close(self):
        """Commit an implicit transaction, roll back an explicit one,
        checkpoint, and leave no log content behind. A failure in the
        middle leaves the log alone: the committed transactions in it
        must survive for the next open to replay."""
        if self._closed:
            return
        finished = False
        try:
            if self._tx_active == "explicit":
                self.rollback()
            elif self._tx_active == "implicit":
                self.commit()
            self._checkpoint_inner()
            finished = True
        finally:
            self._closed = True
            if finished:
                try:
                    if (self._log_fh is None
                            and self._vfs.exists(self._wal_path)):
                        # a log beside a brand-new main file is stray
                        # content
                        self._log_fh = self._vfs.open(self._wal_path)
                    if self._log_fh is not None:
                        try:
                            self._log_fh.truncate(0)
                        finally:
                            self._log_fh.close()
                            self._log_fh = None
                finally:
                    self._file.close()
            else:
                self._file.close()

    # -- transactions ---------------------------------------------------------
    def begin(self):
        """Start an explicit transaction. Inside one: DatabaseError."""
        self._check_open()
        if self._tx_active is not None:
            raise DatabaseError("a transaction is already running")
        self._begin_tx("explicit")

    def commit(self):
        """Write all changes of the transaction to the log (page contents,
        page count and free list) and sync. Ends the transaction."""
        self._check_open()
        if self._tx_active is None:
            raise DatabaseError("no transaction to commit")
        # every dirty page goes into its log record first
        while True:
            page_no = self._cache.pop_dirty()
            if page_no is None:
                break
            self._spill(page_no, self._cache.get(page_no))
            self._cache.clear_dirty(page_no)
        if self._tx_records or self._tx_ops:
            self._log_append(wal.meta_record(self._page_count, self._tx_ops))
            self._log_append(wal.commit_record(self._commit_seq))
            self._commit_seq += 1
            self._log_open().sync()
        # the transaction's records become the committed ones
        for page_no, off in self._tx_records.items():
            self._wal_pos[page_no] = off
        self._tx_records = {}
        self._tx_ops = []
        self._tx_active = None
        self._maybe_autocheckpoint()

    def rollback(self):
        """Undo everything of the transaction: content, page_count and free
        list, on disk (the log is cut back to its savepoint) and in memory.
        Trees that existed before begin() keep working."""
        self._check_open()
        if self._tx_active is None:
            raise DatabaseError("no transaction to roll back")
        # undo the free-list operations, newest first
        for kind, pno in reversed(self._tx_ops):
            if kind == wal.OP_FREE:
                if not self._free_stack or self._free_stack[-1] != pno:
                    raise DatabaseError(
                        "internal error: rollback cannot undo the free list")
                self._free_stack.pop()
                self._free_set.discard(pno)
            elif kind == wal.OP_ALLOC_POP:
                self._free_stack.append(pno)
                self._free_set.add(pno)
            # OP_ALLOC_GROW: the page vanishes with the restored count
        self._page_count = self._tx_page_count0
        # nothing the transaction touched may be read from the cache any
        # more: its committed version comes from the log or the main file
        for page_no in self._tx_records:
            self._cache.discard(page_no)
        for page_no in list(self._cache._dirty):
            self._cache.discard(page_no)
        # cut the log back to the savepoint
        if self._log_fh is not None and self._wal_size > self._tx_savepoint:
            self._log_fh.truncate(self._tx_savepoint)
        self._wal_size = self._tx_savepoint
        del self._wal_page_positions[self._tx_saved_positions:]
        self._wal_page_count = self._tx_saved_page_count
        self._tx_records = {}
        self._tx_ops = []
        self._tx_active = None

    def checkpoint(self):
        """Copy the log into the main file and let it start over. Inside a
        transaction: DatabaseError (uncommitted content must not reach the
        main file)."""
        self._check_open()
        if self._tx_active is not None:
            raise DatabaseError("cannot checkpoint inside a transaction")
        self._checkpoint_inner()

    def _begin_implicit(self):
        if self._tx_active is None:
            self._begin_tx("implicit")

    def _begin_tx(self, kind):
        self._tx_active = kind
        self._tx_savepoint = self._wal_size
        self._tx_saved_positions = len(self._wal_page_positions)
        self._tx_saved_page_count = self._wal_page_count
        self._tx_page_count0 = self._page_count
        self._tx_records = {}
        self._tx_ops = []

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
        # the newest version of the page: this transaction's log record
        # first, then the newest committed one, then the main file
        log_off = self._tx_records.get(page_no)
        if log_off is None:
            log_off = self._wal_pos.get(page_no)
        if log_off is not None:
            self._stats["reads"] += 1
            buf = bytearray(self._log_read(log_off, page_no))
            self._cache.put(page_no, buf, False)
            return bytes(buf)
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
        """Write exactly page_size bytes to a user page (marks it dirty;
        the bytes reach the log at eviction or commit)."""
        self._check_open()
        self._check_user_page(page_no)
        self._check_not_free(page_no)
        if len(data) != self._page_size:
            raise DatabaseError(
                "page data must be exactly %d bytes, got %d"
                % (self._page_size, len(data)))
        self._begin_implicit()
        cached = self._cache.get(page_no)
        if cached is not None:
            cached[:] = data
            self._cache.put(page_no, cached, True)
            return
        buf = bytearray(data)
        self._cache.put(page_no, buf, True)

    def allocate(self):
        """Return a page number: reuse a free page if there is one, else
        grow the file by one page. The returned page reads as all zeros.
        The zeros go to the log; the main file is untouched until the next
        checkpoint."""
        self._check_open()
        self._begin_implicit()
        zero = bytes(bytearray(self._page_size))
        if self._free_stack:
            page_no = self._free_stack.pop()
            self._free_set.discard(page_no)
            self._tx_ops.append((wal.OP_ALLOC_POP, page_no))
            # the page content becomes zeros again
            self._cache.discard(page_no)
        else:
            page_no = self._page_count
            self._page_count += 1
            self._tx_ops.append((wal.OP_ALLOC_GROW, page_no))
        off = self._log_append(wal.page_record(page_no, zero))
        self._tx_records[page_no] = off
        self._wal_page_positions.append((off, page_no))
        self._wal_page_count += 1
        self._stats["writes"] += 1
        return page_no

    def free(self, page_no):
        """Put a user page on the free list. The page stays in the file;
        its content is zero-filled again when it is reallocated. O(1): the
        list lives in memory as a stack of page numbers; the transaction
        logs the operation, the checkpoint writes the list."""
        self._check_open()
        self._check_user_page(page_no)
        if page_no in self._free_set:
            raise DatabaseError("page %d is already free" % page_no)
        self._begin_implicit()
        # a freed page needs no cache image (and must not be written back)
        self._cache.discard(page_no)
        self._free_stack.append(page_no)
        self._free_set.add(page_no)
        self._tx_ops.append((wal.OP_FREE, page_no))

    # -- free-list persistence ------------------------------------------------
    def _load_free_list(self, free_head, free_total, expected_crc):
        """Read and verify the persisted free list into memory. Raises
        DatabaseError on any broken list; the visited set bounds the walk,
        so a loop can never hang. expected_crc is the CRC over the area
        pages in chain order, as the header carries it: a list that walks
        cleanly but was overwritten by a half-finished checkpoint does not
        match and is caught here."""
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
        crc = 0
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
            crc = zlib.crc32(bytes(buf), crc)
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
        if crc != (expected_crc & 0xFFFFFFFF):
            raise DatabaseError(
                "the free list does not match the header (CRC)")
        self._free_stack = stack
        self._free_set = seen

    def _write_free_area(self):
        """Persist the free stack as arrays over the free pages themselves;
        return the CRC over the area pages in chain order, for the header."""
        stack = self._free_stack
        if not stack:
            return 0
        entries_per_page = (self._page_size - FREE_DATA_OFF) // 4
        n_areas = (len(stack) + entries_per_page - 1) // entries_per_page
        crc = 0
        for i in range(n_areas):
            buf = bytearray(self._page_size)
            nxt = stack[i + 1] if i + 1 < n_areas else 0
            buf[FREE_NEXT_OFF:FREE_NEXT_OFF + 4] = _p32(nxt)
            chunk = stack[i * entries_per_page:(i + 1) * entries_per_page]
            for j, x in enumerate(chunk):
                off = FREE_DATA_OFF + 4 * j
                buf[off:off + 4] = _p32(x)
            self._write_page_now(stack[i], bytes(buf))
            crc = zlib.crc32(bytes(buf), crc)
            self._stats["writes"] += 1
        return crc & 0xFFFFFFFF

    # -- write-ahead log -------------------------------------------------------
    def _log_open(self):
        if self._log_fh is None:
            self._log_fh = self._vfs.open(self._wal_path)
        return self._log_fh

    def _log_append(self, data):
        """Append raw bytes to the log; return their offset."""
        off = self._wal_size
        self._log_open().write_at(off, data)
        self._wal_size += len(data)
        return off

    def _spill(self, page_no, data):
        """Put a dirty cached page into its log record: the record is
        appended once per transaction, later changes update it in place.
        Called from cache eviction and from commit()."""
        off = self._tx_records.get(page_no)
        if off is None:
            off = self._log_append(wal.page_record(page_no, data))
            self._tx_records[page_no] = off
            self._wal_page_positions.append((off, page_no))
            self._wal_page_count += 1
        else:
            f = self._log_open()
            f.write_at(off + wal.REC_HDR + REC_PAGE_DATA_OFF, data)
            f.write_at(off, wal.page_record_header(page_no, data))
        self._stats["writes"] += 1

    def _log_read(self, off, page_no):
        """The page image of the PAGE record at log offset `off`."""
        buf = self._log_open().read_at(off + wal.REC_HDR,
                                       REC_PAGE_DATA_OFF + self._page_size)
        if len(buf) != REC_PAGE_DATA_OFF + self._page_size:
            raise DatabaseError("short read of the log record at %d" % off)
        if buf[:4] != _p32(page_no):
            raise DatabaseError("log record at %d holds another page" % off)
        return bytes(buf[REC_PAGE_DATA_OFF:])

    def _replay_wal(self):
        """Apply every complete transaction of the log that is not yet in
        the main file. A commit below `self._replay_threshold` was already
        checkpointed (a crash can leave its records in the log); applying
        it again would double its free-list operations, so it is skipped
        and cut away. An incomplete transaction or a damaged record ends
        the replay, and the log is cut back to the end of the last
        complete transaction."""
        if self._log_fh is None:
            return
        lf = self._log_fh
        size = lf.size()
        off = 0
        good_end = 0
        threshold = self._replay_threshold
        tx_positions = []   # (offset, page) of the transaction being scanned
        tx_page_count = None
        tx_ops = []
        while off < size:
            hdr = lf.read_at(off, wal.REC_HDR)
            parsed = wal.parse_header(hdr)
            if parsed is None:
                break  # the log ends mid-record
            rtype, plen, crc = parsed
            if rtype == wal.REC_PAGE:
                if plen != 4 + self._page_size:
                    break  # damaged: a page record holds exactly one page
            elif rtype == wal.REC_COMMIT:
                if plen != 4:
                    break
            elif rtype == wal.REC_META:
                if plen < 8 or (plen - 8) % 8:
                    break
            else:
                break  # unknown record type
            payload = lf.read_at(off + wal.REC_HDR, plen)
            if len(payload) < plen:
                break
            if not wal.crc_ok(hdr, payload, crc):
                break  # damaged record: nothing after it can be trusted
            end = off + wal.REC_HDR + plen
            if rtype == wal.REC_PAGE:
                tx_positions.append((off, _u32(payload, REC_PAGE_NO_OFF)))
            elif rtype == wal.REC_META:
                tx_page_count = _u32(payload, 0)
                n_ops = _u32(payload, 4)
                if tx_page_count < 1 or 8 + 8 * n_ops != plen:
                    break
                tx_ops = []
                bad = False
                for i in range(n_ops):
                    kind = _u32(payload, 12 + 8 * i)
                    if kind not in (wal.OP_FREE, wal.OP_ALLOC_POP,
                                    wal.OP_ALLOC_GROW):
                        bad = True
                        break
                    tx_ops.append((kind, _u32(payload, 8 + 8 * i)))
                if bad:
                    break
            else:  # REC_COMMIT: the transaction is complete
                seq = _u32(payload, 0)
                if seq + 1 > self._commit_seq:
                    self._commit_seq = seq + 1
                if seq >= threshold:
                    # the free-list ops run against the page count the
                    # previous transaction left; growths are consecutive
                    # from there and the record's count is the result
                    count = self._page_count
                    for kind, pno in tx_ops:
                        if kind == wal.OP_FREE:
                            if pno < 1 or pno >= count \
                                    or pno in self._free_set:
                                raise DatabaseError(
                                    "damaged log: cannot free page %d" % pno)
                            self._free_stack.append(pno)
                            self._free_set.add(pno)
                        elif kind == wal.OP_ALLOC_POP:
                            if not self._free_stack \
                                    or self._free_stack[-1] != pno:
                                raise DatabaseError(
                                    "damaged log: cannot allocate page %d"
                                    % pno)
                            self._free_stack.pop()
                            self._free_set.discard(pno)
                        else:  # OP_ALLOC_GROW
                            if pno != count:
                                raise DatabaseError(
                                    "damaged log: growth to page %d" % pno)
                            count += 1
                    if tx_page_count is not None:
                        if tx_page_count != count:
                            raise DatabaseError(
                                "damaged log: page_count %d does not match "
                                "the logged operations" % tx_page_count)
                        self._page_count = count
                    for _po, pno in tx_positions:
                        if pno < 1 or pno >= count:
                            raise DatabaseError(
                                "damaged log: page %d out of range" % pno)
                    for po, pno in tx_positions:
                        self._wal_pos[pno] = po
                    self._wal_page_positions.extend(tx_positions)
                    self._wal_page_count += len(tx_positions)
                # else: this commit is already in the main file (the
                # snapshot's sequence says so); its records are cut away
                # without being replayed
                good_end = end
                tx_positions = []
                tx_page_count = None
                tx_ops = []
            off = end
        if good_end < size:
            # an incomplete transaction or a damaged tail: cut it away
            lf.truncate(good_end)
        self._wal_size = good_end
        if self._recovery_lenient:
            # every page the committed state needs but the main file does
            # not reach must come from the log
            have = self._file.size() // self._page_size
            if have < self._page_count:
                for pno in range(have, self._page_count):
                    if pno not in self._wal_pos:
                        raise DatabaseError(
                            "page %d is missing from the file and the log"
                            % pno)

    def _checkpoint_inner(self):
        """Copy the log into the main file, rewrite the free-list area and
        the header, and let the log start over. Between checkpoints the
        main file is not changed; a checkpoint is the only other moment it
        is written.

        Order and why (task 1.2b): the main file is synced BEFORE the
        snapshot and BEFORE the log is cut. A crash before the sync may
        leave the main file torn or stale - then the log (still intact)
        plus the previous snapshot rebuild everything, and the snapshot of
        this checkpoint does not exist yet. A crash after the sync leaves
        the main file whole; the log may still hold the checkpointed
        commits, and their sequence numbers say so - recovery skips them
        instead of replaying them twice."""
        if self._wal_size == 0:
            return
        for off, page_no in self._wal_page_positions:
            data = self._log_read(off, page_no)
            self._write_page_now(page_no, data)
            self._stats["writes"] += 1
        # the main file must cover the committed page count
        need = self._page_count * self._page_size
        if self._file.size() < need:
            self._file.truncate(need)
        area_crc = self._write_free_area()
        self._write_header_page(area_crc)
        self._file.sync()
        self._write_free_snapshot()
        if self._log_fh is not None:
            self._log_fh.truncate(0)
        self._wal_pos.clear()
        self._wal_page_positions.clear()
        self._wal_page_count = 0
        self._wal_size = 0

    def _maybe_autocheckpoint(self):
        t = self._wal_autocheckpoint
        if t and (self._wal_page_count >= t
                  or self._wal_size >= t * self._page_size):
            self._checkpoint_inner()

    # -- disk access (all through the vfs object) ------------------------------
    def _write_page_now(self, page_no, data):
        self._file.write_at(page_no * self._page_size, data)

    def _write_header_page(self, area_crc):
        head = self._free_stack[0] if self._free_stack else 0
        blk = bytearray(HDR_BLOCK)
        blk[0:8] = MAGIC
        blk[OFF_PAGE_SIZE:OFF_PAGE_SIZE + 4] = _p32(self._page_size)
        blk[OFF_PAGE_COUNT:OFF_PAGE_COUNT + 4] = _p32(self._page_count)
        blk[OFF_FREE_HEAD:OFF_FREE_HEAD + 4] = _p32(head)
        blk[OFF_FREE_COUNT:OFF_FREE_COUNT + 4] = _p32(len(self._free_stack))
        blk[OFF_AREA_CRC:OFF_AREA_CRC + 4] = _p32(area_crc & 0xFFFFFFFF)
        blk[OFF_CKPT_SEQ:OFF_CKPT_SEQ + 4] = _p32(self._commit_seq)
        crc = zlib.crc32(bytes(blk[:OFF_HDR_CRC])) & 0xFFFFFFFF
        blk[OFF_HDR_CRC:OFF_HDR_CRC + 4] = _p32(crc)
        buf = bytearray(self._page_size)
        buf[0:HDR_BLOCK] = blk
        self._write_page_now(0, bytes(buf))