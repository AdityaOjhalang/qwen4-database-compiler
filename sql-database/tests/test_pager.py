"""Tests for layer 1 (vfs) and layer 2 (pager)."""

import os
import random
import shutil
import tempfile
import time
import unittest

from minidb import DatabaseError
from minidb.pager import Pager
from minidb.vfs import OsVfs

MAGIC = b"MINIDB\x00\x01"


class TempDirCase(unittest.TestCase):
    """Base: a fresh temp directory and an OsVfs, cleaned up afterwards."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="minidb-test-")
        self.vfs = OsVfs()
        self._pagers = []

    def tearDown(self):
        for p in self._pagers:
            try:
                p.close()
            except Exception:
                pass
        shutil.rmtree(self.dir, ignore_errors=True)

    def path(self, name="test.db"):
        return os.path.join(self.dir, name)

    def make_pager(self, name="test.db", **kw):
        p = Pager(os.path.join(self.dir, name), **kw)
        self._pagers.append(p)
        return p


class VfsTests(TempDirCase):
    def test_open_creates_file(self):
        p = self.path()
        self.assertFalse(self.vfs.exists(p))
        f = self.vfs.open(p)
        try:
            self.assertTrue(self.vfs.exists(p))
            self.assertEqual(f.size(), 0)
        finally:
            f.close()

    def test_read_write_at(self):
        f = self.vfs.open(self.path())
        try:
            f.write_at(0, b"hello")
            f.write_at(10, b"world")
            self.assertEqual(f.size(), 15)  # the gap is zero-filled by the OS
            self.assertEqual(f.read_at(0, 5), b"hello")
            self.assertEqual(f.read_at(5, 3), b"\x00\x00\x00")
            self.assertEqual(f.read_at(10, 5), b"world")
            # short read at end of file
            self.assertEqual(f.read_at(12, 10), b"rld")
            self.assertEqual(f.read_at(100, 4), b"")
        finally:
            f.close()

    def test_truncate_and_sync(self):
        f = self.vfs.open(self.path())
        try:
            f.write_at(0, b"x" * 100)
            f.truncate(40)
            self.assertEqual(f.size(), 40)
            f.sync()  # real fsync; must not raise
        finally:
            f.close()

    def test_closed_file_raises(self):
        f = self.vfs.open(self.path())
        f.close()
        with self.assertRaises(ValueError):
            f.read_at(0, 4)
        f.close()  # idempotent

    def test_lock_is_exclusive_and_non_blocking(self):
        p = self.path()
        f1 = self.vfs.open(p)
        f2 = self.vfs.open(p)
        try:
            self.assertTrue(f1.lock())
            # a second handle cannot lock the same file, even in-process
            self.assertFalse(f2.lock())
        finally:
            f1.close()
        # the lock is released when the holder closes the file
        self.assertTrue(f2.lock())
        f2.close()

    def test_exists_and_delete(self):
        p = self.path()
        f = self.vfs.open(p)
        f.close()
        self.assertTrue(self.vfs.exists(p))
        self.vfs.delete(p)
        self.assertFalse(self.vfs.exists(p))
        self.vfs.delete(p)  # deleting a missing file is not an error


class PagerCreationTests(TempDirCase):
    def test_new_file_header(self):
        p = self.make_pager(page_size=1024)
        self.assertEqual(p.page_size, 1024)
        self.assertEqual(p.page_count, 1)
        self.assertEqual(p.free_count, 0)
        self.assertEqual(p.cached_pages, 0)
        with open(self.path(), "rb") as fh:
            head = fh.read(24)
        self.assertEqual(head[0:8], MAGIC)
        self.assertEqual(int.from_bytes(head[8:12], "little"), 1024)
        self.assertEqual(int.from_bytes(head[12:16], "little"), 1)
        p.close()

    def test_bad_page_size(self):
        for bad in (0, 256, 511, 513, 1000, 65537, -512):
            with self.assertRaises(DatabaseError):
                self.make_pager(page_size=bad)

    def test_page_size_bounds(self):
        for good in (512, 65536):
            p = self.make_pager(name="ps%d.db" % good, page_size=good)
            self.assertEqual(p.page_size, good)
            p.close()

    def test_existing_file_keeps_its_page_size(self):
        p = self.make_pager(page_size=512)
        root = p.allocate()
        p.write(root, b"A" * 512)
        p.close()
        p = self.make_pager(page_size=4096)  # asks for a different size
        self.assertEqual(p.page_size, 512)
        self.assertEqual(p.read(root), b"A" * 512)
        p.close()

    def test_non_minidb_file_raises(self):
        with open(self.path(), "wb") as fh:
            fh.write(b"this is definitely not a minidb file, not even close")
        with self.assertRaises(DatabaseError):
            self.make_pager()

    def test_empty_file_is_treated_as_new(self):
        with open(self.path(), "wb") as fh:
            pass
        p = self.make_pager(page_size=512)
        self.assertEqual(p.page_count, 1)
        p.close()
        with open(self.path(), "rb") as fh:
            self.assertEqual(fh.read(8), MAGIC)

    def test_file_size_must_match_page_count(self):
        p = self.make_pager(page_size=512)
        p.allocate()
        p.allocate()
        p.close()
        # truncate to a size that is not a whole number of pages
        with open(self.path(), "r+b") as fh:
            fh.truncate(512 * 2 + 1)
        with self.assertRaises(DatabaseError):
            self.make_pager()
        # and one that is too small
        with open(self.path(), "r+b") as fh:
            fh.truncate(512)
        with self.assertRaises(DatabaseError):
            self.make_pager()


class PagerAccessTests(TempDirCase):
    def test_allocate_grows_file(self):
        p = self.make_pager(page_size=512)
        a = p.allocate()
        b = p.allocate()
        self.assertEqual((a, b), (1, 2))
        self.assertEqual(p.page_count, 3)
        self.assertEqual(p.free_count, 0)
        self.assertEqual(len(os.listdir(self.dir)) >= 1, True)

    def test_allocated_page_reads_as_zeros(self):
        p = self.make_pager(page_size=512)
        a = p.allocate()
        self.assertEqual(p.read(a), b"\x00" * 512)

    def test_write_read_roundtrip(self):
        p = self.make_pager(page_size=512)
        a = p.allocate()
        data = bytes(range(256)) * 2
        p.write(a, data)
        self.assertEqual(p.read(a), data)
        p.close()
        p = self.make_pager()
        self.assertEqual(p.read(a), data)
        p.close()

    def test_out_of_range_pages_raise(self):
        p = self.make_pager(page_size=512)
        p.allocate()
        for bad in (0, -1, p.page_count, p.page_count + 5):
            with self.assertRaises(DatabaseError):
                p.read(bad)
            with self.assertRaises(DatabaseError):
                p.write(bad, b"\x00" * 512)
            with self.assertRaises(DatabaseError):
                p.free(bad)

    def test_write_wrong_length_raises(self):
        p = self.make_pager(page_size=512)
        a = p.allocate()
        with self.assertRaises(DatabaseError):
            p.write(a, b"\x00" * 511)
        with self.assertRaises(DatabaseError):
            p.write(a, b"\x00" * 513)

    def test_use_after_close_raises(self):
        p = self.make_pager(page_size=512)
        a = p.allocate()
        p.close()
        with self.assertRaises(DatabaseError):
            p.read(a)
        with self.assertRaises(DatabaseError):
            p.allocate()

    def test_close_idempotent(self):
        p = self.make_pager(page_size=512)
        p.close()
        p.close()


class PagerFreeListTests(TempDirCase):
    def test_freed_pages_are_reused_before_growth(self):
        p = self.make_pager(page_size=512)
        pages = [p.allocate() for _ in range(5)]
        count = p.page_count
        p.free(pages[1])
        p.free(pages[3])
        self.assertEqual(p.free_count, 2)
        self.assertEqual(p.page_count, count)
        # the free list is LIFO: the last freed page comes first
        self.assertEqual(p.allocate(), pages[3])
        self.assertEqual(p.allocate(), pages[1])
        self.assertEqual(p.free_count, 0)
        self.assertEqual(p.page_count, count)  # no growth
        # a reused page reads as zeros again
        self.assertEqual(p.read(pages[3]), b"\x00" * 512)

    def test_double_free_raises(self):
        p = self.make_pager(page_size=512)
        a = p.allocate()
        p.free(a)
        with self.assertRaises(DatabaseError):
            p.free(a)

    def test_free_header_raises(self):
        p = self.make_pager(page_size=512)
        with self.assertRaises(DatabaseError):
            p.free(0)

    def test_free_list_survives_reopen(self):
        p = self.make_pager(page_size=512)
        pages = [p.allocate() for _ in range(6)]
        p.write(pages[0], b"content-0".ljust(512, b"\x00"))
        p.free(pages[2])
        p.free(pages[4])
        p.free(pages[5])
        p.close()
        p = self.make_pager()
        self.assertEqual(p.free_count, 3)
        self.assertEqual(p.page_count, 7)
        # allocation pops the free list (LIFO) in the same order
        self.assertEqual(p.allocate(), pages[5])
        self.assertEqual(p.allocate(), pages[4])
        self.assertEqual(p.allocate(), pages[2])
        self.assertEqual(p.free_count, 0)
        p.close()

    def test_random_alloc_free_accounting(self):
        rnd = random.Random(11)
        p = self.make_pager(page_size=512, cache_pages=8)
        live = set()
        for i in range(500):
            if live and rnd.random() < 0.4:
                victim = rnd.choice(sorted(live))
                p.free(victim)
                live.discard(victim)
            else:
                pg = p.allocate()
                self.assertNotIn(pg, live)
                live.add(pg)
            self.assertEqual(p.page_count - 1 - p.free_count, len(live))
        # every live page is readable and writable
        for pg in live:
            p.write(pg, bytes([pg & 0xFF]) * 512)
            self.assertEqual(p.read(pg), bytes([pg & 0xFF]) * 512)
        p.close()


class PagerFreeListFastTests(TempDirCase):
    """Task 1.1a: free()/allocate() must not depend on the number of free
    pages, and a large free list must load fast on open."""

    def test_alloc_free_alloc_is_fast(self):
        # 50k allocate, 50k free, 50k allocate: under 5 s in total
        p = self.make_pager(page_size=512, cache_pages=8)
        t0 = time.perf_counter()
        pages = [p.allocate() for _ in range(50000)]
        for pg in pages:
            p.free(pg)
        for _ in range(50000):
            p.allocate()
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 5.0, "50k/50k/50k took %.2fs" % elapsed)
        self.assertEqual(p.free_count, 0)
        self.assertEqual(p.page_count, 50001)  # reused, never grew twice
        self.assertLessEqual(p.cached_pages, 8)
        p.close()

    def test_open_with_many_free_pages_is_fast(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        pages = [p.allocate() for _ in range(50000)]
        for pg in pages:
            p.free(pg)
        p.close()
        t0 = time.perf_counter()
        p2 = self.make_pager(cache_pages=8)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 2.0, "open took %.2fs" % elapsed)
        self.assertEqual(p2.free_count, 50000)
        self.assertEqual(p2.page_count, 50001)
        # the last freed page comes first (LIFO), and free pages reject reads
        with self.assertRaises(DatabaseError):
            p2.read(pages[-1])
        self.assertEqual(p2.allocate(), pages[-1])
        self.assertEqual(p2.read(pages[-1]), b"\x00" * 512)
        p2.close()


class PagerFreePageAccessTests(TempDirCase):
    def test_free_page_cannot_be_read_or_written(self):
        p = self.make_pager(page_size=512)
        a = p.allocate()
        p.write(a, b"x" * 512)
        p.free(a)
        with self.assertRaises(DatabaseError):
            p.read(a)
        with self.assertRaises(DatabaseError):
            p.write(a, b"y" * 512)
        # after reallocation it works again
        b = p.allocate()
        self.assertEqual(b, a)
        p.write(b, b"y" * 512)
        self.assertEqual(p.read(b), b"y" * 512)

    def test_double_free_after_reopen_raises(self):
        p = self.make_pager(page_size=512)
        a = p.allocate()
        p.free(a)
        p.close()
        p = self.make_pager()
        self.assertEqual(p.free_count, 1)
        with self.assertRaises(DatabaseError):
            p.free(a)
        # and reading it still raises in the reopened session
        with self.assertRaises(DatabaseError):
            p.read(a)


class PagerFreeListCorruptionTests(TempDirCase):
    """A damaged free list (loop, out-of-range number, wrong count) must
    raise DatabaseError when the file is opened, and never hang."""

    def _file_with_free_pages(self):
        """Pages 1,2,3; free 2 then 1 -> stack [2, 1], one area page (2):
        next=0 at offset 0, entries [2, 1] at offsets 4 and 8."""
        p = self.make_pager(page_size=512)
        a, b, c = p.allocate(), p.allocate(), p.allocate()
        p.free(b)
        p.free(a)
        p.close()
        return a, b, c  # 1, 2, 3

    def _patch(self, offset, value):
        with open(self.path(), "r+b") as fh:
            fh.seek(offset)
            fh.write(value.to_bytes(4, "little"))

    def test_area_loop_raises(self):
        # 130 free pages on 512-byte pages need two area pages (127 entries
        # each): page 1 -> page 2 -> 0. Make page 1 point to itself; the
        # walk must notice the loop instead of hanging.
        p = self.make_pager(page_size=512)
        pages = [p.allocate() for _ in range(131)]  # pages 1..131
        for pg in pages[:130]:
            p.free(pg)
        p.close()
        self.assertEqual(self._free_head_of_file(), 1)
        self._patch(1 * 512 + 0, 1)
        with self.assertRaises(DatabaseError):
            self.make_pager()

    def _free_head_of_file(self):
        with open(self.path(), "rb") as fh:
            fh.seek(16)
            return int.from_bytes(fh.read(4), "little")

    def test_out_of_range_entry_raises(self):
        a, b, c = self._file_with_free_pages()
        self._patch(b * 512 + 4, 999999)  # first entry of the area page
        with self.assertRaises(DatabaseError):
            self.make_pager()

    def test_wrong_count_raises(self):
        a, b, c = self._file_with_free_pages()
        self._patch(20, 3)  # header says 3, the area holds 2
        with self.assertRaises(DatabaseError):
            self.make_pager()

    def test_duplicate_entry_raises(self):
        a, b, c = self._file_with_free_pages()
        self._patch(b * 512 + 8, b)  # second entry becomes a duplicate
        with self.assertRaises(DatabaseError):
            self.make_pager()


class PagerRandomModelTests(TempDirCase):
    """Random allocate/free/write/reopen compared with a simple model:
    a LIFO stack of freed pages, a set of live pages and their contents."""

    def test_random_ops_match_model(self):
        rnd = random.Random(7)
        path = os.path.join(self.dir, "model.db")
        live, stack, data = set(), [], {}
        page_count = 1
        p = Pager(path, page_size=512, cache_pages=8)
        try:
            for i in range(600):
                roll = rnd.random()
                if roll < 0.35 or not live:
                    if stack:
                        want = stack.pop()
                    else:
                        want = page_count
                        page_count += 1
                    got = p.allocate()
                    self.assertEqual(got, want, "step %d allocate" % i)
                    live.add(got)
                    data[got] = b"\x00" * 512
                elif roll < 0.6:
                    victim = rnd.choice(sorted(live))
                    p.free(victim)
                    live.discard(victim)
                    stack.append(victim)
                    del data[victim]
                    with self.assertRaises(DatabaseError):
                        p.free(victim)  # double free
                    if rnd.random() < 0.5:
                        with self.assertRaises(DatabaseError):
                            p.read(victim)
                elif roll < 0.9:
                    pg = rnd.choice(sorted(live))
                    blob = bytes(rnd.getrandbits(8) for _ in range(512))
                    p.write(pg, blob)
                    data[pg] = blob
                    self.assertEqual(p.read(pg), blob, "step %d read" % i)
                else:
                    # reopen: counts, contents and free pages must survive
                    p.close()
                    p = Pager(path, page_size=512, cache_pages=8)
                    self.assertEqual(p.page_count, page_count)
                    self.assertEqual(p.free_count, len(stack))
                    for pg, blob in data.items():
                        self.assertEqual(p.read(pg), blob)
                    for pg in stack:
                        with self.assertRaises(DatabaseError):
                            p.read(pg)
        finally:
            p.close()


class PagerCacheTests(TempDirCase):
    def test_cache_never_exceeds_limit(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        pages = [p.allocate() for _ in range(40)]
        for pg in pages:
            p.read(pg)
            p.write(pg, b"\x01" * 512)
            self.assertLessEqual(p.cached_pages, 8)
        # churn with interleaved reads of old pages
        for i in range(200):
            p.read(pages[i % 40])
            self.assertLessEqual(p.cached_pages, 8)

    def test_minimum_cache_of_8_works(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        pages = [p.allocate() for _ in range(30)]
        for pg in pages:
            p.write(pg, bytes([pg & 0xFF]) * 512)
        for pg in pages:
            self.assertEqual(p.read(pg), bytes([pg & 0xFF]) * 512)
        self.assertLessEqual(p.cached_pages, 8)

    def test_dirty_pages_survive_eviction(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        keep = p.allocate()
        p.write(keep, b"precious" + b"\x00" * (512 - 8))
        others = [p.allocate() for _ in range(20)]
        for pg in others:  # evict `keep` through the cache
            p.read(pg)
        self.assertLess(p.cached_pages, 9)
        p.close()
        p = self.make_pager()
        self.assertEqual(p.read(keep), b"precious" + b"\x00" * (512 - 8))
        p.close()

    def test_stats(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        st = p.stats
        self.assertEqual(set(st), {"reads", "writes", "hits"})
        a = p.allocate()  # zero-fill = one write
        writes0 = p.stats["writes"]
        self.assertEqual(writes0, st["writes"] + 1)
        p.read(a)
        reads0 = p.stats["reads"]
        p.read(a)  # cached
        self.assertEqual(p.stats["reads"], reads0)
        self.assertEqual(p.stats["hits"], st["hits"] + 1)


if __name__ == "__main__":
    unittest.main()