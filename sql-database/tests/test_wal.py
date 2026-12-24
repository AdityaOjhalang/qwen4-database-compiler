"""Tests for the write-ahead log and transactions (task 1.2a)."""

import os
import random
import shutil
import tempfile
import unittest

from minidb import DatabaseError
from minidb import wal
from minidb.btree import BTree
from minidb.pager import Pager
from minidb.vfs import OsVfs


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="minidb-wal-")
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

    def wal_path(self, name="test.db"):
        return self.path(name) + "-wal"

    def wal_size(self, name="test.db"):
        p = self.wal_path(name)
        return os.path.getsize(p) if os.path.exists(p) else 0

    def make_pager(self, name="test.db", **kw):
        p = Pager(self.path(name), **kw)
        self._pagers.append(p)
        return p


class SyncCountingVfs:
    """Wraps a vfs and counts sync() calls on every file it opens."""

    def __init__(self, inner):
        self._inner = inner
        self.syncs = 0

    def open(self, path):
        f = self._inner.open(path)
        outer = self
        orig = f.sync

        def sync():
            outer.syncs += 1
            return orig()

        f.sync = sync
        return f

    def exists(self, path):
        return self._inner.exists(path)

    def delete(self, path):
        return self._inner.delete(path)


class WalApiTests(TempDirCase):
    def test_transaction_api_errors(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        self.assertFalse(p.in_transaction)
        with self.assertRaises(DatabaseError):
            p.commit()
        with self.assertRaises(DatabaseError):
            p.rollback()
        p.begin()
        self.assertTrue(p.in_transaction)
        with self.assertRaises(DatabaseError):
            p.begin()            # begin inside a transaction
        with self.assertRaises(DatabaseError):
            p.checkpoint()       # not inside a transaction
        p.rollback()
        self.assertFalse(p.in_transaction)
        with self.assertRaises(DatabaseError):
            p.rollback()         # rollback without a transaction
        # a change starts an implicit transaction; commit() ends it
        p.allocate()
        self.assertTrue(p.in_transaction)
        with self.assertRaises(DatabaseError):
            p.begin()            # the implicit transaction is one too
        p.commit()
        self.assertFalse(p.in_transaction)
        with self.assertRaises(DatabaseError):
            p.commit()
        p.close()

    def test_implicit_transaction_started_by_every_change(self):
        for change in ("allocate", "free", "write"):
            p = self.make_pager(name="imp-%s.db" % change,
                                page_size=512, cache_pages=8)
            pg = p.allocate()
            p.write(pg, b"x" * 512)
            p.commit()
            self.assertFalse(p.in_transaction)
            p.begin()
            if change == "allocate":
                p.allocate()
            elif change == "free":
                p.free(pg)
            else:
                p.write(pg, b"y" * 512)
            self.assertTrue(p.in_transaction, change)
            p.rollback()
            self.assertFalse(p.in_transaction)
            p.close()

    def test_commit_without_changes_writes_nothing(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        p.allocate()
        p.commit()
        size0 = self.wal_size()
        self.assertGreater(size0, 0)
        p.begin()
        p.commit()               # an empty transaction logs nothing
        self.assertEqual(self.wal_size(), size0)
        p.close()
        self.assertEqual(self.wal_size(), 0)

    def test_close_commits_implicit_and_rolls_back_explicit(self):
        # an implicit transaction survives close()
        p = self.make_pager(page_size=512, cache_pages=8)
        a = p.allocate()
        p.write(a, b"I" * 512)
        p.close()
        p = self.make_pager()
        self.assertEqual(p.read(a), b"I" * 512)
        p.close()
        # an explicit transaction is rolled back by close()
        p = self.make_pager()
        p.begin()
        b = p.allocate()
        p.write(b, b"E" * 512)
        p.close()
        p = self.make_pager()
        self.assertEqual(p.page_count, 2)
        with self.assertRaises(DatabaseError):
            p.read(b)
        p.close()

    def test_no_log_content_after_close(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        pg = p.allocate()
        p.write(pg, b"z" * 512)
        p.close()                # commits the implicit transaction
        self.assertEqual(self.wal_size(), 0)
        # a rolled-back transaction leaves nothing behind either
        p = self.make_pager()
        p.begin()
        p.allocate()
        p.rollback()
        p.close()
        self.assertEqual(self.wal_size(), 0)
        # and a pager that never changed anything leaves no log either
        p = self.make_pager()
        p.close()
        self.assertEqual(self.wal_size(), 0)


class WalCommitTests(TempDirCase):
    def test_main_file_untouched_between_checkpoints(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        a = p.allocate()
        p.write(a, b"A" * 512)
        p.close()
        with open(self.path(), "rb") as fh:
            before = fh.read()
        p = self.make_pager()
        b = p.allocate()
        p.write(b, b"B" * 512)
        p.commit()               # no checkpoint: the main file must not move
        with open(self.path(), "rb") as fh:
            self.assertEqual(fh.read(), before)
        p.checkpoint()
        with open(self.path(), "rb") as fh:
            self.assertNotEqual(fh.read(), before)
        p.close()
        p = self.make_pager()
        self.assertEqual(p.read(a), b"A" * 512)
        self.assertEqual(p.read(b), b"B" * 512)
        p.close()

    def test_commit_syncs_once_without_checkpoint(self):
        cvfs = SyncCountingVfs(self.vfs)
        p = Pager(self.path(), page_size=512, cache_pages=8, vfs=cvfs,
                  wal_autocheckpoint=0)
        self._pagers.append(p)
        p.begin()
        pg = p.allocate()
        p.write(pg, b"x" * 512)
        syncs0 = cvfs.syncs
        p.commit()
        self.assertEqual(cvfs.syncs - syncs0, 1,
                         "commit without checkpoint synced %d times"
                         % (cvfs.syncs - syncs0))
        p.close()

    def test_page_count_and_free_list_are_part_of_the_transaction(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        pages = [p.allocate() for _ in range(4)]
        p.commit()
        p.begin()
        p.free(pages[1])
        p.free(pages[3])
        self.assertEqual(p.free_count, 2)
        p.rollback()
        self.assertEqual(p.free_count, 0)
        p.begin()
        p.free(pages[1])
        p.commit()
        p.close()
        p = self.make_pager()
        self.assertEqual(p.free_count, 1)
        with self.assertRaises(DatabaseError):
            p.read(pages[1])
        # the free list is LIFO across the reopen: last freed first
        self.assertEqual(p.allocate(), pages[1])
        p.close()

    def test_grown_file_visible_after_reopen(self):
        # a committed transaction grows the file; the main file is only
        # extended at the checkpoint, the log carries the pages meanwhile
        p = self.make_pager(page_size=512, cache_pages=8)
        p.begin()
        a = p.allocate()
        p.write(a, b"A" * 512)
        p.commit()
        p.close()                # checkpoint extends the main file
        p = self.make_pager()
        self.assertEqual(p.page_count, 2)
        self.assertEqual(p.read(a), b"A" * 512)
        p.close()

    def test_uncommitted_changes_visible_inside_then_gone(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        a = p.allocate()
        p.write(a, b"A" * 512)
        p.commit()
        p.begin()
        p.write(a, b"B" * 512)
        self.assertEqual(p.read(a), b"B" * 512)
        p.rollback()
        self.assertEqual(p.read(a), b"A" * 512)
        p.close()
        p = self.make_pager()
        self.assertEqual(p.read(a), b"A" * 512)
        p.close()


class WalRollbackTests(TempDirCase):
    def test_rollback_restores_everything(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        base = p.allocate()
        p.write(base, b"base" + b"\0" * (512 - 4))
        p.free(p.allocate())     # a free page to pop later
        p.commit()
        p.begin()
        grown = p.allocate()     # pops the free page
        grown2 = p.allocate()    # grows the file
        p.write(grown, b"g" * 512)
        p.write(grown2, b"h" * 512)
        p.free(base)
        p.rollback()
        self.assertEqual(p.page_count, 3)
        self.assertEqual(p.free_count, 1)
        self.assertEqual(p.read(base), b"base" + b"\0" * (512 - 4))
        # the free list is back to its old shape: LIFO, the page that was
        # free before the transaction pops first
        self.assertEqual(p.allocate(), grown)
        p.write(grown, b"n" * 512)
        self.assertEqual(p.read(grown), b"n" * 512)
        p.close()
        p = self.make_pager()
        self.assertEqual(p.page_count, 3)
        self.assertEqual(p.free_count, 0)
        self.assertEqual(p.read(base), b"base" + b"\0" * (512 - 4))
        self.assertEqual(p.read(grown), b"n" * 512)
        p.close()

    def test_rollback_keeps_previous_commits(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        p.begin()
        a = p.allocate()
        p.write(a, b"A" * 512)
        p.commit()
        p.begin()
        b = p.allocate()
        p.write(b, b"B" * 512)
        p.rollback()             # the log is cut back to the savepoint
        self.assertEqual(p.read(a), b"A" * 512)
        p.close()
        p = self.make_pager()
        self.assertEqual(p.read(a), b"A" * 512)
        self.assertEqual(p.page_count, 2)
        with self.assertRaises(DatabaseError):
            p.read(b)
        p.close()

    def test_btree_works_after_rollback(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        t = BTree.create(p)
        for i in range(60):
            t.put(b"k%03d" % i, b"v%03d" % i)
        t.check()
        snapshot = list(t.scan())
        p.commit()               # end the implicit transaction
        p.begin()
        for i in range(60, 90):
            t.put(b"k%03d" % i, b"v%03d" % i)
            self.assertTrue(t.delete(b"k%03d" % (i - 30)))
        t.check()
        p.rollback()
        t.check()
        self.assertEqual(list(t.scan()), snapshot)
        # and the tree keeps working inside a later transaction
        p.begin()
        for i in range(60, 90):
            t.put(b"k%03d" % i, b"v%03d" % i)
        p.commit()
        t.check()
        self.assertEqual(len(list(t.scan())), 90)
        p.close()
        p = self.make_pager()
        t = BTree(p, t.root)
        t.check()
        self.assertEqual(len(list(t.scan())), 90)
        p.close()


class WalCheckpointTests(TempDirCase):
    def test_checkpoint_copies_the_log_into_the_main_file(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        a = p.allocate()
        p.write(a, b"A" * 512)
        p.commit()
        self.assertGreater(self.wal_size(), 0)
        p.checkpoint()
        self.assertEqual(self.wal_size(), 0)
        # the page really is in the main file now
        with open(self.path(), "rb") as fh:
            fh.seek(a * 512)
            self.assertEqual(fh.read(512), b"A" * 512)
        self.assertEqual(p.read(a), b"A" * 512)
        p.close()
        p = self.make_pager()
        self.assertEqual(p.read(a), b"A" * 512)
        p.close()

    def test_autocheckpoint_bounds_the_log(self):
        p = self.make_pager(page_size=512, cache_pages=8,
                            wal_autocheckpoint=20)
        for i in range(300):
            pg = p.allocate()
            p.write(pg, b"z" * 512)
            p.commit()
            size = self.wal_size()
            self.assertLess(size, 12 * 1024,
                            "log grew to %d bytes at commit %d" % (size, i))
        p.close()
        self.assertEqual(self.wal_size(), 0)
        p = self.make_pager()
        self.assertEqual(p.page_count, 301)
        p.close()

    def test_autocheckpoint_zero_never_copies(self):
        p = self.make_pager(page_size=512, cache_pages=8,
                            wal_autocheckpoint=0)
        for i in range(50):
            pg = p.allocate()
            p.write(pg, b"y" * 512)
            p.commit()
        self.assertGreater(self.wal_size(), 50 * 500)
        p.checkpoint()
        self.assertEqual(self.wal_size(), 0)
        for i in range(5):
            pg = p.allocate()
            p.write(pg, b"x" * 512)
            p.commit()
        self.assertGreater(self.wal_size(), 0)
        p.close()
        self.assertEqual(self.wal_size(), 0)
        p = self.make_pager()
        self.assertEqual(p.page_count, 56)
        p.close()


class WalBigTransactionTests(TempDirCase):
    def test_big_transaction_beyond_the_cache(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        n = 300
        expect = {}
        p.begin()
        for i in range(n):
            pg = p.allocate()
            blob = bytes([(i * 7) & 0xFF]) * 512
            p.write(pg, blob)
            expect[pg] = blob
            self.assertLessEqual(p.cached_pages, 8)
        self.assertEqual(p.page_count, n + 1)
        p.commit()
        for pg, blob in expect.items():
            self.assertEqual(p.read(pg), blob)
        p.close()
        p = self.make_pager()
        self.assertEqual(p.page_count, n + 1)
        for pg, blob in expect.items():
            self.assertEqual(p.read(pg), blob, "page %d lost" % pg)
        p.close()

    def test_big_transaction_rollback(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        base = p.allocate()
        p.write(base, b"base" + b"\0" * (512 - 4))
        p.commit()
        p.begin()
        for i in range(200):
            pg = p.allocate()
            p.write(pg, bytes([i & 0xFF]) * 512)
            self.assertLessEqual(p.cached_pages, 8)
        p.rollback()
        self.assertEqual(p.page_count, 2)
        self.assertEqual(p.free_count, 0)
        self.assertEqual(p.read(base), b"base" + b"\0" * (512 - 4))
        # the pages the transaction grew are gone and reusable
        pg = p.allocate()
        self.assertEqual(pg, 2)
        p.write(pg, b"x" * 512)
        self.assertEqual(p.read(pg), b"x" * 512)
        p.close()
        p = self.make_pager()
        self.assertEqual(p.page_count, 3)
        p.close()


class WalCopyTests(TempDirCase):
    def test_copy_between_commits(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        a = p.allocate()
        p.write(a, b"A" * 512)
        p.commit()               # synced; the main file is still 1 page
        b = p.allocate()         # grows the committed state to 3 pages
        p.write(b, b"B" * 512)
        p.commit()
        # copy the two files as they are between checkpoints
        db2 = self.path("copy.db")
        shutil.copy(self.path(), db2)
        shutil.copy(self.wal_path(), db2 + "-wal")
        p2 = self.make_pager(name="copy.db", cache_pages=8)
        self.assertEqual(p2.page_count, 3)
        self.assertEqual(p2.read(a), b"A" * 512)
        self.assertEqual(p2.read(b), b"B" * 512)   # only in the log
        p2.close()
        p.close()

    def test_incomplete_transaction_ignored(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        a = p.allocate()
        p.write(a, b"A" * 512)
        p.commit()
        p.close()
        # a valid PAGE record and META with no COMMIT: a transaction that
        # never finished (in 1.2b's world: a crash mid-commit)
        with open(self.wal_path(), "ab") as fh:
            fh.write(wal.page_record(2, b"C" * 512))
            fh.write(wal.meta_record(3, [(wal.OP_ALLOC_GROW, 2)]))
            fh.flush()
        p2 = self.make_pager()
        self.assertEqual(p2.page_count, 2)
        with self.assertRaises(DatabaseError):
            p2.read(2)
        p2.close()
        # the tail was cut away: the log holds no content any more
        self.assertEqual(self.wal_size(), 0)
        p2 = self.make_pager()
        self.assertEqual(p2.read(a), b"A" * 512)
        p2.close()

    def test_damaged_log_uses_commits_before_the_damage(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        a = p.allocate()
        p.write(a, b"A" * 512)
        p.commit()
        b = p.allocate()
        p.write(b, b"B" * 512)
        p.commit()
        # copy the two files, then damage the copy's log near its end
        # (inside the second transaction)
        db2 = self.path("dmg.db")
        shutil.copy(self.path(), db2)
        shutil.copy(self.wal_path(), db2 + "-wal")
        with open(db2 + "-wal", "r+b") as fh:
            size = fh.seek(0, os.SEEK_END)
            fh.seek(size - 30)
            byte = fh.read(1)
            fh.seek(size - 30)
            fh.write(bytes([byte[0] ^ 0xFF]))
        p2 = self.make_pager(name="dmg.db", cache_pages=8)
        self.assertEqual(p2.page_count, 2)
        self.assertEqual(p2.read(a), b"A" * 512)
        with self.assertRaises(DatabaseError):
            p2.read(b)           # page 2 is beyond the recovered count
        p2.close()
        p2 = self.make_pager(name="dmg.db")   # and the state sticks
        self.assertEqual(p2.page_count, 2)
        self.assertEqual(p2.read(a), b"A" * 512)
        p2.close()
        p.close()


class WalSmallTransactionTests(TempDirCase):
    def test_small_transaction_with_50000_free_pages(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        pages = [p.allocate() for _ in range(50001)]
        for pg in pages[:-1]:
            p.free(pg)
        p.commit()               # the free list is part of the transaction
        p.checkpoint()           # the base file now holds 50000 free pages
        self.assertEqual(p.free_count, 50000)
        self.assertEqual(p.page_count, 50002)
        # a small transaction writes only a few pages to the log
        p.begin()
        p.write(pages[-1], b"q" * 512)
        p.commit()
        size = self.wal_size()
        self.assertLess(size, 4 * 512,
                        "a small transaction wrote %d log bytes" % size)
        p.close()
        p = self.make_pager()
        self.assertEqual(p.free_count, 50000)
        self.assertEqual(p.read(pages[-1]), b"q" * 512)
        p.close()


class WalModelTests(TempDirCase):
    """Random transactions, rollbacks, checkpoints and reopens compared
    with a model: a LIFO stack of free pages, the live pages with their
    contents, and the page count."""

    def test_random_transactions_match_model(self):
        rnd = random.Random(101)
        path = self.path("model.db")

        page_count = 1
        stack = []          # free pages, LIFO
        live = {}           # page -> bytes
        tx = None           # None | "implicit" | "explicit"
        snap = None         # model state at begin()

        def model_begin(kind):
            nonlocal tx, snap
            tx = kind
            snap = (page_count, list(stack), dict(live))

        def model_rollback():
            nonlocal page_count, stack, live, tx
            page_count, stack, live = snap
            tx = None

        p = Pager(path, page_size=512, cache_pages=8, wal_autocheckpoint=10)
        self._pagers.append(p)
        for i in range(600):
            r = rnd.random()
            if r < 0.08:
                if tx is None:
                    p.begin()
                    model_begin("explicit")
                else:
                    with self.assertRaises(DatabaseError):
                        p.begin()
            elif r < 0.22:
                # allocate + write
                if tx is None:
                    model_begin("implicit")
                if stack:
                    want = stack.pop()
                else:
                    want = page_count
                    page_count += 1
                got = p.allocate()
                self.assertEqual(got, want, "step %d allocate" % i)
                blob = bytes(rnd.getrandbits(8) for _ in range(512))
                p.write(got, blob)
                live[want] = blob
            elif r < 0.32:
                # free
                if live and tx is None:
                    model_begin("implicit")
                if live:
                    victim = rnd.choice(sorted(live))
                    p.free(victim)
                    stack.append(victim)
                    del live[victim]
                    with self.assertRaises(DatabaseError):
                        p.free(victim)
            elif r < 0.44:
                # write
                if live:
                    pg = rnd.choice(sorted(live))
                    if tx is None:
                        model_begin("implicit")
                    blob = bytes(rnd.getrandbits(8) for _ in range(512))
                    p.write(pg, blob)
                    live[pg] = blob
            elif r < 0.54:
                # commit
                if tx is not None:
                    p.commit()
                    tx = None
                else:
                    with self.assertRaises(DatabaseError):
                        p.commit()
            elif r < 0.64:
                # rollback
                if tx is not None:
                    p.rollback()
                    model_rollback()
                else:
                    with self.assertRaises(DatabaseError):
                        p.rollback()
            elif r < 0.70:
                # checkpoint
                if tx is None:
                    p.checkpoint()
                else:
                    with self.assertRaises(DatabaseError):
                        p.checkpoint()
            elif r < 0.80:
                # every live page reads back its content
                for pg in sorted(live):
                    self.assertEqual(p.read(pg), live[pg],
                                     "step %d read page %d" % (i, pg))
            elif r < 0.86:
                # free pages reject reads
                for pg in sorted(stack)[:5]:
                    with self.assertRaises(DatabaseError):
                        p.read(pg)
            else:
                # reopen: close() commits an implicit and rolls back an
                # explicit transaction, then checkpoints
                if tx == "explicit":
                    model_rollback()
                tx = None
                p.close()
                p = Pager(path, page_size=512, cache_pages=8,
                          wal_autocheckpoint=10)
                self._pagers.append(p)
                self.assertEqual(p.page_count, page_count,
                                 "step %d reopen page_count" % i)
                self.assertEqual(p.free_count, len(stack),
                                 "step %d reopen free_count" % i)
                for pg, blob in live.items():
                    self.assertEqual(p.read(pg), blob,
                                     "step %d reopen read %d" % (i, pg))
                for pg in stack:
                    with self.assertRaises(DatabaseError):
                        p.read(pg)
            # invariants after every step
            self.assertEqual(p.page_count, page_count,
                             "step %d page_count" % i)
            self.assertEqual(p.free_count, len(stack),
                             "step %d free_count" % i)
            self.assertEqual(p.in_transaction, tx is not None,
                             "step %d in_transaction" % i)
        # the end: close (commit/roll back) and verify the final state
        if tx == "explicit":
            model_rollback()
        p.close()
        p = Pager(path, page_size=512, cache_pages=8, wal_autocheckpoint=10)
        self._pagers.append(p)
        self.assertEqual(p.page_count, page_count)
        self.assertEqual(p.free_count, len(stack))
        for pg, blob in live.items():
            self.assertEqual(p.read(pg), blob)
        p.close()


if __name__ == "__main__":
    unittest.main()