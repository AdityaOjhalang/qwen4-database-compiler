"""Random multi-life crash test (task 1.2b follow-up).

Problem 1: with several lives in a row (work, crash, reopen, more work,
crash ...), random rollbacks and wal_autocheckpoint values, the database
ends up unopenable ("damaged log: ...", "page number out of range").
Problem 2: a copy of the two database files taken while the database is
open (after a commit or in the middle of a transaction) sometimes does
not open with the last committed state.

This test runs random lives under the crash simulation: every life does
random transactions against a model, then the process dies (the unsynced
writes are lost, kept or torn). After the crash the database is reopened
with a clean vfs and must show exactly the state after the last completed
commit. The second test copies the two files while the database is open
and opens the copy. The last two tests cover the checkpoint windows
deterministically: a crash at every step of a commit whose automatic
checkpoint fires inside it, and a crash with a large free list (the
FREECOPY record carries the whole stack).
"""

import os
import random
import shutil
import tempfile
import unittest

try:
    from test_crash import SimVfs, SimCrash, Model, read_state
except ImportError:  # imported as part of the package
    from .test_crash import SimVfs, SimCrash, Model, read_state

from minidb.pager import Pager


def state_of(model):
    """A frozen snapshot of the model: (page_count, live dict copy,
    sorted free stack)."""
    return (model.page_count, dict(model.live), sorted(model.stack))


class MultiLifeCrashTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="minidb-random-")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def path(self, name):
        return os.path.join(self.dir, name)

    def open_clean(self, path):
        return Pager(path, page_size=512, cache_pages=8,
                     wal_autocheckpoint=0)

    def test_random_lives_with_crashes(self):
        """Several lives in a row: work, crash (the process dies), reopen
        with a clean vfs and verify, work on, crash, ... The state after
        every crash must be exactly the state after the last completed
        commit."""
        for run in range(12):
            rnd = random.Random(9000 + run)
            path = self.path("lives%d.db" % run)
            auto = rnd.choice([0, 5, 10, 50, 1000])
            model = Model()
            expected = state_of(model)  # after the last completed commit
            for life in range(rnd.randrange(2, 6)):
                sim = SimVfs(seed=run * 100 + life)
                tx = False
                snap = None
                crashed = False
                in_commit = False
                allowed = [expected]
                try:
                    p = Pager(path, page_size=512, cache_pages=8, vfs=sim,
                              wal_autocheckpoint=auto)
                    steps = rnd.randrange(10, 60)
                    for step in range(steps):
                        r = rnd.random()
                        if r < 0.10:
                            if not tx:
                                p.begin()
                                tx = True
                                snap = model.copy()
                        elif r < 0.30:
                            if not tx:
                                tx = True
                                snap = model.copy()
                            pg = p.allocate()
                            self.assertEqual(pg, model.allocate(),
                                             "run %d life %d step %d" %
                                             (run, life, step))
                        elif r < 0.52 and model.live:
                            if not tx:
                                tx = True
                                snap = model.copy()
                            pg = rnd.choice(sorted(model.live))
                            blob = bytes(rnd.getrandbits(8)
                                         for _ in range(512))
                            p.write(pg, blob)
                            model.write(pg, blob)
                        elif r < 0.62 and model.live:
                            if not tx:
                                tx = True
                                snap = model.copy()
                            victim = rnd.choice(sorted(model.live))
                            p.free(victim)
                            model.free(victim)
                        elif r < 0.76:
                            if tx:
                                in_commit = True
                                p.commit()
                                in_commit = False
                                tx = False
                                snap = None
                                expected = state_of(model)
                                allowed = [expected]
                        elif r < 0.84:
                            if tx:
                                p.rollback()
                                model = snap.copy()
                                tx = False
                                snap = None
                        elif r < 0.92:
                            if not tx:
                                p.checkpoint()
                        else:
                            if model.live:
                                pg = rnd.choice(sorted(model.live))
                                self.assertEqual(p.read(pg), model.live[pg])
                        # the process may die at any moment
                        if rnd.random() < 0.06:
                            sim.force_crash()
                            crashed = True
                            break
                except SimCrash:
                    crashed = True
                    if in_commit:
                        # a crash inside commit() may leave the state
                        # before or after that commit - never a mix
                        allowed = [state_of(snap), state_of(model)]
                finally:
                    if not crashed:
                        try:
                            sim.force_crash()
                        except SimCrash:
                            pass
                    if tx and not in_commit:
                        # the uncommitted transaction is not in the
                        # database: the model goes back to its start
                        model = snap.copy()
                    sim.dispose()
                # reopen with a clean vfs: exactly the last committed state
                p2 = self.open_clean(path)
                try:
                    st = read_state(p2)
                    self.assertTrue(
                        any(st == a for a in allowed),
                        "run %d life %d: state after crash %r not in %r"
                        % (run, life, st, allowed))
                finally:
                    p2.close()
                # the next life continues on the recovered database
                # (the model is the source of truth; p2 is closed again)

    def test_copy_while_open(self):
        """A copy of the two files taken while the database is open - after
        a commit or in the middle of a transaction - must open with the
        last committed state."""
        for run in range(12):
            rnd = random.Random(9500 + run)
            base = self.path("copy%d.db" % run)
            auto = rnd.choice([0, 5, 50, 1000])
            p = Pager(base, page_size=512, cache_pages=8,
                      wal_autocheckpoint=auto)
            model = Model()
            expected = state_of(model)
            tx = False
            snap = None
            try:
                for step in range(80):
                    r = rnd.random()
                    if r < 0.10:
                        if not tx:
                            p.begin()
                            tx = True
                            snap = model.copy()
                    elif r < 0.30:
                        if not tx:
                            tx = True
                            snap = model.copy()
                        pg = p.allocate()
                        self.assertEqual(pg, model.allocate())
                    elif r < 0.52 and model.live:
                        if not tx:
                            tx = True
                            snap = model.copy()
                        pg = rnd.choice(sorted(model.live))
                        blob = bytes(rnd.getrandbits(8)
                                     for _ in range(512))
                        p.write(pg, blob)
                        model.write(pg, blob)
                    elif r < 0.62 and model.live:
                        if not tx:
                            tx = True
                            snap = model.copy()
                        victim = rnd.choice(sorted(model.live))
                        p.free(victim)
                        model.free(victim)
                    elif r < 0.78:
                        if tx:
                            p.commit()
                            tx = False
                            snap = None
                            expected = state_of(model)
                    elif r < 0.86:
                        if tx:
                            p.rollback()
                            model = snap.copy()
                            tx = False
                            snap = None
                    elif r < 0.92:
                        if not tx:
                            p.checkpoint()
                    # copy the two files at this quiet moment
                    if rnd.random() < 0.25:
                        out = base + ".copy"
                        shutil.copyfile(base, out)
                        if os.path.exists(base + "-wal"):
                            shutil.copyfile(base + "-wal", out + "-wal")
                        try:
                            p2 = self.open_clean(out)
                            try:
                                st = read_state(p2)
                                self.assertEqual(
                                    st, expected,
                                    "run %d step %d: copy while open" %
                                    (run, step))
                            finally:
                                p2.close()
                        finally:
                            for f in (out, out + "-wal"):
                                if os.path.exists(f):
                                    os.unlink(f)
            finally:
                p.close()


class CheckpointWindowTests(unittest.TestCase):
    """The checkpoint windows of the new design, crashed deterministically:
    the FREECOPY record is synced before the main file is touched, the
    main file is synced before the log is cut, and the cut is synced
    before the next transaction appends. A crash at any single step must
    still give the state before or after the commit."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="minidb-window-")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def path(self, name="test.db"):
        return os.path.join(self.dir, name)

    def save_files(self):
        out = {}
        for p in (self.path(), self.path() + "-wal"):
            if os.path.exists(p):
                with open(p, "rb") as fh:
                    out[p] = fh.read()
        return out

    def restore_files(self, saved):
        for p in (self.path(), self.path() + "-wal"):
            if p in saved:
                with open(p, "wb") as fh:
                    fh.write(saved[p])
            elif os.path.exists(p):
                os.unlink(p)

    def test_crash_at_every_step_of_autocheckpoint_commit(self):
        model = Model()
        p = Pager(self.path(), page_size=512, cache_pages=8,
                  wal_autocheckpoint=5)
        for i in range(3):
            for _ in range(3):
                pg = model.allocate()
                p.allocate()
                blob = bytes([0xA0 + i]) * 512
                p.write(pg, blob)
                model.write(pg, blob)
            p.commit()
        p.close()
        base = model.copy()
        saved = self.save_files()

        blob = b"C" * 512
        victim = sorted(base.live)[0]

        def risky(p):
            p.begin()
            for _ in range(6):       # past the checkpoint threshold
                pg = p.allocate()
                p.write(pg, blob)
            p.free(victim)
            p.commit()               # the checkpoint fires inside here

        after = base.copy()
        for _ in range(6):
            after.write(after.allocate(), blob)
        after.free(victim)

        # how many vfs steps the whole thing takes
        sim = SimVfs(seed=0)
        p = Pager(self.path(), page_size=512, cache_pages=8, vfs=sim,
                  wal_autocheckpoint=5)
        risky(p)
        total = sim.step_count
        sim.dispose()
        self.assertGreater(total, 10)

        for k in range(-1, total):
            self.restore_files(saved)
            sim = SimVfs(seed=1000 + k)
            sim.crash_at = (k if k >= 0 else None)
            try:
                p = Pager(self.path(), page_size=512, cache_pages=8,
                          vfs=sim, wal_autocheckpoint=5)
                risky(p)
                if k < 0:
                    sim.force_crash()
            except SimCrash:
                pass
            finally:
                sim.dispose()
            p2 = Pager(self.path(), page_size=512, cache_pages=8,
                       wal_autocheckpoint=0)
            try:
                st = read_state(p2)
                self.assertTrue(
                    st == base.state() or st == after.state(),
                    "crash at step %d: neither the state before nor "
                    "the state after the commit" % k)
            finally:
                p2.close()

    def test_crash_with_many_free_pages(self):
        """A large free list survives crashes: the FREECOPY record
        carries the whole stack, the area in the main file carries it
        too, and recovery rebuilds the exact LIFO order."""
        path = self.path("big.db")
        n = 2000
        sim = SimVfs(seed=7)
        p = Pager(path, page_size=512, cache_pages=8, vfs=sim,
                  wal_autocheckpoint=0)
        pages = [p.allocate() for _ in range(n)]
        for pg in pages[:-1]:
            p.free(pg)
        p.commit()
        # crash before any checkpoint: the log carries the whole
        # transaction, the main file is still the header page
        try:
            sim.force_crash()
        except SimCrash:
            pass
        sim.dispose()
        p = Pager(path, page_size=512, cache_pages=8,
                  wal_autocheckpoint=0)
        self.assertEqual(p.page_count, n + 1)
        self.assertEqual(p.free_count, n - 1)
        self.assertEqual(p.allocate(), pages[n - 2])  # LIFO: last freed
        p.close()
        # crash after a checkpoint: the main file holds the area, the
        # log is empty
        sim = SimVfs(seed=8)
        p = Pager(path, page_size=512, cache_pages=8, vfs=sim,
                  wal_autocheckpoint=0)
        p.checkpoint()
        p.begin()
        pg = p.allocate()
        p.write(pg, b"q" * 512)
        p.commit()
        try:
            sim.force_crash()
        except SimCrash:
            pass
        sim.dispose()
        p = Pager(path, page_size=512, cache_pages=8,
                  wal_autocheckpoint=0)
        try:
            # n-1 pages were freed; the first session popped one, the
            # committed transaction of the second session popped one
            self.assertEqual(p.page_count, n + 1)
            self.assertEqual(p.free_count, n - 3)
            self.assertEqual(p.read(pg), b"q" * 512)
            self.assertEqual(p.allocate(), pages[n - 4])
        finally:
            p.close()


if __name__ == "__main__":
    unittest.main()