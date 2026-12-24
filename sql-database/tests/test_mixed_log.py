"""Old and new log bytes mixed by a crash (task 1.2b follow-up).

The disk history of the runs that still failed (about 1 in 5000):

- the main file was complete and had no unsynced writes at the moment of
  the crash, so it was undamaged;
- an earlier crash had left the tail of an unfinished transaction in the
  log. The next open truncated the log to the end of the last commit -
  WITHOUT a sync yet - wrote a new transaction over the same offsets and
  then began a checkpoint, when the power went off:
      truncate E; write 528 bytes at E; write 32 at E+528; write 16 at
      E+560
- after the crash the unsynced operations were lost and kept, in any
  combination: the truncate was lost, so the OLD tail bytes were still
  behind or between the new ones.

Old intact records (their CRCs are still valid) glued onto the new
bytes could parse as a transaction that never existed: wrong free-list
operations or wrong page contents got committed, or the replay raised
and the open died with the misleading "damaged database" error.

The fix has two parts, each pinned by a test here:

1. The recovery cut is SYNCED before the session appends anything, so
   the real log file ends exactly at the end of the last complete
   transaction: no old bytes exist at or beyond any offset a later
   transaction appends to, and gluing cannot happen.
2. A transaction verifies against its META: every PAGE record must hold
   exactly the image the META names (newest record per page), which
   also catches the version mix inside one session - an in-place update
   a crash lost while the original append was kept would otherwise
   commit an intermediate page version that is neither the state before
   nor the state after the commit.

The tests: one builds the historical mixed state directly, byte by
byte; one tries EVERY combination of lost and kept operations for short
histories (not only random ones); the last runs 10000 fast random
crash lives on an in-memory vfs.
"""

import itertools
import random
import unittest
import zlib

try:
    from test_crash import SimVfs, SimCrash, Model, read_state
except ImportError:  # imported as part of the package
    from .test_crash import SimVfs, SimCrash, Model, read_state

from minidb import wal
from minidb.pager import Pager

PS = 512
PAGE_LEN = 12 + 4 + PS          # 528: one PAGE record
META_WRITE_ONLY = 12 + 4 + 4 + 4 + 8  # 32: page_count, n_ops=0, n_img,
#                                      1 pair; the 12-byte record header


def img(data):
    return zlib.crc32(data) & 0xFFFFFFFF


# ---------------------------------------------------------------------------
# an in-memory vfs: fast enough for 10000 crash runs

class MemFile:
    """A file as a bytearray; no disk, no fsync."""

    def __init__(self):
        self._img = bytearray()

    def read_at(self, offset, n):
        if offset >= len(self._img):
            return b""
        return bytes(self._img[offset:min(offset + n, len(self._img))])

    def write_at(self, offset, data):
        if offset + len(data) > len(self._img):
            self._img.extend(b"\0" * (offset + len(data) - len(self._img)))
        self._img[offset:offset + len(data)] = data

    def truncate(self, size):
        if size < len(self._img):
            del self._img[size:]
        else:
            self._img.extend(b"\0" * (size - len(self._img)))

    def size(self):
        return len(self._img)

    def sync(self):
        pass   # the image IS the disk

    def lock(self):
        return True

    def close(self):
        pass


class MemVfs:
    """A vfs over MemFiles; the files live as long as the vfs."""

    def __init__(self):
        self._files = {}

    def open(self, path):
        f = self._files.get(path)
        if f is None:
            f = MemFile()
            self._files[path] = f
        return f

    def exists(self, path):
        return path in self._files

    def delete(self, path):
        self._files.pop(path, None)

    def snapshot(self):
        return {p: bytes(f._img) for p, f in self._files.items()}

    def restore(self, snap):
        for p, data in snap.items():
            f = self.open(p)
            f.truncate(0)
            f.write_at(0, data)
        for p in list(self._files):
            if p not in snap:
                del self._files[p]


def apply_combo(real, ops, combo, reverse=False):
    """Apply the recorded unsynced operations to the real file: every
    operation is kept or lost exactly as `combo` says (False = lost),
    in recorded order or reversed - the power-loss model keeps, loses
    and reorders every unsynced operation independently."""
    seq = list(zip(ops, combo))
    if reverse:
        seq.reverse()
    for op, keep in seq:
        if not keep:
            continue
        if op[0] == "t":
            real.truncate(op[1])
        else:
            _kind, off, data = op
            real.write_at(off, data)


# ---------------------------------------------------------------------------
# the shared hand-built starting state

def build_state(mem, path):
    """The two files of the history: an undamaged main file (complete,
    no unsynced writes) and a log of ONE complete committed transaction
    (the prefix, ending at E) plus the untrusted tail of an unfinished
    transaction an earlier crash left: its first PAGE record torn, the
    records behind it intact. Returns (E, before_state)."""
    p = Pager(path, page_size=PS, cache_pages=8, vfs=mem,
              wal_autocheckpoint=0)
    p.allocate()                    # page 1
    p.write(1, b"A" * PS)
    p.allocate()                    # page 2
    p.write(2, b"B" * PS)
    p.commit()
    p.checkpoint()                  # the main file is a complete base
    p.close()                       # (log cut to zero)
    # the prefix: one committed transaction (seq 1): page 1 = "P"
    prefix = (wal.page_record(1, b"P" * PS)
              + wal.meta_record(3, [], [(1, img(b"P" * PS))])
              + wal.commit_record(1))
    # the untrusted tail of an unfinished transaction (seq 2): page 1
    # = "T", page 2 = "U", page 2 freed - its first record torn by the
    # earlier crash, the records behind it intact (glue material)
    tail = (wal.page_record(1, b"T" * PS)[:100]
            + wal.page_record(2, b"U" * PS)
            + wal.meta_record(3, [(wal.OP_FREE, 2)],
                              [(1, img(b"T" * PS)), (2, img(b"U" * PS))])
            + wal.commit_record(2))
    wf = mem.open(wal.wal_path(path))
    wf.truncate(0)
    wf.write_at(0, prefix + tail)
    # the state after the last completed commit: the prefix replays
    before = (3, {1: b"P" * PS, 2: b"B" * PS}, [])
    return len(prefix), before


def open_clean(mem, path, cache=8):
    return Pager(path, page_size=PS, cache_pages=cache, vfs=mem,
                 wal_autocheckpoint=0)


class MixedStateTests(unittest.TestCase):
    """The historical state, built directly byte by byte."""

    def setUp(self):
        self.mem = MemVfs()
        self.path = "test.db"
        self.E, self.before = build_state(self.mem, self.path)
        self.snapshot = self.mem.snapshot()

    def _open_and_state(self):
        p = open_clean(self.mem, self.path)
        try:
            return read_state(p)
        finally:
            p.close()

    def test_recovery_cut_leaves_the_prefix_only(self):
        """The recovery cut is synced: after an open, the log holds
        exactly the prefix - the torn tail is gone from the real file -
        and even a crash right after the open (nothing unsynced left)
        cannot bring the tail bytes back."""
        E = self.E
        sim = SimVfs(inner=self.mem, seed=1)
        p = Pager(self.path, page_size=PS, cache_pages=8, vfs=sim,
                  wal_autocheckpoint=0)
        # the open cut and synced the log; nothing is unsynced now
        try:
            sim.force_crash()
        except SimCrash:
            pass
        finally:
            sim.dispose()
        self.assertEqual(self.mem.open(wal.wal_path(self.path)).size(), E)
        self.assertEqual(self._open_and_state(), self.before)

    def test_every_mix_of_the_historical_writes(self):
        """The truncate a crash lost, the three writes of the new
        transaction kept, lost or torn in EVERY combination, on top of
        the old tail bytes: recovery gives the state after the last
        completed commit or after the interrupted one - never a mix,
        never an error, never the old tail's data."""
        E = self.E
        # the interrupted transaction wrote page 1 only (as in the
        # history: one PAGE record, a META without free-list ops)
        after = (3, {1: b"N" * PS, 2: b"B" * PS}, [])
        new_page = wal.page_record(1, b"N" * PS)
        new_meta = wal.meta_record(3, [], [(1, img(b"N" * PS))])
        new_commit = wal.commit_record(2)
        self.assertEqual(len(new_page), PAGE_LEN)
        self.assertEqual(len(new_meta), META_WRITE_ONLY)
        # the new transaction's writes, relative to E: the page record
        # at E, its META at E+528, its COMMIT right behind (E+560)
        writes = [(0, new_page), (PAGE_LEN, new_meta),
                  (PAGE_LEN + META_WRITE_ONLY, new_commit)]
        tail = self.mem.open(wal.wal_path(self.path)).read_at(E, 4096)
        seen_after = 0
        for modes in itertools.product(("kept", "lost", "torn"), repeat=3):
            region = bytearray(tail)
            for (off, data), mode in zip(writes, modes):
                if mode == "lost":
                    continue
                if mode == "torn":
                    data = data[:max(1, len(data) * 3 // 5)]
                end = off + len(data)
                if end > len(region):
                    region.extend(b"\0" * (end - len(region)))
                region[off:off + len(data)] = data
            # the historical state: the truncate was LOST (the old tail
            # bytes are still there), the new writes landed as chosen
            self.mem.restore(self.snapshot)
            wf = self.mem.open(wal.wal_path(self.path))
            wf.truncate(0)
            wf.write_at(0, self.snapshot[wal.wal_path(self.path)][:E]
                        + bytes(region))
            st = self._open_and_state()
            self.assertIn(st, (self.before, after),
                          "mix %r: %r" % (modes, st))
            if st == after:
                seen_after += 1
        # the all-kept mix IS the interrupted commit: it may show up as
        # the state after it (the crash was inside commit())
        self.assertGreater(seen_after, 0)


class ExhaustiveComboTests(unittest.TestCase):
    """EVERY combination of lost and kept unsynced operations of a
    short history - not only random ones. The histories are the ones
    of the bug: a session that appends over a recovered log and dies
    before its sync, a session that dies at the recovery cut itself,
    and a commit with an in-place page update whose versions can mix."""

    def setUp(self):
        self.mem = MemVfs()
        self.path = "test.db"
        self.E, self.before = build_state(self.mem, self.path)
        self.snapshot = self.mem.snapshot()

    def _recovered_open(self, combo, crash_at):
        """Reopen the hand-built state under a simulation whose damage
        applies `combo` (keep/lose per unsynced operation) instead of
        random choices, crashing at step `crash_at`. Returns the state
        of the next clean open."""
        self.mem.restore(self.snapshot)
        sim = SimVfs(inner=self.mem, seed=7)
        sim.crash_at = crash_at
        real_wal = self.mem.open(wal.wal_path(self.path))
        if combo is not None:
            def damage():
                for f in list(sim._files.values()):
                    if f._closed or not f._ops:
                        continue
                    if f._real is real_wal:
                        apply_combo(real_wal, f._ops, combo)
                    else:
                        for op in f._ops:   # the main file: keep all
                            if op[0] == "t":
                                f._real.truncate(op[1])
                            else:
                                f._real.write_at(op[1], op[2])
            sim._damage = damage
        try:
            p = Pager(self.path, page_size=PS, cache_pages=2, vfs=sim,
                      wal_autocheckpoint=0)
        except SimCrash:
            p = None
        finally:
            sim.dispose()
        del p
        p2 = open_clean(self.mem, self.path, cache=4)
        try:
            return read_state(p2)
        finally:
            p2.close()

    def test_crash_at_the_recovery_cut(self):
        """The process dies at the recovery cut itself: the truncate is
        recorded but its sync never lands, so the cut is kept or lost.
        Lost means the tail bytes stay in the real log - the next open
        must cut them away again, never replay them."""
        # SimFile records an operation and then ticks, and sync ticks
        # before it flushes: crash_at=1 means the truncate ran and the
        # crash fired at the cut's sync - exactly the historical window
        for combo in ([True], [False]):
            st = self._recovered_open(combo, 1)
            self.assertEqual(st, self.before, "cut combo %r" % (combo,))

    def test_crash_after_appending_a_new_transaction(self):
        """The historical shape: recovery cut the log (synced), a new
        transaction appended its records over the same offsets and the
        process died before the commit's sync. Every combination of
        lost and kept operations of the unsynced writes, in recorded
        and in reversed order."""
        after = (3, {1: b"N" * PS, 2: b"M" * PS}, [])
        n_ops = 4   # spill page 1, spill page 2, META, COMMIT
        for combo in itertools.product((True, False), repeat=n_ops):
            for reverse in (False, True):
                self.mem.restore(self.snapshot)
                sim = SimVfs(inner=self.mem, seed=11)
                wal_real = self.mem.open(wal.wal_path(self.path))
                p = Pager(self.path, page_size=PS, cache_pages=2,
                          vfs=sim, wal_autocheckpoint=0)
                # the process dies at the commit's sync: the records are
                # written, the sync never lands
                wal_f = sim._files[wal.wal_path(self.path)]
                ops = None

                def die_at_sync():
                    raise SimCrash()

                wal_f.sync = die_at_sync
                try:
                    p.write(1, b"N" * PS)
                    p.write(2, b"M" * PS)
                    p.commit()
                    self.fail("the crash did not fire")
                except SimCrash:
                    pass
                finally:
                    ops = list(wal_f._ops)
                self.assertEqual(len(ops), n_ops, "combos %r" % (combo,))
                apply_combo(wal_real, ops, combo, reverse)
                sim.dispose()
                p2 = open_clean(self.mem, self.path, cache=4)
                try:
                    st = read_state(p2)
                finally:
                    p2.close()
                self.assertIn(st, (self.before, after),
                              "combo %r reverse %r" % (combo, reverse))

    def test_crash_with_an_in_place_updated_page(self):
        """The version mix inside one session: a page is spilled twice
        (cache eviction, then the commit's flush updates the record in
        place). If the update is lost while the original append and the
        COMMIT are kept, the record holds an INTERMEDIATE version -
        neither the state before nor the state after the commit. The
        META image CRCs must catch that in every combination."""
        after = (3, {1: b"N2" * (PS // 2), 2: b"M1" * (PS // 2)}, [])
        n_ops = 6   # spill a=N1, spill b=M1, upd data, upd hdr, META,
        #           COMMIT. The dangerous combination - the append kept,
        #           both update operations lost, META and COMMIT kept -
        #           IS in this enumeration: the record would hold the
        #           intermediate version N1, which is neither the state
        #           before nor the state after the commit. The META
        #           image CRCs must catch it in every combination.
        for combo in itertools.product((True, False), repeat=n_ops):
            self.mem.restore(self.snapshot)
            sim = SimVfs(inner=self.mem, seed=13)
            wal_real = self.mem.open(wal.wal_path(self.path))
            p = Pager(self.path, page_size=PS, cache_pages=1, vfs=sim,
                      wal_autocheckpoint=0)
            wal_f = sim._files[wal.wal_path(self.path)]
            wal_f.sync = lambda: (_ for _ in ()).throw(SimCrash())
            try:
                p.write(1, b"N1" * (PS // 2))
                p.write(2, b"M1" * (PS // 2))
                p.write(1, b"N2" * (PS // 2))
                p.commit()
                self.fail("the crash did not fire")
            except SimCrash:
                pass
            finally:
                ops = list(wal_f._ops)
            self.assertEqual(len(ops), n_ops, "combo %r" % (combo,))
            apply_combo(wal_real, ops, combo)
            sim.dispose()
            p2 = open_clean(self.mem, self.path, cache=4)
            try:
                st = read_state(p2)
            finally:
                p2.close()
            self.assertIn(st, (self.before, after),
                          "in-place combo %r" % (combo,))


class FastRandomCrashTests(unittest.TestCase):
    """10000 fast random crash lives on an in-memory vfs: every life
    works, dies (its unsynced operations lost, kept and torn in random
    order) and the database is reopened with a clean vfs; the state
    must be exactly the one after the last completed commit (before or
    after it, when the crash was inside commit())."""

    RUNS = 10000

    def test_ten_thousand_random_crash_runs(self):
        for run in range(self.RUNS):
            self._one_run(run)

    def _one_run(self, run):
        mem = MemVfs()
        path = "db.db"
        rnd = random.Random(run)
        auto = rnd.choice([0, 2, 5, 1000])
        cache = rnd.choice([1, 2, 4, 8])
        model = Model()
        expected = state_of(model)
        allowed = [expected]
        for life in range(rnd.randrange(1, 4)):
            sim = SimVfs(inner=mem, seed=run * 10 + life)
            p = None
            tx = False
            snap = None
            in_commit = False
            crashed = False
            try:
                p = Pager(path, page_size=PS, cache_pages=cache, vfs=sim,
                          wal_autocheckpoint=auto)
                for _step in range(rnd.randrange(3, 12)):
                    r = rnd.random()
                    if r < 0.08:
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
                                         "run %d life %d" % (run, life))
                    elif r < 0.50 and model.live:
                        if not tx:
                            tx = True
                            snap = model.copy()
                        pg = rnd.choice(sorted(model.live))
                        blob = bytes(rnd.getrandbits(8) for _ in range(PS))
                        p.write(pg, blob)
                        model.write(pg, blob)
                    elif r < 0.60 and model.live:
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
                    elif r < 0.86:
                        if tx:
                            p.rollback()
                            model = snap.copy()
                            tx = False
                            snap = None
                    elif r < 0.94:
                        if not tx:
                            p.checkpoint()
                    else:
                        if model.live:
                            pg = rnd.choice(sorted(model.live))
                            self.assertEqual(p.read(pg), model.live[pg])
                    if rnd.random() < 0.25:
                        sim.force_crash()
                        crashed = True
                        break
            except SimCrash:
                crashed = True
                if in_commit:
                    # a crash inside commit() may leave the state before
                    # or after that one - never a mix
                    allowed = [state_of(snap), state_of(model)]
            finally:
                if not crashed:
                    try:
                        sim.force_crash()
                    except SimCrash:
                        pass
                if tx and not in_commit:
                    model = snap.copy()
                sim.dispose()
            # the clean reopen: exactly the last committed state
            p2 = open_clean(mem, path, cache=4)
            try:
                st = read_state(p2)
                self.assertTrue(
                    any(st == a for a in allowed),
                    "run %d life %d: %r not in %r" % (run, life, st,
                                                      allowed))
            finally:
                p2.close()


def state_of(model):
    return (model.page_count, dict(model.live), sorted(model.stack))


if __name__ == "__main__":
    unittest.main()