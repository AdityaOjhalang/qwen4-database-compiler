"""Tests for crash safety (task 1.2b).

A simulated vfs keeps every file's contents in memory until sync(): all
writes and truncates since the last sync are recorded as operations. A
crash discards the in-memory state and applies those operations to the
real files one by one, in random order, each one kept, lost or torn
(only part of the write kept). That is the power-loss model of the brief:
every write or truncate since the last sync may be lost, kept, kept in
part, in any order - during commit, checkpoint, close, recovery, anywhere.

After a crash the database must open to exactly the state after the last
completed commit (or, for a crash inside commit(), before or after that
one - never a mix).
"""

import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

from minidb import DatabaseError, DatabaseLocked
from minidb.pager import Pager
from minidb.vfs import OsVfs

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable


class SimCrash(Exception):
    """Raised inside the vfs at the simulated power loss."""


class SimFile:
    """One file of the simulation: the contents the process sees live in
    `img`; every write/truncate since the last sync is a recorded
    operation; only sync() (or a normal close) puts the image into the
    real file."""

    def __init__(self, real, sim):
        self._real = real
        self._sim = sim
        self._img = bytearray(real.read_at(0, real.size()))
        self._ops = []   # ("w", offset, data) / ("t", size), unsynced
        self._closed = False
        self._dead = False

    # -- what the process sees ------------------------------------------
    def read_at(self, offset, n):
        if not self._dead:
            self._check_open()
        if offset >= len(self._img):
            return b""
        end = min(offset + n, len(self._img))
        return bytes(self._img[offset:end])

    def size(self):
        if not self._dead:
            self._check_open()
        return len(self._img)

    def write_at(self, offset, data):
        if self._dead:
            return   # the process is gone; nothing is ever written again
        self._check_open()
        if offset + len(data) > len(self._img):
            self._img.extend(b"\0" * (offset + len(data) - len(self._img)))
        self._img[offset:offset + len(data)] = data
        self._ops.append(("w", offset, bytes(data)))
        self._sim._tick()

    def truncate(self, size):
        if self._dead:
            return
        self._check_open()
        if size > len(self._img):
            self._img.extend(b"\0" * (size - len(self._img)))
        else:
            del self._img[size:]
        self._ops.append(("t", size))
        self._sim._tick()

    def sync(self):
        if self._dead:
            return
        self._check_open()
        self._sim._tick()
        self._flush()

    def lock(self):
        return True   # the simulation owns the machine

    # -- lifecycle --------------------------------------------------------
    def _flush(self):
        self._real.truncate(len(self._img))
        self._real.write_at(0, bytes(self._img))
        self._ops = []

    def close(self):
        """A normal close persists everything, like the real one."""
        if self._dead or self._closed:
            return
        self._closed = True
        self._flush()
        self._real.close()

    def kill(self):
        """Abrupt end (crash): the real file keeps its last synced state
        plus whatever damage was applied; nothing else is ever written.
        Afterwards every operation is a no-op: on a real power loss no
        `finally` block runs, so the database code must not be able to
        change anything after the crash point."""
        self._dead = True
        self._closed = True
        self._real.close()

    def _check_open(self):
        if self._closed:
            raise ValueError("file is closed")


class SimVfs:
    """A vfs in the power-loss simulation.

    `crash_at` arms the crash: when the (crash_at+1)-th write/truncate/
    sync is attempted, the damage happens and SimCrash is raised before
    the operation runs. `force_crash` damages right away."""

    def __init__(self, inner=None, seed=0):
        self._inner = inner if inner is not None else OsVfs()
        self._files = {}
        self._rnd = random.Random(seed)
        self.step_count = 0
        self.crash_at = None
        self.crashed = False

    def open(self, path):
        f = self._files.get(path)
        if f is not None and not f._closed:
            return f
        f = SimFile(self._inner.open(path), self)
        self._files[path] = f
        return f

    def exists(self, path):
        return self._inner.exists(path)

    def delete(self, path):
        f = self._files.pop(path, None)
        if f is not None and not f._closed:
            f.kill()
        self._inner.delete(path)

    def _tick(self):
        self.step_count += 1
        if self.crash_at is not None and self.step_count > self.crash_at:
            self.force_crash()

    def force_crash(self):
        if self.crashed:
            return
        self.crashed = True
        self._damage()
        # the process is gone: every handle dies now, so no code path
        # (not even a `finally` block) can write anything afterwards
        for f in list(self._files.values()):
            if not f._closed:
                f.kill()
        raise SimCrash()

    def _damage(self):
        """Apply every unsynced operation of every file to the real file:
        kept, lost or torn, in random order."""
        rnd = self._rnd
        for f in list(self._files.values()):
            if f._closed:
                continue
            ops = list(f._ops)
            if not ops:
                continue
            rnd.shuffle(ops)
            for op in ops:
                r = rnd.random()
                if r < 0.25:
                    continue          # lost
                if op[0] == "t":
                    f._real.truncate(op[1])
                    continue
                _kind, off, data = op
                if r < 0.6 and len(data) > 1:
                    # torn: only a part of the write made it
                    a = rnd.randrange(len(data))
                    b = rnd.randrange(a + 1, len(data) + 1)
                    f._real.write_at(off + a, data[a:b])
                else:
                    f._real.write_at(off, data)

    def dispose(self):
        """End the simulation. Unsynced contents are lost; the real
        handles are closed (the damage bytes are flushed with them)."""
        for f in list(self._files.values()):
            if not f._closed:
                f.kill()
        self._files = {}


# ---------------------------------------------------------------------------
# helpers

class Model:
    """The reference state: page count, the LIFO free stack and the live
    pages with their contents."""

    def __init__(self):
        self.page_count = 1
        self.stack = []
        self.live = {}

    def copy(self):
        m = Model()
        m.page_count = self.page_count
        m.stack = list(self.stack)
        m.live = dict(self.live)
        return m

    def allocate(self):
        if self.stack:
            pg = self.stack.pop()
        else:
            pg = self.page_count
            self.page_count += 1
        self.live[pg] = b"\0" * 512
        return pg

    def write(self, pg, blob):
        self.live[pg] = blob

    def free(self, pg):
        del self.live[pg]
        self.stack.append(pg)

    def state(self):
        return (self.page_count, self.live, sorted(self.stack))


def read_state(p):
    """(page_count, {live page: content}, sorted free pages) of an open
    pager: every readable page is live, every page that raises is free."""
    live = {}
    for pg in range(1, p.page_count):
        try:
            live[pg] = p.read(pg)
        except DatabaseError:
            pass
    free = [pg for pg in range(1, p.page_count) if pg not in live]
    return p.page_count, live, free


class CrashCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="minidb-crash-")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def path(self, name="test.db"):
        return os.path.join(self.dir, name)

    def all_files(self, name="test.db"):
        base = self.path(name)
        return [base, base + "-wal", base + "-free.0", base + "-free.1"]

    def save_files(self, name="test.db"):
        out = {}
        for p in self.all_files(name):
            if os.path.exists(p):
                with open(p, "rb") as fh:
                    out[p] = fh.read()
        return out

    def restore_files(self, saved, name="test.db"):
        for p in self.all_files(name):
            if p in saved:
                with open(p, "wb") as fh:
                    fh.write(saved[p])
            elif os.path.exists(p):
                os.unlink(p)

    def open_clean(self, path):
        return Pager(path, page_size=512, cache_pages=8,
                     wal_autocheckpoint=0)

    def run_crashed(self, path, plan, seed, crash_at=None):
        """Run `plan(pager)` under the crashing simulation; recover the
        database with a clean vfs afterwards; return its state."""
        sim = SimVfs(seed=seed)
        sim.crash_at = crash_at
        p = None
        try:
            p = Pager(path, page_size=512, cache_pages=8, vfs=sim,
                      wal_autocheckpoint=0)
            plan(p)
            if crash_at is None:
                sim.force_crash()
        except SimCrash:
            pass
        finally:
            sim.dispose()
        p2 = self.open_clean(path)
        try:
            return read_state(p2)
        finally:
            p2.close()


class LockTests(CrashCase):
    CHILD_PROBE = r"""
import sys
sys.path.insert(0, sys.argv[1])
from minidb import DatabaseLocked
from minidb.pager import Pager
path = sys.argv[2]
try:
    p = Pager(path, page_size=512, cache_pages=8)
except DatabaseLocked:
    sys.exit(3)
p.close()
sys.exit(0)
"""

    CHILD_WORK = r"""
import sys, time
sys.path.insert(0, sys.argv[1])
from minidb.pager import Pager
path = sys.argv[2]
commit = sys.argv[3] == "commit"
p = Pager(path, page_size=512, cache_pages=8)
pg = p.allocate()
p.write(pg, b"K" * 512)
if commit:
    p.commit()
print("READY", flush=True)
time.sleep(60)
"""

    def _write_child(self, name, code):
        p = os.path.join(self.dir, name)
        with open(p, "w") as fh:
            fh.write(code)
        return p

    def _run_child(self, script, *args, timeout=90):
        proc = subprocess.run([PY, script, PROJECT_DIR] + list(args),
                              capture_output=True, timeout=timeout)
        return proc.returncode

    def _spawn_worker(self, script, path, mode):
        proc = subprocess.Popen([PY, script, PROJECT_DIR, path, mode],
                                stdout=subprocess.PIPE, text=True)
        line = proc.stdout.readline()
        self.assertTrue(line.startswith("READY"), line)
        return proc

    def test_lock_blocks_second_opener_in_this_process(self):
        path = self.path()
        p1 = self.open_clean(path)
        try:
            with self.assertRaises(DatabaseLocked):
                self.open_clean(path)
        finally:
            p1.close()
        # the lock is gone when the owner closes
        p2 = self.open_clean(path)
        p2.close()

    def test_lock_blocks_another_process(self):
        path = self.path()
        script = self._write_child("probe.py", self.CHILD_PROBE)
        p = self.open_clean(path)
        try:
            self.assertEqual(self._run_child(script, path), 3)
        finally:
            p.close()
        self.assertEqual(self._run_child(script, path), 0)

    def test_killed_child_releases_the_lock_and_keeps_its_commit(self):
        path = self.path()
        script = self._write_child("work.py", self.CHILD_WORK)
        proc = self._spawn_worker(script, path, "commit")
        try:
            proc.kill()
            proc.wait(timeout=30)
            proc.stdout.close()
        finally:
            if proc.poll() is None:
                proc.kill()
        # the OS released the lock when the child died; the committed
        # transaction survived (commit() had returned before the kill)
        p = self.open_clean(path)
        try:
            self.assertEqual(p.page_count, 2)
            self.assertEqual(p.read(1), b"K" * 512)
        finally:
            p.close()

    def test_killed_child_without_commit_leaves_the_old_state(self):
        path = self.path("nokill.db")
        script = self._write_child("work2.py", self.CHILD_WORK)
        proc = self._spawn_worker(script, path, "nocommit")
        try:
            proc.kill()
            proc.wait(timeout=30)
            proc.stdout.close()
        finally:
            if proc.poll() is None:
                proc.kill()
        p = self.open_clean(path)
        try:
            # the child never committed: the uncommitted transaction is
            # not there, and the lock is gone
            self.assertEqual(p.page_count, 1)
        finally:
            p.close()


class CrashStepTests(CrashCase):
    """Crash at every possible step of a commit, of a checkpoint and of
    a close."""

    def _build_base(self, path, model, commits=3, per_commit=3):
        p = self.open_clean(path)
        for i in range(commits):
            for _ in range(per_commit):
                pg = model.allocate()
                p.allocate()
                blob = bytes([0xA0 + i]) * 512
                p.write(pg, blob)
                model.write(pg, blob)
            p.commit()
        p.close()

    def _count_steps(self, path, risky):
        """Run `risky` once under a simulation that never crashes;
        return the number of vfs operations it takes."""
        sim = SimVfs(seed=0)
        p = Pager(path, page_size=512, cache_pages=8, vfs=sim,
                  wal_autocheckpoint=0)
        risky(p)
        total = sim.step_count
        sim.dispose()
        return total

    def test_crash_at_every_step_of_commit(self):
        model = Model()
        path = self.path()
        self._build_base(path, model)
        base = model.copy()
        saved = self.save_files()
        blob = b"C" * 512
        victim = sorted(base.live)[0]

        def risky(p):
            p.begin()
            pg = p.allocate()
            p.write(pg, blob)
            p.free(victim)
            p.commit()

        after = base.copy()
        new_pg = after.allocate()
        after.write(new_pg, blob)
        after.free(victim)

        total = self._count_steps(path, risky)
        self.restore_files(saved)
        self.assertGreater(total, 3)
        for k in range(-1, total):
            self.restore_files(saved)
            st = self.run_crashed(path, risky, seed=1000 + k,
                                  crash_at=(k if k >= 0 else None))
            ok_before = st == base.state()
            ok_after = st == after.state()
            self.assertTrue(
                ok_before or ok_after,
                "crash at commit step %d: %r is neither the state before "
                "nor the state after the commit" % (k, st))

    def test_crash_at_every_step_of_checkpoint(self):
        model = Model()
        path = self.path()
        self._build_base(path, model)
        base = model.copy()
        # one committed transaction waiting in the log (no close: the
        # log must not be checkpointed away)
        sim = SimVfs(seed=1)
        p = Pager(path, page_size=512, cache_pages=8, vfs=sim,
                  wal_autocheckpoint=0)
        for i in range(3):
            pg = sorted(model.live)[i]
            blob = bytes([0xB0 + i]) * 512
            p.write(pg, blob)
            model.write(pg, blob)
        p.commit()
        pending = model.copy()
        sim.dispose()
        saved = self.save_files()

        blob = b"D" * 512

        def risky(pp):
            pp.checkpoint()
            pp.begin()
            pg = pp.allocate()
            pp.write(pg, blob)
            pp.commit()

        after = pending.copy()
        new_pg = after.allocate()
        after.write(new_pg, blob)

        total = self._count_steps(path, risky)
        self.restore_files(saved)
        self.assertGreater(total, 5)
        for k in range(-1, total):
            self.restore_files(saved)
            st = self.run_crashed(path, risky, seed=2000 + k,
                                  crash_at=(k if k >= 0 else None))
            # a checkpoint never changes the logical state: the answer
            # is the state after the last completed commit
            self.assertTrue(st == pending.state() or st == after.state(),
                            "crash at checkpoint step %d: %r" % (k, st))

    def test_crash_at_every_step_of_close(self):
        model = Model()
        path = self.path()
        self._build_base(path, model)
        base = model.copy()
        saved = self.save_files()
        blob = b"F" * 512

        # close() commits an implicit transaction, checkpoints and cuts
        # the log: the crash may hit anywhere inside that
        def risky(pp):
            pg = pp.allocate()
            pp.write(pg, blob)
            pp.close()

        after = base.copy()
        new_pg = after.allocate()
        after.write(new_pg, blob)

        total = self._count_steps(path, risky)
        self.restore_files(saved)
        self.assertGreater(total, 3)
        for k in range(-1, total):
            self.restore_files(saved)
            st = self.run_crashed(path, risky, seed=3000 + k,
                                  crash_at=(k if k >= 0 else None))
            self.assertTrue(st == base.state() or st == after.state(),
                            "crash at close step %d: %r" % (k, st))


class RecoveryCrashTests(CrashCase):
    """The crash may also happen inside the recovery itself."""

    def _build_log(self, path, model, commits=4):
        """commits complete transactions (synced), then leaves an
        unfinished one in the log; returns the settled model state."""
        sim = SimVfs(seed=3)
        p = Pager(path, page_size=512, cache_pages=8, vfs=sim,
                  wal_autocheckpoint=0)
        for i in range(commits):
            pg = model.allocate()
            p.allocate()
            blob = bytes([0xC0 + i]) * 512
            p.write(pg, blob)
            model.write(pg, blob)
            p.commit()
        settled = model.copy()
        # an unfinished transaction: recovery must cut it away
        p.begin()
        pg = model.allocate()
        p.allocate()
        p.write(pg, b"E" * 512)
        sim.dispose()
        return settled

    def test_crash_during_recovery(self):
        model = Model()
        path = self.path()
        settled = self._build_log(path, model)
        saved = self.save_files()
        expected = settled.state()
        # a garbage tail so the recovery has a log cut to do
        with open(path + "-wal", "ab") as fh:
            fh.write(b"\xff\xfe\xfd\xfc\xfb\xfa")

        for k in range(-1, 5):
            self.restore_files(saved)
            with open(path + "-wal", "ab") as fh:
                fh.write(b"\xff\xfe\xfd\xfc\xfb\xfa")
            crash_at = (k if k >= 0 else None)
            sim = SimVfs(seed=4000 + k)
            sim.crash_at = crash_at
            p = None
            try:
                p = Pager(path, page_size=512, cache_pages=8, vfs=sim,
                          wal_autocheckpoint=0)
                p.read(1)
                p.checkpoint()
                if crash_at is None:
                    sim.force_crash()
            except SimCrash:
                pass
            finally:
                sim.dispose()
            p2 = self.open_clean(path)
            try:
                self.assertEqual(read_state(p2), expected,
                                 "recovery crashed at step %d" % k)
            finally:
                p2.close()

    def test_cut_log_uses_the_commits_before_the_cut(self):
        model = Model()
        path = self.path()
        models = [model.copy()]
        ranges = []
        sim = SimVfs(seed=5)
        p = Pager(path, page_size=512, cache_pages=8, vfs=sim,
                  wal_autocheckpoint=0)
        for i in range(4):
            start = os.path.getsize(path + "-wal") \
                if os.path.exists(path + "-wal") else 0
            pg = model.allocate()
            p.allocate()
            blob = bytes([0xD0 + i]) * 512
            p.write(pg, blob)
            model.write(pg, blob)
            p.commit()
            end = os.path.getsize(path + "-wal")
            ranges.append((start, end))
            models.append(model.copy())
        sim.dispose()
        saved = self.save_files()
        wal = path + "-wal"
        size = os.path.getsize(wal)
        self.assertGreater(size, 100)
        cuts = sorted({0, 1, 5, 13, size // 4, size // 2,
                       size - 40, size - 1, size})
        for c in cuts:
            self.restore_files(saved)
            with open(wal, "r+b") as fh:
                fh.truncate(c)
            # the first transaction that is not complete before the cut
            i = next((j for j, (s, e) in enumerate(ranges) if e > c),
                     len(ranges))
            p2 = self.open_clean(path)
            st = read_state(p2)
            p2.close()
            self.assertEqual(
                st, models[i].state(),
                "cut at %d: expected the state after %d commits" % (c, i))
            # and the state sticks: close (checkpoint), reopen, same
            p3 = self.open_clean(path)
            st3 = read_state(p3)
            p3.close()
            self.assertEqual(st3, st, "cut at %d did not stick" % c)


class DamagedLogTests(CrashCase):
    """Every single damaged byte of the log: recovery uses all commits
    before the damage and nothing after it."""

    def test_single_damaged_byte(self):
        model = Model()
        path = self.path()
        models = [model.copy()]
        ranges = []
        sim = SimVfs(seed=6)
        p = Pager(path, page_size=512, cache_pages=8, vfs=sim,
                  wal_autocheckpoint=0)
        for i in range(4):
            start = os.path.getsize(path + "-wal") \
                if os.path.exists(path + "-wal") else 0
            pg = model.allocate()
            p.allocate()
            blob = bytes([0xE0 + i]) * 512
            p.write(pg, blob)
            model.write(pg, blob)
            p.commit()
            end = os.path.getsize(path + "-wal")
            ranges.append((start, end))
            models.append(model.copy())
        sim.dispose()
        saved = self.save_files()
        wal = path + "-wal"
        size = os.path.getsize(wal)
        for seed in range(8):
            rnd = random.Random(seed)
            self.restore_files(saved)
            off = rnd.randrange(size)
            with open(wal, "r+b") as fh:
                fh.seek(off)
                byte = fh.read(1)
                fh.seek(off)
                fh.write(bytes([byte[0] ^ 0xFF]))
            # the damaged byte belongs to this transaction, which is
            # therefore not complete; all commits before it survive
            tx = next((j for j, (s, e) in enumerate(ranges) if s <= off < e),
                      len(ranges))
            p2 = self.open_clean(path)
            try:
                self.assertEqual(
                    read_state(p2), models[tx].state(),
                    "seed %d: damage at %d (tx %d)" % (seed, off, tx))
            finally:
                p2.close()


class CrashModelTests(CrashCase):
    """Random transactions with a crash at a random point, compared with
    a model."""

    def _gen_plan(self, rnd, n):
        """A plan of concrete operations plus the model state after every
        prefix of the plan. The transaction bookkeeping mirrors the
        pager's: the first change of a transaction starts it implicitly,
        and a rollback restores the state snapshotted at that moment."""
        model = Model()
        plan = []
        states = [model.copy()]
        tx = False
        snap = None

        def begin_tx():
            nonlocal tx, snap
            if not tx:
                tx = True
                snap = model.copy()

        for _ in range(n):
            r = rnd.random()
            before = len(plan)
            if r < 0.08:
                if not tx:
                    plan.append(("begin",))
                    begin_tx()
            elif r < 0.30:
                begin_tx()
                plan.append(("allocate", model.allocate()))
            elif r < 0.55 and model.live:
                begin_tx()
                pg = rnd.choice(sorted(model.live))
                blob = bytes(rnd.getrandbits(8) for _ in range(512))
                plan.append(("write", pg, blob))
                model.write(pg, blob)
            elif r < 0.63 and model.live:
                begin_tx()
                victim = rnd.choice(sorted(model.live))
                plan.append(("free", victim))
                model.free(victim)
            elif r < 0.78:
                if tx:
                    plan.append(("commit",))
                    tx = False
                    snap = None
            elif r < 0.86:
                if tx:
                    plan.append(("rollback",))
                    model = snap.copy()
                    tx = False
                    snap = None
            elif r < 0.94:
                if not tx:
                    plan.append(("checkpoint",))
            else:
                plan.append(("read",))
            # states[j] is the model after plan step j-1: only steps
            # that made it into the plan get an entry
            if len(plan) > before:
                states.append(model.copy())
        return plan, states

    def test_random_transactions_with_crashes(self):
        for run in range(2):
            rnd = random.Random(50 + run)
            plan, states = self._gen_plan(rnd, 120)
            points = sorted(rnd.sample(range(1, len(plan) + 1), 6))
            for t in points:
                path = self.path("crash%d-%d.db" % (run, t))
                # run plan steps 0..t-2 against the pager and the model
                # in lockstep, then crash: whatever is unsynced is lost
                model = Model()
                tx = False
                snap = None
                sim = SimVfs(seed=7000 + t)
                try:
                    p = Pager(path, page_size=512, cache_pages=8, vfs=sim,
                              wal_autocheckpoint=0)
                    for i in range(t - 1):
                        name = plan[i][0]
                        args = plan[i][1:]
                        if name == "begin":
                            p.begin()
                            tx = True
                            snap = model.copy()
                        elif name == "allocate":
                            if not tx:
                                tx = True
                                snap = model.copy()
                            got = p.allocate()
                            self.assertEqual(got, model.allocate(),
                                             "run %d step %d allocate"
                                             % (run, i))
                        elif name == "write":
                            if not tx:
                                tx = True
                                snap = model.copy()
                            p.write(args[0], args[1])
                            model.write(args[0], args[1])
                        elif name == "free":
                            if not tx:
                                tx = True
                                snap = model.copy()
                            p.free(args[0])
                            model.free(args[0])
                        elif name == "commit":
                            p.commit()
                            tx = False
                            snap = None
                        elif name == "rollback":
                            p.rollback()
                            model = snap.copy()
                            tx = False
                            snap = None
                        elif name == "checkpoint":
                            p.checkpoint()
                        elif name == "read":
                            for pg in sorted(model.live)[:4]:
                                self.assertEqual(p.read(pg),
                                                 model.live[pg])
                    sim.force_crash()
                except SimCrash:
                    pass
                finally:
                    sim.dispose()
                # the expected state: after the last commit that ran to
                # completion (steps 0..t-2); an uncommitted transaction
                # or a rolled-back one is not in it
                last = -1
                for i in range(t - 1):
                    if plan[i][0] == "commit":
                        last = i
                expected = states[last + 1] if last >= 0 else states[0]
                p2 = self.open_clean(path)
                try:
                    st = read_state(p2)
                    self.assertEqual(
                        st, expected.state(),
                        "run %d crash after step %d" % (run, t))
                finally:
                    p2.close()


if __name__ == "__main__":
    unittest.main()