"""Scratch repro v5: trace the page numbers read during the worst put."""
import os
import random
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minidb.btree import BTree
from minidb.pager import Pager
from minidb.vfs import OsVfs


class TracingVfs:
    def __init__(self, inner):
        self._inner = inner
        self.trace = []
        self.tracing = False

    def open(self, path):
        f = self._inner.open(path)
        outer = self
        orig = f.read_at

        def read_at(offset, n):
            if outer.tracing:
                outer.trace.append(offset // outer._page_size
                                    if hasattr(outer, "_page_size") else offset // 512)
            return orig(offset, n)

        f.read_at = read_at
        return f

    def exists(self, path):
        return self._inner.exists(path)

    def delete(self, path):
        return self._inner.delete(path)


def main():
    seed, psize, cache, target_op = 18, 512, 8, 1158
    d = tempfile.mkdtemp(prefix="repro1e-")
    vfs = TracingVfs(OsVfs())
    p = Pager(os.path.join(d, "t.db"), page_size=psize, cache_pages=cache, vfs=vfs)
    vfs._page_size = psize
    t = BTree.create(p)
    ref = {}
    rnd = random.Random(seed)
    prefix = bytes((i * 37 + 11) & 0xFF for i in range(64))
    worst = (0, None, None, None)
    for i in range(1500):
        phase = i * 3 // 1500
        r = rnd.random()
        if (r < (0.75 if phase == 1 else 0.4)) and ref:
            dk = rnd.choice(list(ref))
            t.delete(dk)
            del ref[dk]
            op = "del"
        elif r < 0.45:
            nk = prefix + bytes(rnd.getrandbits(8) for _ in range(rnd.choice([0, 1, 600])))
            t.delete(nk)
            op = "miss"
        else:
            kl = rnd.choice([0, 1, 5, 16, 17, 121, 122, 130, 600, 5000])
            k = bytes(rnd.getrandbits(8) for _ in range(kl))
            k = prefix + k
            vl = rnd.choice([0, 10, 100, 600, 5000])
            v = bytes(rnd.getrandbits(8) for _ in range(vl))
            t.put(k, v)
            ref[k] = v
            op = "put"
        n = len(vfs.trace)
        # count reads this op via stats diff instead
        if i >= target_op - 5 and op == "put":
            pass
        # simpler: track stats
        if i == target_op:
            pass
    # second pass with stats-based per-op read counting and full trace of worst
    p.close()
    shutil.rmtree(d, ignore_errors=True)

    # rerun cleanly with pager stats
    d = tempfile.mkdtemp(prefix="repro1e2-")
    vfs = OsVfs()
    p = Pager(os.path.join(d, "t.db"), page_size=psize, cache_pages=cache, vfs=vfs)
    t = BTree.create(p)
    ref = {}
    rnd = random.Random(seed)
    prefix = bytes((i * 37 + 11) & 0xFF for i in range(64))
    worst_reads = -1
    worst_i = -1
    hist = []
    for i in range(1500):
        phase = i * 3 // 1500
        r = rnd.random()
        before = p.stats["reads"]
        if (r < (0.75 if phase == 1 else 0.4)) and ref:
            dk = rnd.choice(list(ref))
            t.delete(dk)
            del ref[dk]
            op = "del"
        elif r < 0.45:
            nk = prefix + bytes(rnd.getrandbits(8) for _ in range(rnd.choice([0, 1, 600])))
            t.delete(nk)
            op = "miss"
        else:
            kl = rnd.choice([0, 1, 5, 16, 17, 121, 122, 130, 600, 5000])
            k = bytes(rnd.getrandbits(8) for _ in range(kl))
            k = prefix + k
            vl = rnd.choice([0, 10, 100, 600, 5000])
            v = bytes(rnd.getrandbits(8) for _ in range(vl))
            t.put(k, v)
            ref[k] = v
            op = "put"
        reads = p.stats["reads"] - before
        hist.append((reads, i, op))
        if reads > worst_reads:
            worst_reads = reads
            worst_i = i
    hist.sort(reverse=True)
    print("top 10 ops by reads:")
    for h in hist[:10]:
        print(h)
    p.close()
    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()