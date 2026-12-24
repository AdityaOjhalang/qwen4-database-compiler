"""Scratch repro v2: search seeds for a delete that reads many pages."""
import os
import random
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minidb.btree import BTree, TYPE_LEAF
from minidb.pager import Pager
from minidb.vfs import OsVfs


class CountingVfs:
    def __init__(self, inner):
        self._inner = inner
        self.reads = 0

    def open(self, path):
        f = self._inner.open(path)
        outer = self
        orig = f.read_at

        def read_at(offset, n):
            outer.reads += 1
            return orig(offset, n)

        f.read_at = read_at
        return f

    def exists(self, path):
        return self._inner.exists(path)

    def delete(self, path):
        return self._inner.delete(path)


def run_seed(seed, psize, cache, nops, klen_choices):
    d = tempfile.mkdtemp(prefix="repro1b-")
    vfs = CountingVfs(OsVfs())
    p = Pager(os.path.join(d, "t.db"), page_size=psize, cache_pages=cache, vfs=vfs)
    t = BTree.create(p)
    rnd = random.Random(seed)
    ref = {}
    for i in range(nops):
        kl = rnd.choice(klen_choices)
        k = bytes(rnd.getrandbits(8) for _ in range(kl))
        v = bytes(rnd.getrandbits(8) for _ in range(rnd.choice([0, 20, 100])))
        t.put(k, v)
        ref[k] = v
    worst = (0, None)
    keys = sorted(ref)
    for i, k in enumerate(keys):
        vfs.reads = 0
        got = t.delete(k)
        assert got
        del ref[k]
        if vfs.reads > worst[0]:
            worst = (vfs.reads, i)
    p.close()
    shutil.rmtree(d, ignore_errors=True)
    return worst


def main():
    best = (0, None)
    for seed in range(30):
        w = run_seed(seed, 512, 8, 1500, [12, 20, 60, 121, 122, 300, 612])
        print("seed", seed, "worst reads", w[0], "at op", w[1])
        if w[0] > best[0]:
            best = (w[0], ("512", seed))
    print("BEST:", best)


if __name__ == "__main__":
    main()