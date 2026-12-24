"""Scratch repro v3: mixed put/delete like BTreeMixedRandomTests, count reads."""
import os
import random
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minidb.btree import BTree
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


def run_seed(seed, psize, cache, nops, use_prefix, klen_choices):
    d = tempfile.mkdtemp(prefix="repro1c-")
    vfs = CountingVfs(OsVfs())
    p = Pager(os.path.join(d, "t.db"), page_size=psize, cache_pages=cache, vfs=vfs)
    t = BTree.create(p)
    ref = {}
    rnd = random.Random(seed)
    prefix = bytes((i * 37 + 11) & 0xFF for i in range(64))
    worst = (0, None, None)
    for i in range(nops):
        phase = i * 3 // nops
        r = rnd.random()
        vfs.reads = 0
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
            kl = rnd.choice(klen_choices)
            k = bytes(rnd.getrandbits(8) for _ in range(kl))
            if use_prefix:
                k = prefix + k
            vl = rnd.choice([0, 10, 100, 600, 5000])
            v = bytes(rnd.getrandbits(8) for _ in range(vl))
            t.put(k, v)
            ref[k] = v
            op = "put"
        if vfs.reads > worst[0]:
            worst = (vfs.reads, i, op)
    p.close()
    shutil.rmtree(d, ignore_errors=True)
    return worst


def main():
    best = (0, None)
    for seed in range(20):
        w = run_seed(seed, 512, 8, 1200, True,
                     [0, 1, 5, 16, 17, 121, 122, 130, 600, 5000])
        print("seed", seed, "worst", w)
        if w[0] > best[0]:
            best = (w[0], ("prefix", seed))
    print("BEST:", best)


if __name__ == "__main__":
    main()