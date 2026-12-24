"""Measure worst per-op disk reads after the rewrite (mixed scenarios)."""
import os
import random
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minidb.btree import BTree
from minidb.pager import Pager
from minidb.vfs import OsVfs


def run_seed(seed, psize, cache, nops, use_prefix, klen_choices, vlen_choices):
    d = tempfile.mkdtemp(prefix="mr-")
    p = Pager(os.path.join(d, "t.db"), page_size=psize, cache_pages=cache,
             vfs=OsVfs())
    t = BTree.create(p)
    ref = {}
    rnd = random.Random(seed)
    prefix = bytes((i * 37 + 11) & 0xFF for i in range(64))
    worst = (0, None, None)
    for i in range(nops):
        phase = i * 3 // nops
        r = rnd.random()
        before = p.stats["reads"]
        if (r < (0.75 if phase == 1 else 0.4)) and ref:
            dk = rnd.choice(list(ref))
            t.delete(dk)
            del ref[dk]
            op = "del"
        elif r < 0.45:
            nk = prefix + bytes(rnd.getrandbits(8)
                                for _ in range(rnd.choice([0, 1, 600])))
            t.delete(nk)
            op = "miss"
        else:
            kl = rnd.choice(klen_choices)
            k = bytes(rnd.getrandbits(8) for _ in range(kl))
            if use_prefix:
                k = prefix + k
            vl = rnd.choice(vlen_choices)
            v = bytes(rnd.getrandbits(8) for _ in range(vl))
            t.put(k, v)
            ref[k] = v
            op = "put"
        reads = p.stats["reads"] - before
        if reads > worst[0]:
            worst = (reads, i, op)
    p.close()
    shutil.rmtree(d, ignore_errors=True)
    return worst


def main():
    best = (0, None)
    for seed in range(12):
        w = run_seed(seed, 512, 8, 1200, True,
                     [0, 1, 5, 16, 17, 121, 122, 130, 600, 5000],
                     [0, 10, 100, 600, 5000])
        if w[0] > best[0]:
            best = (w[0], ("prefix512", seed))
        w2 = run_seed(seed, 4096, 8, 800, True,
                      [0, 8, 16, 17, 300, 5000],
                      [0, 50, 300, 2000, 50000])
        if w2[0] > best[0]:
            best = (w2[0], ("prefix4096", seed))
    print("WORST per-op reads over all seeds:", best)


if __name__ == "__main__":
    main()