"""Heavy random stress: mixed key lengths, check() after every op."""
import os
import random
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minidb.btree import BTree
from minidb.pager import Pager
from minidb.vfs import OsVfs


def run_seed(seed, psize, cache, nops, klen_choices, vlen_choices,
             use_prefix, prefix_len):
    d = tempfile.mkdtemp(prefix="stress-")
    p = Pager(os.path.join(d, "t.db"), page_size=psize, cache_pages=cache,
              vfs=OsVfs())
    t = BTree.create(p)
    ref = {}
    rnd = random.Random(seed)
    prefix = bytes((i * 37 + 11) & 0xFF for i in range(prefix_len))
    for i in range(nops):
        phase = i * 3 // nops
        r = rnd.random()
        if (r < (0.72 if phase == 1 else 0.4)) and ref:
            dk = rnd.choice(list(ref))
            assert t.delete(dk), "delete answer op %d" % i
            del ref[dk]
        elif r < 0.45:
            nk = prefix + bytes(rnd.getrandbits(8)
                                for _ in range(rnd.choice([0, 1, 600])))
            assert t.delete(nk) == (nk in ref), "missing-delete op %d" % i
            ref.pop(nk, None)
        else:
            kl = rnd.choice(klen_choices)
            k = bytes(rnd.getrandbits(8) for _ in range(kl))
            if use_prefix:
                k = prefix + k
            vl = rnd.choice(vlen_choices)
            v = bytes(rnd.getrandbits(8) for _ in range(vl))
            t.put(k, v)
            ref[k] = v
        expected = sorted(ref.items())
        try:
            t.check()
        except Exception as e:
            print("SEED %d psize %d op %d CHECK FAILED: %s" % (seed, psize, i, e))
            print("  ref size", len(ref))
            raise
        if list(t.scan()) != expected:
            print("SEED %d psize %d op %d SCAN MISMATCH" % (seed, psize, i))
            raise SystemExit(1)
        assert len(set(t.pages())) + p.free_count + 1 == p.page_count, \
            "page leak op %d" % i
    p.close()
    shutil.rmtree(d, ignore_errors=True)


def main():
    n = 0
    for seed in range(6):
        run_seed(seed, 512, 8, 500, [0, 1, 12, 16, 17, 121, 122, 300, 612],
                 [0, 10, 100, 600], True, 64)
        n += 1
        run_seed(seed + 100, 512, 8, 500, [12, 20, 60, 121, 122, 300, 612],
                 [0, 20, 100], False, 0)
        n += 1
        run_seed(seed + 200, 4096, 8, 400, [0, 8, 16, 17, 300, 5000],
                 [0, 50, 300, 2000, 50000], True, 64)
        n += 1
        run_seed(seed + 300, 4096, 256, 400, [1, 5, 16, 130, 600],
                 [0, 7, 300], False, 0)
        n += 1
        print("seed group", seed, "ok")
    print("STRESS PASSED:", n, "runs")


if __name__ == "__main__":
    main()