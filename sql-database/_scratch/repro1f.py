"""Scratch repro v6: trace pager.read calls during one specific op."""
import collections
import os
import random
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minidb.btree import BTree
from minidb.pager import Pager
from minidb.vfs import OsVfs

TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 483


def main():
    seed, psize, cache = 18, 512, 8
    d = tempfile.mkdtemp(prefix="repro1f-")
    p = Pager(os.path.join(d, "t.db"), page_size=psize, cache_pages=cache, vfs=OsVfs())
    t = BTree.create(p)
    ref = {}
    rnd = random.Random(seed)
    prefix = bytes((i * 37 + 11) & 0xFF for i in range(64))

    log = []
    orig_read = p.read

    def read_spy(page_no):
        log.append(page_no)
        return orig_read(page_no)

    p.read = read_spy
    for i in range(TARGET + 1):
        phase = i * 3 // 1500
        r = rnd.random()
        log.clear()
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
    print("op", TARGET, op, "reads:", len(log))
    print("sequence:", log)
    print("counts:", collections.Counter(log).most_common(12))
    p.close()
    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()