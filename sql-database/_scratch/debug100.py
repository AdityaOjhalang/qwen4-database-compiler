"""Reproduce the seed-100 crash with argument printing."""
import os
import random
import shutil
import sys
import tempfile
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minidb.btree import BTree
from minidb.pager import Pager
from minidb.vfs import OsVfs

orig = BTree._repair_child_split


def spy(self, page_no, pos, new_child, path):
    try:
        parent = self._read(page_no)
        left_no = self._child_no(parent, pos)
        print("repair_child_split page_no=%d pos=%d new_child=%d path=%s "
              "left_no=%d parent.count=%d children=%s"
              % (page_no, pos, new_child, path, left_no, parent.count,
                 [parent.child0] + [c for _k, c in parent.entries]))
        return orig(self, page_no, pos, new_child, path)
    except Exception:
        print("FAILED: page_no=%d pos=%d new_child=%d path=%s"
              % (page_no, pos, new_child, path))
        raise


BTree._repair_child_split = spy


def main():
    seed, psize, cache = 102, 512, 8
    d = tempfile.mkdtemp(prefix="dbg3-")
    p = Pager(os.path.join(d, "t.db"), page_size=psize, cache_pages=cache,
              vfs=OsVfs())
    t = BTree.create(p)
    ref = {}
    rnd = random.Random(seed)
    prefix = bytes((i * 37 + 11) & 0xFF for i in range(64))
    for i in range(500):
        phase = i * 3 // 500
        r = rnd.random()
        op = "?"
        if (r < (0.72 if phase == 1 else 0.4)) and ref:
            dk = rnd.choice(list(ref))
            op = "del"
            t.delete(dk)
            del ref[dk]
        elif r < 0.45:
            nk = prefix + bytes(rnd.getrandbits(8)
                                for _ in range(rnd.choice([0, 1, 600])))
            op = "miss"
            t.delete(nk)
            ref.pop(nk, None)
        else:
            kl = rnd.choice([12, 20, 60, 121, 122, 300, 612])
            k = bytes(rnd.getrandbits(8) for _ in range(kl))
            vl = rnd.choice([0, 20, 100])
            v = bytes(rnd.getrandbits(8) for _ in range(vl))
            op = "put"
            t.put(k, v)
            ref[k] = v
        try:
            t.check()
        except Exception as e:
            print("op %d %s: CHECK FAILED: %s" % (i, op, e))
            break
    else:
        print("no check failure in 500 ops")
    p.close()
    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()