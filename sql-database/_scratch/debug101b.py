"""Trace op 149 of seed 101: before-state, fixup/merge activity."""
import os
import random
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minidb import btree as btree_mod
from minidb.btree import BTree
from minidb.pager import Pager
from minidb.vfs import OsVfs


def dump(t, label):
    print("---", label)
    for pno in sorted(t.pages()):
        pg = t._read(pno)
        kind = "L" if pg.type == 0 else "I"
        kids = []
        if pg.type != 0:
            kids = [pg.child0] + [c for _k, c in pg.entries]
        print("  page %-4d %s count=%-3d used=%-4d nxt=%-4d prev=%-4d kids=%s"
              % (pno, kind, pg.count, pg.used,
                 pg.nxt if pg.type == 0 else 0,
                 pg.prev if pg.type == 0 else 0, kids))


def main():
    seed, psize, cache, TARGET = 101, 512, 8, 149
    d = tempfile.mkdtemp(prefix="dbg2-")
    p = Pager(os.path.join(d, "t.db"), page_size=psize, cache_pages=cache,
              vfs=OsVfs())
    t = BTree.create(p)
    ref = {}
    rnd = random.Random(seed)
    prefix = bytes((i * 37 + 11) & 0xFF for i in range(64))

    log = []
    orig_merge = BTree._merge
    orig_borrow = BTree._borrow_one
    orig_fixup = BTree._fixup

    def merge_spy(self, pno, parent_no, parent, idx, sib_no, side):
        r = orig_merge(self, pno, parent_no, parent, idx, sib_no, side)
        log.append("merge pno=%d sib=%d side=%s -> %d" % (pno, sib_no, side, r))
        return r

    def borrow_spy(self, pno, parent_no, parent, idx, sib_no, side):
        r = orig_borrow(self, pno, parent_no, parent, idx, sib_no, side)
        log.append("borrow_one pno=%d sib=%d side=%s" % (pno, sib_no, side))
        return r

    def fixup_spy(self, leaf_no, path):
        log.append("fixup leaf=%d path=%s" % (leaf_no, path))
        return orig_fixup(self, leaf_no, path)

    BTree._merge = merge_spy
    BTree._borrow_one = borrow_spy
    BTree._fixup = fixup_spy

    for i in range(TARGET + 1):
        phase = i * 3 // 500
        r = rnd.random()
        op = "?"
        key = None
        if i == TARGET:
            dump(t, "before op %d" % i)
            log.clear()
        if (r < (0.72 if phase == 1 else 0.4)) and ref:
            dk = rnd.choice(list(ref))
            op = "del"
            key = dk
            t.delete(dk)
            del ref[dk]
        elif r < 0.45:
            nk = prefix + bytes(rnd.getrandbits(8)
                                for _ in range(rnd.choice([0, 1, 600])))
            op = "miss"
            key = nk
            t.delete(nk)
            ref.pop(nk, None)
        else:
            kl = rnd.choice([12, 20, 60, 121, 122, 300, 612])
            k = bytes(rnd.getrandbits(8) for _ in range(kl))
            vl = rnd.choice([0, 20, 100])
            v = bytes(rnd.getrandbits(8) for _ in range(vl))
            op = "put"
            key = k
            if i == TARGET:
                log.append("put: existing=%s klen=%d vlen=%d oldlen=%d"
                           % (k in ref, len(k), len(v),
                              len(ref.get(k, b""))))
            t.put(k, v)
            ref[k] = v
        if i == TARGET:
            print("op %d was %s key=%r len=%d vlen=%d"
                  % (i, op, key[:12], len(key),
                     len(ref.get(key, b"")) if op == "put" else -1))
            for line in log:
                print("   ", line)
            dump(t, "after op %d" % i)
    p.close()
    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()