"""Replay stress seed 101, find the op that creates the violation, dump tree."""
import os
import random
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minidb.btree import BTree
from minidb.pager import Pager
from minidb.vfs import OsVfs


def dump(t, p, label):
    print("---", label)
    for pno in sorted(t.pages()):
        pg = t._read(pno)
        kind = "L" if pg.type == 0 else "I"
        print("  page %-4d %s count=%-3d used=%-4d nxt=%d prev=%d child0=%d"
              % (pno, kind, pg.count, pg.used,
                 pg.nxt if pg.type == 0 else -1,
                 pg.prev if pg.type == 0 else -1,
                 0 if pg.type == 0 else pg.child0))
    print("  free:", p.free_count)


def violations(t):
    """pages that fail the fill rule, found by walking with parent info"""
    out = []

    def walk(pno, sibs):
        pg = t._read(pno)
        if pg.count == 0 and pno != t.root:
            out.append((pno, "empty"))
        elif pno != t.root and pg.used < t._quarter:
            for s, sep in sibs:
                sp = t._read(s)
                extra = 0 if pg.type == 0 else t._sep_size(sep)
                if pg.used + sp.used + extra <= t._usable:
                    out.append((pno, "used %d + sib %d (%s) used %d + extra %d = %d <= %d"
                                % (pg.used, s, "leaf" if sp.type == 0 else "int",
                                   sp.used, extra, pg.used + sp.used + extra,
                                   t._usable)))
        if pg.type != 0:
            n = pg.count
            kids = []
            if n == 0:
                kids = [(pg.child0, [])]
            else:
                kids = [(pg.child0, [(pg.entries[0][1], pg.entries[0][0])])]
                for i in range(n - 1):
                    s = [(t._child_no(pg, i), pg.entries[i][0])]
                    if i + 2 <= n:
                        s.append((pg.entries[i + 1][1], pg.entries[i + 1][0]))
                    kids.append((pg.entries[i][1], s))
                kids.append((pg.entries[n - 1][1],
                             [(t._child_no(pg, n - 1), pg.entries[n - 1][0])]))
            for c, s in kids:
                walk(c, s)

    walk(t.root, [])
    return out


def main():
    seed, psize, cache = 101, 512, 8
    d = tempfile.mkdtemp(prefix="dbg-")
    p = Pager(os.path.join(d, "t.db"), page_size=psize, cache_pages=cache,
              vfs=OsVfs())
    t = BTree.create(p)
    ref = {}
    rnd = random.Random(seed)
    prefix = bytes((i * 37 + 11) & 0xFF for i in range(64))
    for i in range(160):
        phase = i * 3 // 500
        r = rnd.random()
        op = "?"
        key = None
        if (r < (0.72 if phase == 1 else 0.4)) and ref:
            dk = rnd.choice(list(ref))
            t.delete(dk)
            del ref[dk]
            op, key = "del", dk
        elif r < 0.45:
            nk = prefix + bytes(rnd.getrandbits(8)
                                for _ in range(rnd.choice([0, 1, 600])))
            t.delete(nk)
            ref.pop(nk, None)
            op, key = "miss", nk
        else:
            kl = rnd.choice([12, 20, 60, 121, 122, 300, 612])
            k = bytes(rnd.getrandbits(8) for _ in range(kl))
            vl = rnd.choice([0, 20, 100])
            v = bytes(rnd.getrandbits(8) for _ in range(vl))
            t.put(k, v)
            ref[k] = v
            op, key = "put", k
        v = violations(t)
        if v:
            print("op %d %s key=%r -> VIOLATIONS %r (ref %d)"
                  % (i, op, key[:20], v, len(ref)))
            dump(t, p, "after op %d" % i)
            break
    else:
        print("no violation in first 160 ops")
    p.close()
    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()