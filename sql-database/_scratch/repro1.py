"""Scratch repro: count disk reads and memo size per single delete."""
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


def tree_height(t):
    h = 1
    pno = t.root
    while t._read(pno).type != TYPE_LEAF:
        pno = t._read(pno).child0 if t._read(pno).count == 0 else t._read(pno).entries[0][1]
        h += 1
    return h


def main():
    d = tempfile.mkdtemp(prefix="repro1-")
    vfs = CountingVfs(OsVfs())
    p = Pager(os.path.join(d, "t.db"), page_size=512, cache_pages=8, vfs=vfs)
    t = BTree.create(p)
    rnd = random.Random(12345)
    ref = {}
    # mixed key lengths 12..612
    for i in range(2000):
        kl = rnd.choice([12, 20, 60, 121, 122, 300, 612])
        k = bytes(rnd.getrandbits(8) for _ in range(kl))
        v = bytes(rnd.getrandbits(8) for _ in range(rnd.choice([0, 20, 100])))
        t.put(k, v)
        ref[k] = v
    print("height:", tree_height(t), "pages:", len(t.pages()), "file:", p.page_count)

    # instrument _read to track memo growth per operation
    worst = (0, None)
    memo_peak = [0]
    orig_read = BTree._read

    def read_spy(self, page_no, memo=None):
        r = orig_read(self, page_no, memo)
        if memo is not None:
            memo_peak[0] = max(memo_peak[0], len(memo))
        return r

    BTree._read = read_spy

    keys = sorted(ref)
    for i, k in enumerate(keys):
        vfs.reads = 0
        memo_peak[0] = 0
        # count distinct pages read
        got = t.delete(k)
        assert got
        del ref[k]
        if vfs.reads > worst[0]:
            worst = (vfs.reads, (i, k[:12], memo_peak[0]))
        if i % 200 == 0:
            print("op", i, "reads", vfs.reads, "memo peak", memo_peak[0])
    print("WORST delete: reads=%d at %r" % (worst[0], worst[1]))
    p.close()
    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()