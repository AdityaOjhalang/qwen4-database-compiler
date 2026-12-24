"""Confirm: a delete that shrinks page B can leave sibling A violating
(A below a quarter, now fitting into B) without repairing A."""
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from minidb.btree import BTree, _Page, TYPE_LEAF, TYPE_INTERNAL
from minidb.pager import Pager
from minidb.vfs import OsVfs


def leaf_entry(k, v):
    return ((len(k), None, None, k), (len(v), None, v))


def main():
    d = tempfile.mkdtemp(prefix="hole-")
    p = Pager(os.path.join(d, "t.db"), page_size=512, cache_pages=8,
              vfs=OsVfs())
    root = p.allocate()
    a = p.allocate()
    b = p.allocate()
    t = BTree(p, root)

    # A: 4 tiny entries (9 bytes each) = 36 used. Legal only because
    # A + B = 506 > 500 (A cannot be absorbed by B).
    akeys = [bytes([0x01 + i]) for i in range(4)]
    a_ents = [leaf_entry(k, b"") for k in akeys]
    # B: 250 + 211 + 9 = 470 used (>= quarter 125).
    k1 = bytes([0x40]) + bytes(range(120))          # 121 bytes
    k2 = bytes([0x41]) + bytes(range(120))          # 121 bytes
    k3 = bytes([0x90])
    b_ents = [
        ((121, None, None, k1), (121, None, b"B" * 121)),   # 250
        ((121, None, None, k2), (82, None, b"C" * 82)),     # 211
        leaf_entry(k3, b""),                                 # 9
    ]
    t._write(a, _Page(TYPE_LEAF, a_ents, nxt=b, prev=0))
    t._write(b, _Page(TYPE_LEAF, b_ents, nxt=0, prev=a))
    t._write(root, _Page(TYPE_INTERNAL,
                         [((121, None, None, k1), b)], child0=a))
    print("A used", t._read(a).used, "B used", t._read(b).used,
          "quarter", t._quarter)
    t.check()
    print("start state legal")
    # delete the 250-byte entry from B: B = 220 (acceptable), but
    # A (36) + B (220) = 256 <= 500 -> A now violates the fill rule
    t.delete(k1)
    pages = t.pages()
    print("pages after delete:", pages)
    for pno in pages:
        pg = t._read(pno)
        print("  page", pno, "type", pg.type, "count", pg.count,
              "used", pg.used)
    try:
        t.check()
        print("check() PASSED - no hole")
    except Exception as e:
        print("check() RAISED:", e)
    p.close()
    shutil.rmtree(d, ignore_errors=True)


if __name__ == "__main__":
    main()