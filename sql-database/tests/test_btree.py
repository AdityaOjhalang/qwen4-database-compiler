"""Tests for layer 3: the B+tree (plus its interaction with the pager)."""

import os
import random
import shutil
import tempfile
import time
import types
import unittest

from minidb import DatabaseError
from minidb.btree import BTree, TYPE_LEAF, OFF_TYPE
from minidb.pager import Pager
from minidb.vfs import OsVfs


class TempDirCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="minidb-test-")
        self.vfs = OsVfs()
        self._pagers = []

    def tearDown(self):
        for p in self._pagers:
            try:
                p.close()
            except Exception:
                pass
        shutil.rmtree(self.dir, ignore_errors=True)

    def make_pager(self, name="test.db", **kw):
        p = Pager(os.path.join(self.dir, name), vfs=self.vfs, **kw)
        self._pagers.append(p)
        return p


class CountingVfs:
    """Wraps a vfs and counts read_at calls, so tests can see how many
    pages an operation really reads from disk."""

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
        page = t._read(pno)
        pno = page.child0 if page.count == 0 else page.entries[0][1]
        h += 1
    return h


def all_leaves(t):
    out = []

    def walk(pno):
        page = t._read(pno)
        if page.type == TYPE_LEAF:
            out.append(pno)
        else:
            if page.child0:
                walk(page.child0)
            for _k, c in page.entries:
                walk(c)

    walk(t.root)
    return out


class BTreeBasicTests(TempDirCase):
    def test_empty_tree(self):
        p = self.make_pager(page_size=512)
        t = BTree.create(p)
        self.assertIsNone(t.get(b"anything"))
        self.assertFalse(t.delete(b"anything"))
        self.assertEqual(list(t.scan()), [])
        self.assertEqual(list(t.scan(lo=b"a", hi=b"z")), [])
        self.assertEqual(list(t.scan(reverse=True)), [])
        t.check()
        self.assertEqual(t.pages(), [t.root])
        self.assertEqual(p.page_count, 2)

    def test_put_get_delete(self):
        p = self.make_pager(page_size=512)
        t = BTree.create(p)
        ref = {}
        rnd = random.Random(7)
        for i in range(200):
            k = bytes(rnd.getrandbits(8) for _ in range(rnd.choice([1, 5, 16, 40])))
            v = bytes(rnd.getrandbits(8) for _ in range(rnd.choice([0, 7, 60])))
            t.put(k, v)
            ref[k] = v
            t.check()
        for k, v in ref.items():
            self.assertEqual(t.get(k), v)
        self.assertEqual(list(t.scan()), sorted(ref.items()))
        # replace some values, delete others
        for k in list(ref):
            if rnd.random() < 0.5:
                v = bytes([rnd.getrandbits(8)]) * rnd.choice([0, 3, 200])
                t.put(k, v)
                ref[k] = v
            else:
                self.assertTrue(t.delete(k))
                del ref[k]
        self.assertFalse(t.delete(b"\xff" * 50))
        for k, v in ref.items():
            self.assertEqual(t.get(k), v)
        self.assertEqual(list(t.scan()), sorted(ref.items()))
        self.assertEqual(list(t.scan(reverse=True)), sorted(ref.items(), reverse=True))
        t.check()

    def test_root_page_never_changes(self):
        p = self.make_pager(page_size=512)
        t = BTree.create(p)
        root = t.root
        rnd = random.Random(3)
        keys = []
        for i in range(600):
            k = bytes(rnd.getrandbits(8) for _ in range(16))
            t.put(k, b"x" * 30)
            keys.append(k)
            self.assertEqual(t.root, root)
        for k in keys[:500]:
            t.delete(k)
            self.assertEqual(t.root, root)
        for k in keys[500:]:
            self.assertEqual(t.get(k), b"x" * 30)
        t.check()

    def test_delete_everything_leaves_one_empty_root(self):
        p = self.make_pager(page_size=512)
        t = BTree.create(p)
        root = t.root
        rnd = random.Random(5)
        keys = [bytes(rnd.getrandbits(8) for _ in range(16)) for _ in range(1000)]
        for k in keys:
            t.put(k, b"v" * 40)
        self.assertGreater(tree_height(t), 1)
        for k in keys:
            self.assertTrue(t.delete(k))
        t.check()
        self.assertEqual(set(t.pages()), {root})
        page = t._read(root)
        self.assertEqual(page.type, TYPE_LEAF)
        self.assertEqual(page.count, 0)
        self.assertEqual(p.free_count, p.page_count - 2)  # root + header

    def test_tree_gets_lower_when_it_shrinks(self):
        p = self.make_pager(page_size=512)
        t = BTree.create(p)
        rnd = random.Random(9)
        keys = [bytes(rnd.getrandbits(8) for _ in range(16)) for _ in range(3000)]
        for k in keys:
            t.put(k, b"v")
        high = tree_height(t)
        self.assertGreater(high, 1)
        for k in keys[::2]:
            t.delete(k)
        for k in keys[::3]:
            t.delete(k)
        t.check()
        # now shrink to the first 50 keys: the tree must come back down
        for k in keys[50:]:
            t.delete(k)
        t.check()
        self.assertLess(tree_height(t), high)
        self.assertLessEqual(len(list(t.scan())), 50)

    def test_argument_types(self):
        p = self.make_pager(page_size=512)
        t = BTree.create(p)
        t.put(bytearray(b"key"), memoryview(b"val"))
        self.assertEqual(t.get(bytearray(b"key")), b"val")
        for bad in ("str", None, 42, ["list"]):
            with self.assertRaises(DatabaseError):
                t.put(bad, b"v")
            with self.assertRaises(DatabaseError):
                t.get(bad)
        with self.assertRaises(DatabaseError):
            t.put(b"k", "not bytes")

    def test_replace_with_bigger_smaller_values(self):
        p = self.make_pager(page_size=512)
        t = BTree.create(p)
        ref = {}
        rnd = random.Random(13)
        keys = [bytes(rnd.getrandbits(8) for _ in range(rnd.choice([1, 16, 130])))
                for _ in range(40)]
        for k in keys:
            for vlen in (600, 5, 300, 0, 121, 122):
                v = bytes(rnd.getrandbits(8) for _ in range(vlen))
                t.put(k, v)
                ref[k] = v
                self.assertEqual(t.get(k), v)
        self.assertEqual(list(t.scan()), sorted(ref.items()))
        t.check()


class BTreeLongKeyTests(TempDirCase):
    def test_shared_long_prefixes(self):
        # page 512 -> inline keys stop at 121 bytes, so all of these keys
        # live on overflow chains and share their first 16 bytes
        p = self.make_pager(page_size=512, cache_pages=8)
        t = BTree.create(p)
        prefix = bytes((i * 7 + 3) & 0xFF for i in range(200))
        ref = {}
        rnd = random.Random(17)
        keys = [prefix + bytes([rnd.getrandbits(8)]) * rnd.choice([0, 1, 5, 40])
                for _ in range(60)]
        # tricky keys: exact 16-byte prefix of the stored keys, shorter
        # prefixes, and a prefix of a prefix
        keys += [prefix[:16], prefix[:15], prefix[:200], prefix + b""]
        keys = list(dict.fromkeys(keys))  # dedupe, keep order
        for k in keys:
            v = b"v" * rnd.choice([0, 30, 500])
            t.put(k, v)
            ref[k] = v
        for k in keys:
            self.assertEqual(t.get(k), ref[k])
        # the 16-byte prefix itself is NOT a key (unless it was added above)
        self.assertEqual(t.get(prefix[:16]), ref.get(prefix[:16]))
        self.assertEqual(list(t.scan()), sorted(ref.items()))
        self.assertEqual(list(t.scan(reverse=True)), sorted(ref.items(), reverse=True))
        # deletes: every other key
        for k in keys[::2]:
            self.assertEqual(t.delete(k), k in ref)
            ref.pop(k, None)
        for k in keys[1::2]:
            self.assertEqual(t.get(k), ref[k])
        self.assertEqual(list(t.scan()), sorted(ref.items()))
        t.check()
        self.assertEqual(len(set(t.pages())) + p.free_count + 1, p.page_count)

    def test_huge_key_and_value(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        t = BTree.create(p)
        big_key = bytes((i * 31 + 7) & 0xFF for i in range(500_000))
        big_val = bytes((i * 13 + 1) & 0xFF for i in range(500_000))
        t.put(big_key, big_val)
        t.put(b"small", b"v")
        self.assertEqual(t.get(big_key), big_val)
        self.assertEqual(t.get(b"small"), b"v")
        self.assertIsNone(t.get(big_key[:1000]))
        items = list(t.scan())
        self.assertEqual([k for k, _ in items], sorted([big_key, b"small"]))
        self.assertEqual(dict(items)[big_key], big_val)
        t.check()
        # delete it again; key chain + value chain go back to the free list
        chain_pages = (500_000 + 507) // 508  # 508 data bytes per page
        before_free = p.free_count
        self.assertTrue(t.delete(big_key))
        self.assertEqual(p.free_count, before_free + 2 * chain_pages)
        self.assertEqual(t.get(big_key), None)
        t.check()
        self.assertEqual(len(set(t.pages())) + p.free_count + 1, p.page_count)

    def test_key_exactly_at_inline_limit(self):
        # page 512: kmax = 121; test keys of length 121, 122 and 123
        p = self.make_pager(page_size=512)
        t = BTree.create(p)
        ref = {}
        for n in (120, 121, 122, 123):
            k = bytes([(i + n) & 0xFF for i in range(n)])
            v = bytes([(i * 3) & 0xFF for i in range(n)])
            t.put(k, v)
            ref[k] = v
        for k, v in ref.items():
            self.assertEqual(t.get(k), v)
        self.assertEqual(list(t.scan()), sorted(ref.items()))
        for k in list(ref):
            self.assertTrue(t.delete(k))
        t.check()


class BTreeRandomTests(TempDirCase):
    def _mixed_ops(self, seed, nops, psize, cache, klen_choices, vlen_choices,
                   check_every=5):
        p = self.make_pager(page_size=psize, cache_pages=cache)
        t = BTree.create(p)
        ref = {}
        rnd = random.Random(seed)
        for i in range(nops):
            r = rnd.random()
            if r < 0.3 and ref:
                dk = rnd.choice(list(ref))
                got = t.delete(dk)
                self.assertEqual(got, dk in ref, "delete answer at op %d" % i)
                ref.pop(dk, None)
            elif r < 0.35:
                nk = bytes(rnd.getrandbits(8)
                           for _ in range(rnd.choice(klen_choices)))
                got = t.delete(nk)
                self.assertEqual(got, nk in ref, "missing-delete at op %d" % i)
                ref.pop(nk, None)
            else:
                k = bytes(rnd.getrandbits(8)
                          for _ in range(rnd.choice(klen_choices)))
                v = bytes(rnd.getrandbits(8)
                          for _ in range(rnd.choice(vlen_choices)))
                t.put(k, v)
                ref[k] = v
            if check_every and i % check_every == 0:
                t.check()
                self.assertEqual(
                    len(set(t.pages())) + p.free_count + 1, p.page_count,
                    "page leak at op %d" % i)
        t.check()
        for k, v in ref.items():
            self.assertEqual(t.get(k), v, "get at end, key %r" % (k[:16],))
        self.assertEqual(list(t.scan()), sorted(ref.items()))
        self.assertEqual(list(t.scan(reverse=True)), sorted(ref.items(),
                                                               reverse=True))
        self.assertEqual(
            list(t.scan(lo=b"\x40", hi=b"\x80")),
            [(k, v) for k, v in sorted(ref.items()) if b"\x40" <= k < b"\x80"])
        self.assertEqual(list(t.scan(lo=b"\xf0")),
                         [(k, v) for k, v in sorted(ref.items())
                          if k >= b"\xf0"])
        return p, t, ref

    def test_random_small_pages_tiny_cache(self):
        p, t, ref = self._mixed_ops(
            1, 400, 512, 8, [0, 1, 15, 16, 17, 50, 200, 1000],
            [0, 10, 100, 600])
        self.assertTrue(ref)
        root = t.root
        p.close()
        # reopen: same content, free list and counts
        p2 = self.make_pager()
        t2 = BTree(p2, root)
        self.assertEqual(t2.root, root)
        for k, v in ref.items():
            self.assertEqual(t2.get(k), v)
        self.assertEqual(list(t2.scan()), sorted(ref.items()))
        t2.check()
        self.assertEqual(len(set(t2.pages())) + p2.free_count + 1,
                         p2.page_count)

    def test_random_medium_pages(self):
        self._mixed_ops(2, 300, 4096, 64,
                        [0, 8, 16, 17, 32, 64, 300, 5000],
                        [0, 50, 300, 2000, 50000])

    def test_random_delete_heavy(self):
        # build a big tree first, then delete most of it
        p = self.make_pager(page_size=512, cache_pages=8)
        t = BTree.create(p)
        rnd = random.Random(21)
        keys = [bytes(rnd.getrandbits(8) for _ in range(16))
                for _ in range(2000)]
        for k in keys:
            t.put(k, b"v" * 30)
        for k in keys[:1900]:
            self.assertTrue(t.delete(k))
        t.check()
        # the remaining 100 keys still work
        for k in keys[1900:]:
            self.assertEqual(t.get(k), b"v" * 30)
        self.assertEqual(list(t.scan()),
                         [(k, b"v" * 30) for k in sorted(keys[1900:])])
        # and no page is nearly empty beyond the documented rule
        for leaf in all_leaves(t):
            if leaf != t.root:
                pg = t._read(leaf)
                self.assertTrue(
                    pg.used >= t._usable // 2 or pg.count <= 2
                    or pg.used >= t._usable // 4,
                    "leaf %d too empty: used %d count %d"
                    % (leaf, pg.used, pg.count))


class BTreeMultiTreeTests(TempDirCase):
    def test_two_trees_in_one_file(self):
        p = self.make_pager(page_size=512, cache_pages=16)
        t1 = BTree.create(p)
        t2 = BTree.create(p)
        self.assertNotEqual(t1.root, t2.root)
        rnd = random.Random(23)
        ref1, ref2 = {}, {}
        for i in range(300):
            which = rnd.random() < 0.5
            k = bytes(rnd.getrandbits(8) for _ in range(rnd.choice([1, 16, 130])))
            v = b"v" * rnd.choice([0, 20, 400])
            if which:
                t1.put(k, v)
                ref1[k] = v
            else:
                t2.put(k, v)
                ref2[k] = v
        for k, v in ref1.items():
            self.assertEqual(t1.get(k), v)
        for k, v in ref2.items():
            self.assertEqual(t2.get(k), v)
        used = set(t1.pages()) | set(t2.pages())
        self.assertEqual(len(used) + p.free_count + 1, p.page_count)
        t1.check()
        t2.check()

    def test_drop_frees_everything(self):
        p = self.make_pager(page_size=512, cache_pages=16)
        t1 = BTree.create(p)
        t2 = BTree.create(p)
        rnd = random.Random(29)
        for _ in range(200):
            k = bytes(rnd.getrandbits(8) for _ in range(16))
            t1.put(k, b"x" * 20)
            t2.put(k, b"y" * 300)
        n2 = len(t2.pages())
        before = p.page_count
        t2.drop()
        self.assertEqual(p.free_count, n2)
        self.assertEqual(p.page_count, before)  # file does not shrink
        t1.check()
        # a new tree reuses the freed pages
        t3 = BTree.create(p)
        self.assertLess(t3.root, before)
        t3.put(b"works", b"after drop")
        self.assertEqual(t3.get(b"works"), b"after drop")
        t1.check()
        self.assertEqual(len(set(t1.pages()) | set(t3.pages()))
                         + p.free_count + 1, p.page_count)


class BTreeScanTests(TempDirCase):
    def _build(self, n, psize=4096, cache=64, seed=31):
        p = self.make_pager(page_size=psize, cache_pages=cache)
        t = BTree.create(p)
        rnd = random.Random(seed)
        keys = [bytes(rnd.getrandbits(8) for _ in range(16)) for _ in range(n)]
        for k in keys:
            t.put(k, b"v" * 10)
        return p, t, sorted(keys)

    def test_scan_is_lazy_and_starts_by_descent(self):
        cvfs = CountingVfs(self.vfs)
        p = Pager(os.path.join(self.dir, "scan.db"), page_size=4096,
                  cache_pages=8, vfs=cvfs)
        self._pagers.append(p)
        t = BTree.create(p)
        rnd = random.Random(37)
        keys = [bytes(rnd.getrandbits(8) for _ in range(16))
                for _ in range(3000)]
        for k in keys:
            t.put(k, b"v" * 10)
        keys.sort()
        it = t.scan()
        self.assertTrue(isinstance(it, types.GeneratorType),
                        "scan must return a lazy iterator")
        h = tree_height(t)
        n_leaves = len(all_leaves(t))
        self.assertGreater(n_leaves, 20)
        # a bounded scan starting in the middle must not read every leaf
        # before it (that would be ~n_leaves/2 reads); descent + a leaf or
        # two is O(height)
        cvfs.reads = 0
        mid = keys[len(keys) // 2]
        got = []
        for item in t.scan(lo=mid):
            got.append(item)
            if len(got) == 5:
                break
        self.assertEqual([k for k, _ in got], keys[len(keys) // 2:
                                                        len(keys) // 2 + 5])
        self.assertLessEqual(cvfs.reads, h + 8,
                             "scan reads too many pages: %d" % cvfs.reads)
        # a full forward scan reads about one page per leaf, not more
        cvfs.reads = 0
        n = sum(1 for _ in t.scan())
        self.assertEqual(n, 3000)
        self.assertLessEqual(cvfs.reads, n_leaves + h + 8)

    def test_get_reads_about_tree_height_pages(self):
        p, t, keys = self._build(3000)
        h = tree_height(t)
        root = t.root
        p.close()
        cvfs = CountingVfs(self.vfs)
        p2 = Pager(os.path.join(self.dir, "test.db"), page_size=4096,
                   cache_pages=8, vfs=cvfs)
        self._pagers.append(p2)
        t2 = BTree(p2, root)
        rnd = random.Random(41)
        cvfs.reads = 0
        for _ in range(10):
            k = rnd.choice(keys)
            self.assertEqual(t2.get(k), b"v" * 10)
        # 10 gets, cache 8: at most a handful of reads per get
        self.assertLessEqual(cvfs.reads, 10 * (h + 2))

    def test_scan_bounds_match_sorted_list(self):
        p, t, keys = self._build(500, psize=512, cache=8, seed=43)
        rnd = random.Random(47)
        ref = {k: b"v" * 10 for k in keys}
        for _ in range(20):
            lo = bytes(rnd.getrandbits(8) for _ in range(rnd.choice([0, 8, 16])))
            hi = bytes(rnd.getrandbits(8) for _ in range(rnd.choice([8, 16])))
            rev = rnd.random() < 0.5
            lo_b, hi_b = None, None
            if rnd.random() < 0.8:
                lo_b = lo
            if rnd.random() < 0.8:
                hi_b = hi
            expect = sorted((k, v) for k, v in ref.items()
                            if (lo_b is None or k >= lo_b)
                            and (hi_b is None or k < hi_b))
            if rev:
                expect.reverse()
            self.assertEqual(list(t.scan(lo=lo_b, hi=hi_b, reverse=rev)),
                             expect)


class BTreeCheckTests(TempDirCase):
    def _built_tree(self, n=200, seed=51):
        p = self.make_pager(page_size=512, cache_pages=16)
        t = BTree.create(p)
        rnd = random.Random(seed)
        keys = [bytes(rnd.getrandbits(8) for _ in range(16))
                for _ in range(n)]
        for k in keys:
            t.put(k, b"v" * 20)
        return p, t

    def test_check_passes_on_good_tree(self):
        p, t = self._built_tree()
        t.check()  # must not raise

    def test_check_catches_bad_page_type(self):
        p, t = self._built_tree()
        data = bytearray(p.read(t.root))
        data[OFF_TYPE] = 7
        p.write(t.root, bytes(data))
        with self.assertRaises(DatabaseError):
            t.check()

    def test_check_catches_out_of_order_keys(self):
        p, t = self._built_tree()
        # find a leaf with at least 2 entries and swap two of them
        target = None
        for leaf in all_leaves(t):
            page = t._read(leaf)
            if page.count >= 2:
                target = leaf
                break
        self.assertIsNotNone(target)
        page = t._read(target)
        page.entries[0], page.entries[1] = page.entries[1], page.entries[0]
        t._write(target, page)
        with self.assertRaises(DatabaseError):
            t.check()

    def test_check_catches_broken_leaf_links(self):
        p, t = self._built_tree(500)
        leaves = all_leaves(t)
        self.assertGreater(len(leaves), 2)
        mid = leaves[1]
        page = t._read(mid)
        page.nxt = 0  # break the chain
        t._write(mid, page)
        with self.assertRaises(DatabaseError):
            t.check()


class BTreeSpeedTests(TempDirCase):
    def test_100k_puts_under_30s(self):
        p = self.make_pager(page_size=4096, cache_pages=256)
        t = BTree.create(p)
        rnd = random.Random(42)
        keys = [bytes(rnd.getrandbits(8) for _ in range(16))
                for _ in range(100_000)]
        val = bytes(rnd.getrandbits(8) for _ in range(50))
        start = time.time()
        for k in keys:
            t.put(k, val)
        elapsed = time.time() - start
        self.assertLess(elapsed, 30.0,
                        "100k puts took %.1fs" % elapsed)
        # sanity: the tree really holds them
        self.assertEqual(t.get(keys[12345]), val)
        self.assertEqual(t.get(keys[99999]), val)
        t.check()


if __name__ == "__main__":
    unittest.main()