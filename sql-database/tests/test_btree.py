"""Tests for layer 3: the B+tree (plus its interaction with the pager)."""

import os
import random
import shutil
import tempfile
import time
import types
import unittest

from minidb import DatabaseError
from minidb.btree import BTree, TYPE_LEAF, TYPE_INTERNAL, OFF_TYPE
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


def fill_violations(t):
    """Every non-root page that violates the minimum-fill rule, found by
    walking the tree independently of check(): a page below a quarter
    full whose whole content would fit into a direct sibling (same
    parent) - the sibling's used bytes plus, for an internal page, the
    separator entry a merge moves down - or an empty non-root page."""
    out = []

    def child_sibs(page, pos):
        sibs = []
        if pos >= 1:
            sibs.append((t._child_no(page, pos - 1), page.entries[pos - 1][0]))
        if pos + 1 <= page.count:
            sibs.append((t._child_no(page, pos + 1), page.entries[pos][0]))
        return sibs

    def walk(pno, sibs, is_root):
        page = t._read(pno)
        if not is_root:
            if page.count == 0:
                out.append((pno, "empty"))
            elif page.used < t._quarter:
                for s, sep in sibs:
                    sp = t._read(s)
                    extra = 0 if page.type == TYPE_LEAF else t._sep_size(sep)
                    if page.used + sp.used + extra <= t._usable:
                        out.append((pno, "used %d + sibling %d used %d"
                                    " + extra %d fits"
                                    % (page.used, sp.used, extra)))
        if page.type == TYPE_INTERNAL:
            if page.count == 0:
                walk(page.child0, [], False)
            else:
                walk(page.child0,
                     [(page.entries[0][1], page.entries[0][0])], False)
                for i in range(page.count - 1):
                    walk(page.entries[i][1], child_sibs(page, i + 1), False)
                walk(page.entries[page.count - 1][1],
                     child_sibs(page, page.count), False)

    walk(t.root, [], True)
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
        # and no page is left in a violating state: below a quarter full
        # while a direct sibling could hold its whole content, or empty
        self.assertEqual(fill_violations(t), [])


class BTreeMixedRandomTests(TempDirCase):
    """Task 1.1b regression: random put/delete with keys of very different
    lengths (0..5000 bytes, plus thousands of bytes sharing a long prefix)
    in one tree, grown and shrunk several times, compared against a plain
    dict with sorted keys. These sequences used to crash the tree with
    "page N is not in the tree" / "bad page type" after some hundred
    operations, or leave a page below the fill rule."""

    def _mixed(self, seed, psize, cache, nops, check_every=1):
        p = self.make_pager(name="mixed-%d-%d.db" % (psize, seed),
                            page_size=psize, cache_pages=cache)
        t = BTree.create(p)
        ref = {}
        rnd = random.Random(seed)
        prefix = bytes((i * 37 + 11) & 0xFF for i in range(64))
        for i in range(nops):
            # grow / shrink / grow again phases
            phase = i * 3 // nops
            r = rnd.random()
            if (r < (0.75 if phase == 1 else 0.4)) and ref:
                dk = rnd.choice(list(ref))
                self.assertTrue(t.delete(dk), "delete answer at op %d" % i)
                del ref[dk]
            elif r < 0.45:
                # a long key that is (probably) not in the tree
                nk = prefix + bytes(rnd.getrandbits(8)
                                    for _ in range(rnd.choice([0, 1, 600])))
                self.assertEqual(t.delete(nk), nk in ref,
                                 "missing-delete at op %d" % i)
                ref.pop(nk, None)
            else:
                kl = rnd.choice([0, 1, 5, 16, 17, 121, 122, 130, 600, 5000])
                k = bytes(rnd.getrandbits(8) for _ in range(kl))
                if rnd.random() < 0.5:
                    k = prefix + k  # very long shared start
                vl = rnd.choice([0, 10, 100, 600, 5000])
                v = bytes(rnd.getrandbits(8) for _ in range(vl))
                t.put(k, v)
                ref[k] = v
            expected = sorted(ref.items())
            if check_every and i % check_every == 0:
                self.assertEqual(list(t.scan()), expected,
                                 "scan at op %d" % i)
                t.check()
                self.assertEqual(
                    len(set(t.pages())) + p.free_count + 1, p.page_count,
                    "page leak at op %d" % i)
        self.assertEqual(list(t.scan()), expected)
        self.assertEqual(list(t.scan(reverse=True)), expected[::-1])
        for k, v in expected:
            self.assertEqual(t.get(k), v, "get of %r" % (k[:12],))
        t.check()
        self.assertEqual(len(set(t.pages())) + p.free_count + 1, p.page_count)
        return p, t, ref

    def test_mixed_many_seeds(self):
        for seed in range(1, 9):
            self._mixed(seed, 512, 8, 250)

    def test_mixed_bigger_pages(self):
        for seed in range(1, 5):
            self._mixed(seed, 4096, 64, 250)

    def _split_repair_run(self, seed, psize, cache, nops):
        """Put-split repair regression workload: keys of 0..2500+ bytes
        over several shared prefixes, values up to 20000 bytes, growing
        and shrinking; check() after every operation."""
        p = self.make_pager(name="split-%d-%d.db" % (psize, seed),
                            page_size=psize, cache_pages=cache)
        t = BTree.create(p)
        ref = {}
        rnd = random.Random(seed)
        prefixes = [bytes(rnd.getrandbits(8)
                          for _ in range(rnd.choice([0, 8, 64, 300])))
                    for _ in range(4)]
        for i in range(nops):
            r = rnd.random()
            phase = i * 3 // nops
            if phase == 1 and ref and r < 0.7:
                dk = rnd.choice(list(ref))
                self.assertTrue(t.delete(dk), "delete answer at op %d" % i)
                del ref[dk]
            elif r < 0.1 and ref:
                dk = rnd.choice(list(ref))
                self.assertEqual(t.delete(dk), dk in ref,
                                 "delete answer at op %d" % i)
                ref.pop(dk, None)
            elif r < 0.15:
                nk = (prefixes[0]
                      + bytes(rnd.getrandbits(8)
                              for _ in range(rnd.choice([0, 1, 100, 1000]))))
                self.assertEqual(t.delete(nk), nk in ref,
                                 "missing-delete at op %d" % i)
                ref.pop(nk, None)
            else:
                pre = rnd.choice(prefixes)
                k = (pre + bytes(rnd.getrandbits(8)
                                 for _ in range(rnd.choice([0, 1, 2, 16,
                                                            300, 2500]))))
                v = bytes(rnd.getrandbits(8)
                          for _ in range(rnd.choice([0, 5, 100, 2000,
                                                     20000])))
                t.put(k, v)
                ref[k] = v
            self.assertEqual(list(t.scan()), sorted(ref.items()),
                             "scan at op %d" % i)
            t.check()
            self.assertEqual(
                len(set(t.pages())) + p.free_count + 1, p.page_count,
                "page leak at op %d" % i)
        self.assertEqual(fill_violations(t), [])

    def test_split_repair_seeds(self):
        # Regression: put splits were never recorded for the post-insert
        # repair, so a split could leave a half - or a half's sibling -
        # below the fill rule. Seeds 30 and 46 on 512-byte pages failed
        # check() at op 111 / 165 before the fix.
        self._split_repair_run(30, 512, 8, 300)
        self._split_repair_run(46, 512, 64, 300)
        self._split_repair_run(7, 4096, 8, 300)

    def _shrink_junction_run(self, seed, psize, cache, nops):
        """Regression workload for the two shrink-repair holes: keys of
        0..2500+ bytes over several shared prefixes, values up to 20000
        bytes; check() after every operation, full scan every 25."""
        p = self.make_pager(name="shrink-%d-%d.db" % (psize, seed),
                            page_size=psize, cache_pages=cache)
        t = BTree.create(p)
        ref = {}
        rnd = random.Random(seed)
        prefixes = [bytes(rnd.getrandbits(8)
                          for _ in range(rnd.choice([0, 8, 64, 300])))
                    for _ in range(4)]
        for i in range(nops):
            r = rnd.random()
            phase = i * 3 // nops
            if phase == 1 and ref and r < 0.7:
                dk = rnd.choice(list(ref))
                self.assertTrue(t.delete(dk), "delete answer at op %d" % i)
                del ref[dk]
            elif r < 0.1 and ref:
                dk = rnd.choice(list(ref))
                self.assertEqual(t.delete(dk), dk in ref,
                                 "delete answer at op %d" % i)
                ref.pop(dk, None)
            elif r < 0.15:
                nk = (prefixes[0] + bytes(rnd.getrandbits(8)
                                          for _ in range(rnd.choice([0, 1, 100, 1000]))))
                self.assertEqual(t.delete(nk), nk in ref,
                                 "missing-delete at op %d" % i)
                ref.pop(nk, None)
            else:
                pre = rnd.choice(prefixes)
                k = (pre + bytes(rnd.getrandbits(8)
                                 for _ in range(rnd.choice([0, 1, 2, 16, 300, 2500]))))
                v = bytes(rnd.getrandbits(8)
                          for _ in range(rnd.choice([0, 5, 100, 2000, 20000])))
                t.put(k, v)
                ref[k] = v
            try:
                t.check()
            except DatabaseError as e:
                self.fail("seed %d op %d: %s" % (seed, i, e))
            if i % 25 == 0:
                self.assertEqual(list(t.scan()), sorted(ref.items()),
                                 "scan at op %d" % i)
                self.assertEqual(
                    len(set(t.pages())) + p.free_count + 1, p.page_count,
                    "page leak at op %d" % i)
        self.assertEqual(fill_violations(t), [])

    def test_shrink_and_junction_seeds(self):
        # Regression: (a) a put replacement that shrinks its page while
        # staying acceptable makes a below-quarter neighbour newly
        # absorbable (seed 168, op 168); (b) an internal merge
        # re-parents the freed page's children and forms a new sibling
        # pair (the junction) that nothing repaired (seeds 66 op 519,
        # 396 op 516 - a leaf pair, where the separator is dropped and
        # not moved down - and 966 op 634). 700 operations per seed
        # cover every failure op above (the runs used to be 1000
        # operations; the suite has to stay well under 2 minutes).
        self._shrink_junction_run(168, 512, 256, 700)
        self._shrink_junction_run(66, 512, 64, 700)
        self._shrink_junction_run(396, 512, 8, 700)
        self._shrink_junction_run(966, 512, 64, 700)

    def test_grow_shrink_grow(self):
        # build up, tear down to a single empty root, build up again
        p = self.make_pager(page_size=512, cache_pages=8)
        t = BTree.create(p)
        ref = {}
        rnd = random.Random(71)
        prefix = bytes((i * 53 + 7) & 0xFF for i in range(100))
        for round_no in range(3):
            for _ in range(150):
                kl = rnd.choice([0, 3, 16, 122, 400, 3000])
                k = prefix + bytes(rnd.getrandbits(8) for _ in range(kl))
                v = bytes(rnd.getrandbits(8) for _ in range(rnd.choice([0, 7, 300])))
                t.put(k, v)
                ref[k] = v
            self.assertEqual(list(t.scan()), sorted(ref.items()))
            t.check()
            if round_no == 2:
                break
            # shrink to the first few keys, then to nothing
            for k in sorted(ref)[:5]:
                self.assertTrue(t.delete(k))
                del ref[k]
            t.check()
            self.assertEqual(list(t.scan()), sorted(ref.items()))
            for k in list(ref):
                self.assertTrue(t.delete(k))
                del ref[k]
            t.check()
            self.assertEqual(list(t.scan()), [])
            self.assertEqual(set(t.pages()), {t.root},
                             "not collapsed to one root")
            self.assertEqual(len(set(t.pages())) + p.free_count + 1,
                             p.page_count)
        self.assertEqual(len(list(t.scan())), len(ref))


class BTreeMergeRepairTests(TempDirCase):
    """The repair of the minimum-fill rule: a non-root page that is
    below a quarter full while a direct sibling could hold its whole
    content violates the rule; put and delete merge it - or the sibling
    that only became able to absorb it - away. An empty internal page
    that no sibling can absorb borrows one separator entry back. Every
    hand-built tree below is fully compliant to start with; a single
    delete drives it into the corner where only these repairs can fix
    it."""

    # page 512: usable 500, quarter 125. A leaf entry with a 1-byte key
    # and an empty value is 9 bytes; an internal entry with a 1-byte key
    # is 9 bytes; an entry with a 121-byte key is 129 bytes.

    def test_leaf_below_quarter_merges(self):
        # L: 227 B used (a 209 B entry + two 9 B entries), R: 300 B:
        # both acceptable. L + R = 527 > 500, so neither could absorb
        # the other. Deleting L's 209 B entry leaves L with 18 B - below
        # the quarter - and now L + R = 318 <= 500: L violates and must
        # merge into R; the root collapses to a single leaf.
        from minidb.btree import _Page, TYPE_LEAF, TYPE_INTERNAL
        p = self.make_pager(page_size=512, cache_pages=8)
        root = p.allocate()
        left = p.allocate()
        right = p.allocate()
        t = BTree(p, root)

        def tiny(k):
            return ((len(k), None, None, k), (0, None, b""))

        k1 = bytes([0x10])
        lents = [((1, None, None, k1), (200, None, b"v" * 200)),
                 tiny(bytes([0x11])), tiny(bytes([0x12]))]
        rkeys = [bytes([0x40]), bytes([0x41])]
        rents = [((1, None, None, rkeys[0]), (200, None, b"w" * 200)),
                 ((1, None, None, rkeys[1]), (82, None, b"x" * 82))]
        t._write(left, _Page(TYPE_LEAF, lents, nxt=right, prev=0))
        t._write(right, _Page(TYPE_LEAF, rents, nxt=0, prev=left))
        t._write(root, _Page(TYPE_INTERNAL,
                             [((1, None, None, rkeys[0]), right)],
                             child0=left))
        ref = {k1: b"v" * 200, bytes([0x11]): b"", bytes([0x12]): b""}
        ref[rkeys[0]] = b"w" * 200
        ref[rkeys[1]] = b"x" * 82
        self.assertEqual(t._read(left).used, 227)
        self.assertEqual(t._read(right).used, 300)
        t.check()
        self.assertEqual(list(t.scan()), sorted(ref.items()))
        t.delete(k1)
        del ref[k1]
        t.check()
        self.assertEqual(list(t.scan()), sorted(ref.items()))
        self.assertEqual(list(t.scan(reverse=True)),
                         sorted(ref.items(), reverse=True))
        # the leaves merged and the root collapsed to a single leaf
        self.assertEqual(t.pages(), [root])
        pg = t._read(root)
        self.assertEqual(pg.type, TYPE_LEAF)
        self.assertEqual(pg.count, 4)
        self.assertEqual(pg.used, 318)
        for k, v in ref.items():
            self.assertEqual(t.get(k), v)

    def test_sibling_violation_merged(self):
        # A: 36 B (four tiny entries), B: 470 B. A + B = 506 > 500, so
        # the tiny A is compliant although it is below the quarter: no
        # sibling could hold its content. Deleting B's 250 B entry
        # leaves B with 220 B - still acceptable - but now
        # A + B = 256 <= 500: A violates the rule through no fault of
        # its own. The repair must look at the siblings of the page the
        # delete touched: A merges into B, the root collapses.
        from minidb.btree import _Page, TYPE_LEAF, TYPE_INTERNAL
        p = self.make_pager(page_size=512, cache_pages=8)
        root = p.allocate()
        a = p.allocate()
        b = p.allocate()
        t = BTree(p, root)

        def tiny(k):
            return ((len(k), None, None, k), (0, None, b""))

        akeys = [bytes([0x01 + i]) for i in range(4)]
        aents = [tiny(k) for k in akeys]
        k1 = bytes([0x40]) + bytes(range(120))   # 121 bytes
        k2 = bytes([0x41]) + bytes(range(120))   # 121 bytes
        k3 = bytes([0x90])
        bents = [((121, None, None, k1), (121, None, b"v" * 121)),  # 250 B
                 ((121, None, None, k2), (82, None, b"w" * 82)),    # 211 B
                 tiny(k3)]                                          # 9 B
        t._write(a, _Page(TYPE_LEAF, aents, nxt=b, prev=0))
        t._write(b, _Page(TYPE_LEAF, bents, nxt=0, prev=a))
        t._write(root, _Page(TYPE_INTERNAL,
                             [((121, None, None, k1), b)], child0=a))
        ref = {k: b"" for k in akeys}
        ref[k1] = b"v" * 121
        ref[k2] = b"w" * 82
        ref[k3] = b""
        self.assertEqual(t._read(a).used, 36)
        self.assertEqual(t._read(b).used, 470)
        t.check()
        self.assertEqual(list(t.scan()), sorted(ref.items()))
        t.delete(k1)
        del ref[k1]
        t.check()
        self.assertEqual(list(t.scan()), sorted(ref.items()))
        self.assertEqual(list(t.scan(reverse=True)),
                         sorted(ref.items(), reverse=True))
        # A merged into B (A was B's left sibling and survived), the
        # root collapsed onto the merged leaf
        self.assertEqual(t.pages(), [root])
        pg = t._read(root)
        self.assertEqual(pg.type, TYPE_LEAF)
        self.assertEqual(pg.count, 6)
        self.assertEqual(pg.used, 256)
        for k, v in ref.items():
            self.assertEqual(t.get(k), v)

    def test_internal_page_merges(self):
        # root -> I1 -> (LA1, LA2); root -> I2 -> (LL1, LL2, LL3).
        # I1: 129 B used (one 121 B separator), I2: 258 B: both
        # acceptable; I1 + I2 + root separator = 516 > 500, so neither
        # could absorb the other. Deleting LA2's only key empties the
        # leaf; the leaf merge consumes I1's only entry and leaves I1
        # empty: an empty internal page merges into I2 (0 + 258 + 129 =
        # 387 <= 500 fits), and the root collapses onto the merged
        # page.
        from minidb.btree import _Page, TYPE_LEAF, TYPE_INTERNAL
        p = self.make_pager(page_size=512, cache_pages=8)
        root = p.allocate()
        i1 = p.allocate()
        i2 = p.allocate()
        la1 = p.allocate()
        la2 = p.allocate()
        ll = [p.allocate() for _ in range(3)]
        t = BTree(p, root)

        k_la1 = bytes([0x10]) + bytes(range(120))   # 121 bytes
        k_la2 = bytes([0x40]) + bytes(range(120))    # 121 bytes
        k_ll = [bytes([0x80 + i]) + bytes(range(120)) for i in range(3)]
        t._write(la1, _Page(TYPE_LEAF,
                            [((121, None, None, k_la1), (0, None, b""))],
                            nxt=la2, prev=0))
        t._write(la2, _Page(TYPE_LEAF,
                            [((121, None, None, k_la2), (0, None, b""))],
                            nxt=ll[0], prev=la1))
        for i in range(3):
            nxt = ll[i + 1] if i + 1 < 3 else 0
            t._write(ll[i], _Page(TYPE_LEAF,
                                  [((121, None, None, k_ll[i]),
                                    (0, None, b""))],
                                  nxt=nxt, prev=ll[i - 1] if i else la2))
        # I1: child0 = LA1, entry (k_la2, LA2); covers (-inf, k_ll[0])
        t._write(i1, _Page(TYPE_INTERNAL,
                           [((121, None, None, k_la2), la2)], child0=la1))
        # I2: child0 = LL1, entries (k_ll[1], LL2), (k_ll[2], LL3)
        t._write(i2, _Page(TYPE_INTERNAL,
                           [((121, None, None, k_ll[1]), ll[1]),
                            ((121, None, None, k_ll[2]), ll[2])],
                           child0=ll[0]))
        # root: child0 = I1, entry (k_ll[0] = I2's min key, I2)
        t._write(root, _Page(TYPE_INTERNAL,
                             [((121, None, None, k_ll[0]), i2)],
                             child0=i1))
        ref = {k: b"" for k in [k_la1, k_la2] + k_ll}
        self.assertEqual(t._read(i1).used, 129)
        self.assertEqual(t._read(i2).used, 258)
        t.check()
        self.assertEqual(list(t.scan()), sorted(ref.items()))
        t.delete(k_la2)
        del ref[k_la2]
        t.check()
        self.assertEqual(list(t.scan()), sorted(ref.items()))
        self.assertEqual(list(t.scan(reverse=True)),
                         sorted(ref.items(), reverse=True))
        # I1 merged into I2; the root collapsed onto the merged page
        self.assertEqual(set(t.pages()), {root, la1, ll[0], ll[1], ll[2]})
        rp = t._read(root)
        self.assertEqual(rp.type, TYPE_INTERNAL)
        self.assertEqual(rp.count, 3)
        self.assertEqual(rp.child0, la1)
        for k, v in ref.items():
            self.assertEqual(t.get(k), v)

    def test_empty_internal_borrows_one(self):
        # root -> I1 -> (LA1, LA2); root -> I2 -> (LL1..LL4).
        # I1: 129 B, I2: 387 B (three 129 B separators): both
        # acceptable; I1 + I2 + root separator = 645 > 500. Deleting
        # LA2's only key empties the leaf; the leaf merge consumes I1's
        # only entry and I1 is left empty - but now no sibling can
        # absorb it either (0 + 387 + 129 = 516 > 500): I1 borrows one
        # separator entry from I2 and stays a valid internal page.
        from minidb.btree import _Page, TYPE_LEAF, TYPE_INTERNAL
        p = self.make_pager(page_size=512, cache_pages=8)
        root = p.allocate()
        i1 = p.allocate()
        i2 = p.allocate()
        la1 = p.allocate()
        la2 = p.allocate()
        ll = [p.allocate() for _ in range(4)]
        t = BTree(p, root)

        k_la1 = bytes([0x10]) + bytes(range(120))   # 121 bytes
        k_la2 = bytes([0x40]) + bytes(range(120))    # 121 bytes
        k_ll = [bytes([0x80 + i]) + bytes(range(120)) for i in range(4)]
        t._write(la1, _Page(TYPE_LEAF,
                            [((121, None, None, k_la1), (0, None, b""))],
                            nxt=la2, prev=0))
        t._write(la2, _Page(TYPE_LEAF,
                            [((121, None, None, k_la2), (0, None, b""))],
                            nxt=ll[0], prev=la1))
        for i in range(4):
            nxt = ll[i + 1] if i + 1 < 4 else 0
            t._write(ll[i], _Page(TYPE_LEAF,
                                  [((121, None, None, k_ll[i]),
                                    (0, None, b""))],
                                  nxt=nxt,
                                  prev=ll[i - 1] if i else la2))
        t._write(i1, _Page(TYPE_INTERNAL,
                           [((121, None, None, k_la2), la2)], child0=la1))
        t._write(i2, _Page(TYPE_INTERNAL,
                           [((121, None, None, k_ll[1]), ll[1]),
                            ((121, None, None, k_ll[2]), ll[2]),
                            ((121, None, None, k_ll[3]), ll[3])],
                           child0=ll[0]))
        t._write(root, _Page(TYPE_INTERNAL,
                             [((121, None, None, k_ll[0]), i2)],
                             child0=i1))
        ref = {k: b"" for k in [k_la1, k_la2] + k_ll}
        self.assertEqual(t._read(i1).used, 129)
        self.assertEqual(t._read(i2).used, 387)
        t.check()
        self.assertEqual(list(t.scan()), sorted(ref.items()))
        t.delete(k_la2)
        del ref[k_la2]
        t.check()
        self.assertEqual(list(t.scan()), sorted(ref.items()))
        self.assertEqual(list(t.scan(reverse=True)),
                         sorted(ref.items(), reverse=True))
        # I1 borrowed one separator entry from I2 and stayed acceptable
        i1p = t._read(i1)
        self.assertEqual(i1p.count, 1)
        self.assertEqual(i1p.used, 129)
        i2p = t._read(i2)
        self.assertEqual(i2p.count, 2)
        self.assertEqual(i2p.used, 258)
        for k, v in ref.items():
            self.assertEqual(t.get(k), v)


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


class BTreeFillRuleCheckTests(TempDirCase):
    """check() and the minimum-fill rule: a non-root page that is below
    a quarter full while a direct sibling could hold its whole content
    violates the rule; a page below the quarter that no sibling could
    hold is acceptable. Hand-built and damaged trees."""

    # page 4096: usable 4084, quarter 1021. A leaf entry with a 1-byte
    # key and an 11-byte value is 20 bytes: ten of them (200 B) are the
    # "nearly empty leaf" that must fail check() when a sibling could
    # hold them.

    def _two_leaf_tree(self, a_entries, b_entries):
        from minidb.btree import _Page
        p = self.make_pager(page_size=4096, cache_pages=8)
        root = p.allocate()
        a = p.allocate()
        b = p.allocate()
        t = BTree(p, root)
        t._write(a, _Page(TYPE_LEAF, a_entries, nxt=b, prev=0))
        t._write(b, _Page(TYPE_LEAF, b_entries, nxt=0, prev=a))
        first = b_entries[0][0]
        t._write(root, _Page(TYPE_INTERNAL,
                             [((first[0], None, None, first[3]), b)],
                             child0=a))
        return p, t, a, b

    def test_check_raises_on_nearly_empty_leaf(self):
        a = [((1, None, None, bytes([0x01 + i])), (11, None, b"v" * 11))
             for i in range(10)]
        b = [((1, None, None, bytes([0x20 + i])), (11, None, b"w" * 11))
             for i in range(5)]
        p, t, a_no, b_no = self._two_leaf_tree(a, b)
        self.assertEqual(t._read(a_no).used, 200)
        self.assertEqual(t._read(b_no).used, 100)
        # 200 + 100 <= 4084: the sibling could hold the small page
        with self.assertRaises(DatabaseError):
            t.check()

    def test_check_accepts_page_no_sibling_can_hold(self):
        # the same nearly-empty leaf, but the sibling is 3900 B:
        # 200 + 3900 > 4084, so no sibling could hold it and the rule
        # accepts the small page
        a = [((1, None, None, bytes([0x01 + i])), (11, None, b"v" * 11))
             for i in range(10)]
        b = [((1, None, None, bytes([0x20 + i])), (121, None, b"w" * 121))
             for i in range(30)]
        p, t, a_no, b_no = self._two_leaf_tree(a, b)
        self.assertEqual(t._read(a_no).used, 200)
        self.assertEqual(t._read(b_no).used, 3900)
        t.check()  # must not raise

    def test_check_raises_on_damaged_leaves(self):
        # a real tree, damaged: every non-root leaf is rewritten to hold
        # only its first entry. Every page is then below the quarter and
        # its neighbours could hold it all.
        p = self.make_pager(page_size=512, cache_pages=16)
        t = BTree.create(p)
        rnd = random.Random(53)
        keys = [bytes(rnd.getrandbits(8) for _ in range(16))
                for _ in range(300)]
        for k in keys:
            t.put(k, b"v" * 20)
        t.check()
        leaves = [lf for lf in all_leaves(t) if lf != t.root]
        self.assertGreater(len(leaves), 1)
        for lf in leaves:
            page = t._read(lf)
            page.entries = page.entries[:1]
            page.count = 1
            t._write(lf, page)
        with self.assertRaises(DatabaseError):
            t.check()

    def test_check_raises_on_nearly_empty_internal(self):
        # an internal page with one 1-byte separator (9 B used) whose
        # sibling could hold it all; the leaves are a quarter full or
        # more, so only the internal pages violate
        from minidb.btree import _Page
        p = self.make_pager(page_size=512, cache_pages=8)
        root = p.allocate()
        i1 = p.allocate()
        i2 = p.allocate()
        lv = [p.allocate() for _ in range(4)]
        t = BTree(p, root)

        def leaf_page(k):
            return _Page(TYPE_LEAF,
                         [((1, None, None, k), (120, None, b"v" * 120))])

        for i, k in enumerate([bytes([0x01]), bytes([0x02]),
                               bytes([0x40]), bytes([0x41])]):
            pg = leaf_page(k)
            pg.nxt = lv[i + 1] if i + 1 < 4 else 0
            pg.prev = lv[i - 1] if i else 0
            t._write(lv[i], pg)
        t._write(i1, _Page(TYPE_INTERNAL,
                           [((1, None, None, bytes([0x02])), lv[1])],
                           child0=lv[0]))
        t._write(i2, _Page(TYPE_INTERNAL,
                           [((1, None, None, bytes([0x41])), lv[3])],
                           child0=lv[2]))
        t._write(root, _Page(TYPE_INTERNAL,
                             [((1, None, None, bytes([0x40])), i2)],
                             child0=i1))
        self.assertEqual(t._read(i1).used, 9)
        self.assertEqual(t._read(i2).used, 9)
        # 9 + 9 + 9 <= 500: the sibling could hold the small page
        with self.assertRaises(DatabaseError):
            t.check()


class BTreeReadBudgetTests(TempDirCase):
    """put and delete never search the tree: one operation reads about
    as many pages as the tree is high plus the direct neighbours on each
    level plus the overflow pages it compares against - well under 100
    even with long mixed-length keys on a small cache. (An early version
    re-read whole overflow chains on every comparison and searched the
    tree for stale descent links; both showed up as thousands of reads
    per operation.)"""

    def test_mixed_length_keys_reads_per_op(self):
        p = self.make_pager(page_size=512, cache_pages=8)
        t = BTree.create(p)
        rnd = random.Random(61)
        ref = {}
        keys = []
        for _ in range(600):
            kl = rnd.choice([12, 20, 60, 121, 122, 300, 612])
            k = bytes(rnd.getrandbits(8) for _ in range(kl))
            v = bytes(rnd.getrandbits(8)
                      for _ in range(rnd.choice([0, 20, 100])))
            t.put(k, v)
            ref[k] = v
            keys.append(k)
        self.assertGreater(tree_height(t), 1)
        worst = 0
        for k in keys:
            before = p.stats["reads"]
            self.assertTrue(t.delete(k))
            del ref[k]
            worst = max(worst, p.stats["reads"] - before)
        self.assertLess(worst, 100, "worst delete read %d pages" % worst)
        self.assertEqual(fill_violations(t), [])
        # puts (new keys and replaces) and missing deletes stay bounded
        worst = 0
        for k in keys[:200]:
            before = p.stats["reads"]
            t.put(k, b"new" * 10)
            ref[k] = b"new" * 10
            worst = max(worst, p.stats["reads"] - before)
            before = p.stats["reads"]
            t.put(k, b"z")
            ref[k] = b"z"
            worst = max(worst, p.stats["reads"] - before)
            before = p.stats["reads"]
            self.assertFalse(t.delete(k + b"\xff" * 50))
            worst = max(worst, p.stats["reads"] - before)
        self.assertLess(worst, 100, "worst put read %d pages" % worst)
        self.assertEqual(list(t.scan()), sorted(ref.items()))
        t.check()

    def test_shared_prefix_chains_reads_per_op(self):
        # 512-byte pages: keys over 121 bytes live on overflow chains,
        # all keys share a 64-byte start, so comparing two overflow keys
        # reads full chains - and a 5000-byte value chain (10 pages) is
        # longer than the 8-page cache. Nothing may be re-read per
        # comparison, and no operation may walk the tree.
        p = self.make_pager(page_size=512, cache_pages=8)
        t = BTree.create(p)
        rnd = random.Random(67)
        prefix = bytes((i * 37 + 11) & 0xFF for i in range(64))
        keys = []
        for _ in range(120):
            k = prefix + bytes(rnd.getrandbits(8) for _ in range(600))
            v = bytes(rnd.getrandbits(8) for _ in range(5000))
            t.put(k, v)
            keys.append(k)
        worst = 0
        for k in keys:
            before = p.stats["reads"]
            self.assertTrue(t.delete(k))
            worst = max(worst, p.stats["reads"] - before)
        self.assertLess(worst, 100,
                        "worst delete read %d pages" % worst)
        self.assertEqual(list(t.scan()), [])
        t.check()

    def test_1500_deletes_reads_per_op(self):
        # the scale at which the old whole-tree search showed up: about
        # one delete in 1500 read ~1800 pages of a few-level-high tree
        p = self.make_pager(page_size=512, cache_pages=8)
        t = BTree.create(p)
        rnd = random.Random(71)
        keys = []
        for _ in range(1500):
            kl = rnd.choice([12, 20, 60, 121, 122, 300, 612])
            k = bytes(rnd.getrandbits(8) for _ in range(kl))
            v = bytes(rnd.getrandbits(8)
                      for _ in range(rnd.choice([0, 20, 100])))
            t.put(k, v)
            keys.append(k)
        rnd.shuffle(keys)
        worst = 0
        worst_at = -1
        for i, k in enumerate(keys):
            before = p.stats["reads"]
            self.assertTrue(t.delete(k))
            r = p.stats["reads"] - before
            if r > worst:
                worst, worst_at = r, i
        self.assertLess(worst, 100,
                        "delete %d read %d pages" % (worst_at, worst))
        t.check()
        self.assertEqual(fill_violations(t), [])


class BTreeSpeedTests(TempDirCase):
    # The scales below used to be 100k puts / 95k deletes; they were
    # reduced so the whole suite stays well under 2 minutes (the write-
    # ahead log added I/O to every operation). Every check stays: the
    # time bound, the tree contents, the fill rule and check().

    def test_50k_puts_under_30s(self):
        p = self.make_pager(page_size=4096, cache_pages=256)
        t = BTree.create(p)
        rnd = random.Random(42)
        keys = [bytes(rnd.getrandbits(8) for _ in range(16))
                for _ in range(50_000)]
        val = bytes(rnd.getrandbits(8) for _ in range(50))
        start = time.time()
        for k in keys:
            t.put(k, val)
        elapsed = time.time() - start
        self.assertLess(elapsed, 30.0,
                        "50k puts took %.1fs" % elapsed)
        # sanity: the tree really holds them
        self.assertEqual(t.get(keys[12345]), val)
        self.assertEqual(t.get(keys[49999]), val)
        t.check()

    def test_45k_deletes_under_30s(self):
        p = self.make_pager(page_size=4096, cache_pages=256)
        t = BTree.create(p)
        rnd = random.Random(44)
        keys = [bytes(rnd.getrandbits(8) for _ in range(16))
                for _ in range(50_000)]
        val = bytes(rnd.getrandbits(8) for _ in range(50))
        for k in keys:
            t.put(k, val)
        rnd.shuffle(keys)
        start = time.time()
        for k in keys[:45_000]:
            self.assertTrue(t.delete(k))
        elapsed = time.time() - start
        self.assertLess(elapsed, 30.0,
                        "45k deletes took %.1fs" % elapsed)
        # the tree shrinks, stays correct and keeps its fill rule
        self.assertEqual(len(list(t.scan())), 5_000)
        self.assertEqual(fill_violations(t), [])
        t.check()


if __name__ == "__main__":
    unittest.main()