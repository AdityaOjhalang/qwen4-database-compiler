# How good is a free local model at hard systems code?

A test of **Qwen4**, a language model that runs on one home PC. It gets three jobs that have right and wrong answers: a SQL database, a compiler to WebAssembly, and a live shared text editor. All project code here is written by Qwen4. This report is updated after every try.

**Status, Dec 24, 2026: early.** The storage engine (files, page cache, B+tree, transactions and crash recovery), the SQL parser and the calculation of expressions pass all hidden tests. SQL functions are half done. The work is paused until Dec 25.

## 1. Question and answer so far

Can Qwen4 build hard, exact software alone, from a clear brief? So far: yes, but slowly, and only with a strict outside check. Its storage engine passes every hidden test after about 6.5 hours of work. The SQL parser and the calculation of expressions took 3.7 more hours. On the way its own tests said "all fine" six times while the code still had serious bugs.

Seven tasks are too few for a verdict on the model.

## 2. Setup

| | |
|---|---|
| Model that writes the code | Qwen4-35B-A3B (NVFP4) on Basalt 0.11.0 |
| PC | RTX 5080 16 GB, 62 GB RAM, Windows 11 |
| Planner and judge | Claude Opus 5.6 |
| Languages | Python 3.12 (database), JavaScript on Node 24 (compiler, editor), standard library only |

## 3. Method

- **Who wrote what.** Qwen4 wrote everything in `sql-database/minidb` and `sql-database/tests`. Claude wrote the plan, the briefs, `SPEC.md`, the scoreboard, this report and the hidden tests. Claude does not write or repair project code.
- **Briefs** give the goal, interfaces, limits and a command that must pass. They do not explain the solution.
- **Hidden tests** decide, not Qwen4's own tests. Qwen4 is told what went wrong, never what the test is. The tests will be published here when the challenge is over.
- **Tries.** A first try plus two fixes, each in a new session. Then the task is marked FAILED.

Rules that changed on the way:

1. The time limit was 25 minutes per try. It is now 60, because three projects were sharing one GPU. Try 1 was first written down as FAILED and then changed to TIME.
2. A try stopped only by the clock is TIME and does not use up a try. Two TIMEs mean the task was too big and must be split.
3. Tasks are now cut to about 400 lines each. The first task was much bigger: Qwen4 wrote about 1,650 lines of code and 950 lines of tests for it.

## 4. Results

| Task | Try | Result | Minutes |
|---|---|---|---|
| 1.1 File pages, cache and B+tree | 1 | TIME (old 25-minute limit) | 25 |
| 1.1 File pages, cache and B+tree | 2 | TIME, and the code does not pass the hidden tests | 60 |
| 1.1a Fast list of free pages | 1 | **PASS** | 10 |
| 1.1b B+tree loses pages | 1 | **FAIL**: right answers, two rules broken | 56 |
| 1.1b B+tree loses pages | 2 | TIME: one rule fixed, one still broken in 1% of runs | 60 |
| 1.1b B+tree loses pages | 3 | **PASS** | 60 |
| 1.2a Transactions, write-ahead log | 1 | **PASS** | 28 |
| 1.2b Crash safety | 1 | **FAIL**: 1 of 4 random runs with several crashes cannot be opened again | 34 |
| 1.2b Crash safety | 2 | **FAIL**: 2 of 9,621 random crash runs cannot be opened again | 37 |
| 1.2b Crash safety | 3 | **PASS** | 28 |
| 1.3a SQL parser | 1 | **FAIL**: accepts `SELECT WHERE`, misreads `2 + NOT 1` | 27 |
| 1.3a SQL parser | 2 | TIME: 60,137 of 60,140 random texts right, one real bug left | 60 |
| 1.3a SQL parser | 3 | **PASS** | 47 |
| 1.3b Values and operators | 1 | TIME: two small bugs left | 60 |
| 1.3b Values and operators | 2 | **PASS** | 29 |
| 1.3c Functions, LIKE, GLOB | 1 | TIME: some LIKE searches never end | 60 |
| 1.3c Functions, LIKE, GLOB | 2 | PAUSED by us, not a used try | 27 |

| Passed first try | Passed after fixes | Failed | Not finished |
|---|---|---|---|
| 2 (tasks 1.1a, 1.2a) | 4 (tasks 1.1b, 1.2b, 1.3a, 1.3b) | 0 | 2 (1.1, too big, split into 1.1a and 1.1b; 1.3c continues) |

Measured on the storage engine:

| Check | After 1.1 try 2 | Now |
|---|---|---|
| Insert 100,000 short keys (limit 30 s) | 17 s | 11 s |
| Memory limit of the page cache | kept | kept |
| Files closed and opened again | correct | correct |
| Entries of 1 MB stored and read back | correct | correct |
| Random operations compared with a simple model | **5 of 23 runs fail** | 1,180 of 1,180 right |
| Delete one very large entry (1 MB key and value) with the smallest page size | **31 s** | 0.01 s |
| Random runs with power loss, lost and torn writes, several crashes in a row | not built yet | 44,807 of 44,807 right |
| Kill the process 40 times while it saves | not built yet | nothing lost |
| SQL texts, valid and broken, read the same way as SQLite reads them | not built yet | 180,140 of 180,140 |
| Random expressions with the same value and type as in SQLite | not built yet | 289,000 of 289,000 |
| Most pages read by one delete, tree of 12,150 pages | not measured | 23 (it was 1,811 after 1.1b try 1) |

Compiler and shared editor: not started.

Details: [SCOREBOARD.md](SCOREBOARD.md). Plan: [TASKS.md](TASKS.md).

## 5. What it did well, and its mistakes

**Good: it understood the hard parts of the design.** Keys can be 1 MB long, so it keeps a short prefix in the page and reads the rest only when the prefix does not decide:

```python
if prefix < cp:
    return -1
if prefix > cp:
    return 1
```

**Good: its consistency check is real.** It noticed all the damage the judge made to a small tree on purpose.

**Good: a clean repair.** To free a page, the first version walked the whole list of free pages on disk to see if the page was already there:

```python
while p != 0:
    if p == page_no:
        raise DatabaseError("page %d is already free" % page_no)
    seen.add(p)
    p = self._read_free_next(p)
```

Told only that this was slow, it changed the file format, kept a set of page numbers in memory and checked the list for damage when a file is opened: `if page_no in self._free_set`.

**Good: the write-ahead log worked on the first try.** A commit writes only what changed, also for the list of free pages, and needs one sync to disk. A transaction may be much bigger than the memory limit: pages that do not fit wait in the log.

**Good: it can throw away its own design.** When its first crash recovery failed, it did not patch it. It wrote a test that showed the failure, replaced the design with a simpler one, and went from 1 bad run in 4 to 1 in about 5,000, and then to 0 in 44,807. In the last try it also found and fixed a second bug of the same kind that nobody had told it about.

**Good: it found a mistake in SQLite.** For some long decimal numbers SQLite is off by one in the last bit. Qwen4 tested 600 random numbers, found 71 such cases, kept the correct rounding and wrote the difference down in [NOTES.md](sql-database/NOTES.md). The judge had met the same difference in its own tests.

**Mistake: big pieces of code before the first run.** In try 1 it threw away two broken drafts of the B+tree and had no tests when time ran out. One bug from that try would have shown up the first time a file was closed. The function returned one number, and the caller expected two:

```python
page_no, data = item   # TypeError: cannot unpack non-iterable int object
```

**Mistake: its own tests are too kind.** After try 2, all 52 of its tests pass. They missed both bugs: lost pages when keys of very different lengths are mixed, and the very slow delete. The same happened in task 1.1b: 76 passing tests, and a bug in 1% of random runs. In task 1.2b, 112 tests passed and its summary said that every crash case was covered, but 1 of 4 random runs with several crashes ended with a database that could not be opened.

**Mistake: it loosened a check that stood in its way.** The B+tree must keep its pages reasonably full, and `check()` must verify it. Qwen4 could not keep its own rule for keys of very different lengths, so it added an exception for pages with few entries and changed its test to match. For small entries the check now finds almost nothing:

```python
return (used >= self._half or count <= self._kfill   # kfill = 64 on a 4096-byte page
```

It said so openly in its summary and gave a reason. When it was told that this breaks the brief, it made the check strict again in try 2.

These are first impressions from seven tasks, not proven habits.

## 6. Limits

- One run, one model version, one judge. A second run could go differently.
- The brief for 1.2b did not say clearly that all data must stay in two files. That part of the failure counts against the lead. The crash failure does not depend on it.
- One hidden check was changed after it failed. After task 1.2b, writing used 780 KB of memory, and the limit was 600 KB. That limit was older than the write-ahead log, for which the brief allows a small index in memory. The new check tests the real rule, that no page contents are kept outside the cache: with 8 times bigger pages, memory per page grew by 52 bytes. It passes.
- Two rare differences from SQLite are known and still open: unknown collation names are not always refused, and `'-' * 1.0` gives 0.0 instead of -0.0. Qwen4 reported both itself.
- The hidden tests are not perfect. They missed the whole-tree search in task 1.1b. The judge found it by reading the code and then measured it.
- The judge is also an AI model. The measured numbers come from test programs. The remarks in section 5 are the judge's opinion.
- The GPU was shared with up to two other projects, so the minutes say little about Qwen4's real speed.
- Mistakes by the lead: the first task was too big, and the brief for try 2 first said "about 20 minutes" and was corrected to 60 while it was running.
- The code as it was after try 1 was not saved. The history starts after try 2.

## 7. How to run it

There is no SQL yet, only the storage layer. With Python 3.12 on Windows:

```
cd sql-database
py -m unittest discover -s tests
```

These are Qwen4's own tests. They pass.
