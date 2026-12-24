# Qwen League: systems challenges (lead: Claude, coder: local qwen4 only)

Rules: `S:\AI\projects\_qwen-league\RULES.md`. Lead's test notes are kept outside this folder. Commit and push after every try, passed or not (`Task 1.1a try 1 (FAIL): ...`).

## Challenge 1: sql-database (Python, reference = sqlite3)
Shared facts for briefs: `sql-database/SPEC.md`. All tasks: `local`.
Each piece is one module of about 400 lines. 60 min per try. Two TIMEs on one task: split it.
 Briefs up to 1.3c are in `sql-database/briefs`.
**PAUSED on Dec 24, 12:40 pm. Start again only after a message to continue (planned: Dec 25, about 12:45 pm).** Nothing is running.

Where to continue:
1. Task 1.3c, still try 2: start a new Qwen4 session with 60 minutes. Used so far: try 1 (TIME) and this pause, which does not count. One more TIME means: split 1.3c into 1.3c-1 (LIKE, GLOB, text functions) and 1.3c-2 (printf, format).
2. The brief for the session: read `SPEC.md` and `briefs/1.3c.md`. `minidb/functions.py` is in the middle of a rewrite of `printf` (`_printf`, `_int_field`, `_float_field`), and 10 of the 359 own tests fail. Already fixed: the endless loops in LIKE and GLOB. Still different from SQLite: `printf` and `format` (most), `concat_ws`, a few LIKE, `unhex`, `substr` and wrong errors in `like`, `max`, `ifnull`. Finish the rewrite, compare every flag, width, precision and letter of the brief with `sqlite3` for all types of arguments and missing arguments, no MemoryError for huge widths, `'%a%a%a%a%a%b'` on 5,000 letters in under 1 second, run 50,000 random calls with a time limit per call, keep a smaller version in `tests/test_functions.py`.
3. After the session: judge it (the lead's notes outside this folder say how), write the scoreboard line, update the README, commit, push.
4. Then send `briefs/1.4a.md` (tables, INSERT), and go on in the order below. All briefs up to 1.10 are written.

- [x] 1.1 two TIMEs, so it is SPLIT (code from try 2 is committed, it does not pass):
  - [x] 1.1a (hard) pager: freeing many pages must not get slower with the length of the free list
  - [x] 1.1b (hard) B+tree put/delete with mixed key lengths: rebalance after delete and put loses track of pages; NOTES.md
- [x] 1.2a (hard) log format, begin/commit/rollback, big transactions that spill
- [x] 1.2b (hard) recovery, checkpoint, lock
- [x] 1.3a (medium) tokenizer + parser for expressions and SELECT without tables
- [x] 1.3b (hard) values: affinity, comparison, arithmetic, CAST, number to text
- [ ] 1.3c (hard) functions, LIKE, GLOB, CASE, IN, collations, params
- [ ] 1.4a (hard) record format, catalog, CREATE/DROP TABLE, INSERT
- [ ] 1.4b (hard) one-table SELECT, ORDER BY, LIMIT, UPDATE, DELETE, constraints
- [ ] 1.5a (hard) inner, left and cross joins
- [ ] 1.5b (hard) aggregates, GROUP BY, HAVING, DISTINCT
- [ ] 1.6a (hard) subqueries, correlated too, derived tables
- [ ] 1.6b (hard) UNION/INTERSECT/EXCEPT, CTE
- [ ] 1.7a (hard) CREATE INDEX, index upkeep, unique indexes
- [ ] 1.7b (hard) planner that uses indexes, EXPLAIN
- [ ] 1.8 (hard) SQL transactions, savepoints, statement rollback, crash safety from SQL
- [ ] 1.9 (medium) command line shell
- [ ] 1.10 (hard) speed and memory on 200k rows
- [ ] Extra, only if usage is left: window functions, recursive CTE
- [ ] Final: whole-project fuzz and crash run, result file `sql-database.md`

## Challenge 2: compiler (JavaScript -> WebAssembly bytes), result `compiler.md`
Planned when challenge 1 is done.

## Challenge 3: shared-editor (CRDT + own WebSocket server), result `shared-editor.md`
Planned when challenge 2 is done.
