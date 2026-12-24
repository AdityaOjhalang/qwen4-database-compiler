# Qwen League: systems challenges (lead: Claude, coder: local qwen4 only)

Rules: `S:\AI\projects\_qwen-league\RULES.md`. Lead's test notes are kept outside this folder. Commit and push after every try, passed or not (`Task 1.1a try 1 (FAIL): ...`).

## Challenge 1: sql-database (Python, reference = sqlite3)
Shared facts for briefs: `sql-database/SPEC.md`. All tasks: `local`.
Each piece is one module of about 400 lines. 60 min per try. Two TIMEs on one task: split it.
 Briefs up to 1.3c are in `sql-database/briefs`.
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
