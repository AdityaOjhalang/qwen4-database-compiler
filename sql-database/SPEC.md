# minidb: shared facts for every task

A SQL database written from scratch in Python 3.12 (`py`), standard library only, on Windows 11.

Hard rules
- The `sqlite3` module (and dbm, shelve) is FORBIDDEN in `minidb/`. In `tests/` you may use `sqlite3` as a reference to compare with.
- Stay inside `S:\AI\projects\qwen-systems\sql-database`. No installs, no downloads, no git commands.
- No fake results, no swallowed errors, no special cases for tests.
- Behaviour rule: for every SQL feature we support, results (values, types, NULLs, column names, sort order) match SQLite 3.49. If this file is silent, do what SQLite does.
- Tests: `tests/test_*.py` with `unittest`, deterministic (fixed seeds). All of them: `py -m unittest discover -s tests` from the `sql-database` folder. The whole suite must stay green and under 2 minutes.
- Do not break public interfaces listed here. Fix bugs you find in earlier layers and say so in your final message.

Folder
- `minidb/` package. `tests/`. `NOTES.md`: short design notes (file format, WAL format, planner), kept up to date by each task.

Layer 1: file access, `minidb/vfs.py`
ALL disk access of the database goes through a vfs object, so tests can replace it.
- `class OsVfs`: `open(path) -> file` (creates if missing), `exists(path) -> bool`, `delete(path)`.
- file: `read_at(offset, n) -> bytes` (short read at end of file), `write_at(offset, data)`, `truncate(size)`, `size() -> int`, `sync()` (real fsync), `lock() -> bool` (exclusive, non-blocking, released when the process dies), `close()`.

Layer 2: `minidb/pager.py`
- `Pager(path, page_size=4096, cache_pages=256, vfs=None)`. An existing file keeps its own page size.
- `allocate() -> int`, `free(page_no)`, `read(page_no) -> bytes`, `write(page_no, data)`, `close()`.
- `page_count` (pages in the file), `free_count` (pages on the free list), `cached_pages` (pages held in memory now, never more than `cache_pages`), `stats` dict with `reads`, `writes`, `hits`.

Layer 3: `minidb/btree.py`, keys and values are `bytes`, sorted by byte order.
- `BTree.create(pager) -> BTree`; `BTree(pager, root)`; `.root` (page number, never changes in the life of the tree).
- `.put(key, value)` (insert or replace), `.get(key) -> bytes | None`, `.delete(key) -> bool`, `.scan(lo=None, hi=None, reverse=False)` -> iterator of `(key, value)` with lo <= key < hi, `.drop()` (free all its pages, root too), `.pages() -> list[int]` (every page it uses), `.check()` (raises on any broken tree rule).
