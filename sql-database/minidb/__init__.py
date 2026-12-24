"""minidb: a small SQL database built from scratch (layers 1-3: vfs, pager, btree)."""

from .vfs import OsVfs


class DatabaseError(Exception):
    """Raised for any database-level error (bad file, bad page number, ...)."""


__all__ = ["DatabaseError", "OsVfs"]