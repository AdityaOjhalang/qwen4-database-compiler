"""minidb: a small SQL database built from scratch (layers 1-3: vfs, pager, btree)."""

from .vfs import OsVfs


class DatabaseError(Exception):
    """Raised for any database-level error (bad file, bad page number, ...)."""


class DatabaseLocked(DatabaseError):
    """Raised when the database file is already open, in this or another
    process. The lock is gone when the owner closes the file or dies."""


__all__ = ["DatabaseError", "DatabaseLocked", "OsVfs"]