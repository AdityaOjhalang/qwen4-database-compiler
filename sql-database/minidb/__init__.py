"""minidb: a small SQL database built from scratch (layers 1-3: vfs, pager,
btree; plus the SQL front end: tokenizer, parser, values and evaluator)."""

from .vfs import OsVfs


class DatabaseError(Exception):
    """Raised for any database-level error (bad file, bad page number, ...)."""


class DatabaseLocked(DatabaseError):
    """Raised when the database file is already open, in this or another
    process. The lock is gone when the owner closes the file or dies."""


class SQLError(DatabaseError):
    """Raised for SQL text that cannot be read: a syntax error, an unknown
    character, an unterminated literal. Carries the character offset of the
    problem (position) and, when known, the word or token text it is about
    (word); both appear in the message when present."""

    def __init__(self, message, position=None, word=None):
        self.message = message
        self.position = position
        self.word = word
        text = message
        if word is not None:
            text += ' near "' + str(word) + '"'
        if position is not None:
            text += " at offset " + str(position)
        super().__init__(text)


# Imported last: database.py (and expr.py with it) reads SQLError from
# this package, which is fully defined by now.
from .database import Database, connect

__all__ = ["DatabaseError", "DatabaseLocked", "SQLError", "OsVfs",
           "Database", "connect"]