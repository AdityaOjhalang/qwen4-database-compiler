"""Layer 1: file access. Every disk access of the database goes through a
vfs object, so tests (and later layers) can replace it.

`OsVfs` is the real implementation on top of `os`/`open`/`msvcrt`/`fcntl`.
"""

import os

LOCK_PATH_SUFFIX = ".minidb.lock"


class VfsFile:
    """A file opened through the vfs: positional read/write, truncate, sync,
    an exclusive non-blocking advisory lock released when the process dies
    (the lock lives in a sidecar file, so it survives even if the data file
    handle is duplicated or reopened)."""

    def __init__(self, path, fh, lock_fh):
        self._path = path
        self._fh = fh
        self._lock_fh = lock_fh
        self._closed = False

    # -- data ------------------------------------------------------------
    def read_at(self, offset, n):
        """Read up to n bytes at offset. Short read at end of file."""
        self._check_open()
        if offset < 0:
            raise ValueError("negative offset")
        if n < 0:
            raise ValueError("negative length")
        self._fh.seek(offset)
        return self._fh.read(n)

    def write_at(self, offset, data):
        self._check_open()
        if offset < 0:
            raise ValueError("negative offset")
        self._fh.seek(offset)
        self._fh.write(data)

    def truncate(self, size):
        self._check_open()
        if size < 0:
            raise ValueError("negative size")
        self._fh.truncate(size)
        self._fh.flush()
        os.fsync(self._fh.fileno())

    def size(self):
        self._check_open()
        self._fh.flush()
        return os.fstat(self._fh.fileno()).st_size

    def sync(self):
        """Real fsync of data and metadata."""
        self._check_open()
        self._fh.flush()
        os.fsync(self._fh.fileno())

    # -- lifecycle ---------------------------------------------------------
    def lock(self):
        """Take the exclusive lock. Returns True if acquired, False if
        someone else holds it. Non-blocking; released when the process dies
        (the OS closes the sidecar handle)."""
        self._check_open()
        import msvcrt

        try:
            msvcrt.locking(self._lock_fh.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self._fh.flush()
        finally:
            self._fh.close()
            self._lock_fh.close()
            try:
                os.unlink(self._lock_path())
            except OSError:
                pass

    def _lock_path(self):
        return self._path + LOCK_PATH_SUFFIX

    def _check_open(self):
        if self._closed:
            raise ValueError("file is closed")


class OsVfs:
    """Vfs on top of the real operating system."""

    def open(self, path):
        """Open (creating the parent directory if needed) and return a VfsFile.
        The file is created if missing."""
        d = os.path.dirname(os.path.abspath(path))
        if d and not os.path.isdir(d):
            os.makedirs(d, exist_ok=True)
        exists = os.path.exists(path)
        fh = open(path, "r+b" if exists else "w+b")
        # sidecar lock file: created if missing, never truncated
        lock_fh = open(self._lock_path(path), "a+b")
        if lock_fh.seek(0, os.SEEK_END) == 0:
            lock_fh.write(b"\0")
            lock_fh.flush()
        return VfsFile(path, fh, lock_fh)

    def exists(self, path):
        return os.path.exists(path)

    def delete(self, path):
        """Delete the data file and its sidecar lock file."""
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass
        try:
            os.unlink(self._lock_path(path))
        except FileNotFoundError:
            pass

    @staticmethod
    def _lock_path(path):
        return path + LOCK_PATH_SUFFIX