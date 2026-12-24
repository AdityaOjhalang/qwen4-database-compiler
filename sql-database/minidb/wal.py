"""Write-ahead log: record format and framing.

The log lives in the file `<db path>-wal`. It is a sequence of records;
each record is a 12-byte header followed by a payload:

    offset  size  field
    0       4     record type (u32)
    4       4     payload length in bytes (u32)
    8       4     CRC32 (zlib) over the 8 header bytes + the payload

Record types:

    REC_PAGE   payload = u32 page number + the page_size bytes of the page.
               A page appears at most once per transaction: a later change
               to the same page updates the record IN PLACE (the position
               is remembered), so the log never grows with repeated writes.
    REC_META   payload = u32 page_count + u32 n_ops + n_ops operations of
               8 bytes each (u32 page number + u32 kind):
                 OP_FREE      the page went onto the free list
                 OP_ALLOC_POP the page was popped from the free list
                 OP_ALLOC_GROW the file grew by one page (the page number
                               is the last one; page_count in the record
                               already includes it)
               The free-list delta is what keeps a small transaction cheap
               even when the file holds tens of thousands of free pages:
               only the operations of THIS transaction are logged, never
               the whole list.
    REC_COMMIT payload = u32 sequence number. Ends a transaction.

Recovery (Pager open) scans records from offset 0. A transaction is
complete only when its REC_COMMIT is intact; PAGE/META records of an
incomplete transaction (a crash mid-commit) and any damaged tail - a bad
CRC, a short read, an impossible length - are ignored, and the log is cut
back to the end of the last complete transaction. Every framing number is
checked before the payload is trusted, so a damaged log can never make
recovery hang or read out of bounds.
"""

import struct
import zlib

WAL_SUFFIX = "-wal"

REC_HDR = 12          # type(4) + length(4) + crc(4)
REC_PAGE = 1
REC_META = 2
REC_COMMIT = 3

OP_FREE = 0
OP_ALLOC_POP = 1
OP_ALLOC_GROW = 2

_HDR = struct.Struct("<II")  # type + length; the crc follows in the header


def wal_path(db_path):
    return db_path + WAL_SUFFIX


def _frame(rtype, payload):
    hdr = _HDR.pack(rtype, len(payload))
    crc = zlib.crc32(hdr + payload) & 0xFFFFFFFF
    return hdr + crc.to_bytes(4, "little") + payload


def page_record(page_no, data):
    """One logged page: the record's payload is the page number plus the
    page_size bytes of data."""
    return _frame(REC_PAGE, page_no.to_bytes(4, "little") + bytes(data))


def page_record_header(page_no, data):
    """The 12-byte header of a PAGE record with this exact content. A
    record updated in place must refresh its header: the CRC covers the
    payload, so the old one would no longer match."""
    plen = 4 + len(data)
    hdr = _HDR.pack(REC_PAGE, plen)
    crc = zlib.crc32(hdr + page_no.to_bytes(4, "little") + bytes(data)) \
        & 0xFFFFFFFF
    return hdr + crc.to_bytes(4, "little")


def meta_record(page_count, ops):
    """The logged transaction header: the committed page count and the
    ordered free-list operations [(kind, page_no), ...]."""
    payload = [page_count.to_bytes(4, "little"), len(ops).to_bytes(4, "little")]
    for kind, pno in ops:
        payload.append(pno.to_bytes(4, "little"))
        payload.append(kind.to_bytes(4, "little"))
    return _frame(REC_META, b"".join(payload))


def commit_record(seq):
    return _frame(REC_COMMIT, seq.to_bytes(4, "little"))


def parse_header(buf):
    """(rtype, payload_len, crc) from 12 header bytes, or None when the
    buffer is short (the log ends mid-record)."""
    if len(buf) < REC_HDR:
        return None
    rtype, plen = _HDR.unpack(buf[0:8])
    return rtype, plen, int.from_bytes(buf[8:12], "little")


def crc_ok(hdr_buf, payload, crc):
    return (zlib.crc32(hdr_buf[0:8] + payload) & 0xFFFFFFFF) == crc