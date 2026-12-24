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
               8 bytes each (u32 page number + u32 kind) + u32 n_img +
               n_img pairs of (u32 page number, u32 image CRC32):
                 OP_FREE      the page went onto the free list
                 OP_ALLOC_POP the page was popped from the free list
                 OP_ALLOC_GROW the file grew by one page (the page number
                               is the last one; page_count in the record
                               already includes it)
               The free-list delta is what keeps a small transaction cheap
               even when the file holds tens of thousands of free pages:
               only the operations of THIS transaction are logged, never
               the whole list. The image CRCs are what make the
               transaction verifiable as a whole: at its COMMIT the scan
               checks that every PAGE record of the transaction holds
               exactly the image the META names (and that the sets match).
               A record whose bytes are an OLDER version of the page - an
               in-place update a crash lost while the original append was
               kept - or bytes glued from another generation then fail
               this check, and the transaction counts as damaged.
    REC_COMMIT payload = u32 sequence number. Ends a transaction.
    REC_FREE   payload = u32 page_count + u32 n + n x u32 free page
               numbers (the whole LIFO free stack). A checkpoint appends
               one at its start and syncs it before it touches the main
               file: it is the free-list base the logged transactions
               depend on, so a crash that tore the main file's header
               and free area still leaves a base to replay from. It is
               cut away when the checkpoint finishes; it is never a
               transaction.

Recovery (Pager open) scans records from offset 0. A transaction is
complete only when its REC_COMMIT is intact AND its records match its
META: every PAGE record of the transaction holds exactly the page image
the META names, and no page is logged twice. PAGE/META records of an
incomplete transaction (a crash mid-commit) and any damaged tail - a bad
CRC, a short read, an impossible length, a record set that does not match
its META - are ignored, and the log is cut back to the end of the last
complete transaction. Every framing number is checked before the payload
is trusted, so a damaged log can never make recovery hang or read out of
bounds.
"""

import struct
import zlib

WAL_SUFFIX = "-wal"

REC_HDR = 12          # type(4) + length(4) + crc(4)
REC_PAGE = 1
REC_META = 2
REC_COMMIT = 3
REC_FREE = 4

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


def meta_record(page_count, ops, img_crcs=()):
    """The logged transaction header: the committed page count, the
    ordered free-list operations [(kind, page_no), ...] and the CRC32 of
    every page image the transaction logged, as (page_no, crc) pairs.
    The image CRCs let the scan verify a transaction as a whole at its
    COMMIT: a PAGE record that holds an older version of the page (a lost
    in-place update) or bytes glued from another generation no longer
    matches the META and the transaction counts as damaged."""
    payload = [page_count.to_bytes(4, "little"), len(ops).to_bytes(4, "little")]
    for kind, pno in ops:
        payload.append(pno.to_bytes(4, "little"))
        payload.append(kind.to_bytes(4, "little"))
    payload.append(len(img_crcs).to_bytes(4, "little"))
    for pno, crc in img_crcs:
        payload.append(pno.to_bytes(4, "little"))
        payload.append((crc & 0xFFFFFFFF).to_bytes(4, "little"))
    return _frame(REC_META, b"".join(payload))


# the fixed part of a META payload: page_count + n_ops; the operations
# (8 bytes each) follow, then u32 n_img and the image pairs (8 each)
META_HDR = 8


def parse_meta(payload):
    """(page_count, ops, img_crcs) from a META payload, or None when the
    payload is short, damaged or impossible (a bad op kind, a page twice,
    a length that does not fit). img_crcs is {page_no: crc32 of image}."""
    if len(payload) < META_HDR + 4:
        return None
    page_count = int.from_bytes(payload[0:4], "little")
    n_ops = int.from_bytes(payload[4:8], "little")
    ops_end = META_HDR + 8 * n_ops
    if len(payload) < ops_end + 4:
        return None
    ops = []
    for i in range(n_ops):
        pno = int.from_bytes(payload[META_HDR + 8 * i:META_HDR + 8 * i + 4],
                             "little")
        kind = int.from_bytes(payload[META_HDR + 8 * i + 4:
                                      META_HDR + 8 * i + 8], "little")
        if kind not in (OP_FREE, OP_ALLOC_POP, OP_ALLOC_GROW):
            return None
        ops.append((kind, pno))
    n_img = int.from_bytes(payload[ops_end:ops_end + 4], "little")
    if len(payload) != ops_end + 4 + 8 * n_img:
        return None
    imgs = {}
    for i in range(n_img):
        off = ops_end + 4 + 8 * i
        pno = int.from_bytes(payload[off:off + 4], "little")
        crc = int.from_bytes(payload[off + 4:off + 8], "little")
        if pno < 1 or pno in imgs:
            return None
        imgs[pno] = crc
    return page_count, ops, imgs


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


# ---------------------------------------------------------------------------
# The FREECOPY record: the free-list base of the log's transactions.
#
# At the start of every checkpoint the pager appends one REC_FREE record
# (the whole LIFO free stack plus the page count it belongs to) to the
# log and syncs it BEFORE it touches the main file. The record is the
# base the logged transactions are replayed onto when a crash tore the
# main file's header and free-list area (a crash mid-checkpoint): those
# two live in the main file and can be lost or torn write by write, but
# the log - untouched by the checkpoint's main-file writes - still holds
# this synced record. When the checkpoint finishes, the log is cut to
# zero and the record is gone; between checkpoints the log holds only
# transactions, so a small commit stays small even with tens of thousands
# of free pages.
#
# Payload layout:
#
#     offset  size  field
#     0       4     page_count (u32) the stack belongs to
#     4       4     n (u32)
#     8       4*n   the free page numbers, LIFO order

FREE_COPY_HDR = 8


def free_copy_record(page_count, stack):
    """The REC_FREE record carrying the whole free stack."""
    body = [page_count.to_bytes(4, "little"), len(stack).to_bytes(4, "little")]
    for pno in stack:
        body.append(pno.to_bytes(4, "little"))
    return _frame(REC_FREE, b"".join(body))


def parse_free_copy(payload):
    """(page_count, stack) from a REC_FREE payload, or None when the
    payload is short, damaged or impossible (a page out of range, a page
    twice, a wrong count)."""
    if len(payload) < FREE_COPY_HDR:
        return None
    page_count = int.from_bytes(payload[0:4], "little")
    n = int.from_bytes(payload[4:8], "little")
    if page_count < 1 or len(payload) != FREE_COPY_HDR + 4 * n:
        return None
    stack = [int.from_bytes(payload[FREE_COPY_HDR + 4 * i:
                                    FREE_COPY_HDR + 4 * i + 4], "little")
             for i in range(n)]
    seen = set()
    for pno in stack:
        if pno < 1 or pno >= page_count or pno in seen:
            return None
        seen.add(pno)
    return page_count, stack