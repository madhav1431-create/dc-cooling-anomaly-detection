"""Conservative read-only recovery of intact BIFF row blocks in the damaged near-normal file."""
from struct import pack, unpack_from
import numpy as np
from prepare import numeric
from workbooks import xlrd


def block(buf, start, first, count, end, strings, headers, formats):
    """Require every numeric record, column offset and row index in the entire block to agree."""
    p = start
    for row in range(first, first+count):
        if unpack_from("<5H", buf, p) != (0x208, 16, row, 0, 66):
            raise ValueError("Invalid row descriptor")
        p += 20
    data = []
    for row in range(first, first+count):
        cells = []
        while len(cells) < 66:
            op, n, r, c = unpack_from("<4H", buf, p)
            if r != row or c != len(cells) or p+4+n > end or n < 10:
                raise ValueError("Missing or invalid cell")
            if row == 0 and op == 0xfd and n == 10:
                cells.append(strings[unpack_from("<I", buf, p+10)[0]])
            elif row > 0 and op == 0x203 and n == 14:
                if unpack_from("<H", buf, p+8)[0] >= formats:
                    raise ValueError("Unexpected numeric format")
                cells.append(unpack_from("<d", buf, p+10)[0])
            elif row > 0 and op in (0xbd, 0x27e):
                if op == 0xbd:
                    last = unpack_from("<H", buf, p+2+n)[0]
                    if n != 6 + (last-c+1)*6 or not c <= last < 66:
                        raise ValueError("Invalid packed cells")
                else:
                    if n != 10:
                        raise ValueError("Invalid scalar")
                    last = c
                for k in range(last-c+1):
                    at = p + 8 + k*6
                    if unpack_from("<H", buf, at)[0] >= formats:
                        raise ValueError("Unexpected packed format")
                    cells.append(xlrd.sheet.unpack_RK(buf[at+2:at+6]))
            else:
                raise ValueError("Unsupported cell")
            p += n+4
        if row == 0:
            if cells != headers:
                raise ValueError("Header inconsistent")
        else:
            data.append(cells)
    if unpack_from("<HHI", buf, p) != (0xd7, 4+2*count, p-start):
        raise ValueError("Missing block trailer")
    if first+count < 5192 and p+8+2*count != end:
        raise ValueError("Overlapping blocks")
    return np.array(data, dtype=float)


def intact(book, fields):
    """Only accept complete 32-row groups with agreeing anchors in the reduced sheet."""
    ref = book.sheet_by_name("Reduced Data Set")
    headers = ["Time", *ref.row_values(0)[1:]]
    cols = [headers.index(k) for k in fields]
    anchors = numeric(ref, ["Time (minutes)", *fields[1:]])
    anchors[:, 0] *= 60
    buf = book.mem
    start, end = book._sh_abs_posn[:2]
    starts = [buf.find(pack("<5H", 0x208, 16, i, 0, 66), start, end) for i in range(0, 5192, 32)]
    if min(starts) < start or max(starts) >= end or sorted(set(starts)) != starts:
        raise ValueError("Cannot locate row descriptors")
    raw = np.full((5191, len(cols)), np.nan)
    counts = {"accepted_blocks": 0, "anchor_matches": 0, "rejected_first_rows": []}
    for j, offset in enumerate(starts):
        first = j*32
        n = min(32, 5192-first)
        stop = starts[j+1] if j+1 < len(starts) else end
        try:
            part = block(buf, offset, first, n, stop, book._sharedstrings, headers, len(book.xf_list))[:, cols]
            lo, hi = max(first-1, 0), first+n-1
            a = np.arange(lo, hi)
            keep = a[a % 12 == 0]
            if (not len(keep) or not np.isfinite(part).all() or np.max(abs(part)) > 1e6 or
                    not np.allclose(part[keep-lo], anchors[keep//12], atol=1e-6, rtol=1e-9)):
                raise ValueError("Missing data or unmatched reference")
            raw[lo:hi] = part
            counts["accepted_blocks"] += 1
            counts["anchor_matches"] += len(keep)
        except (ValueError, IndexError):
            counts["rejected_first_rows"].append(first+1)
    counts["rejected_rows"] = int(np.isnan(raw[:, 0]).sum())
    return raw, counts
