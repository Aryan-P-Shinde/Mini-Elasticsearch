"""Variable-length integers (LEB128-style). Small numbers cost 1 byte, which is
why delta-encoding sorted doc ids / positions shrinks postings so much."""


def put_varint(buf: bytearray, n: int) -> None:
    assert n >= 0
    while n >= 0x80:
        buf.append((n & 0x7F) | 0x80)
        n >>= 7
    buf.append(n)


def get_varint(buf, pos: int) -> tuple[int, int]:
    """Returns (value, next_pos). `buf` can be bytes or an mmap."""
    result = shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if b < 0x80:
            return result, pos
        shift += 7


def common_prefix_len(a: bytes, b: bytes) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i
