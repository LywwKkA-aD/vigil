"""Minimal IPv4 CIDR summarisation without the `ipaddress` module."""


def _parse_entry(entry: str) -> tuple[int, int]:
    """Return the inclusive [first, last] integer range of one CIDR entry."""
    text = entry.strip()
    if not text:
        raise ValueError("empty CIDR entry")

    address, slash, prefix_text = text.partition("/")
    octets = address.split(".")
    if len(octets) != 4:
        raise ValueError(f"not an IPv4 address: {entry!r}")

    value = 0
    for octet in octets:
        if not octet or any(char not in "0123456789" for char in octet):
            raise ValueError(f"bad octet in {entry!r}")
        number = int(octet)
        if number > 255:
            raise ValueError(f"octet out of range in {entry!r}")
        value = value * 256 + number

    if slash:
        if not prefix_text or any(char not in "0123456789" for char in prefix_text):
            raise ValueError(f"bad prefix length in {entry!r}")
        prefix = int(prefix_text)
        if prefix > 32:
            raise ValueError(f"prefix length out of range in {entry!r}")
    else:
        prefix = 32  # a bare address denotes a single host

    first = value & (((1 << prefix) - 1) << (32 - prefix))  # clear the host bits
    last = first | ((1 << (32 - prefix)) - 1)
    return first, last


def _range_to_blocks(first: int, last: int) -> list[tuple[int, int]]:
    """Cover [first, last] with the fewest aligned power-of-two blocks."""
    blocks: list[tuple[int, int]] = []
    while first <= last:
        remaining = last - first + 1
        size = 1
        while size * 2 <= remaining and first % (size * 2) == 0:
            size *= 2
        blocks.append((first, size))
        first += size
    return blocks


def _format(first: int, size: int) -> str:
    prefix = 33 - size.bit_length()  # size == 2 ** (32 - prefix)
    return f"{first >> 24}.{(first >> 16) & 255}.{(first >> 8) & 255}.{first & 255}/{prefix}"


def merge_cidrs(cidrs: list[str]) -> list[str]:
    """Collapse IPv4 CIDR entries into the minimal, sorted, non-overlapping cover."""
    ranges = sorted(_parse_entry(entry) for entry in cidrs)

    merged: list[list[int]] = []
    for first, last in ranges:
        if merged and first <= merged[-1][1] + 1:  # overlapping or adjacent
            if last > merged[-1][1]:
                merged[-1][1] = last
        else:
            merged.append([first, last])

    return [
        _format(first, size)
        for block in merged
        for first, size in _range_to_blocks(block[0], block[1])
    ]


if __name__ == "__main__":
    for line in merge_cidrs(["10.0.0.5/24", "10.0.1.0/24", "192.168.0.1", "0.0.0.0/0"]):
        print(line)