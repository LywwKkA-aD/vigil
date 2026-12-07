import ipaddress
import random
import time

import pytest

from cidr_merge import merge_cidrs


def test_empty():
    assert merge_cidrs([]) == []


def test_single_host_forms():
    assert merge_cidrs(["10.0.0.5"]) == ["10.0.0.5/32"]
    assert merge_cidrs(["10.0.0.5/32"]) == ["10.0.0.5/32"]


def test_host_bits_masked():
    assert merge_cidrs(["10.0.0.5/24"]) == ["10.0.0.0/24"]
    assert merge_cidrs(["10.0.0.255/25"]) == ["10.0.0.128/25"]
    assert merge_cidrs(["1.2.3.4/0"]) == ["0.0.0.0/0"]
    assert merge_cidrs(["255.255.255.255/0"]) == ["0.0.0.0/0"]


def test_duplicates_and_nested():
    assert merge_cidrs(["10.0.0.0/8", "10.0.0.0/8", "10.1.2.0/24", "10.0.0.0/16"]) == [
        "10.0.0.0/8"
    ]


def test_adjacent_blocks():
    assert merge_cidrs(["10.0.1.0/24", "10.0.0.0/24"]) == ["10.0.0.0/23"]
    assert merge_cidrs(["10.0.0.0/25", "10.0.0.128/25"]) == ["10.0.0.0/24"]
    # 10.0.0.0/2 already swallows 10.64.0.0/10 and 11.0.0.0/8
    assert merge_cidrs(["10.0.0.0/2", "10.64.0.0/10", "11.0.0.0/8"]) == ["0.0.0.0/2"]
    assert merge_cidrs(["0.0.0.0/1", "128.0.0.0/1"]) == ["0.0.0.0/0"]
    assert merge_cidrs(["0.0.0.0/2", "64.0.0.0/2", "128.0.0.0/2", "192.0.0.0/2"]) == [
        "0.0.0.0/0"
    ]


def test_overlap_and_order():
    assert merge_cidrs(["192.168.0.0/16", "192.168.1.0/24", "172.16.0.0/12"]) == [
        "172.16.0.0/12",
        "192.168.0.0/16",
    ]


def test_gap_is_preserved():
    assert merge_cidrs(["10.0.0.0/24", "10.0.2.0/24"]) == ["10.0.0.0/24", "10.0.2.0/24"]


def test_minimal_summarisation():
    assert merge_cidrs(
        ["10.0.0.0/24", "10.0.1.0/24", "10.0.2.0/24", "10.0.3.0/24"]
    ) == ["10.0.0.0/22"]
    # cannot be summarised: /24 + /25 leaves a hole
    assert merge_cidrs(["10.0.0.0/24", "10.0.2.0/25"]) == ["10.0.0.0/24", "10.0.2.0/25"]


def test_boundaries():
    assert merge_cidrs(["0.0.0.0/0", "255.255.255.255"]) == ["0.0.0.0/0"]
    assert merge_cidrs(["0.0.0.1", "0.0.0.0"]) == ["0.0.0.0/31"]
    assert merge_cidrs(["255.255.255.254", "255.255.255.255"]) == ["255.255.255.254/31"]
    assert merge_cidrs(["255.255.255.255"]) == ["255.255.255.255/32"]


def test_whitespace_and_padding():
    assert merge_cidrs(["  10.0.0.0/24 ", "10.0.1.0/24"]) == ["10.0.0.0/23"]
    assert merge_cidrs(["10.0.0.0/024"]) == ["10.0.0.0/24"]


@pytest.mark.parametrize(
    "bad",
    ["10.0.0", "10.0.0.256", "10.0.0.0/33", "10.0.0.0/x", "10.0.0.0/24/8",
     "10.0.0.0/", "10.0.0.-1", "", "   ", "10.0.0.0/ 24"],
)
def test_invalid(bad):
    with pytest.raises(ValueError):
        merge_cidrs([bad])


def test_matches_address_set_randomly():
    random.seed(7)
    for _ in range(300):
        entries = [
            f"{random.randint(0, 255)}.{random.randint(0, 255)}."
            f"{random.randint(0, 255)}.{random.randint(0, 255)}/{random.randint(20, 32)}"
            for _ in range(random.randint(1, 12))
        ]
        expected = set()
        for entry in entries:
            expected |= set(ipaddress.ip_network(entry, strict=False))

        got = merge_cidrs(entries)
        actual = set()
        for block in got:
            actual |= set(ipaddress.ip_network(block))
        assert actual == expected

        # output is sorted, non-overlapping and non-adjacent
        nets = [ipaddress.ip_network(b) for b in got]
        assert nets == sorted(nets)
        for a, b in zip(nets, nets[1:]):
            assert a.network_address < b.network_address
            assert a.broadcast_address + 1 < b.network_address
        # minimality: no two output blocks share a summarisable parent pair
        for a, b in zip(nets, nets[1:]):
            assert not (a.prefixlen == b.prefixlen and a.network_address ^ (b.network_address) == 2 ** (32 - a.prefixlen)
                        and a.network_address % 2 ** (33 - a.prefixlen) == 0)


def _ranges(entries):
    """Inclusive integer ranges of the input entries, via ipaddress."""
    return [(int(n.network_address), int(n.broadcast_address))
            for n in (ipaddress.ip_network(e, strict=False) for e in entries)]


def _covered(probes, ranges):
    return {p for p in probes if any(first <= p <= last for first, last in ranges)}


def test_matches_address_set_full_space():
    random.seed(11)
    probes = list(range(0, 1 << 32, 997))
    for _ in range(60):
        entries = []
        for _ in range(random.randint(1, 20)):
            addr = random.getrandbits(32)
            prefix = random.randint(0, 32)
            entries.append(
                f"{addr >> 24}.{(addr >> 16) & 255}.{(addr >> 8) & 255}.{addr & 255}/{prefix}"
            )
        got = merge_cidrs(entries)
        expected = _covered(probes, _ranges(entries))
        actual = _covered(probes, _ranges(got))
        assert actual == expected


def test_minimality_bruteforce():
    # exhaustive over a tiny range: total size must equal the exact covered count
    for first in range(0, 16):
        for last in range(first, 16):
            got = merge_cidrs([f"0.0.0.{first}", f"0.0.0.{last}"])
            total = sum(2 ** (32 - int(b.split("/")[1])) for b in got)
            assert total == last - first + 1
            assert len(got) == len(set(got))


def test_large_input_performance():
    # a full /16 expressed as 256 /24s, and 65536 scattered /32 hosts
    entries = [f"10.0.{i}.0/24" for i in range(256)]
    start = time.time()
    assert merge_cidrs(entries) == ["10.0.0.0/16"]
    assert time.time() - start < 5

    hosts = [f"192.168.{i >> 8}.{i & 255}" for i in range(65536)]
    random.shuffle(hosts)
    start = time.time()
    out = merge_cidrs(hosts)
    assert time.time() - start < 5
    assert out == ["192.168.0.0/16"]

    # worst case: maximal number of separate blocks
    scattered = [f"10.{i}.0.0/24" for i in range(256) if i % 2 == 0]
    out = merge_cidrs(scattered)
    assert out == [f"10.{i}.0.0/24" for i in range(0, 256, 2)]