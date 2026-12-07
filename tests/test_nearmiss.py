from vigil.nearmiss import closest

FILE = "import os\n\n\ndef merge(a, b):\n    result = a + b\n    return result\n\n\ndef split(x):\n    return x\n"


def test_a_line_with_different_spacing_is_found_with_its_number_as_read_file_shows_it():
    assert closest(FILE, "def merge(a,b):") == "4  def merge(a, b):"


def test_for_several_lines_the_block_starting_at_the_closest_line_is_shown():
    old = "def merge(a, b):\n  result = a+b\n  return result\n"
    assert closest(FILE, old) == "4  def merge(a, b):\n5      result = a + b\n6      return result"


def test_up_to_three_similar_places_are_shown_in_file_order():
    text = "".join(f"value_{i} = compute({i})\n" for i in range(10))
    got = closest(text, "value_5 = compute(50)")
    assert got.count("\n") == 2 and "value_5 = compute(5)" in got
    numbers = [int(line.split()[0]) for line in got.splitlines()]
    assert numbers == sorted(numbers)


def test_nothing_when_no_line_is_similar_enough():
    assert closest(FILE, "class Totally(Different):") is None
    assert closest(FILE, "   \n") is None


def test_long_lines_are_cut():
    text = "x = '" + "a" * 1000 + "'\n"
    got = closest(text, "x = '" + "a" * 990)
    assert got is not None and len(got) < 300
