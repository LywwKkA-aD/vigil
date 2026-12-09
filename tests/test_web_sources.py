"""Pages get short IDs that stay the same for the whole session."""
import stat

from vigil.web.sources import Sources


def test_ids_count_up_through_the_session_and_one_page_keeps_one_id():
    sources = Sources()
    assert sources.add("https://example.org/a", "A") == "S1"
    assert sources.add("https://example.org/b", "B") == "S2"
    assert sources.add("https://EXAMPLE.org:443/a#part", "A again") == "S1"
    assert sources.add("http://example.org/a", "plain http is another page") == "S3"
    assert sources.get("S2").url == "https://example.org/b" and sources.get("S2").title == "B"
    assert sources.get("s2").url == "https://example.org/b"
    assert sources.get("S9") is None and sources.get("nonsense") is None


def test_urls_the_engineer_typed_get_their_own_ids():
    sources = Sources()
    assert sources.add("https://example.org/a", "A") == "S1"
    assert sources.add("https://example.org/typed", "", typed=True) == "U1"
    assert sources.add("https://example.org/a", "", typed=True) == "U2"       # typed by the engineer: a fact of its own
    assert sources.get("U1").url == "https://example.org/typed"


def test_the_ids_survive_a_restart_of_the_program(tmp_path):
    path = tmp_path / "web" / "sources.json"
    first = Sources(path)
    first.add("https://example.org/a", "A")
    first.add("https://example.org/b", "B")
    again = Sources(path)
    assert again.get("S2").title == "B"
    assert again.add("https://example.org/c", "C") == "S3" and again.add("https://example.org/a", "A") == "S1"
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_a_damaged_file_starts_an_empty_list_instead_of_failing(tmp_path):
    path = tmp_path / "sources.json"
    path.write_text("{not json")
    sources = Sources(path)
    assert sources.get("S1") is None and sources.add("https://example.org/a", "A") == "S1"
