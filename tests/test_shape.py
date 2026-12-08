"""The shape of a requested JSON file: when the request shows an example of the file, the file that was written must
have the example's containers and keys. Found mechanically from the request; compared in the sandbox."""
import json

import pytest

from vigil.config import Config
from vigil.sandbox import sandbox_available
from vigil.shape import examples, misshapen, shape

FLEET = """## What to hand in

### 1. `report.json` (workspace root)

(an example of the format; the host and the values are made up)

```json
{
  "audit_date": "2026-12-01",
  "hosts": [
    {
      "host": "srv-00",
      "compliant": false,
      "deviations": [
        {"rule": "SSH-03", "subject": "MaxAuthTries", "found": "8", "covered_by": null}
      ]
    }
  ]
}
```

### 2. `summary.csv`

```
host,role,deviations_total
```
"""

INCIDENT = """## 1. `report.json` (workspace root)

One JSON object with exactly these keys:

```json
{
  "attacker_ips": ["<ip>", ...],
  "first_successful_login": {"host": "...", "user": "..."},
  "compromised_accounts": {"bastion01": ["..."], "web01": ["..."]},
  "persistence": [{"host": "...", "type": "...", "path": "..."}],
  "timeline": {
    "bruteforce_start": "...", "initial_access": "..."
  }
}
```
"""

INLINE = ('Write `leak.json` in the workspace root: `{"added_in": "<full hash>", "removed_in": "<full hash>", '
          '"path": "<path>", "author_email": "<email>"}`.')


def test_the_example_under_the_heading_of_a_requested_file_gives_its_shape():
    found = examples(FLEET, ["report.json", "summary.csv"])
    assert list(found) == ["report.json"]
    top = found["report.json"]
    assert top["t"] == "object" and set(top["keys"]) == {"audit_date", "hosts"} and top["keys"]["audit_date"] is None
    hosts = top["keys"]["hosts"]
    assert hosts["t"] == "list" and set(hosts["item"]["keys"]) == {"host", "compliant", "deviations"}
    assert set(hosts["item"]["keys"]["deviations"]["item"]["keys"]) == {"rule", "subject", "found", "covered_by"}


def test_an_example_with_ellipses_is_read_and_an_inline_example_too():
    top = examples(INCIDENT, ["report.json"])["report.json"]
    assert set(top["keys"]) == {"attacker_ips", "first_successful_login", "compromised_accounts", "persistence", "timeline"}
    assert top["keys"]["attacker_ips"] == {"t": "list", "item": None}
    assert set(top["keys"]["persistence"]["item"]["keys"]) == {"host", "type", "path"}
    assert set(examples(INLINE, ["leak.json"])["leak.json"]["keys"]) == {"added_in", "removed_in", "path", "author_email"}


@pytest.mark.parametrize("request_text, paths", [
    ("Write `report.json`.\n\nThe input `events.json` looks like this:\n\n```json\n{\"events\": []}\n```\n", ["report.json"]),
    ("Write `report.json` and `other.json`.\n\n```json\n{\"a\": []}\n```\n", ["report.json", "other.json"]),   # whose is it?
    ("Write `report.json`.\n\n```json\n{\"a\": [}\n```\n", ["report.json"]),                                   # not JSON
    ("Write `report.json`.\n\n```yaml\na: []\n```\n", ["report.json"]),
    ("Write `report.json`.\n\n" + "filler text. " * 80 + "\n\n```json\n{\"a\": []}\n```\n", ["report.json"]),    # too far away
    ("Write the result to `report.json`.", ["report.json"]),
    ("Write `notes.md`:\n\n```json\n{\"a\": []}\n```\n", ["notes.md"]),
    ("Write `report.json`:\n\n```json\n\"just a string\"\n```\n", ["report.json"]),
])
def test_no_shape_where_the_example_is_not_clearly_the_requested_file(request_text, paths):
    assert examples(request_text, paths) == {}


def test_placeholder_keys_say_nothing_and_scalars_say_nothing():
    assert shape({"alerts": [{"detection": "...", "...": "..."}], "<host>": 1, "n": 0}) == {
        "t": "object", "keys": {"alerts": {"t": "list", "item": {"t": "object", "keys": {"detection": None}}}, "n": None}}
    assert shape("text") is None and shape([1, 2]) == {"t": "list", "item": None}


needs_sandbox = pytest.mark.skipif(not sandbox_available(), reason="bwrap is not installed")
GOOD = {"audit_date": "2026-12-01", "hosts": [{"host": "a", "compliant": True, "deviations": []},
                                              {"host": "b", "compliant": False, "deviations": [
                                                  {"rule": "R", "subject": "s", "found": "1", "covered_by": None}]}]}


@needs_sandbox
async def test_a_file_with_another_container_or_without_a_key_of_the_example_is_reported(tmp_path):
    want = examples(FLEET, ["report.json"])["report.json"]
    files = {
        "good.json": GOOD,
        "keyed.json": {"audit_date": "2026-12-01", "hosts": {"a": {"compliant": True, "deviations": []}}},
        "list.json": [GOOD],
        "nokey.json": {"hosts": []},
        "item.json": {"audit_date": "x", "hosts": [GOOD["hosts"][0], {"hostname": "b", "compliant": False, "deviations": [
            {"rule": "R", "subject": "s", "value": "1", "covered_by": None}]}]},
        "scalar.json": {"audit_date": "x", "hosts": "none"},
        "extra.json": {**GOOD, "generated_by": "tool"},
        "null.json": {"audit_date": "x", "hosts": None},                  # "none": not for a format check to judge
    }
    for name, content in files.items():
        (tmp_path / name).write_text(json.dumps(content))
    (tmp_path / "broken.json").write_text("{")
    cfg = Config.load(None, workspace=tmp_path)
    found = await misshapen(cfg, {name: want for name in [*files, "broken.json", "missing.json"]})
    assert set(found) == {"keyed.json", "list.json", "nokey.json", "item.json", "scalar.json"}
    assert found["keyed.json"] == ["`hosts` is an object; the request's example shows a list there"]
    assert found["list.json"] == ["the top level is a list; the request's example shows an object"]
    assert found["nokey.json"] == ["there is no `audit_date`, which the request's example has"]
    assert found["item.json"] == ["`hosts[1]` has no `host`, which the entries of the request's example have",
                                  "`hosts[1].deviations[0]` has no `found`, which the entries of the request's example have"]
    assert found["scalar.json"] == ["`hosts` is a string; the request's example shows a list there"]
