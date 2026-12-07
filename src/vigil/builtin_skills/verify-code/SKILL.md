---
name: verify-code
description: Test code you wrote or changed (script, function, filter, regex) with the request's own examples, an independent oracle and edge cases, then stop.
---
# Verify code

Use this when the answer or a deliverable is code that you wrote or changed.

1. Copy the request's examples into a test script as data, word for word: the input, the expected output, and the
   sentence that states the rule. Expected values come from the request or from an oracle, never from running your
   own code.
2. Add an independent oracle where one exists: a brute-force version over a small input range, or a standard-library
   function (ipaddress, json, csv, datetime, shlex, re) used only inside the test.
3. Add the edge cases the request makes likely: empty input, one item, boundaries, odd formats (spaces, upper case,
   missing fields, no trailing newline), and the invalid input it mentions.
4. Collect every failure in one run, and exit non-zero when any check failed:

```python
import sys

failures = []


def check(name, got, want):
    if got != want:
        failures.append(f"{name}: got {got!r}, want {want!r}")


def under_test(text):  # replace with the code under test, e.g. `from tool import parse`
    return text.strip().lower()


check("example 1 from the request", under_test("  Hello "), "hello")
check("empty input", under_test(""), "")
print("\n".join(failures) or "all checks passed")
sys.exit(1 if failures else 0)
```

5. Run it under a time limit: `timeout 20 python3 /tmp/test_tool.py; echo "exit=$?"`. A plain script like this needs
   no test framework.
6. For a shell script: run `bash -n script.sh` first, then feed it input with printf and check its exit code as well.
7. When a check fails, quote the sentence of the request that decides that case. Decide which side is wrong, the
   code or the expected value, and fix that side; fix every case of the same kind at once. Never change an expected
   value only because the code produced something else.
8. Once a part passes all its checks, stop changing it. After a change to another part, run the whole test once more.

Stop when every example, oracle comparison and edge case passes on the exact file you hand over, and that file has
not changed since that run. Then answer, and name the command you ran and its result.
