---
name: report-to-schema
description: Produce a deliverable in a fixed format (a JSON, YAML or CSV report with stated fields) by generating it with a script and validating it against the stated schema with a second script.
---
# Report to schema

Use this when the deliverable is a file or an answer with a fixed format: required fields, types, order, counts.

1. Write the format down as a checker script first: the required keys and no others, types, allowed values, null
   versus absent, sort order, counts, units, the time format and time zone (for example ISO 8601 with Z), and number
   formats.
2. Generate the report with a script from parsed data (json.dump, the csv module). Never type values by hand. Sort as
   the request says; otherwise keep the order of the input.
3. Run the checker on the written file. It prints every problem and exits non-zero when there is one:

```python
import json
import re
import sys

UTC = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")  # the time format the request states
problems = []
with open(sys.argv[1], encoding="utf-8") as f:
    report = json.load(f)
if set(report) != {"generated_at", "findings"}:
    problems.append(f"top-level keys are {sorted(report)}")
findings = report.get("findings", [])
for i, item in enumerate(findings):
    if set(item) != {"id", "severity", "first_seen"}:
        problems.append(f"finding {i}: keys are {sorted(item)}")
        continue
    if item["severity"] not in ("low", "medium", "high"):
        problems.append(f"finding {i}: severity {item['severity']!r}")
    if not UTC.fullmatch(str(item["first_seen"])):
        problems.append(f"finding {i}: first_seen {item['first_seen']!r}")
ids = [str(item.get("id")) for item in findings]
if ids != sorted(ids):
    problems.append("findings are not sorted by id")
print("\n".join(problems) or f"OK: {len(findings)} findings")
sys.exit(1 if problems else 0)
```

4. Cross-check one count with an independent method, for example `grep -c` on the input.
5. When the answer itself must be only the object, give exactly the validated content, with nothing before or after
   it.

Stop when the checker prints OK on the final file after your last change to it.
