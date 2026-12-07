---
name: rule-evaluation
description: Decide what a rule set allows, matches or denies (firewall rules, access policies, selectors, permissions) or compute a formula, by encoding it in a script that prints every case.
---
# Rule evaluation

Use this for every question of the form "which of these cases does this rule set allow, match or deny", and for any
arithmetic the answer depends on. Do not evaluate rules or numbers in your head.

1. Get the rule text and its semantics from a source: the files in the workspace, lookup, a man page. Put the
   deciding sentences into the script as comments with their source; mark anything else "from memory".
2. Settle the semantics before you write code, each from the source:
   - When no rule matches, is the default allow or deny?
   - Does the first match win, the last match, or does any deny beat any allow?
   - Are the entries of a list ORed and the fields inside one entry ANDed? Does an empty or missing field match
     everything or nothing?
   - Are ranges inclusive? How are wildcards, network prefixes and ports matched? How does a formula round?
3. Load the inputs by parsing the files (json, csv, a small parser), not by retyping them.
4. Write one small function per rule clause, run every case the request asks about, and print one row per case: the
   inputs, the rule that decided it and the result. The shape, for first match wins with default deny:

```python
import ipaddress

RULES = [  # (action, source network, port or None for any); source: <file:line>
    ("allow", "10.0.0.0/8", 443),
    ("deny", "10.0.5.0/24", None),
    ("allow", "0.0.0.0/0", 80),
]
DEFAULT = "deny"  # source: <file:line or document>


def decide(ip, port):
    address = ipaddress.ip_address(ip)
    for number, (action, network, wanted) in enumerate(RULES, 1):
        if address in ipaddress.ip_network(network) and wanted in (None, port):
            return action, number
    return DEFAULT, "default"


print(f"{'source':<15} {'port':>5}  {'rule':>7}  result")
for ip, port in [("10.0.5.7", 443), ("10.0.5.7", 22), ("192.0.2.1", 80), ("192.0.2.1", 22)]:
    action, rule = decide(ip, port)
    print(f"{ip:<15} {port:>5}  {rule:>7}  {action}")
```

5. Check two rows by hand against the quoted rule text. When they disagree, fix the encoding of the rule, never a row.
6. Compute every number in the script and print the intermediate values.
7. Answer from the printed table: copy each field of the answer from its row, and check each field on its own.

Stop when every case the request asks about is a row of printed output and the answer copies those rows. Do not
derive the same rows a second way.
