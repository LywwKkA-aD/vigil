---
name: config-audit
description: Find the effective configuration of a program (precedence, includes, first or last match) and audit it against a baseline, with the file and line of every finding.
---
# Config audit

Use this when the request asks what a configuration really does, or whether it meets a baseline.

1. List every source that contributes: the main file, include and drop-in directories (include lines, conf.d/,
   *.d/), command-line options, environment variables, built-in defaults, overlays and values files, and every
   document of a multi-document YAML file. `rg -n -i include` finds most include lines.
2. Learn the precedence for this program from a source (`man 5 <name>`, lookup, the documentation in the workspace):
   does the first value of a key win or the last one? Does an included file apply where its include line stands?
   Do conditional blocks (match blocks, sections, profiles) override the global values? Which wins: command line,
   environment or file?
3. Prefer the program's own evaluation when the program exists in the sandbox (`command -v <program>`): many have a
   test or dump mode that prints the effective configuration; find it in the man page. Run it under `timeout 20` and
   treat its output as the truth.
4. Otherwise write a small script that applies the precedence from step 2 and prints each effective key with the file
   and line it came from:

```python
import glob
import sys

FIRST_WINS = sys.argv[1] == "first"  # from step 2: does the first or the last value of a key win?
effective = {}


def read(path):
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            words = line.split("#", 1)[0].split(None, 1)
            if len(words) < 2:
                continue
            key, value = words[0].lower(), words[1].strip()
            if key == "include":  # here an included file applies where its include line stands
                for included in sorted(glob.glob(value)):
                    read(included)
            elif not (FIRST_WINS and key in effective):
                effective[key] = (value, f"{path}:{number}")


read(sys.argv[2])
for key, (value, source) in sorted(effective.items()):
    print(f"{key:<24} {value:<24} {source}")
```

5. Compare with the baseline the request gives, control by control. Before you report a finding, search the workspace
   for documented exceptions: `rg -n -i 'exception|waiver|exempt|allowlist'`.
6. Give every finding its source: the file:line of the effective value and the baseline item it breaks.
7. When you change a file: change the minimum, keep comments and format, validate it (the program's test mode, or
   parse it), then run the audit once more.

Stop when every baseline control has an effective value with its source and a verdict, and every file you changed
was validated after your last change to it.
