"""Writes REPORT.md: the parts that come from the repository are filled in here, so they cannot go out of date.

    python docs/redesign-4.0/report.py <report-text.md>   ->  REPORT.md

{{FILES}} in the text becomes the list of files changed since the tag before-redesign-4.
"""
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent


def git(*a):
    return subprocess.run(['git', *a], cwd=ROOT, capture_output=True, text=True, encoding='utf-8').stdout.splitlines()


kinds = defaultdict(list)
for line in git('-c', 'core.safecrlf=false', 'diff', '--name-status', '--no-renames', 'before-redesign-4'):
    how, name = line.split('\t')
    kinds[{'M': 'Changed', 'D': 'Removed', 'A': 'New'}[how]].append(name)
kinds['New'] += [f for f in git('ls-files', '--others', '--exclude-standard') if f not in kinds['New']]

out = []
for kind in ('New', 'Changed', 'Removed'):
    folders = defaultdict(list)
    for f in sorted(kinds[kind]):
        folders[str(Path(f).parent).replace('\\', '/')].append(Path(f).name)
    out += [f'**{kind} ({len(kinds[kind])})**', '']
    out += [f'- `{d}/`: {", ".join(n)}' for d, n in folders.items()] + ['']
text = Path(sys.argv[1]).read_text(encoding='utf-8').replace('{{FILES}}', '\n'.join(out).strip())
(HERE / 'REPORT.md').write_text(text, encoding='utf-8', newline='\n')
print({k: len(v) for k, v in kinds.items()})
