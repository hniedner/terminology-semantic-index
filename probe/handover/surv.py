"""Survivors of the logs given, without those that change nothing but the text of a cast."""
import re, sys
for path in sys.argv[1:]:
    t = open(path, errors='replace').read()
    head = re.findall(r'^ +\d+ (?:survived|timeout|no tests|suspicious)$', t, re.M); print(path.split('-')[-1], [h.strip() for h in head])
    for name, body in re.findall(r'^@@ (terminology\S+)\n((?:(?:@@ -|[-+]).*\n)*)', t, re.M):
        lines = [l for l in body.splitlines() if l[0] in '-+']
        plain = lambda s: re.sub(r"cast\((?:None|'[^']*'),", 'cast(', s[1:])
        old, new = ''.join(plain(l) for l in lines if l[0] == '-'), ''.join(plain(l) for l in lines if l[0] == '+')
        if old == new: continue
        print('@@', name.split('.')[-1]); print('\n'.join(l[:230] for l in lines))
