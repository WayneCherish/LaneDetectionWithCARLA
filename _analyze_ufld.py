# -*- coding: utf-8 -*-
import os

ROOT = r"\\wsl$\UniAD\home\wayne\Ultra-Fast-Lane-Detection-v2"

def human(n):
    for unit in ("B", "K", "M", "G", "T"):
        if n < 1024:
            return "%.1f%s" % (n, unit)
        n /= 1024.0
    return "%.1fP" % n

# top-level breakdown
print("=== TOP-LEVEL ===")
items = []
for name in os.listdir(ROOT):
    p = os.path.join(ROOT, name)
    total = 0
    cnt = 0
    for dp, dns, fns in os.walk(p):
        for fn in fns:
            try:
                total += os.path.getsize(os.path.join(dp, fn))
                cnt += 1
            except OSError:
                pass
    items.append((total, cnt, name))
for total, cnt, name in sorted(items, reverse=True):
    print("%10s  %5d files  %s" % (human(total), cnt, name))

print("\n=== LARGE FILES > 20M ===")
big = []
for dp, dns, fns in os.walk(ROOT):
    for fn in fns:
        fp = os.path.join(dp, fn)
        try:
            sz = os.path.getsize(fp)
        except OSError:
            continue
        if sz > 20 * 1024 * 1024:
            big.append((sz, os.path.relpath(fp, ROOT)))
for sz, rel in sorted(big, reverse=True)[:40]:
    print("%10s  %s" % (human(sz), rel))

print("\n=== SOURCE FILE TOTALS (by extension) ===")
ext_totals = {}
for dp, dns, fns in os.walk(ROOT):
    for fn in fns:
        ext = os.path.splitext(fn)[1].lower() or "(none)"
        try:
            sz = os.path.getsize(os.path.join(dp, fn))
        except OSError:
            continue
        a = ext_totals.setdefault(ext, [0, 0])
        a[0] += sz
        a[1] += 1
for ext, (sz, cnt) in sorted(ext_totals.items(), key=lambda x: -x[1][0])[:20]:
    print("%10s  %5d files  %s" % (human(sz), cnt, ext))
