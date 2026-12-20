import pickle
from collections import defaultdict

OLD, NEW = "0.95.0", "0.110.3"


def sh(text, n=4):
    w = text.split()
    if not w:
        return set()
    return {tuple(w[i:i + n]) for i in range(max(len(w) - n + 1, 1))}


meta = pickle.load(open("vector_db/metadata.pkl", "rb"))

files = defaultdict(set)
for it in meta:
    m = it["metadata"]
    v = m.get("version")
    if v in (OLD, NEW):
        src = str(m.get("source") or m.get("file") or m.get("filename") or m.get("title"))
        files[(src.replace(str(v), ""), v)] |= sh(it.get("text", ""))

rows = []
for (src, v), old in files.items():
    if v != OLD:
        continue
    new = files.get((src, NEW))
    if new and len(old) > 80:
        rows.append((len(old & new) / len(old), src))

if not rows:
    print("No files found in both versions. Check OLD/NEW values.")
for overlap, src in sorted(rows)[:15]:
    print(f"overlap={overlap:.2f}  {src[-80:]}")