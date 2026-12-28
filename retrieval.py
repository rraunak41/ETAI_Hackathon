"""Search helpers. Chroma distances are comparable here because indexes share a model and metric."""
import re

SAMPLE = [
    ("Shift log · 08:10", "P-101 reported elevated vibration at the drive end. Ticket WO-42 opened."),
    ("Inspection · 09:30", "P-101 inspection recorded bearing wear. Ticket WO-42 remains open."),
    ("Shift log · 10:00", "P-102 recorded normal vibration after alignment. Ticket WO-43 closed."),
    ("Inventory · 11:15", "Two spare bearings reserved for WO-42 on P-101."),
]


def keywords(text):
    return set(re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", text.lower()))


def search_sample(query):
    terms = keywords(query)
    hits = []
    for source, passage in SAMPLE:
        matches = terms & keywords(passage)
        if matches:
            hits.append((source, passage, sorted(matches)))
    return sorted(hits, key=lambda hit: -len(hit[2]))


def ranked_search(stores, query, k=5):
    hits, failed = [], []
    for name, store in stores.items():
        try:
            hits.extend(store.similarity_search_with_score(query, k=k))
        except Exception:
            failed.append(name)
    hits.sort(key=lambda hit: hit[1])
    return hits[:k], failed
