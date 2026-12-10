"""Acceptance: versioned import with 512 single-frame revisions under an RSS cap.

Builds one base sample (three evidence occurrences, two dimensions, 8,000
frames) and 512 sequential revisions that each insert one frame, ingests the
stream in 4 KiB blocks, then trains one step each on revision 1, revision 512,
revision 256, and the base version. The delta-backed store must produce
exactly the same training trajectory as naive explicit expansion, and peak RSS
must stay within 52 MiB.
"""
import io
import json
import resource

from alignlab.data import Revision, Sample, Edit, encode_records, read_records
from alignlab.train import Model, step
from alignlab.versions import VersionStore

FRAMES = 8000
REVISIONS = 512
CHUNK = 4096
RSS_LIMIT_KIB = 52 * 1024
WIDTH = 2
VOCAB = 4
SELECTED = ("r1", "r512", "r256", "sample-0000")


def scenario_records():
    frames = tuple(
        ((i % 97) * 0.02 - 0.96, ((i * 7) % 53) * 0.03 - 0.78) for i in range(FRAMES)
    )
    base = Sample(
        "sample-0000", frames, (1, 2, 1), 1.0, "all",
        ((100, 180), (3000, 3250), (7000, 7600)),
    )
    records = [base]
    for k in range(1, REVISIONS + 1):
        parent = "sample-0000" if k == 1 else f"r{k - 1}"
        frame = ((k % 31) * 0.01 - 0.15, (k % 17) * 0.02 - 0.16)
        records.append(Revision(f"r{k}", "sample-0000", parent, (Edit(50, 0, (frame,)),), ()))
    return records


def explicit_expand(records, version_id):
    """Expand a version the naive way: full frame copies, spans tracked by hand."""
    samples = {}
    revisions = {}
    for record in records:
        if isinstance(record, Sample):
            samples[record.key] = record
        else:
            revisions[record.rev_id] = record
    chain = []
    current = version_id
    while current in revisions:
        chain.append(current)
        current = revisions[current].parent
    base = samples[current]
    frames = list(base.frames)
    occurrences = [
        [index, label, start, end]
        for index, (label, (start, end)) in enumerate(zip(base.labels, base.evidence))
    ]
    for rev_id in reversed(chain):
        revision = revisions[rev_id]
        for op in revision.ops:
            insert = len(op.frames)
            frames[op.at:op.at + op.delete] = op.frames
            for occ in occurrences:
                if occ[1] is None:
                    continue
                _, _, start, end = occ
                if end <= op.at:
                    continue
                if start >= op.at + op.delete:
                    occ[2] += insert - op.delete
                    occ[3] += insert - op.delete
                    continue
                lost = max(0, min(end, op.at + op.delete) - max(start, op.at))
                if lost >= end - start:
                    if insert and op.at == start and op.at + op.delete == end:
                        occ[2] = start
                        occ[3] = start + insert
                    else:
                        occ[1] = None
                    continue
                if start < op.at:
                    pass
                elif start < op.at + op.delete:
                    occ[2] = op.at + insert
                else:
                    occ[2] = start - op.delete + insert
                if end <= op.at:
                    pass
                elif end <= op.at + op.delete:
                    occ[3] = op.at + insert
                else:
                    occ[3] = end - op.delete + insert
        relabel = dict(revision.relabel)
        mapped = []
        for oid, label, start, end in occurrences:
            if label is None:
                continue
            if oid in relabel:
                label = relabel[oid]
                if label is None:
                    continue
            mapped.append([oid, label, start, end])
        occurrences = mapped
    labels = tuple(occ[1] for occ in occurrences)
    evidence = tuple((occ[2], occ[3]) for occ in occurrences)
    return Sample(version_id, tuple(frames), labels, base.weight, base.cohort, evidence)


def train_sequence(materialize):
    model = Model.initialize(WIDTH, VOCAB, 17)
    reports = []
    for version_id in SELECTED:
        model, metrics = step(model, [materialize(version_id)], workers=1, rate=0.05)
        reports.append(metrics)
    return model, reports


def run():
    records = scenario_records()
    payload = encode_records(records)

    store = VersionStore()
    for record in read_records(io.BytesIO(payload), chunk_size=CHUNK):
        store.add(record)
    assert not store.rejected, store.rejected
    assert len(store) == 1 + REVISIONS

    for version_id in SELECTED:
        assert store.materialize(version_id) == explicit_expand(records, version_id), version_id

    model, reports = train_sequence(store.materialize)
    expanded_model, expanded_reports = train_sequence(
        lambda version_id: explicit_expand(records, version_id)
    )
    assert model == expanded_model
    assert reports == expanded_reports

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps({
        "versions": len(store),
        "selected": list(SELECTED),
        "chunk": CHUNK,
        "losses": [report["loss"] for report in reports],
        "used": [report["used"] for report in reports],
        "iteration": model.iteration,
        "exact_match": True,
        "rss_kib": rss,
        "rss_limit_kib": RSS_LIMIT_KIB,
        "rss_ok": rss <= RSS_LIMIT_KIB,
    }, indent=2))
    if rss > RSS_LIMIT_KIB:
        raise SystemExit(f"peak RSS {rss} KiB exceeds {RSS_LIMIT_KIB} KiB")


if __name__ == "__main__":
    run()
