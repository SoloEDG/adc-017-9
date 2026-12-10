"""Versioned samples: base records plus local revisions with label provenance.

A base sample may attach one contiguous evidence span to every label
occurrence, giving each occurrence its own identity (its index in the label
sequence). A revision splices contiguous frame runs of a published parent
version and may relabel occurrences. A label is inherited only when its
evidence survives intact and still contiguous; an occurrence whose evidence
is partially replaced or internally extended must be relabeled or unlabeled,
otherwise the whole revision is rejected. An occurrence whose evidence is
fully deleted disappears together with its label, while replacing exactly
its span with new frames counts as broken evidence that must be relabeled or
unlabeled. Rejected revisions are recorded in ``rejected`` and never become
visible for training; published versions are immutable, so old versions and
branches each keep their own frames and labels.
"""

from __future__ import annotations

from dataclasses import dataclass

from .data import Revision, Sample


@dataclass(frozen=True)
class _Occurrence:
    oid: int
    label: int
    start: int
    end: int


@dataclass(frozen=True)
class _Version:
    version_id: str
    sample: str
    parent: str | None
    ops: tuple
    labels: tuple
    occurrences: tuple
    length: int
    width: int | None


class VersionStore:
    """Immutable sample versions assembled from base samples and revisions."""

    def __init__(self):
        self._samples = {}
        self._versions = {}
        self.rejected = []

    def __len__(self):
        return len(self._versions)

    def base_ids(self):
        """Ids of the base versions, in stream order."""
        return list(self._samples)

    def version_ids(self, sample=None):
        """Ids of every published version, optionally restricted to one sample."""
        return [vid for vid, version in self._versions.items() if sample is None or version.sample == sample]

    def add(self, record):
        """Publish a base sample or apply a revision. Returns True when published."""
        if isinstance(record, Revision):
            return self._apply(record)
        return self._publish_base(record)

    def _publish_base(self, sample):
        if sample.key in self._versions:
            raise ValueError(f"duplicate sample id {sample.key!r}")
        self._samples[sample.key] = sample
        occurrences = tuple(
            _Occurrence(index, label, start, end)
            for index, (label, (start, end)) in enumerate(zip(sample.labels, sample.evidence))
        )
        width = len(sample.frames[0]) if sample.frames else None
        self._versions[sample.key] = _Version(
            sample.key, sample.key, None, (), sample.labels, occurrences, len(sample.frames), width
        )
        return True

    def _apply(self, revision):
        if revision.rev_id in self._versions:
            return self._reject(revision, "duplicates a published version id")
        parent = self._versions.get(revision.parent)
        if parent is None:
            return self._reject(revision, f"unknown parent version {revision.parent!r}")
        if parent.sample != revision.sample:
            return self._reject(revision, f"parent {revision.parent!r} belongs to another sample")
        if len(parent.occurrences) != len(parent.labels):
            return self._reject(revision, f"parent {revision.parent!r} has no evidence map")

        occurrences = [[occ.oid, occ.label, occ.start, occ.end] for occ in parent.occurrences]
        length = parent.length
        width = parent.width
        broken = set()
        deleted = set()
        for op in revision.ops:
            insert = len(op.frames)
            if insert == 0 and op.delete == 0:
                return self._reject(revision, "contains an empty edit")
            if op.at > length or op.at + op.delete > length:
                return self._reject(revision, f"edit at {op.at} exceeds {length} frames")
            if insert:
                op_width = len(op.frames[0])
                if width is None:
                    width = op_width
                elif op_width != width:
                    return self._reject(revision, "edit frames have incompatible width")
            for occ in occurrences:
                oid, _, start, end = occ
                if oid in deleted or end <= op.at:
                    continue
                if start >= op.at + op.delete:
                    occ[2] += insert - op.delete
                    occ[3] += insert - op.delete
                    continue
                lost = max(0, min(end, op.at + op.delete) - max(start, op.at))
                if lost >= end - start:
                    if insert and op.at == start and op.at + op.delete == end:
                        broken.add(oid)
                        occ[2] = start
                        occ[3] = start + insert
                    else:
                        deleted.add(oid)
                    continue
                if lost > 0 or (start < op.at < end and insert):
                    broken.add(oid)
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
            length += insert - op.delete

        relabel = dict(revision.relabel)
        known = {occ[0] for occ in occurrences}
        for oid in relabel:
            if oid not in known:
                return self._reject(revision, f"unknown occurrence {oid}")
            if oid in deleted:
                return self._reject(revision, f"occurrence {oid} lost all evidence")
        for oid in sorted(broken):
            if oid not in relabel:
                return self._reject(revision, f"occurrence {oid} evidence changed without relabel")

        survivors = []
        for oid, label, start, end in occurrences:
            if oid in deleted:
                continue
            if oid in relabel:
                label = relabel[oid]
                if label is None:
                    continue
            survivors.append(_Occurrence(oid, label, start, end))
        survivors.sort(key=lambda occ: (occ.start, occ.oid))
        final = tuple(survivors)
        labels = tuple(occ.label for occ in final)
        self._versions[revision.rev_id] = _Version(
            revision.rev_id, revision.sample, revision.parent, revision.ops,
            labels, final, length, width,
        )
        return True

    def _reject(self, revision, reason):
        self.rejected.append({"rev": revision.rev_id, "reason": reason})
        return False

    def materialize(self, version_id):
        """Expand a published version into a standalone sample."""
        version = self._versions.get(version_id)
        if version is None:
            raise ValueError(f"unknown version {version_id!r}")
        chain = []
        cursor = version
        while cursor.parent is not None:
            chain.append(cursor)
            cursor = self._versions[cursor.parent]
        base = self._samples[cursor.sample]
        frames = list(base.frames)
        for step in reversed(chain):
            for op in step.ops:
                frames[op.at:op.at + op.delete] = op.frames
        evidence = tuple((occ.start, occ.end) for occ in version.occurrences)
        if len(evidence) != len(version.labels):
            evidence = ()
        return Sample(version_id, tuple(frames), version.labels, base.weight, base.cohort, evidence)
