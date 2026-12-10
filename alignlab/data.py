"""Sample records and streaming NDJSON input."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import BinaryIO, Iterable, Iterator


DEFAULT_MAX_RECORD = 1 << 20


@dataclass(frozen=True)
class Sample:
    key: str
    frames: tuple[tuple[float, ...], ...]
    labels: tuple[int, ...]
    weight: float = 1.0
    cohort: str = "all"
    evidence: tuple[tuple[int, int], ...] = ()


@dataclass(frozen=True)
class Edit:
    """One contiguous splice: delete ``delete`` frames at ``at`` and insert ``frames`` there."""

    at: int
    delete: int
    frames: tuple[tuple[float, ...], ...]


@dataclass(frozen=True)
class Revision:
    """A local edit against a published parent version of a sample.

    ``relabel`` pairs occurrence identities (indexes into the base label
    sequence) with a new symbol, or None to withdraw the label.
    """

    rev_id: str
    sample: str
    parent: str
    ops: tuple[Edit, ...]
    relabel: tuple[tuple[int, "int | None"], ...]


class SampleError(ValueError):
    """Invalid input at a zero-based byte offset in the stream."""

    def __init__(self, offset: int, detail: str):
        super().__init__(f"byte {offset}: {detail}")
        self.offset = offset


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _number(value, field):
    if type(value) not in (int, float):
        raise ValueError(f"{field} must be a finite number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{field} must be a finite number")
    return number


def _name(value, field):
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a nonempty string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{field} must contain valid Unicode") from exc
    return value


def _frames(value, field):
    if not isinstance(value, list):
        raise ValueError(f"{field} must be an array")
    width = None
    frames = []
    for row in value:
        if not isinstance(row, list) or not row:
            raise ValueError("each frame must be a nonempty array")
        if width is None:
            width = len(row)
        if len(row) != width:
            raise ValueError("frames must have the same width within a record")
        frames.append(tuple(_number(cell, "frame value") for cell in row))
    return tuple(frames)


def _evidence(record, labels, frame_count):
    raw = record.get("evidence")
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError("evidence must be an array")
    spans = []
    for span in raw:
        if not isinstance(span, list) or len(span) != 2:
            raise ValueError("each evidence span must be a [start, end] pair")
        start, end = span
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= frame_count:
            raise ValueError("evidence spans must be integer [start, end) pairs within the frame range")
        if spans and start < spans[-1][1]:
            raise ValueError("evidence spans must be ordered and non-overlapping")
        spans.append((start, end))
    if len(spans) != len(labels):
        raise ValueError("evidence must provide one span per label")
    return tuple(spans)


def _sample(record):
    if not isinstance(record, dict):
        raise ValueError("expected a JSON object")
    unknown = record.keys() - {"id", "frames", "labels", "weight", "cohort", "evidence"}
    if unknown:
        raise ValueError(f"unknown field {min(unknown)!r}")

    key = _name(record.get("id"), "id")
    cohort = _name(record.get("cohort", "all"), "cohort")
    weight = _number(record.get("weight", 1.0), "weight")
    if weight <= 0:
        raise ValueError("weight must be positive")

    frames = _frames(record.get("frames"), "frames")

    labels = record.get("labels")
    if not isinstance(labels, list) or any(type(label) is not int or label <= 0 for label in labels):
        raise ValueError("labels must be an array of positive integers")
    evidence = _evidence(record, labels, len(frames))
    return Sample(key, frames, tuple(labels), weight, cohort, evidence)


def _revision(record):
    if not isinstance(record, dict):
        raise ValueError("expected a JSON object")
    unknown = record.keys() - {"rev", "sample", "parent", "ops", "relabel"}
    if unknown:
        raise ValueError(f"unknown field {min(unknown)!r}")

    rev_id = _name(record.get("rev"), "rev")
    sample = _name(record.get("sample"), "sample")
    parent = _name(record.get("parent"), "parent")

    raw_ops = record.get("ops", [])
    if not isinstance(raw_ops, list):
        raise ValueError("ops must be an array")
    ops = []
    for raw in raw_ops:
        if not isinstance(raw, dict):
            raise ValueError("each op must be an object")
        unknown = raw.keys() - {"at", "del", "frames"}
        if unknown:
            raise ValueError(f"unknown op field {min(unknown)!r}")
        at = raw.get("at")
        delete = raw.get("del", 0)
        if type(at) is not int or at < 0:
            raise ValueError("op at must be a nonnegative integer")
        if type(delete) is not int or delete < 0:
            raise ValueError("op del must be a nonnegative integer")
        ops.append(Edit(at, delete, _frames(raw.get("frames", []), "frames")))

    raw_relabel = record.get("relabel", {})
    if not isinstance(raw_relabel, dict):
        raise ValueError("relabel must be an object")
    relabel = []
    for key, value in raw_relabel.items():
        if not key.isascii() or not key.isdecimal() or str(int(key)) != key:
            raise ValueError("relabel keys must be canonical occurrence indexes")
        if not (value is None or (type(value) is int and value > 0)):
            raise ValueError("relabel values must be positive integers or null")
        relabel.append((int(key), value))
    relabel.sort()
    return Revision(rev_id, sample, parent, tuple(ops), tuple(relabel))


def _decode_record(line, offset, seen):
    carriage_return = line.find(b"\r")
    if carriage_return != -1:
        raise SampleError(offset + carriage_return, "unexpected carriage return")
    try:
        source = line.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SampleError(offset + exc.start, "invalid UTF-8") from exc
    try:
        record = json.loads(source, object_pairs_hook=_unique_object)
        item = _revision(record) if isinstance(record, dict) and "rev" in record else _sample(record)
    except json.JSONDecodeError as exc:
        position = len(source[:exc.pos].encode("utf-8"))
        raise SampleError(offset + position, exc.msg) from exc
    except (ValueError, RecursionError) as exc:
        raise SampleError(offset, str(exc)) from exc

    kind = "revision" if isinstance(item, Revision) else "sample"
    identity = item.rev_id if isinstance(item, Revision) else item.key
    if identity in seen:
        raise SampleError(offset, f"duplicate {kind} id {identity!r}")
    seen.add(identity)
    return item


def read_records(
    binary_stream: BinaryIO, chunk_size: int = 4096, max_record: int = DEFAULT_MAX_RECORD
) -> "Iterator[Sample | Revision]":
    """Read UTF-8 records separated by LF or CRLF, with an optional final newline.

    Yields base samples and revisions in stream order. The size limit excludes
    line endings. Schema and identity errors point to the start of the record.
    Syntax and UTF-8 errors point into the record.
    """
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    if type(max_record) is not int or max_record <= 0:
        raise ValueError("max_record must be a positive integer")

    seen = set()
    pending = bytearray()
    offset = 0
    while True:
        block = binary_stream.read(chunk_size)
        if not block:
            break
        start = 0
        while start < len(block):
            end = block.find(b"\n", start)
            part_end = len(block) if end == -1 else end
            has_cr = block[part_end - 1] == 13 if part_end > start else pending.endswith(b"\r")
            record_size = len(pending) + part_end - start
            if record_size - has_cr > max_record:
                raise SampleError(offset + max_record, "record exceeds max_record")
            pending.extend(block[start:part_end])
            if end == -1:
                break

            if has_cr:
                pending.pop()
            yield _decode_record(pending, offset, seen)
            pending.clear()
            offset += record_size + 1
            start = end + 1

    if pending:
        if len(pending) > max_record:
            raise SampleError(offset + max_record, "record exceeds max_record")
        yield _decode_record(pending, offset, seen)


def read_samples(
    binary_stream: BinaryIO, chunk_size: int = 4096, max_record: int = DEFAULT_MAX_RECORD
) -> Iterator[Sample]:
    """Read only the base samples of a record stream, skipping revisions."""
    for record in read_records(binary_stream, chunk_size, max_record):
        if isinstance(record, Sample):
            yield record


def encode_records(records: "Iterable[Sample | Revision]") -> bytes:
    """Encode samples and revisions as compact UTF-8 NDJSON with sorted object keys."""
    lines = []
    for item in records:
        if isinstance(item, Revision):
            record = {
                "rev": item.rev_id,
                "sample": item.sample,
                "parent": item.parent,
                "ops": [{"at": op.at, "del": op.delete, "frames": op.frames} for op in item.ops],
                "relabel": {str(occ): label for occ, label in item.relabel},
            }
        else:
            record = {
                "id": item.key,
                "frames": item.frames,
                "labels": item.labels,
                "weight": item.weight,
                "cohort": item.cohort,
            }
            if item.evidence:
                record["evidence"] = [list(span) for span in item.evidence]
        line = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        lines.append(line + "\n")
    return "".join(lines).encode("utf-8")


def encode_samples(samples: Iterable[Sample]) -> bytes:
    """Encode samples as compact UTF-8 NDJSON with sorted object keys."""
    return encode_records(samples)
