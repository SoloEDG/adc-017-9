import io
import json
import subprocess
import sys
import unittest
from pathlib import Path

from alignlab.data import (
    Edit,
    Revision,
    Sample,
    encode_records,
    read_records,
    read_samples,
)
from alignlab.train import Model, step
from alignlab.versions import VersionStore

ROOT = Path(__file__).resolve().parent.parent


def base():
    frames = tuple((float(i % 5) - 2.0, float(i % 3) - 1.0) for i in range(12))
    return Sample("s", frames, (1, 2, 1), 1.0, "all", ((2, 4), (5, 8), (9, 11)))


def insert(at, frame=(0.0, 0.0)):
    return Edit(at, 0, (frame,))


class CutStream(io.BytesIO):
    def __init__(self, payload, cut):
        super().__init__(payload)
        self.cut = cut

    def read(self, size=-1):
        if self.tell() < self.cut:
            size = min(size, self.cut - self.tell())
        return super().read(size)


def build_store(records, chunk_size=4096):
    store = VersionStore()
    for record in read_records(io.BytesIO(encode_records(records)), chunk_size=chunk_size):
        store.add(record)
    return store


class RecordTests(unittest.TestCase):
    def test_revision_round_trip_survives_every_byte_cut(self):
        records = [
            base(),
            Revision("r1", "s", "s", (insert(0),), ()),
            Revision("r2", "s", "r1", (Edit(3, 2, ((1.5, -0.5),)),), ((0, 3), (2, None))),
        ]
        payload = encode_records(records)
        for cut in range(1, len(payload)):
            with self.subTest(cut=cut):
                self.assertEqual(list(read_records(CutStream(payload, cut))), records)
        self.assertEqual(list(read_records(io.BytesIO(payload), chunk_size=1)), records)

    def test_read_samples_skips_revisions(self):
        payload = encode_records([base(), Revision("r1", "s", "s", (insert(0),), ())])
        self.assertEqual(list(read_samples(io.BytesIO(payload))), [base()])

    def test_record_id_namespace_is_shared(self):
        payload = encode_records([base(), Revision("r1", "s", "s", (), ())])
        payload += encode_records([Sample("r1", ((0.0, 0.0),), (1,))])
        with self.assertRaisesRegex(ValueError, r"duplicate sample id"):
            list(read_records(io.BytesIO(payload)))

    def test_rejects_invalid_revision_schema(self):
        records = (
            b'{"rev":"r1","sample":"s","parent":"s","ops":{"at":0}}',
            b'{"rev":"r1","sample":"s","parent":"s","ops":[{"at":-1}]}',
            b'{"rev":"r1","sample":"s","parent":"s","ops":[{"at":0,"del":true}]}',
            b'{"rev":"r1","sample":"s","parent":"s","ops":[{"at":0,"frames":[[1],[2,3]]}]}',
            b'{"rev":"r1","sample":"s","parent":"s","relabel":[{"0":1}]}',
            b'{"rev":"r1","sample":"s","parent":"s","relabel":{"0":0}}',
            b'{"rev":"r1","sample":"s","parent":"s","relabel":{"01":2}}',
            b'{"rev":"r1","sample":"s","parent":"s","relabel":{"x":2}}',
            b'{"rev":"r1","sample":"s","parent":"s","weight":2}',
            b'{"rev":"","sample":"s","parent":"s"}',
            b'{"rev":"r1","sample":"s"}',
        )
        for record in records:
            with self.subTest(record=record):
                with self.assertRaisesRegex(ValueError, r"\bbyte 0\b"):
                    list(read_records(io.BytesIO(record)))

    def test_rejects_invalid_evidence_schema(self):
        records = (
            b'{"id":"a","frames":[[1,2]],"labels":[1],"evidence":[[0]]}',
            b'{"id":"a","frames":[[1,2]],"labels":[1],"evidence":[[0,2]]}',
            b'{"id":"a","frames":[[1,2]],"labels":[1],"evidence":[[0,0]]}',
            b'{"id":"a","frames":[[1,2]],"labels":[1],"evidence":[[0.5,1]]}',
            b'{"id":"a","frames":[[1,2]],"labels":[1],"evidence":[[0,1],[0,1]]}',
            b'{"id":"a","frames":[[1,2]],"labels":[1],"evidence":[]}',
            b'{"id":"a","frames":[[1,2]],"labels":[1,2],"evidence":[[0,1]]}',
            b'{"id":"a","frames":[[1,2]],"labels":[1],"evidence":1}',
        )
        for record in records:
            with self.subTest(record=record):
                with self.assertRaisesRegex(ValueError, r"\bbyte 0\b"):
                    list(read_records(io.BytesIO(record)))

    def test_encode_omits_empty_evidence(self):
        self.assertEqual(
            encode_records([Sample("a", ((1.0, 2.0),), (1,))]),
            b'{"cohort":"all","frames":[[1.0,2.0]],"id":"a","labels":[1],"weight":1.0}\n',
        )
        with_evidence = Sample("a", ((1.0, 2.0),), (1,), 1.0, "all", ((0, 1),))
        self.assertEqual(
            encode_records([with_evidence]),
            b'{"cohort":"all","evidence":[[0,1]],"frames":[[1.0,2.0]],"id":"a","labels":[1],"weight":1.0}\n',
        )


class RevisionRuleTests(unittest.TestCase):
    def setUp(self):
        self.store = VersionStore()
        self.store.add(base())

    def revise(self, rev_id, ops=(), relabel=(), parent="s"):
        revision = Revision(rev_id, "s", parent, tuple(ops), tuple(relabel))
        self.assertTrue(self.store.add(revision), self.store.rejected)
        return self.store.materialize(rev_id)

    def test_insert_outside_evidence_is_inherited(self):
        sample = self.revise("r1", [insert(0)])
        self.assertEqual(sample.labels, (1, 2, 1))
        self.assertEqual(sample.evidence, ((3, 5), (6, 9), (10, 12)))
        self.assertEqual(len(sample.frames), 13)
        self.assertEqual(sample.frames[0], (0.0, 0.0))
        self.assertEqual(sample.frames[1:], base().frames)

    def test_insert_at_evidence_boundary_is_inherited(self):
        at_start = self.revise("r1", [insert(2)])
        self.assertEqual(at_start.labels, (1, 2, 1))
        self.assertEqual(at_start.evidence, ((3, 5), (6, 9), (10, 12)))
        at_end = self.revise("r2", [insert(4)])
        self.assertEqual(at_end.labels, (1, 2, 1))
        self.assertEqual(at_end.evidence, ((2, 4), (6, 9), (10, 12)))

    def test_internal_insert_requires_relabel_or_unlabel(self):
        rejected = Revision("r1", "s", "s", (insert(6),), ())
        self.assertFalse(self.store.add(rejected))
        self.assertIn("without relabel", self.store.rejected[-1]["reason"])
        self.assertNotIn("r1", self.store.version_ids())
        with self.assertRaises(ValueError):
            self.store.materialize("r1")

        relabeled = self.revise("r2", [insert(6)], relabel=[(1, 3)])
        self.assertEqual(relabeled.labels, (1, 3, 1))
        self.assertEqual(relabeled.evidence, ((2, 4), (5, 9), (10, 12)))

        unlabeled = self.revise("r3", [insert(6)], relabel=[(1, None)])
        self.assertEqual(unlabeled.labels, (1, 1))
        self.assertEqual(unlabeled.evidence, ((2, 4), (10, 12)))

    def test_partial_replace_requires_relabel(self):
        edit = Edit(5, 1, ((9.0, 9.0),))
        self.assertFalse(self.store.add(Revision("r1", "s", "s", (edit,), ())))
        sample = self.revise("r2", [edit], relabel=[(1, 4)])
        self.assertEqual(sample.labels, (1, 4, 1))
        self.assertEqual(sample.evidence, ((2, 4), (6, 8), (9, 11)))
        self.assertEqual(sample.frames[5], (9.0, 9.0))

    def test_identical_value_replacement_is_detected(self):
        same = base().frames[2:4]
        edit = Edit(2, 2, same)
        self.assertFalse(self.store.add(Revision("r1", "s", "s", (edit,), ())))
        self.assertIn("without relabel", self.store.rejected[-1]["reason"])
        sample = self.revise("r2", [edit], relabel=[(0, 2)])
        self.assertEqual(sample.labels, (2, 2, 1))
        self.assertEqual(sample.frames, base().frames)
        self.assertEqual(sample.evidence, ((2, 4), (5, 8), (9, 11)))

    def test_full_delete_removes_occurrence(self):
        sample = self.revise("r1", [Edit(5, 3, ())])
        self.assertEqual(sample.labels, (1, 1))
        self.assertEqual(sample.evidence, ((2, 4), (6, 8)))
        self.assertEqual(len(sample.frames), 9)

    def test_delete_swallowing_evidence_removes_occurrence(self):
        sample = self.revise("r1", [Edit(4, 5, ((0.0, 0.0),))])
        self.assertEqual(sample.labels, (1, 1))
        self.assertEqual(sample.evidence, ((2, 4), (5, 7)))
        self.assertEqual(len(sample.frames), 8)

    def test_relabel_of_deleted_occurrence_is_rejected(self):
        revision = Revision("r1", "s", "s", (Edit(5, 3, ()),), ((1, 4),))
        self.assertFalse(self.store.add(revision))
        self.assertIn("lost all evidence", self.store.rejected[-1]["reason"])

    def test_pure_relabel_revision(self):
        sample = self.revise("r1", relabel=[(0, 3)])
        self.assertEqual(sample.labels, (3, 2, 1))
        self.assertEqual(sample.frames, base().frames)

    def test_same_symbol_occurrences_are_independent(self):
        sample = self.revise("r1", relabel=[(0, 3)])
        self.assertEqual(sample.labels, (3, 2, 1))
        sample = self.revise("r2", relabel=[(2, 3)])
        self.assertEqual(sample.labels, (1, 2, 3))

    def test_unknown_targets_are_rejected(self):
        self.assertFalse(self.store.add(Revision("r1", "s", "nope", (), ())))
        self.assertFalse(self.store.add(Revision("r2", "other", "s", (), ())))
        self.assertFalse(self.store.add(Revision("r3", "s", "s", (), ((9, 1),))))
        self.assertEqual(len(self.store.rejected), 3)
        self.assertEqual(self.store.version_ids(), ["s"])

    def test_revision_without_evidence_map_is_rejected(self):
        self.store.add(Sample("plain", ((0.0, 0.0),), (1,)))
        self.assertFalse(self.store.add(Revision("r1", "plain", "plain", (insert(0),), ())))
        self.assertIn("no evidence map", self.store.rejected[-1]["reason"])

    def test_rejected_revision_cannot_be_parent(self):
        broken = Revision("r1", "s", "s", (insert(6),), ())
        self.assertFalse(self.store.add(broken))
        self.assertFalse(self.store.add(Revision("r2", "s", "r1", (), ())))
        self.assertIn("unknown parent", self.store.rejected[-1]["reason"])

    def test_out_of_range_and_empty_edits_are_rejected(self):
        self.assertFalse(self.store.add(Revision("r1", "s", "s", (Edit(13, 0, ((0.0, 0.0),)),), ())))
        self.assertFalse(self.store.add(Revision("r2", "s", "s", (Edit(11, 2, ()),), ())))
        self.assertFalse(self.store.add(Revision("r3", "s", "s", (Edit(4, 0, ()),), ())))
        self.assertFalse(self.store.add(Revision("r4", "s", "s", (Edit(0, 0, ((1.0,),)),), ())))

    def test_branches_keep_their_own_frames_and_labels(self):
        self.revise("r1", [insert(0)])
        self.revise("r2", [Edit(9, 2, ())], parent="s")
        first = self.store.materialize("r1")
        second = self.store.materialize("r2")
        self.assertEqual(len(first.frames), 13)
        self.assertEqual(first.labels, (1, 2, 1))
        self.assertEqual(len(second.frames), 10)
        self.assertEqual(second.labels, (1, 2))
        untouched = self.store.materialize("s")
        self.assertEqual(untouched.frames, base().frames)
        self.assertEqual(untouched.labels, (1, 2, 1))

    def test_sequential_ops_use_intermediate_coordinates(self):
        sample = self.revise("r1", [insert(0), insert(1), Edit(3, 1, ())])
        self.assertEqual(len(sample.frames), 13)
        self.assertEqual(sample.labels, (1, 2, 1))
        self.assertEqual(sample.evidence, ((3, 5), (6, 9), (10, 12)))
        self.assertEqual(sample.frames[3], base().frames[2])

    def test_incomplete_revision_is_never_published(self):
        payload = encode_records([base(), Revision("r1", "s", "s", (insert(0),), ())])
        cut = payload.rindex(b"\n") - 5
        store = VersionStore()
        with self.assertRaises(ValueError):
            for record in read_records(io.BytesIO(payload[:cut])):
                store.add(record)
        self.assertEqual(store.version_ids(), ["s"])
        self.assertEqual(store.materialize("s").frames, base().frames)

    def test_arbitrary_chunking_yields_identical_store(self):
        records = [base()] + [
            Revision(f"r{k}", "s", "s" if k == 1 else f"r{k - 1}", (insert(0, (float(k), 0.0)),), ())
            for k in range(1, 8)
        ]
        payload = encode_records(records)
        expected = build_store(records).materialize("r7")
        for chunk_size in (1, 2, 3, 4096):
            with self.subTest(chunk_size=chunk_size):
                store = VersionStore()
                for record in read_records(io.BytesIO(payload), chunk_size=chunk_size):
                    store.add(record)
                self.assertFalse(store.rejected)
                self.assertEqual(store.materialize("r7"), expected)


class ExpansionTests(unittest.TestCase):
    def test_materialize_matches_naive_splice_application(self):
        store = VersionStore()
        store.add(base())
        edits = [
            ("r1", (insert(0, (5.0, 5.0)),), ()),
            ("r2", (Edit(6, 2, ((7.0, 7.0),)),), ((1, 5),)),
            ("r3", (Edit(0, 3, ()),), ()),
        ]
        frames = list(base().frames)
        for rev_id, ops, relabel in edits:
            parent = "s" if rev_id == "r1" else f"r{int(rev_id[1]) - 1}"
            self.assertTrue(store.add(Revision(rev_id, "s", parent, ops, relabel)), store.rejected)
            for op in ops:
                frames[op.at:op.at + op.delete] = [tuple(row) for row in op.frames]
            self.assertEqual(store.materialize(rev_id).frames, tuple(frames))
        self.assertEqual(store.materialize("r3").labels, (1, 5, 1))

    def test_training_steps_match_explicit_expansion(self):
        records = [base()]
        for k in range(1, 6):
            parent = "s" if k == 1 else f"r{k - 1}"
            records.append(Revision(f"r{k}", "s", parent, (insert(0, (float(k) * 0.1, -0.2)),), ()))
        store = build_store(records)
        self.assertFalse(store.rejected)

        expanded = {}
        frames = {0: list(base().frames)}
        for k in range(1, 6):
            frames[k] = list(frames[k - 1])
            frames[k][0:0] = [(k * 0.1, -0.2)]
            expanded[f"r{k}"] = Sample(f"r{k}", tuple(frames[k]), (1, 2, 1), 1.0, "all")
        expanded["s"] = Sample("s", base().frames, (1, 2, 1), 1.0, "all")

        for version_id in ("r1", "r5", "r3", "s"):
            with self.subTest(version_id=version_id):
                model = Model.initialize(2, 4, 17)
                stepped, report = step(model, [store.materialize(version_id)], 1)
                reference, reference_report = step(model, [expanded[version_id]], 1)
                self.assertEqual(report, reference_report)
                self.assertEqual(stepped, reference)


class CliTests(unittest.TestCase):
    def run_cli(self, *args, payload):
        return subprocess.run(
            [sys.executable, "-m", "alignlab", *args],
            input=payload, capture_output=True, cwd=ROOT, timeout=60,
        )

    def test_train_defaults_to_base_and_selects_versions(self):
        records = [
            base(),
            Revision("r1", "s", "s", (insert(0, (0.25, -0.5)),), ()),
            Revision("bad", "s", "s", (insert(6),), ()),
        ]
        payload = encode_records(records)
        result = self.run_cli("train", "-", "--width", "2", "--vocab", "4", payload=payload)
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(output["steps"][0]["used"], ["s"])
        self.assertEqual([entry["rev"] for entry in output["rejected"]], ["bad"])

        result = self.run_cli(
            "train", "-", "--width", "2", "--vocab", "4",
            "--select", "r1", "--select", "s", payload=payload,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        output = json.loads(result.stdout)
        self.assertEqual(output["versions"], ["r1", "s"])
        self.assertEqual(output["steps"][0]["used"], ["r1", "s"])

        result = self.run_cli("train", "-", "--select", "missing", payload=payload)
        self.assertEqual(result.returncode, 2)
        self.assertIn(b"unknown version", result.stderr)


class AcceptanceTests(unittest.TestCase):
    def test_512_revisions_stay_within_rss_and_match_expansion(self):
        result = subprocess.run(
            [sys.executable, "versioncheck.py"],
            capture_output=True, cwd=ROOT, timeout=300,
        )
        self.assertEqual(result.returncode, 0, result.stderr.decode())
        summary = json.loads(result.stdout)
        self.assertTrue(summary["exact_match"])
        self.assertTrue(summary["rss_ok"])
        self.assertEqual(summary["versions"], 513)
        self.assertEqual(summary["selected"], ["r1", "r512", "r256", "sample-0000"])
        self.assertEqual(summary["chunk"], 4096)
        self.assertEqual(summary["iteration"], 4)
        self.assertLessEqual(summary["rss_kib"], 52 * 1024)


if __name__ == "__main__":
    unittest.main()
