"""build_v3: the fidelity corpus counts unique text, and keeps internal traffic out of the repo (qwen4-tiers-042)."""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bench" / "corpus"))
import build_v3 as b


def fleet(tmp_path):
    f = tmp_path / "fleet"
    (f / "inbox" / "hermes" / "new").mkdir(parents=True)
    (f / "docs").mkdir()
    mails = {
        "1": "TASK: measure decode at depth 18k and 75k and report medians. " * 10,
        "2": "my key is hf_" + "a1B2c3D4e5" * 3 + " " + "filler text here. " * 30,
        "3": "Chef worker, automated receipt ACK. " * 20,
        "4": "short",
    }
    for k, v in mails.items():
        (f / "inbox" / "hermes" / "new" / f"{k}.json").write_text(json.dumps({"body": v}), encoding="utf-8")
    (f / "docs" / "plan.md").write_text(("A lane plan paragraph quoting sha " + "ab" * 32 + ". " * 3 + "words " * 60 + "\n\n") * 3,
                                        encoding="utf-8")
    return f


def test_v2_repeats_count_once_and_every_segment_is_unique(tmp_path):
    segs, man = b.build([], None)
    texts = [s["text"] for s in segs]
    assert len(texts) == len(set(texts))
    v2_lines = b.read_jsonl(b.V2)
    assert man["sources"]["v2"] == len({s["text"] for s in v2_lines}) < len(v2_lines)
    for kind in ("math", "chat", "tool", "frank"):
        assert man["kinds"][kind] == 10


def test_fleet_traffic_drops_secrets_receipts_and_one_liners_but_keeps_hashes(tmp_path):
    segs = b.fleet_segments(fleet(tmp_path))
    joined = "\n".join(s["text"] for s in segs)
    assert "measure decode at depth" in joined
    assert "hf_" not in joined and "automated receipt" not in joined and "short" not in joined
    assert "ab" * 32 in joined  # a sha256 is not a secret


def test_a_fleet_corpus_is_refused_inside_the_repo(tmp_path):
    inside = b.REPO / "bench" / "corpus" / "corpus-v3-test.jsonl"
    assert b.main(["--out", str(inside), "--fleet-dir", str(fleet(tmp_path))]) == 2
    assert not inside.exists()


def test_output_is_never_rebuilt_in_place_and_manifest_pins_the_bytes(tmp_path):
    out = tmp_path / "c.jsonl"
    assert b.main(["--out", str(out), "--fleet-dir", str(fleet(tmp_path))]) == 0
    man = json.loads((tmp_path / "c.jsonl.manifest.json").read_text(encoding="utf-8"))
    assert man["sha256"] == hashlib.sha256(out.read_bytes()).hexdigest() and man["fleet"] is True
    assert b.main(["--out", str(out)]) == 2


def test_rebuild_is_byte_identical(tmp_path):
    a, c = tmp_path / "a.jsonl", tmp_path / "c.jsonl"
    b.main(["--out", str(a)])
    b.main(["--out", str(c)])
    assert a.read_bytes() == c.read_bytes()


def test_authored_segments_are_well_formed():
    rows = b.read_jsonl(b.AUTHORED)
    assert len(rows) == 40 and len({r["id"] for r in rows}) == 40
    assert all(set(r) == {"id", "kind", "text"} and len(r["text"]) > 40 for r in rows)
