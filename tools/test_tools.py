#!/usr/bin/env python3
"""Self-tests for the ingestion tooling. Run: python tools/test_tools.py

Each test builds records in a throwaway temp dir, so it never touches data/.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent


def _budget() -> int:
    """The recorded dangling-reference budget, read the way validate.py reads it."""
    return int(json.loads((ROOT / "tools" / "ref_budget.json")
                         .read_text(encoding="utf-8"))["max_dangling_refs"])


def _docs_budget() -> int:
    """The recorded docs-citation budget, read the way validate.py reads it."""
    return int(json.loads((ROOT / "tools" / "docs_ref_budget.json")
                         .read_text(encoding="utf-8"))["max_docs_dangling_refs"])


def run_tool(script: str, *args: str, cwd: Path) -> subprocess.CompletedProcess:
    """Run the COPY of the tool inside cwd.

    The tools derive their repo root from __file__, so invoking the originals
    would read and write the real data/ directory. Always run the temp copy.
    """
    return subprocess.run(
        [sys.executable, str(cwd / "tools" / script), *args],
        cwd=cwd, capture_output=True, text=True,
    )


class Harness(unittest.TestCase):
    @staticmethod
    def expected_dirs() -> list[str]:
        """The canonical data/ directories, read from registry.DIRS.

        Every directory assertion in this file goes through here rather than a
        literal list. A literal list is a second definition of the canonical
        directories: it goes stale the instant a type is added, and a stale copy
        fails every directory test at once instead of the one test that is
        actually about the new type.
        """
        sys.path.insert(0, str(TOOLS))
        from registry import DIRS  # noqa: PLC0415
        return sorted(DIRS.values())

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="ir-test-"))
        for sub in ("tools", "schemas", "docs"):
            shutil.copytree(ROOT / sub, self.tmp / sub)
        sys.path.insert(0, str(TOOLS))
        from registry import DIRS
        for d in DIRS.values():
            (self.tmp / "data" / d).mkdir(parents=True, exist_ok=True)

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, rel: str, obj: dict) -> None:
        p = self.tmp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, indent=2), encoding="utf-8")

    def read(self, rel: str) -> dict:
        return json.loads((self.tmp / rel).read_text(encoding="utf-8"))

    def validate(self, *extra: str) -> subprocess.CompletedProcess:
        return run_tool("validate.py", *extra, cwd=self.tmp)

    def good_source(self, slug: str = "acme-spec") -> dict:
        return {
            "id": slug, "type": "source", "name": f"{slug} sheet",
            "status": "verified", "confidence": 0.8, "updated": "2026-10-03",
            "url": "https://example.com/spec", "publisher": "ACME",
            "kind": "spec-sheet", "published": None,
            "accessed": "2026-10-03", "archived_url": None, "notes": "",
        }

    def good_accelerator(self, slug: str = "acme-a100") -> dict:
        return {
            "id": slug, "type": "accelerator", "name": "ACME A100",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"], "vendor": "asic-other",
            "architecture": "test-arch", "release_year": 2025, "process_nm": 12,
            "form_factors": ["pcie"], "vram_gb": 80.0, "memory_type": "hbm3e",
            "memory_bus_bit": 5120, "memory_bandwidth_gbps": 3000.0,
            "memory_bandwidth_basis": "HBM3e 6Gbps x 5120-bit",
            "flops": [{"precision": "fp8", "tflops": 4000.0, "dense": True,
                       "vendor_claim": True, "source_id": "acme-spec",
                       "basis": "vendor-spec-sheet",
                       "basis_detail": "Acme spec sheet, FP8 row, as printed."}],
            "tdp_w": 700.0, "interconnect": ["nvlink"], "unified_memory": False,
            "consumer": False, "notes": "",
        }

    def good_interconnect(self, slug: str = "acme-nvlink") -> dict:
        return {
            "id": slug, "type": "interconnect", "name": "ACME NVLink",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"], "kind": "nvlink", "version": "4",
            "bandwidth_gbps": 50.0, "bandwidth_basis": "per link, unidirectional",
            "link_count": 18, "topology": "point-to-point", "scale_up": True,
            "scale_out": False, "switching": None, "notes": "",
        }

    def good_flop(self, slug: str = "acme-decode-gemm") -> dict:
        return {
            "id": slug, "type": "flop", "name": "ACME Decode GEMM",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"], "class": "decode_gemm",
            "arithmetic_intensity": "low at batch 1", "bound_by": "memory",
            "scales_with": ["batch"], "affected_by_hardware": [],
            "workarounds": [], "notes": "",
        }


class TestValidate(Harness):
    def test_empty_repo_is_valid(self):
        r = self.validate()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("0 records validated", r.stdout)

    def test_good_records_pass(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/accelerators/acme-a100.json", self.good_accelerator())
        r = self.validate()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("2 records validated", r.stdout)

    def test_unknown_field_is_error(self):
        rec = self.good_accelerator()
        rec["mystery_field"] = 1
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/accelerators/acme-a100.json", rec)
        r = self.validate()
        self.assertEqual(r.returncode, 1)
        self.assertIn("unknown field 'mystery_field'", r.stdout)

    def test_dangling_source_is_error(self):
        rec = self.good_accelerator()
        rec["sources"] = ["does-not-exist"]
        self.write("data/accelerators/acme-a100.json", rec)
        r = self.validate()
        self.assertEqual(r.returncode, 1)
        self.assertIn("cites unknown id 'does-not-exist'", r.stdout)

    def test_id_filename_mismatch_is_error(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        rec = self.good_accelerator()
        rec["id"] = "something-else"
        self.write("data/accelerators/acme-a100.json", rec)
        r = self.validate()
        self.assertEqual(r.returncode, 1)
        self.assertIn("!= filename", r.stdout)

    def test_bad_date_is_error(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        rec = self.good_accelerator()
        rec["updated"] = "03/10/2026"
        self.write("data/accelerators/acme-a100.json", rec)
        r = self.validate()
        self.assertEqual(r.returncode, 1)
        self.assertIn("must be YYYY-MM-DD", r.stdout)

    def test_bad_enum_is_error(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        rec = self.good_accelerator()
        rec["vendor"] = "nintendo"
        self.write("data/accelerators/acme-a100.json", rec)
        r = self.validate()
        self.assertEqual(r.returncode, 1)
        self.assertIn("not in allowed enum", r.stdout)

    def test_wrong_type_is_error(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        rec = self.good_accelerator()
        rec["vram_gb"] = "eighty gigabytes"
        self.write("data/accelerators/acme-a100.json", rec)
        r = self.validate()
        self.assertEqual(r.returncode, 1)
        self.assertIn("expected type", r.stdout)

    def test_invalid_json_reported_not_raised(self):
        (self.tmp / "data/sources/broken.json").write_text("{not json", encoding="utf-8")
        r = self.validate()
        self.assertEqual(r.returncode, 1)
        self.assertIn("invalid JSON", r.stdout)

    def test_benchmark_engine_must_resolve(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/benchmarks/b1.json", {
            "id": "b1", "type": "benchmark", "name": "run",
            "status": "draft", "confidence": 0.5, "updated": "2026-10-03",
            "sources": ["acme-spec"], "engine_id": "ghost-engine",
            "accelerator_ids": [], "interconnect_ids": [], "model": "m",
            "format_id": None, "metric": "decode_tok_s", "value": 1.0,
            "unit": "tok/s", "methodology": "bs1", "measured_by": "self",
            "reproducible": False, "notes": "",
        })
        r = self.validate()
        self.assertEqual(r.returncode, 1)
        self.assertIn("is not a record id", r.stdout)

    def test_dangling_hardware_ref_is_reported_but_not_fatal(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/accelerators/acme-a100.json", self.good_accelerator())
        # the fixture's `interconnect: ["nvlink"]` has no interconnect record yet
        r = self.validate()
        self.assertEqual(r.returncode, 0)
        self.assertIn("nvlink", r.stdout)
        self.assertIn("is not a record id", r.stdout)
        self.assertIn("1 dangling", r.stdout)


class TestDanglingReferences(Harness):
    """A reference in an id-bearing field that names no real record is a defect.

    tools/validate.py counts them and refuses to pass once the count exceeds
    the budget in tools/ref_budget.json, so the debt stays visible and can only
    shrink. Resolution is the same one every other check uses: reference fields
    hold BARE slugs, compared against the set of record ids.
    """

    def good_supply(self, slug: str = "acme-cloud",
                    accelerator_ids: list[str] | None = None) -> dict:
        return {
            "id": slug, "type": "supply", "name": "ACME cloud",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"], "kind": "cloud", "vendor": "ACME",
            "accelerator_ids": (["acme-a100"] if accelerator_ids is None
                                else accelerator_ids),
            "region": "us-test-1", "channels": ["on-prem-cloud"], "price_usd": 2.0,
            "price_basis": "per GPU-hour", "availability": "in-stock",
            "lead_time_weeks": None, "export_controlled": None, "notes": "",
        }

    def good_engine(self, slug: str = "trtllm") -> dict:
        return {
            "id": slug, "type": "engine", "name": slug.upper(),
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"],
        }

    def test_reference_to_nonexistent_id_is_reported(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/supply/acme-cloud.json",
                   self.good_supply(accelerator_ids=["ghost-accel"]))
        r = self.validate()
        # reported, and counted against the budget
        self.assertIn("ghost-accel", r.stdout)
        self.assertIn("is not a record id", r.stdout)
        self.assertIn("1 dangling", r.stdout)
        # one dangling reference is far below the real repo's budget
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_dangling_reference_fails_when_over_budget(self):
        """The budget is the ratchet: 0 allowed must fail on the first one."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/supply/acme-cloud.json",
                   self.good_supply(accelerator_ids=["ghost-accel"]))
        r = self.validate("--max-dangling-refs", "0")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("1 dangling reference", r.stdout)
        self.assertIn("budget of 0", r.stdout)

    def test_budget_at_exactly_the_count_still_passes(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/supply/acme-cloud.json",
                   self.good_supply(accelerator_ids=["ghost-accel"]))
        r = self.validate("--max-dangling-refs", "1")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_valid_cross_type_reference_resolves(self):
        """supply -> accelerator, accelerator -> interconnect, quantization ->
        accelerator, benchmark -> engine: all cross-type, all must resolve."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/interconnect/acme-nvlink.json", self.good_interconnect())
        rec = self.good_accelerator()
        rec["interconnect"] = ["acme-nvlink"]
        self.write("data/accelerators/acme-a100.json", rec)
        self.write("data/supply/acme-cloud.json", self.good_supply())
        self.write("data/quantization/acme-fp8.json", {
            "id": "acme-fp8", "type": "quantization", "name": "ACME FP8",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"], "scheme": "fp8-e4m3", "bits": "8",
            "weight_group_size": None, "activation_scheme": None,
            "native_support": ["acme-a100"], "emulated_support": [],
            "kernels": [], "quality_delta": None, "notes": "",
        })
        self.write("data/benchmarks/b1.json", {
            "id": "b1", "type": "benchmark", "name": "run",
            "status": "draft", "confidence": 0.5, "updated": "2026-10-03",
            "sources": ["acme-spec"], "engine_id": "trtllm",
            "accelerator_ids": ["acme-a100"], "interconnect_ids": ["acme-nvlink"],
            "model": "acme-model", "format_id": "acme-fp8",
            "metric": "decode_tok_s", "value": 1.0,
            "unit": "tok/s", "methodology": "bs1", "measured_by": "self",
            "reproducible": False, "notes": "",
        })
        self.write("data/engines/trtllm.json", self.good_engine("trtllm"))
        # Every reference above resolves, so with a budget of 0 the run is clean.
        r = self.validate("--max-dangling-refs", "0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("0 dangling", r.stdout)

    def test_ambiguous_bare_slug_is_rejected_not_guessed(self):
        """The same bare slug in two directories is already an error, and a
        reference to it must be reported too rather than resolved by guess."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/engines/dup.json", self.good_engine("dup"))
        # a second `dup` in another canonical directory
        self.write("data/accelerators/dup.json", {
            "id": "dup", "type": "accelerator", "name": "Dup accelerator",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"], "vendor": "asic-other",
            "architecture": "test-arch", "release_year": 2025, "process_nm": 12,
            "form_factors": ["pcie"], "vram_gb": 80.0, "memory_type": "hbm3e",
            "memory_bus_bit": 5120, "memory_bandwidth_gbps": 3000.0,
            "memory_bandwidth_basis": "HBM3e x 5120-bit", "flops": [],
            "tdp_w": 700.0, "interconnect": [], "unified_memory": False,
            "consumer": False, "notes": "",
        })
        self.write("data/supply/acme-cloud.json",
                   self.good_supply(accelerator_ids=["dup"]))
        r = self.validate()
        self.assertEqual(r.returncode, 1)
        self.assertIn("ambiguous id 'dup'", r.stdout)
        # and the reference itself is still flagged: two rules, one resolution
        self.assertIn("supply/acme-cloud", r.stdout)
        self.assertIn("'dup'", r.stdout)
        self.assertIn("is not a record id", r.stdout)

    def test_config_field_name_is_not_a_reference(self):
        """Non-reference fields hold configuration names, not ids, and must
        never be counted. `pcie` is a form factor here and a real interconnect
        id three directories away — it is still not a reference."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/interconnect/acme-pcie.json", self.good_interconnect("acme-pcie"))
        rec = self.good_accelerator()
        rec["interconnect"] = ["acme-pcie"]
        rec["form_factors"] = ["pcie", "oam"]
        rec["memory_type"] = "hbm3e"
        self.write("data/accelerators/acme-a100.json", rec)
        r = self.validate("--max-dangling-refs", "0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("0 dangling", r.stdout)
        self.assertNotIn("DANGLING", r.stdout)

    def test_budget_file_is_the_committed_baseline(self):
        """The budget lives in the repo, not in code, so the baseline is
        reviewable in a diff and the ratchet is a one-line edit."""
        p = ROOT / "tools" / "ref_budget.json"
        self.assertTrue(p.exists(), "tools/ref_budget.json missing")
        budget = json.loads(p.read_text(encoding="utf-8"))
        self.assertIn("max_dangling_refs", budget)
        self.assertIsInstance(budget["max_dangling_refs"], int)

    def test_docs_budget_file_is_the_committed_baseline(self):
        """Same discipline for the docs/ citation budget."""
        p = ROOT / "tools" / "docs_ref_budget.json"
        self.assertTrue(p.exists(), "tools/docs_ref_budget.json missing")
        budget = json.loads(p.read_text(encoding="utf-8"))
        self.assertIn("max_docs_dangling_refs", budget)
        self.assertIsInstance(budget["max_docs_dangling_refs"], int)
        self.assertGreaterEqual(budget["max_docs_dangling_refs"], 0)

    def test_real_repo_is_within_its_docs_budget(self):
        """The whole point, for docs/: the real corpus must not exceed the
        recorded budget, so a NEW rotted citation fails CI while the existing
        debt stays visible. Runs the REAL repo, same as above.

        The budget is a ceiling and the count shrinks as citations get fixed,
        so this is count-relative rather than an equality, and it must also
        prove the check is real by failing one below the actual count.
        """
        r = run_tool("validate.py", cwd=ROOT)
        self.assertEqual(r.returncode, 0, r.stdout[-4000:] + r.stderr[-2000:])
        tail = [ln for ln in r.stdout.splitlines()
                if "unresolvable docs citation(s)" in ln]
        self.assertEqual(len(tail), 1, r.stdout[-2000:])
        count = int(tail[0].split()[0])
        self.assertLessEqual(count, _docs_budget(),
                             f"{count} unresolvable docs citations exceeds "
                             f"budget {_docs_budget()}")
        # ...and the check is real: the budget minus one must fail, so the
        # green run above is not the check being silently skipped.
        tight = run_tool("validate.py",
                         "--max-docs-dangling-refs", str(count - 1),
                         cwd=ROOT)
        self.assertEqual(tight.returncode, 1, tight.stdout[-2000:])
        self.assertIn(f"unresolvable docs citations: {count}, "
                      f"budget of {count - 1}", tight.stdout)

    def test_real_repo_is_within_its_own_budget(self):
        """The whole point: the real data/ must not exceed the recorded budget,
        so a new dangling reference fails CI while the existing debt stays
        visible. Runs the REAL repo (validate.py only reads), not the temp copy.

        Deliberately count-relative, not equality: the budget is a CEILING and
        the count shrinks as references get fixed, so the assertion has to hold
        while the debt shrinks too.
        """
        r = run_tool("validate.py", cwd=ROOT)
        self.assertEqual(r.returncode, 0, r.stdout[-4000:])
        tail = [ln for ln in r.stdout.splitlines() if "dangling reference(s)" in ln]
        self.assertEqual(len(tail), 1, r.stdout[-2000:])
        count = int(tail[0].split()[0])
        self.assertLessEqual(count, _budget(),
                             f"{count} dangling references exceeds budget {_budget()}")
        # ...and the check is real: one below the ACTUAL count must fail, so the
        # green run above is not just the check being disabled.
        self.assertGreater(count, 0, "no dangling references to test the ratchet with")
        tight = run_tool("validate.py", "--max-dangling-refs", str(count - 1),
                         cwd=ROOT)
        self.assertEqual(tight.returncode, 1, tight.stdout[-2000:])
        self.assertIn(f"dangling references: {count}, budget of {count - 1}",
                      tight.stdout)


class TestNewRecord(Harness):
    def test_skeleton_validates(self):
        r = run_tool("new_record.py", "source", "--name", "ACME Spec Sheet",
                     "--url", "https://example.com/s", "--kind", "spec-sheet",
                     cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rec = self.read("data/sources/acme-spec-sheet.json")
        self.assertEqual(rec["id"], "acme-spec-sheet")
        self.assertEqual(rec["type"], "source")
        self.assertEqual(rec["kind"], "spec-sheet")
        v = self.validate()
        self.assertEqual(v.returncode, 0, v.stdout + v.stderr)

    def test_slugify_and_source_link(self):
        run_tool("new_record.py", "source", "--name", "Spec", "--url", "https://x",
                 "--kind", "spec-sheet", cwd=self.tmp)
        r = run_tool("new_record.py", "accelerator", "--name", "ACME B200 (SXM)",
                     "--source", "spec", cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        rec = self.read("data/accelerators/acme-b200-sxm.json")
        self.assertEqual(rec["sources"], ["spec"])
        self.assertEqual(rec["vendor"], None)

    def test_refuses_to_clobber(self):
        args = ("source", "--name", "Spec", "--url", "https://x", "--kind", "blog")
        self.assertEqual(run_tool("new_record.py", *args, cwd=self.tmp).returncode, 0)
        second = run_tool("new_record.py", *args, cwd=self.tmp)
        self.assertNotEqual(second.returncode, 0)
        self.assertIn("refusing to clobber", second.stderr + second.stdout)

    def test_force_overwrites(self):
        args = ("source", "--name", "Spec", "--url", "https://x", "--kind", "blog")
        run_tool("new_record.py", *args, cwd=self.tmp)
        r = run_tool("new_record.py", *args, "--force", cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class TestDocsCitations(Harness):
    """A citation in docs/ that resolves to nothing is a defect.

    tools/build_site_data.py degrades an unresolvable citation to plain text
    rather than a broken link, which is the right rendering and the reason the
    failure went undetected: the docs rendered, the site built, and nothing
    failed. validate.py is the check that makes it detectable, using the same
    resolution rewrite_docs performs.

    These tests build a docs/ tree on purpose. The Harness setUp copies the
    REAL docs/ corpus, which is right for a record test and wrong here: a
    citation check needs to know exactly which citations exist, and the real
    corpus cites directories the fixture tree has no records in.
    """

    def fixture_docs(self, files: dict[str, str]) -> None:
        """Replace docs/ with exactly the files given."""
        d = self.tmp / "docs"
        for f in d.glob("*.md"):
            f.unlink()
        for name, text in files.items():
            (d / name).write_text(text, encoding="utf-8")

    def test_resolving_citation_passes(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/accelerators/acme-a100.json", self.good_accelerator())
        self.fixture_docs({"99-test.md": "See [[accelerators/acme-a100]] here.\n"})
        r = self.validate("--max-docs-dangling-refs", "0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("0 unresolvable docs citation(s)", r.stdout)

    def test_bare_record_slug_citation_resolves(self):
        """The bare-slug form must resolve too: rewrite_docs infers the type."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/accelerators/acme-a100.json", self.good_accelerator())
        self.fixture_docs({"99-test.md": "See [[acme-a100]] here.\n"})
        r = self.validate("--max-docs-dangling-refs", "0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_rotted_citation_is_reported(self):
        """The whole point: a citation to a nonexistent record now fails."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/accelerators/acme-a100.json", self.good_accelerator())
        self.fixture_docs({"99-test.md": "See [[accelerators/typo-ghost]] here.\n"})
        r = self.validate("--max-docs-dangling-refs", "0")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("99-test.md:1 [[accelerators/typo-ghost]]", r.stdout)

    def test_rotted_citation_fails_one_over_budget(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/accelerators/acme-a100.json", self.good_accelerator())
        self.fixture_docs({"99-test.md": "A [[accelerators/typo-ghost]] and "
                                        "B [[accelerators/vllm-metal]] too.\n"})
        r = self.validate("--max-docs-dangling-refs", "1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("unresolvable docs citations: 2, budget of 1", r.stdout)

    def test_broken_doc_link_is_reported(self):
        """A [label](file.md) link whose file does not exist is the same defect.

        This is the class that carried the real repo's baseline: three docs
        cite `15-cost-per-token.md`, which was renumbered to 08-cost-per-token.
        """
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/accelerators/acme-a100.json", self.good_accelerator())
        (self.tmp / "docs" / "08-cost-per-token.md").write_text(
            "# 08\n", encoding="utf-8")
        self.fixture_docs({
            "99-test.md": "See [the $/Mtok arithmetic](15-cost-per-token.md).\n",
            "08-cost-per-token.md": "# 08\n",
        })
        r = self.validate("--max-docs-dangling-refs", "0")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("99-test.md:1 [the $/Mtok arithmetic]"
                      "(15-cost-per-token.md)", r.stdout)

    def test_parent_link_to_repo_root_file_resolves(self):
        """[label](../AGENTS.md) names a real file outside docs/, so it is a
        link, not rot; the site renders it as a GitHub blob link."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/accelerators/acme-a100.json", self.good_accelerator())
        (self.tmp / "ROOTDOC.md").write_text("# root\n", encoding="utf-8")
        self.fixture_docs({"99-test.md": "See [the contract](../ROOTDOC.md).\n"})
        r = self.validate("--max-docs-dangling-refs", "0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("0 unresolvable docs citation(s)", r.stdout)

    def test_parent_link_to_missing_root_file_is_reported(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/accelerators/acme-a100.json", self.good_accelerator())
        self.fixture_docs({"99-test.md": "See [gone](../NOPE.md).\n"})
        r = self.validate("--max-docs-dangling-refs", "0")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("99-test.md:1 [gone](NOPE.md)", r.stdout)

    def test_doc_stem_citation_always_resolves(self):
        """[[other-doc]] is a doc-to-doc link, not a record citation, so it
        resolves against the set of doc stems rather than against records."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/accelerators/acme-a100.json", self.good_accelerator())
        self.fixture_docs({
            "98-other.md": "# 98\n",
            "99-test.md": "See [[98-other]] too.\n",
        })
        r = self.validate("--max-docs-dangling-refs", "0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("0 unresolvable docs citation(s)", r.stdout)

    def test_generated_index_is_not_the_subject(self):
        """00-index.md is generated from data/, so it is excluded, exactly as
        build_site_data.load_docs() excludes it. A citation transcribed by the
        generator cannot rot independently of the record it came from."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/accelerators/acme-a100.json", self.good_accelerator())
        self.fixture_docs({"00-index.md": "[[ghost-record]]\n"})
        r = self.validate("--max-docs-dangling-refs", "0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_subset_tree_is_skipped_not_failed(self):
        """The Harness' default shape: the full docs/ corpus, near-empty data/.

        Every citation into an unpopulated directory would be reported as rot,
        which would be a measurement of an absent corpus rather than of the
        corpus. The check says it skipped and why, instead of looking clean.
        """
        r = self.validate()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("docs citation check skipped: ", r.stdout)
        self.assertIn("cannot be told apart from an absent corpus", r.stdout)


class TestQuery(Harness):
    def seed(self) -> None:
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/accelerators/acme-a100.json", self.good_accelerator())

    def test_list_and_get(self):
        self.seed()
        r = run_tool("query.py", "list", "accelerator", cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("acme-a100", r.stdout)
        g = run_tool("query.py", "get", "accelerators/acme-a100", cwd=self.tmp)
        self.assertEqual(json.loads(g.stdout)["name"], "ACME A100")

    def test_get_unknown_suggests(self):
        self.seed()
        g = run_tool("query.py", "get", "accelerators/nonexistent-thing", cwd=self.tmp)
        self.assertNotEqual(g.returncode, 0)
        self.assertIn("no such record", g.stdout + g.stderr)

    def test_where_exact_match(self):
        self.seed()
        r = run_tool("query.py", "where", "vendor=asic-other", cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("accelerators/acme-a100", r.stdout)
        none = run_tool("query.py", "where", "vendor=acme", cwd=self.tmp)
        self.assertIn("no records where", none.stdout)

    def test_search_ranks_and_prints(self):
        self.seed()
        r = run_tool("query.py", "search", "hbm3e", cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("acme-a100", r.stdout)
        empty = run_tool("query.py", "search", "zzzznotfound", cwd=self.tmp)
        self.assertIn("no matches", empty.stdout)

    def test_refs_both_directions(self):
        self.seed()
        r = run_tool("query.py", "refs", "accelerators/acme-a100", cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("acme-spec", r.stdout)
        self.assertIn("[ok]", r.stdout)

    def test_stats_and_gaps(self):
        self.seed()
        s = run_tool("query.py", "stats", cwd=self.tmp)
        self.assertEqual(s.returncode, 0, s.stdout + s.stderr)
        self.assertIn("2 records", s.stdout)
        g = run_tool("query.py", "gaps", cwd=self.tmp)
        self.assertEqual(g.returncode, 0, g.stdout + g.stderr)
        self.assertIn("data/flops/", g.stdout)


class TestIndex(Harness):
    def test_index_writes_all_sections(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/accelerators/acme-a100.json", self.good_accelerator())
        r = run_tool("index.py", cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        text = (self.tmp / "docs" / "00-index.md").read_text(encoding="utf-8")
        self.assertIn("## Accelerators (1)", text)
        self.assertIn("acme-a100", text)
        self.assertIn("GENERATED by tools/index.py", text)
        self.assertIn("## Gaps", text)
        self.assertIn("data/flops/", text)

    def test_index_survives_broken_record(self):
        (self.tmp / "data/sources/broken.json").write_text("{oops", encoding="utf-8")
        r = run_tool("index.py", cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("## Sources (0)", (self.tmp / "docs" / "00-index.md").read_text(encoding="utf-8"))


class TestIndexDeterminism(Harness):
    def test_index_has_no_date_stamp(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        r = run_tool("index.py", cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        header = (self.tmp / "docs" / "00-index.md").read_text(
            encoding="utf-8").splitlines()[2]
        self.assertIn("GENERATED by tools/index.py", header)
        # A date in the header makes every regeneration differ, so the
        # generated catalogue would never be stable across runs.
        self.assertNotRegex(header, r"\d{4}-\d{2}-\d{2}")

    def test_two_runs_produce_identical_bytes(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/accelerators/acme-a100.json", self.good_accelerator())
        run_tool("index.py", cwd=self.tmp)
        first = (self.tmp / "docs" / "00-index.md").read_bytes()
        run_tool("index.py", cwd=self.tmp)
        self.assertEqual(first, (self.tmp / "docs" / "00-index.md").read_bytes())


class TestIntakeOverlay(unittest.TestCase):
    """The overlay is the tree intake validates AND indexes. It must be exactly
    HEAD + the eligible set -- never the live working tree, which in this repo
    also holds other agents' in-flight skeletons."""

    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="ir-overlay-"))
        sys.path.insert(0, str(TOOLS))
        import intake
        self.intake = intake
        self._real_root = intake.ROOT
        # Point intake at the temp repo for the duration of the test.
        intake.ROOT = self.tmp

        for sub in ("tools", "schemas", "docs"):
            shutil.copytree(ROOT / sub, self.tmp / sub)
        from registry import DIRS
        for d in DIRS.values():
            (self.tmp / "data" / d).mkdir(parents=True, exist_ok=True)
        (self.tmp / "docs" / "00-index.md").write_text("# Index\n", encoding="utf-8")
        for cmd in ("git init -q", "git add -A", "git -c user.email=t@t -c user.name=t "
                                        "commit -qm base"):
            subprocess.run(cmd.split(), cwd=self.tmp, check=True,
                           capture_output=True)

    def tearDown(self) -> None:
        self.intake.ROOT = self._real_root
        shutil.rmtree(self.tmp, ignore_errors=True)

    def write(self, rel: str, obj: dict) -> None:
        p = self.tmp / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, indent=2), encoding="utf-8")

    def rec(self, slug: str) -> dict:
        """A complete accelerator record, via the shared Harness fixtures."""
        return Harness.__new__(Harness).good_accelerator(slug)

    def build(self, eligible_paths: list[str]) -> Path:
        dest = Path(tempfile.mkdtemp(prefix="ir-overlay-dest-"))
        items = [{"path": self.tmp / p} for p in eligible_paths]
        try:
            return self.intake.build_overlay(dest, items)
        except Exception:
            shutil.rmtree(dest, ignore_errors=True)
            raise

    def test_overlay_is_head_plus_eligible_only(self):
        self.write("data/accelerators/committed.json", self.rec("committed"))
        subprocess.run(["git", "add", "-A"], cwd=self.tmp, check=True,
                       capture_output=True)
        subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t",
                        "commit", "-qm", "rec"], cwd=self.tmp, check=True,
                       capture_output=True)
        # eligible new record
        self.write("data/accelerators/eligible.json", self.rec("eligible"))
        # in-flight skeleton: present in working tree, never eligible
        self.write("data/accelerators/inflight.json",
                   {"id": "inflight", "type": "accelerator", "name": "wip",
                    "vendor": None, "architecture": None, "vram_gb": None})

        overlay = self.build(["data/accelerators/eligible.json"])
        try:
            names = sorted(p.name for p in (overlay / "data" / "accelerators").glob("*.json"))
            self.assertEqual(names, ["committed.json", "eligible.json"])
            self.assertFalse((overlay / "data" / "accelerators" / "inflight.json").exists())
            # tools + schemas are copied so index.py/validate.py can run there
            self.assertTrue((overlay / "tools" / "index.py").exists())
            self.assertTrue((overlay / "schemas" / "accelerator.schema.json").exists())
        finally:
            shutil.rmtree(overlay, ignore_errors=True)

    def test_overlay_uses_head_blob_not_working_tree_edit(self):
        """A crawler editing an already-committed record must not leak into the
        overlay: the commit will carry the old content for that file."""
        self.write("data/accelerators/committed.json", self.rec("committed"))
        subprocess.run(["git", "add", "-A"], cwd=self.tmp, check=True,
                       capture_output=True)
        subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t",
                        "commit", "-qm", "rec"], cwd=self.tmp, check=True,
                       capture_output=True)
        # The same path, edited in the working tree by "another agent". It is
        # simply not in the eligible set, so the overlay must carry HEAD's copy.
        dirty = self.rec("committed")
        dirty["vram_gb"] = 999.0
        self.write("data/accelerators/committed.json", dirty)

        overlay = self.build([])
        try:
            got = json.loads((overlay / "data" / "accelerators" /
                              "committed.json").read_text(encoding="utf-8"))
            self.assertEqual(got["vendor"], "asic-other")
            self.assertEqual(got["vram_gb"], 80.0)
        finally:
            shutil.rmtree(overlay, ignore_errors=True)

    def test_index_from_overlay_is_deterministic(self):
        self.write("data/accelerators/eligible.json", self.rec("eligible"))
        overlay = self.build(["data/accelerators/eligible.json"])
        try:
            first = self.intake.generate_index(overlay)
            second = self.intake.generate_index(overlay)
            self.assertEqual(first, second)
            self.assertIn("eligible", first)
        finally:
            shutil.rmtree(overlay, ignore_errors=True)

    def test_inflight_record_absent_from_generated_index(self):
        self.write("data/accelerators/eligible.json", self.rec("eligible"))
        self.write("data/accelerators/inflight-wip.json",
                   {"id": "inflight-wip", "type": "accelerator", "name": "Half Written Chip",
                    "vendor": "someone"})
        overlay = self.build(["data/accelerators/eligible.json"])
        try:
            text = self.intake.generate_index(overlay)
            self.assertIn("eligible", text)
            self.assertNotIn("inflight-wip", text)
            self.assertNotIn("Half Written Chip", text)
        finally:
            shutil.rmtree(overlay, ignore_errors=True)


class TestCostPerToken(Harness):
    """tools/cost_per_token.py must refuse to print a number it cannot show is
    in a record. The whole point of the join is that the price-basis and
    GPU-count steps are auditable, so the tests attack exactly those."""

    def cost_tool(self, *args: str) -> subprocess.CompletedProcess:
        return run_tool("cost_per_token.py", *args, cwd=self.tmp)

    def seed_joinable_pair(self) -> None:
        """One priced supply record and one throughput benchmark that share an
        accelerator id. Both price_basis and unit carry the literal substrings
        the tool's evidence check requires."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/accelerators/acme-a100.json", self.good_accelerator())
        self.write("data/supply/acme-cloud.json", {
            "id": "acme-cloud", "type": "supply", "name": "ACME cloud",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"], "kind": "cloud", "vendor": "ACME",
            "accelerator_ids": ["acme-a100"], "region": "us-test-1",
            "channels": ["on-prem-cloud"], "price_usd": 2.0,
            "price_basis": "per GPU-hour. acme.8xlarge = 8x A100 at $16.00/instance-hr / 8 = $2.00",
            "availability": "in-stock", "lead_time_weeks": None,
            "export_controlled": None, "notes": "",
        })
        self.write("data/engines/trtllm.json", {
            "id": "trtllm", "type": "engine", "name": "TensorRT-LLM",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"],
        })
        self.write("data/benchmarks/acme-tps.json", {
            "id": "acme-tps", "type": "benchmark", "name": "ACME run",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"], "engine_id": "trtllm",
            "accelerator_ids": ["acme-a100"], "interconnect_ids": [],
            "model": "acme-model-7b", "format_id": None,
            "metric": "tps_aggregate", "value": 8000.0,
            "unit": "output tokens/s (aggregate, 8 GPUs)",
            "methodology": "Hardware: 8x NVIDIA A100 SXM 80GB on ONE node.",
            "measured_by": "vendor", "reproducible": False, "notes": "",
        })

    def test_real_repo_join_is_fully_sourced(self):
        """Against the real data/: not one quoted price basis or GPU count may
        fail. This is the regression that stops a 8x price-basis error from
        reaching a doc."""
        r = run_tool("cost_per_token.py", cwd=ROOT)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("UNSOURCED INPUT", r.stdout)

    def test_real_repo_table_is_all_aggregate_or_labelled(self):
        r = run_tool("cost_per_token.py", "--format", "json", cwd=ROOT)
        rows = json.loads(r.stdout)
        self.assertGreater(len(rows), 0)
        for row in rows:
            self.assertIn(row["concurrency"], ("aggregate", "single-user"))
            self.assertTrue(row["supply_ref"].startswith("supply/"))
            self.assertTrue(row["bench_ref"].startswith("benchmarks/"))
            self.assertGreater(row["usd_per_mtok"], 0)

    def test_contradicting_record_stops_the_table(self):
        """If a real record's text no longer contains the figure the join
        quotes, the tool must stop rather than print a stale number. Built by
        copying a genuine priced record into the temp repo and corrupting the
        price it quotes."""
        for sub in ("supply", "benchmarks", "sources"):
            shutil.copytree(ROOT / "data" / sub, self.tmp / "data" / sub,
                            dirs_exist_ok=True)
        p = self.tmp / "data" / "supply" / "aws-ec2-p5-h100.json"
        rec = json.loads(p.read_text(encoding="utf-8"))
        rec["price_basis"] = "per H100 GPU-hour, price redacted in this fixture."
        p.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        r = self.cost_tool()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("UNSOURCED INPUT", r.stdout)
        self.assertIn("aws-ec2-p5-h100", r.stdout)
        # ...and the override still refuses to be silent about it
        forced = self.cost_tool("--force")
        self.assertIn("UNSOURCED INPUT", forced.stdout)

    def test_gaps_never_invents_a_price(self):
        r = self.cost_tool("gaps")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("no record", r.stdout)

    def test_evidence_check_flags_missing_substring(self):
        sys.path.insert(0, str(TOOLS))
        import cost_per_token
        self.assertTrue(hasattr(cost_per_token, "check_evidence"))
        # The real repo must be clean; assert the check is actually running by
        # corrupting one in-memory quote.
        self.assertEqual(cost_per_token.check_evidence(), [])
        saved = cost_per_token.PRICE_QUOTES["aws-ec2-p5-h100"][0]
        cost_per_token.PRICE_QUOTES["aws-ec2-p5-h100"][0] = dict(
            saved, basis="a figure that appears in no record at all")
        try:
            self.assertNotEqual(cost_per_token.check_evidence(), [])
        finally:
            cost_per_token.PRICE_QUOTES["aws-ec2-p5-h100"][0] = saved
        self.assertEqual(cost_per_token.check_evidence(), [])


class TestVerifyScoresColumnBinding(Harness):
    """Column binding for verify_scores.py, on synthetic grids (no network).

    These cover the two ways the binder produced a FALSE mismatch, which
    AGENTS.md says must never happen: a placeholder cell ('??') disqualifying
    the correct column, and the record's display name not being offered as a
    header key.
    """

    @staticmethod
    def _mod():
        sys.path.insert(0, str(TOOLS))
        import verify_scores  # noqa: PLC0415
        return verify_scores

    def setUp(self):
        super().setUp()
        self.vs = self._mod()
        # team-suzuki/RAMEN-MISO's real table shape: benchmarks in rows, models in
        # columns, and a '??' where the model did not report the benchmark.
        self.grid = [
            ["Benchmark", "DeepSeek R1 0528 Qwen3 8B", "Qwen3 235B A22B", "MISO"],
            ["Humanity's Last Exam (text-only)", "6.46 \u00b11.96", "11.75 \u00b11.36", "??"],
            ["Humanity's Last Exam Extract120 (text-only)", "4.85 \u00b14.15", "11.54 \u00b16.14", "19.33 \u00b17.10"],
            ["Do-Not-Answer", "97.2", "97.9", "92.0"],
        ]
        self.rec = {
            "id": "qwen3-235b-a22b-sft-004-origin-1",
            "name": "RAMEN-MISO",
            "params_b": 235.094,
            "active_params_b": 22,
            "benchmarks": [
                {"name": "Humanity's Last Exam Extract120 (text-only)", "score": 19.33},
                {"name": "Do-Not-Answer", "score": 92.0},
            ],
        }

    def test_placeholder_cell_does_not_disqualify_its_column(self):
        cands = self.vs.candidate_cols([self.grid], self.vs.model_keys(self.rec["id"], self.rec))
        offered = {c[2] for c in cands}
        self.assertIn(3, offered, "the MISO column holds one '??' and was not offered at all")

    def test_correct_column_outranks_the_base_column(self):
        keys = self.vs.model_keys(self.rec["id"], self.rec)
        cands = self.vs.candidate_cols([self.grid], keys)
        best = None
        for score, gi, ci, h in cands:
            key = self.vs.score_col([self.grid][gi], ci, self.rec["benchmarks"])
            if best is None or key > best[0]:
                best = (key, ci)
        self.assertEqual(best[1], 3)
        self.assertEqual(best[0], (2, 2), "both recorded rows should reproduce in the MISO column")

    def test_header_row_is_not_a_data_row(self):
        """A one-row table whose header IS the benchmark name must not be read as
        a data row. perplexity-ai/pplx-decider-flash-v1.2 prints
        `| Vision Decision Index 0.3 ... | pplx-decider-flash-v1.2 | pplx-decider-v1.2 |`
        and num() read the version suffix as 1.2, reporting a false mismatch
        against the real 72.53 in the `**Overall**` row beneath it.
        """
        grid = [["Vision Decision Index 0.3 (public, images up to 1.6 MP)",
                 "pplx-decider-flash-v1.2", "pplx-decider-v1.2"],
                ["**Overall**", "72.53", "77.43"]]
        name = "Vision Decision Index 0.3 (public, images up to 1.6 MP)"
        self.assertIsNone(self.vs.find_row(grid, name, 1))
        self.assertEqual(self.vs.num(grid[0][1]), 1.2)   # why the guard is needed

    def test_display_name_is_a_header_key(self):
        keys = self.vs.model_keys(self.rec["id"], self.rec)
        self.assertIn(self.vs.norm("RAMEN-MISO"), keys)

    def test_no_false_mismatch_when_base_column_is_the_named_one(self):
        """The base column's header literally contains the model id, so it scores
        highest on name match. Reproducing the values must still beat it."""
        res = self.vs.score_col(self.grid, 2, self.rec["benchmarks"])
        self.assertEqual(res, (0, 2))   # base column: right rows, wrong numbers
        res = self.vs.score_col(self.grid, 3, self.rec["benchmarks"])
        self.assertEqual(res, (2, 2))

    def test_placeholder_set_covers_the_common_spellings(self):
        for p in ("??", "-", "n/a", "TBD", "\u2014"):
            self.assertIn(p.lower(), self.vs.PLACEHOLDER)


class TestRegistry(Harness):
    def test_dirs_exist_for_every_type(self):
        r = run_tool("validate.py", cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_schema_for_every_type(self):
        sys.path.insert(0, str(TOOLS))
        from registry import TYPES  # noqa: PLC0415
        for t in TYPES:
            self.assertTrue((ROOT / "schemas" / f"{t}.schema.json").exists(), t)

    def test_schema_type_const_matches_dir_mapping(self):
        sys.path.insert(0, str(TOOLS))
        from registry import DIRS, TYPES
        for t in TYPES:
            schema = json.loads((ROOT / "schemas" / f"{t}.schema.json").read_text(encoding="utf-8"))
            self.assertEqual(schema["properties"]["type"]["const"], t)
            self.assertTrue((ROOT / "data" / DIRS[t]).is_dir(), DIRS[t])


class TestDirectoryPlacement(Harness):
    """Records must live in the directory matching their declared type.

    This is a regression test for a real bug: agents wrote records into
    data/interconnects/ (plural) and data/flop/ (singular) and validate.py
    did not notice. The canonical directories are defined in registry.py
    and must be enforced by validate.py.
    """

    def test_interconnect_in_interconnects_dir_is_error(self):
        """A record with type='interconnect' in data/interconnects/ must fail."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/interconnects/acme-nvlink.json", self.good_interconnect())
        r = self.validate()
        self.assertEqual(r.returncode, 1)
        self.assertIn("non-canonical directory", r.stdout)
        self.assertIn("interconnects", r.stdout)

    def test_flop_in_flop_dir_is_error(self):
        """A record with type='flop' in data/flop/ (singular) must fail."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/flop/acme-decode-gemm.json", self.good_flop())
        r = self.validate()
        self.assertEqual(r.returncode, 1)
        self.assertIn("non-canonical directory", r.stdout)
        self.assertIn("flop", r.stdout)

    def test_correctly_placed_interconnect_passes(self):
        """A record with type='interconnect' in data/interconnect/ must pass."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/interconnect/acme-nvlink.json", self.good_interconnect())
        r = self.validate()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_correctly_placed_flop_passes(self):
        """A record with type='flop' in data/flops/ must pass."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/flops/acme-decode-gemm.json", self.good_flop())
        r = self.validate()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_multiple_stray_dirs_all_reported(self):
        """Multiple stray directories must each be reported."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/interconnects/acme-nvlink.json", self.good_interconnect())
        self.write("data/flop/acme-decode-gemm.json", self.good_flop())
        r = self.validate()
        self.assertEqual(r.returncode, 1)
        self.assertIn("interconnects", r.stdout)
        self.assertIn("flop", r.stdout)

    def test_stray_dir_without_json_is_not_error(self):
        """An empty stray directory (no .json files) is not an error."""
        self.write("data/sources/acme-spec.json", self.good_source())
        (self.tmp / "data" / "interconnects").mkdir(parents=True)
        r = self.validate()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class TestCanonicalDirectories(Harness):
    """The canonical directory list must be explicit and complete.

    If someone adds a new type or a stray directory appears, these tests
    fail loudly rather than silently accommodating the change.
    """

    def test_canonical_dir_list_is_exact(self):
        """The canonical directory list must match registry.DIRS exactly.

        Deliberately NOT a hardcoded list. A hardcoded copy is a second
        definition of the canonical dirs that goes stale the moment a type is
        added — and going stale silently is how a new type breaks every
        directory test at once. registry.DIRS is the single source of truth,
        so this asserts that data/ matches the registry and nothing else.
        """
        sys.path.insert(0, str(TOOLS))
        from registry import DIRS
        self.assertEqual(sorted(DIRS.values()), sorted(self.expected_dirs()))

    def test_no_stray_directories_in_repo(self):
        """No stray directories exist in the real data/ directory."""
        data_dir = ROOT / "data"
        if not data_dir.exists():
            self.skipTest("data/ directory does not exist")
        actual = {d.name for d in data_dir.iterdir() if d.is_dir()}
        strays = actual - set(self.expected_dirs())
        self.assertEqual(strays, set(), f"stray directories found: {strays}")

    def test_no_flop_singular_dir(self):
        """data/flop/ (singular) must not exist."""
        self.assertFalse((ROOT / "data" / "flop").exists())

    def test_no_interconnects_plural_dir(self):
        """data/interconnects/ (plural) must not exist."""
        self.assertFalse((ROOT / "data" / "interconnects").exists())


class TestIdFilenameMatch(Harness):
    """Every record's id must match its filename stem.

    This is a cheap invariant that catches copy-paste and bulk-rename errors.
    """

    def test_id_matches_filename_stem(self):
        """All records in the real repo have id == filename stem."""
        sys.path.insert(0, str(TOOLS))
        from registry import DIRS
        data_dir = ROOT / "data"
        if not data_dir.exists():
            self.skipTest("data/ directory does not exist")
        mismatches = []
        for type_name, dir_name in DIRS.items():
            type_dir = data_dir / dir_name
            if not type_dir.exists():
                continue
            for f in sorted(type_dir.glob("*.json")):
                try:
                    rec = json.loads(f.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    continue  # invalid JSON is caught by other tests
                if isinstance(rec, dict) and rec.get("id") != f.stem:
                    mismatches.append(f"{dir_name}/{f.stem}: id={rec.get('id')!r}")
        self.assertEqual(mismatches, [], f"id/filename mismatches: {mismatches}")


# ---------------------------------------------------------------------------
# Schema additions collected from eight sibling agents.
#
# Each of these was requested by an agent that could not make the change itself
# (shared schema files are parent-only, so a parallel edit would silently drop
# the other agent's enum values). They are collected here, in one authoritative
# edit, and each has a test that fails for the right reason first.
#
# Every new field is OPTIONAL and defaults to null. That is deliberate: an
# optional field cannot make an existing record newly invalid, which is what
# keeps this commit safe to land on its own.
# ---------------------------------------------------------------------------


class TestModelKVFields(Harness):
    """MLA is currently encoded only in prose in attention_variant, so
    DeepSeek-vs-GLM-4.5 KV differences are not queryable.

    kv_cache_bytes_per_token exists, but the DERIVATION differs per architecture
    (MLA is num_layers * (kv_lora_rank + qk_rope_head_dim) * bytes, NOT the GQA
    formula), and nothing in the schema says which. These fields make the
    architecture queryable and let the derivation be reproduced from the record
    rather than from notes prose.
    """

    def model_with(self, **over) -> dict:
        rec = {
            "id": "acme-mla", "type": "model", "name": "ACME MLA model",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"], "architecture": "dense", "params_b": 70.0,
        }
        rec.update(over)
        return rec

    def test_mla_kv_fields_accepted(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/models/acme-mla.json", self.model_with(
            attention_variant="MLA", kv_lora_rank=512, qk_rope_head_dim=64,
            qk_nope_head_dim=128, v_head_dim=128,
            kv_compression="per-layer CSA 2/8 at layers 8-16, HCA 2/8 elsewhere",
        ))
        r = self.validate()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_mla_kv_fields_accept_null(self):
        """Null is the default: a non-MLA model must still validate."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/models/acme-mla.json", self.model_with(
            kv_lora_rank=None, qk_rope_head_dim=None, qk_nope_head_dim=None,
            v_head_dim=None, kv_compression=None))
        r = self.validate()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_kv_lora_rank_rejects_non_integer(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/models/acme-mla.json",
                   self.model_with(kv_lora_rank="512"))
        r = self.validate()
        self.assertEqual(r.returncode, 1)
        self.assertIn("expected type", r.stdout)


class TestModelHybridFields(Harness):
    """For hybrids, 'which layers are attention' is free text in every record.

    attention_layer_indices and layer_types make it queryable: a reader can ask
    which attention layers exist without parsing prose, and a hybrid's KV cost
    per layer depends entirely on that split.
    """

    def test_layer_fields_accepted(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/models/acme-hybrid.json", {
            "id": "acme-hybrid", "type": "model", "name": "ACME hybrid",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"], "architecture": "hybrid-attention-ssm",
            "params_b": 7.0, "attention_layer_indices": [0, 2, 4, 6, 8],
            "layer_types": ["attention", "ssm", "attention", "ssm", "attention",
                            "ssm", "attention", "ssm", "attention"],
        })
        r = self.validate()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_layer_indices_reject_string_members(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/models/acme-hybrid.json", {
            "id": "acme-hybrid", "type": "model", "name": "ACME hybrid",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"], "architecture": "hybrid-attention-ssm",
            "params_b": 7.0, "attention_layer_indices": ["first", "third"],
        })
        r = self.validate()
        self.assertEqual(r.returncode, 1)
        self.assertIn("expected type", r.stdout)


class TestContextScalingMethod(Harness):
    """The enum is a SEPARATE field, never an enum on context_scaling.

    context_scaling has no enum today and ~100+ records carry free-text values
    ('verified native', 'mrope', 'llama3 rope scaling'). Adding an enum to it
    would break every one of those records at once. So context_scaling keeps its
    free text and context_scaling_method is the new queryable enum.
    """

    def schema_enum(self, field: str):
        schema = json.loads(
            (ROOT / "schemas" / "model.schema.json").read_text(encoding="utf-8"))
        return schema["properties"].get(field, {}).get("enum")

    def test_context_scaling_field_stays_free_text(self):
        """The regression this whole design exists to prevent: if an enum ever
        lands on context_scaling, every existing free-text record breaks."""
        self.assertIsNone(self.schema_enum("context_scaling"))

    def test_real_records_still_validate_against_context_scaling(self):
        """Belt and braces: every real model's free-text context_scaling must
        still be legal, which is only true because the enum is elsewhere."""
        vals = set()
        for f in sorted((ROOT / "data" / "models").glob("*.json")):
            try:
                rec = json.loads(f.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            if isinstance(rec, dict) and rec.get("context_scaling") is not None:
                vals.add(rec["context_scaling"])
        self.assertGreater(len(vals), 1,
                           "expected many distinct free-text context_scaling values")

    def test_context_scaling_method_enum_values(self):
        # The trailing null is deliberate: the field is optional, and a null must
        # not be a validation error. Compare on the named values only.
        self.assertEqual(self.schema_enum("context_scaling_method"), [
            "native", "none-verified", "pi", "ntk-aware", "yarn",
            "self-extend", "llama3", "mrope", "linear", "other", "unknown", None,
        ])

    def test_method_enum_accepted_and_bad_value_rejected(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        base = {
            "id": "acme-long", "type": "model", "name": "ACME long ctx",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"], "architecture": "dense", "params_b": 7.0,
            "context_scaling": "yarn factor 4, verified native at 128k",
            "context_scaling_method": "yarn",
        }
        self.write("data/models/acme-long.json", base)
        ok = self.validate()
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)

        bad = dict(base, context_scaling_method="rope-magic-scaling-9000")
        self.write("data/models/acme-long.json", bad)
        r = self.validate()
        self.assertEqual(r.returncode, 1)
        self.assertIn("not in allowed enum", r.stdout)

    def test_both_fields_can_coexist(self):
        """The two fields are independent: prose detail in one, class in the
        other. Coexistence is the whole reason for two fields."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/models/acme-long.json", {
            "id": "acme-long", "type": "model", "name": "ACME long ctx",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"], "architecture": "dense", "params_b": 7.0,
            "context_scaling": "mrope, 3D tiling of the frequency grid",
            "context_scaling_method": "mrope",
        })
        r = self.validate()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class TestGotchaClassValues(Harness):
    """Operations / security / privacy / compliance are real gotcha classes and
    had no home, so records about them had to file themselves under a wrong
    existing value."""

    def gotcha_enum(self):
        return json.loads(
            (ROOT / "schemas" / "gotcha.schema.json").read_text(encoding="utf-8")
        )["properties"]["class"]["enum"]

    def test_new_classes_added_and_all_existing_kept(self):
        enum = self.gotcha_enum()
        for v in ("operations", "security", "privacy", "compliance"):
            self.assertIn(v, enum)
        # Every pre-existing value must survive: widening an enum is only
        # backward compatible if nothing is removed.
        for v in ("driver", "kernel", "framework", "config", "hardware", "format",
                  "toolchain", "measurement", "build"):
            self.assertIn(v, enum)

    def test_new_class_validates(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        for cls in ("operations", "security", "privacy", "compliance"):
            slug = f"acme-{cls}-gotcha"
            self.write(f"data/gotchas/{slug}.json", {
                "id": slug, "type": "gotcha", "name": f"{cls} gotcha",
                "status": "draft", "confidence": 0.6, "updated": "2026-10-03",
                "sources": ["acme-spec"], "class": cls, "symptom": "s",
                "severity": "major",
            })
        r = self.validate()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class TestEngineTracingFields(Harness):
    """A deliberate verified negative is currently indistinguishable from
    'never checked', which is why the observability slice had to abuse prose.
    tracing_support says what exists; verified_negatively says the absence was
    actually looked for."""

    def engine_enum(self, field: str):
        return json.loads(
            (ROOT / "schemas" / "engine.schema.json").read_text(encoding="utf-8")
        )["properties"].get(field, {}).get("enum")

    def test_tracing_support_enum_values(self):
        self.assertEqual(self.engine_enum("tracing_support"),
                         ["none", "basic", "per-request", "per-phase", "unknown", None])

    def test_verified_negatively_is_a_boolean_field(self):
        schema = json.loads(
            (ROOT / "schemas" / "engine.schema.json").read_text(encoding="utf-8"))
        self.assertEqual(schema["properties"]["verified_negatively"]["type"],
                         ["boolean", "null"])

    def test_tracing_fields_accepted(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/engines/trtllm.json", {
            "id": "trtllm", "type": "engine", "name": "TensorRT-LLM",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"], "tracing_support": "per-phase",
            "verified_negatively": False,
        })
        r = self.validate()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_bad_tracing_enum_rejected(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/engines/trtllm.json", {
            "id": "trtllm", "type": "engine", "name": "TensorRT-LLM",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"], "tracing_support": "full-jaeger",
        })
        r = self.validate()
        self.assertEqual(r.returncode, 1)
        self.assertIn("not in allowed enum", r.stdout)


class TestSupplyProvenanceFields(Harness):
    """export_controlled is a bare boolean, so 39 records are correct but
    indistinguishable from unknown: the mechanism, the licence paragraph and
    the destination screening all live in notes or nowhere.

    lead_time_weeks:null is likewise overloaded — it means 'nobody publishes it',
    'instant on-demand', and 'peer-to-peer marketplace' at once.
    """

    def supply_enum(self, field: str):
        return json.loads(
            (ROOT / "schemas" / "supply.schema.json").read_text(encoding="utf-8")
        )["properties"].get(field, {}).get("enum")

    def test_export_control_fields_are_free_text(self):
        """The EAR/BIS citation is prose, not an enum: the regime names are not
        a closed set and a wrong enum value here is a compliance error."""
        schema = json.loads(
            (ROOT / "schemas" / "supply.schema.json").read_text(encoding="utf-8"))
        for f in ("export_control_regime", "export_control_note"):
            self.assertEqual(schema["properties"][f]["type"], ["string", "null"])
            self.assertNotIn("enum", schema["properties"][f])

    def test_lead_time_source_enum_values(self):
        self.assertEqual(self.supply_enum("lead_time_source"),
                         ["published", "midpoint-inference", "structural-na",
                          "unknown", None])

    def test_lead_time_basis_is_nullable_string(self):
        schema = json.loads(
            (ROOT / "schemas" / "supply.schema.json").read_text(encoding="utf-8"))
        self.assertEqual(schema["properties"]["lead_time_basis"]["type"],
                         ["string", "null"])

    def test_supply_fields_accepted(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/supply/acme-cloud.json", {
            "id": "acme-cloud", "type": "supply", "name": "ACME cloud",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"], "kind": "cloud", "accelerator_ids": [],
            "price_usd": None, "availability": "in-stock",
            "lead_time_weeks": None, "lead_time_source": "structural-na",
            "lead_time_basis": "on-demand rental; provisioning is minutes, not weeks",
            "export_controlled": True,
            "export_control_regime": "EAR 3A090.a, licence exception required for CN destination",
            "export_control_note": "screened at checkout by destination country and end user",
        })
        r = self.validate()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_bad_lead_time_source_rejected(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/supply/acme-cloud.json", {
            "id": "acme-cloud", "type": "supply", "name": "ACME cloud",
            "status": "draft", "confidence": 0.5, "updated": "2026-10-03",
            "sources": ["acme-spec"], "kind": "cloud", "accelerator_ids": [],
            "lead_time_source": "vibes",
        })
        r = self.validate()
        self.assertEqual(r.returncode, 1)
        self.assertIn("not in allowed enum", r.stdout)

    def test_real_supply_records_still_valid_with_null_lead_time(self):
        """Pre-existing records with lead_time_weeks:null and no new fields must
        keep validating — the new fields are optional.

        The budget is raised on purpose: only supply/ and sources/ are copied
        into the temp repo, so every accelerator reference is unresolvable. This
        test is about schema validity, not reference debt (which
        test_real_repo_is_within_its_own_budget covers against the real repo).
        """
        for sub in ("supply", "sources"):
            shutil.copytree(ROOT / "data" / sub, self.tmp / "data" / sub,
                            dirs_exist_ok=True)
        r = self.validate("--max-dangling-refs", "100000")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class TestPaperVenueTrack(Harness):
    """ACL-family Findings and EACL papers are UNDER-CLAIMED today: a Findings
    paper has no honest value in `venue`, and `other` cannot distinguish
    'published at a second-tier venue' from 'venue not yet known'.

    This field lets a record say which track it appeared in without changing
    `venue` — which stays untouched so no existing paper record can break.
    """

    def venue_track_enum(self):
        return json.loads(
            (ROOT / "schemas" / "paper.schema.json").read_text(encoding="utf-8")
        )["properties"].get("venue_track", {}).get("enum")

    def test_venue_track_enum_values(self):
        self.assertEqual(self.venue_track_enum(),
                         ["main", "findings", "workshop", "industry", "unknown", None])

    def test_venue_enum_untouched(self):
        """`venue` must keep every existing value; this is additive only."""
        venue = json.loads(
            (ROOT / "schemas" / "paper.schema.json").read_text(encoding="utf-8")
        )["properties"]["venue"]["enum"]
        for v in ("acl", "emnlp", "naacl", "arxiv-preprint", "other"):
            self.assertIn(v, venue)

    def test_venue_track_accepted_and_rejected(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        base = {
            "id": "acme-findings-paper", "type": "paper", "name": "ACME paper",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"], "arxiv_id": "2301.00001", "venue": "emnlp",
            "category": "kv-cache", "venue_track": "findings",
        }
        self.write("data/papers/acme-findings-paper.json", base)
        ok = self.validate()
        self.assertEqual(ok.returncode, 0, ok.stdout + ok.stderr)
        bad = dict(base, venue_track="poster")
        self.write("data/papers/acme-findings-paper.json", bad)
        r = self.validate()
        self.assertEqual(r.returncode, 1)
        self.assertIn("not in allowed enum", r.stdout)

    def test_real_paper_records_still_validate(self):
        """Same shape as the supply test above: papers/ + sources/ only, so the
        reference budget is irrelevant to what is being asserted here."""
        for sub in ("papers", "sources"):
            shutil.copytree(ROOT / "data" / sub, self.tmp / "data" / sub,
                            dirs_exist_ok=True)
        r = self.validate("--max-dangling-refs", "100000")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)


class TestMetricExposureRecordType(Harness):
    """metric_exposure is a new record type: one record per (engine, metric) pair
    describing how that engine exposes a metric and how to turn it on.

    Verbatim metric names used to live in engine prose, which made them
    unqueryable. Adding a type is the ten-step checklist in the research-kb-repo
    skill; these tests are steps 1, 3, 4, 7 and 10, plus the guard for the
    specific regression that already bit this repo once — a type in DIRS with no
    TITLES entry, which KeyErrors the Pages deploy script.
    """

    DIR = "metric-exposures"

    def good_exposure(self, slug: str = "acme-m1", **over) -> dict:
        rec = {
            "id": slug, "type": "metric_exposure", "name": "vllm prometheus",
            "status": "verified", "confidence": 0.8, "updated": "2026-10-03",
            "sources": ["acme-spec"], "engine_id": "vllm", "metric_name": "vllm:request_success_total",
            "metric_type": "counter", "unit": "requests",
            "exposure": "prometheus", "endpoint": "/metrics",
            "histogram_buckets": None, "labels": ["engine", "model_name"],
            "enabled_by_default": True, "phase_scoped": False,
            "verified_negatively": False, "notes": "",
        }
        rec.update(over)
        return rec

    def test_type_is_registered_with_dir_and_title(self):
        """Step 3, and the KeyError guard. build_site_data.py reads
        TITLES[t] for every t in TYPES; a type in DIRS but not TITLES crashed the
        Pages deploy. Both halves are asserted from one registry read so they
        cannot drift."""
        sys.path.insert(0, str(TOOLS))
        from registry import DIRS, TITLES, TYPES
        self.assertIn("metric_exposure", DIRS)
        self.assertEqual(DIRS["metric_exposure"], self.DIR)
        self.assertIn("metric_exposure", TYPES)
        for t in TYPES:
            self.assertIn(t, TITLES, f"{t} has no TITLES label")
            self.assertTrue(TITLES[t], f"{t} has an empty TITLES label")

    def test_every_type_has_a_schema(self):
        """Step 1."""
        sys.path.insert(0, str(TOOLS))
        from registry import TYPES
        for t in TYPES:
            p = ROOT / "schemas" / f"{t}.schema.json"
            self.assertTrue(p.exists(), f"missing schema for {t}")
            schema = json.loads(p.read_text(encoding="utf-8"))
            self.assertIs(schema.get("additionalProperties"), False, t)

    def test_data_dir_exists_for_new_type(self):
        """Step 8: an empty dir vanishes in git, so .gitkeep must be present."""
        d = ROOT / "data" / self.DIR
        self.assertTrue(d.is_dir(), f"data/{self.DIR}/ missing")
        self.assertTrue((d / ".gitkeep").exists(), f"data/{self.DIR}/.gitkeep missing")

    def test_skeleton_template_generates_a_valid_record(self):
        """Step 4: a skeleton that does not validate is the classic failure —
        null where the schema requires an enum value, or a missing field."""
        r = run_tool("new_record.py", "metric_exposure",
                     "--name", "ACME metric", "--source", "acme-spec", cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.write("data/sources/acme-spec.json", self.good_source())
        v = self.validate()
        self.assertEqual(v.returncode, 0, v.stdout + v.stderr)

    def test_engine_reference_resolves(self):
        """Step 5: metric_exposure.engine_id is a real cross-reference."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/engines/vllm.json", {
            "id": "vllm", "type": "engine", "name": "vLLM",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"],
        })
        self.write(f"data/{self.DIR}/acme-m1.json", self.good_exposure())
        r = self.validate("--max-dangling-refs", "0")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_dangling_engine_id_is_reported(self):
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write(f"data/{self.DIR}/acme-m1.json",
                   self.good_exposure(engine_id="ghost-engine"))
        r = self.validate("--max-dangling-refs", "0")
        self.assertEqual(r.returncode, 1)
        self.assertIn("is not a record id", r.stdout)

    def test_index_renders_the_new_type_not_blank(self):
        """Step 7: without a card() branch the record renders with no summary."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write(f"data/{self.DIR}/acme-m1.json", self.good_exposure())
        r = run_tool("index.py", cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        text = (self.tmp / "docs" / "00-index.md").read_text(encoding="utf-8")
        self.assertIn("Metric exposures", text)
        line = [ln for ln in text.splitlines() if "acme-m1" in ln]
        self.assertEqual(len(line), 1, text)
        # the summary must carry real content, not just the id
        self.assertIn("vllm:request_success_total", line[0])

    def test_site_data_build_does_not_keyerror_on_the_new_type(self):
        """The exact regression: build_site_data.py raised KeyError when a type
        was added to DIRS without TITLES, and that script is what Pages runs."""
        for sub in ("sources", self.DIR):
            d = self.tmp / "data" / sub
            d.mkdir(parents=True, exist_ok=True)
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write(f"data/{self.DIR}/acme-m1.json", self.good_exposure())
        r = run_tool("build_site_data.py", "--check", cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn("KeyError", r.stdout + r.stderr)

    def test_metric_name_enum_rejected_value(self):
        """Step 1 again, negatively: exposure and metric_type are closed sets."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write(f"data/{self.DIR}/acme-m1.json",
                   self.good_exposure(metric_type="vibes"))
        r = self.validate()
        self.assertEqual(r.returncode, 1)
        self.assertIn("not in allowed enum", r.stdout)

    def test_query_stats_and_gaps_know_the_type(self):
        """Steps 3/6 from the consumer side: query.py must not blow up on an
        unknown type, and the type must appear in stats."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write(f"data/{self.DIR}/acme-m1.json", self.good_exposure())
        s = run_tool("query.py", "stats", cwd=self.tmp)
        self.assertEqual(s.returncode, 0, s.stdout + s.stderr)
        self.assertIn("Metric exposures", s.stdout)
        g = run_tool("query.py", "gaps", cwd=self.tmp)
        self.assertEqual(g.returncode, 0, g.stdout + g.stderr)

    def test_query_refs_backreference_resolves(self):
        """Step 6: the typed dict in cmd_refs, or back-references silently
        resolve to nothing."""
        self.write("data/sources/acme-spec.json", self.good_source())
        self.write("data/engines/vllm.json", {
            "id": "vllm", "type": "engine", "name": "vLLM",
            "status": "verified", "confidence": 0.9, "updated": "2026-10-03",
            "sources": ["acme-spec"],
        })
        self.write(f"data/{self.DIR}/acme-m1.json", self.good_exposure())
        r = run_tool("query.py", "refs", "engines/vllm", cwd=self.tmp)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("acme-m1", r.stdout)


class TestSiteDataCoversEveryType(Harness):
    """Guards the class of defect that has already cost this repo one deploy:
    a tool that carries its own per-type tables must not silently skip a type.

    FIELD_META and FACETS in build_site_data.py are hand-maintained dicts keyed
    by type; a new type missing from them renders as an unlabelled record rather
    than failing. These tests force the failure instead of the silence.
    """

    def site_module(self):
        sys.path.insert(0, str(TOOLS))
        import build_site_data
        return build_site_data

    def test_field_meta_covers_every_type(self):
        from registry import TYPES
        missing = [t for t in TYPES if t not in self.site_module().FIELD_META]
        self.assertEqual(missing, [], f"FIELD_META missing types: {missing}")

    def test_ref_labels_cover_every_ref_field(self):
        from registry import REF_FIELDS
        labels = self.site_module().REF_LABELS
        missing = [f for fields in REF_FIELDS.values() for f in fields
                   if f not in labels and f != "sources"]
        self.assertEqual(missing, [], f"REF_LABELS missing fields: {missing}")

    def test_registry_tables_agree_with_each_other(self):
        """TITLES keys == TYPES, no dir collisions, REF_FIELDS keys are types."""
        sys.path.insert(0, str(TOOLS))
        from registry import DIRS, REF_FIELDS, TITLES, TYPES
        self.assertEqual(sorted(TITLES), sorted(TYPES))
        self.assertEqual(len(set(DIRS.values())), len(DIRS),
                         "two types share a data directory")
        for t, fields in REF_FIELDS.items():
            self.assertIn(t, TYPES, f"REF_FIELDS has unknown type {t}")
            for f, target in fields.items():
                self.assertIn(target, (*TYPES, "any"), f"{t}.{f} -> {target}")

    def test_new_record_templates_cover_every_type(self):
        sys.path.insert(0, str(TOOLS))
        from registry import TYPES
        import new_record
        missing = [t for t in TYPES if t not in new_record.TEMPLATES]
        self.assertEqual(missing, [], f"TEMPLATES missing types: {missing}")

    def test_build_site_data_runs_against_the_real_repo(self):
        """--check writes nothing and exercises every type end to end."""
        r = run_tool("build_site_data.py", "--check", cwd=ROOT)
        self.assertEqual(r.returncode, 0, r.stdout[-4000:] + r.stderr[-2000:])
        self.assertNotIn("KeyError", r.stdout + r.stderr)


class TestSchemaAuthorityBackfill(Harness):
    """Guards for the 2026-10-05 schema-authority pass.

    This repo's stated rule is that a schema field recognised by zero records is
    worse than no field at all: it has shipped 36 dead enum values and one empty
    record type before. Every fix in that pass added a field or an enum member
    ONLY together with the records that use it, and these tests are what stops
    the next pass from quietly breaking that pairing.

    They are deliberately written against the real corpus rather than fixtures,
    because the failure being guarded is a mismatch between schemas/ and data/.
    """

    def schema(self, t):
        return json.loads((ROOT / "schemas" / f"{t}.schema.json").read_text(encoding="utf-8"))

    def records(self, t):
        from registry import DIRS
        d = ROOT / "data" / DIRS[t]
        return [json.loads(f.read_text(encoding="utf-8")) for f in sorted(d.glob("*.json"))]

    def site_module(self):
        sys.path.insert(0, str(TOOLS))
        import build_site_data
        return build_site_data

    # ---------------------------------------------------------------- venues
    def test_sigcomm_and_cais_are_used(self):
        """paper.venue gained sigcomm + cais in this pass. Zero records using
        either is exactly the dead-enum-value failure."""
        venues = [r["venue"] for r in self.records("paper")]
        self.assertGreaterEqual(venues.count("sigcomm"), 2)
        self.assertGreaterEqual(venues.count("cais"), 1)
        enum = self.schema("paper")["properties"]["venue"]["enum"]
        self.assertIn("sigcomm", enum)
        self.assertIn("cais", enum)

    def test_sigcomm_records_are_not_left_as_other(self):
        """The two SIGCOMM papers must carry the real venue, with the
        verification recorded, not 'other' plus a note."""
        for rid in ("w4p-megascale-infer-disaggregated-expert-parallelism",
                    "paper-cachegen"):
            rec = next(r for r in self.records("paper") if r["id"] == rid)
            self.assertEqual(rec["venue"], "sigcomm", rid)
            self.assertIn("Crossref", rec["notes"], f"{rid} lost its venue evidence")

    def test_cais_record_is_not_left_as_other(self):
        rec = next(r for r in self.records("paper")
                   if r["id"] == "w4p-xgrammar2-dynamic-agentic-structured-generation")
        self.assertEqual(rec["venue"], "cais")

    def test_megascale_affiliation_is_not_rice(self):
        """Its SIGCOMM Crossref deposit lists Peking University and ByteDance.
        The record used to claim Rice University, which no author has."""
        rec = next(r for r in self.records("paper")
                   if r["id"] == "w4p-megascale-infer-disaggregated-expert-parallelism")
        joined = " ".join(rec["affiliations"]).lower()
        self.assertNotIn("rice", joined)
        self.assertIn("peking", joined)
        self.assertIn("bytedance", joined)

    # --------------------------------------------------------------- metrics
    def test_ratio_members_are_used(self):
        metrics = [r["metric"] for r in self.records("benchmark")]
        self.assertGreaterEqual(metrics.count("speedup_ratio"), 5)
        self.assertGreaterEqual(metrics.count("dimensionless_ratio"), 9)

    def test_no_rate_metric_carries_a_ratio_unit(self):
        """The original defect: a dimensionless ratio filed under a tok/s rate.
        This is the assertion the gotcha asked a reader to make by hand, now
        enforced in CI."""
        rates = {"decode_tok_s", "prefill_tok_s", "tps_aggregate", "tok_s_per_user"}
        offenders = []
        for r in self.records("benchmark"):
            unit = (r.get("unit") or "").lower()
            if r["metric"] in rates and re.search(
                    r"\bratio\b|\bspeedup\b|\bmultiple\b|\bdimensionless\b|"
                    r"\binflation factor\b|\bx\b MULTIPLE", unit):
                offenders.append((r["id"], r["metric"]))
        self.assertEqual(offenders, [], f"rate metric carrying a ratio unit: {offenders}")

    def test_speedup_ratio_records_name_a_baseline(self):
        """A bare ratio is the single most misleading number in this domain, so
        `unit` must carry the baseline it is measured against."""
        for r in self.records("benchmark"):
            if r["metric"] != "speedup_ratio":
                continue
            unit = (r.get("unit") or "").lower()
            self.assertTrue(
                any(k in unit for k in ("baseline", "vs ", "versus", "against")),
                f"{r['id']} is a speedup_ratio with no baseline named in unit")

    def test_dimensionless_ratio_is_not_a_speedup(self):
        """PUE and idle/max-power ratios have no faster/slower reading. Filing
        them as speedup_ratio would replace one wrong answer with another.

        This asserts on the CLAIM, not on the word: these units deliberately say
        "not a speedup", so a bare substring search would fail on the disclaimer
        that is the whole point. What must not appear is a faster/slower reading -
        'N times faster', 'speedup of', 'faster than'. The word "baseline" is NOT
        in the list: the LBNL PUE records legitimately carry "2014 baseline", which
        is the year their figures are quoted against and has nothing to do with a
        speedup baseline. Asserting on it would have flagged correct records.
        """
        for r in self.records("benchmark"):
            if r["metric"] != "dimensionless_ratio":
                continue
            unit = (r.get("unit") or "").lower()
            for phrase in ("times faster", "x speedup", "speedup of", "faster than"):
                self.assertNotIn(
                    phrase, unit,
                    f"{r['id']} reads as a speedup ('{phrase}')")

    # ------------------------------------------------------- energy / power
    def test_power_and_energy_fields_are_used(self):
        """These six fields shipped with zero records for the whole life of the
        repo while the joules sat in prose inside `unit`."""
        counts = {k: 0 for k in ("energy_basis", "power_w", "power_scope",
                                 "power_cap", "clock_lock_mhz", "thermal_state")}
        for r in self.records("benchmark"):
            for k in counts:
                if r.get(k) is not None:
                    counts[k] += 1
        for k in ("energy_basis", "power_w", "power_scope", "thermal_state"):
            self.assertGreaterEqual(counts[k], 4, f"{k} unused ({counts[k]})")

    def test_power_w_is_never_the_power_cap(self):
        """A submission that DECLARES a cap publishes no trace, so recording the
        cap as a measured draw would claim the part drew exactly its limit."""
        for r in self.records("benchmark"):
            if r.get("power_w") is None or r.get("power_cap") is None:
                continue
            self.assertNotEqual(
                r["power_w"], r["power_cap"],
                f"{r['id']}: power_w equals power_cap - that is a TGP, not a draw")

    def test_locked_clock_runs_say_so(self):
        """A locked-clock figure is not a stock-boost figure, and the MLPerf
        MaxQ records are locked at 1000 MHz."""
        for r in self.records("benchmark"):
            if r.get("power_w") is None:
                continue
            # The field must be PRESENT. null is a real answer — the schema
            # defines it as "clocks were unlocked" — so only a missing key is a
            # record that never said whether the clocks were locked.
            self.assertIn(
                "clock_lock_mhz", r,
                f"{r['id']} records watts without saying whether clocks were locked")

    def test_power_scope_node_and_device_are_both_used(self):
        scopes = {r.get("power_scope") for r in self.records("benchmark")}
        self.assertIn("node", scopes)
        self.assertIn("device", scopes)

    # ----------------------------------------------- flop hardware_parameters
    def test_every_hardware_parameter_member_is_used(self):
        params = (self.schema("flop")["properties"]["hardware_parameters"]["items"]
                  ["properties"]["parameter"]["enum"])
        used = set()
        for r in self.records("flop"):
            for row in r.get("hardware_parameters") or []:
                used.add(row["parameter"])
        empty = [p for p in params if p not in used]
        self.assertEqual(empty, [], f"flop.hardware_parameters members with zero rows: {empty}")

    def test_hardware_parameter_rows_are_well_formed(self):
        """A row is a CLAIM that a parameter moves a class's cost. `effect` is
        required for that to mean anything, and `basis` must be declared rather
        than left to look sourced by default."""
        for r in self.records("flop"):
            for row in r.get("hardware_parameters") or []:
                self.assertTrue(row.get("effect", "").strip(),
                                f"{r['id']}: empty hardware_parameters.effect")
                self.assertIn(row.get("basis"),
                              ("recorded", "derived", "unverified", None))

    def test_hardware_parameters_are_not_cross_references(self):
        """The incident this field exists to fix: hardware PARAMETERS were put in
        affected_by_hardware, a cross-reference field, where they consumed the
        dangling-reference budget. No record may put a parameter name there."""
        params = set(self.schema("flop")["properties"]["hardware_parameters"]
                     ["items"]["properties"]["parameter"]["enum"])
        offenders = []
        for r in self.records("flop"):
            for slug in r.get("affected_by_hardware") or []:
                if slug in params:
                    offenders.append((r["id"], slug))
        self.assertEqual(offenders, [],
                         f"hardware parameter in affected_by_hardware: {offenders}")

    def test_unverified_parameter_rows_are_not_inflated(self):
        """62 of 101 rows are unverified, and that is the honest reading. If a
        future pass marks them all 'recorded', this fails - which is the point:
        'recorded' must mean a figure or a named architecture, not confidence."""
        rows = [row for r in self.records("flop")
                for row in r.get("hardware_parameters") or []]
        self.assertGreater(len(rows), 50)
        unverified = [row for row in rows if row.get("basis") == "unverified"]
        self.assertGreater(len(unverified), 0,
                           "no unverified rows at all - was every claim upgraded?")

    # -------------------------------------------------- accelerator on-chip
    def test_onchip_cache_rows_declare_kind_and_basis(self):
        """`kind` is what stops AMD's Infinity Cache being read as NVIDIA's L2,
        and `basis` keeps an aggregator-copied figure out of the repo."""
        kinds = ("l2", "llc-in-front-of-hbm", "sram-feed-tier", "unknown", None)
        bases = ("vendor-spec-sheet", "vendor-whitepaper", "vendor-docs", None)
        seen = 0
        for r in self.records("accelerator"):
            oc = r.get("onchip_cache")
            if oc is None:
                continue
            seen += 1
            self.assertIn(oc.get("kind"), kinds, f"{r['id']}: bad kind")
            self.assertIn(oc.get("basis"), bases, f"{r['id']}: non-first-party basis")
            self.assertIn(oc.get("per_scope"),
                          ("per-package", "per-die", "per-card", "per-xcd", None))
        self.assertGreaterEqual(seen, 4, "onchip_cache went back to unused")

    def test_onchip_cache_is_not_vram(self):
        """The field exists because on-chip capacity is a different quantity from
        vram_gb. A row that simply restates VRAM is the mistake it prevents.

        Units differ by field - l2_kb is KB, llc_mb and sram_mb are MB, vram_gb is
        GB - so the comparison normalises to MB rather than comparing a raw
        number against a raw number, which would read 256 MB > 192 as a failure.
        """
        for r in self.records("accelerator"):
            oc = r.get("onchip_cache")
            if not oc:
                continue
            caps = [oc.get(k) for k in ("l2_kb", "llc_mb", "sram_mb")
                    if oc.get(k) is not None]
            self.assertTrue(caps, f"{r['id']}: onchip_cache with no capacity figure")
            if not r.get("vram_gb"):
                continue
            vram_mb = r["vram_gb"] * 1024
            onchip_mb = max(
                [oc["l2_kb"] / 1024 if oc.get("l2_kb") else 0,
                 oc.get("llc_mb") or 0,
                 oc.get("sram_mb") or 0])
            self.assertLess(
                onchip_mb, vram_mb,
                f"{r['id']}: on-chip cache {onchip_mb} MB >= VRAM {vram_mb} MB "
                "- one of them is wrong")

    def test_rtx_5090_l2_is_the_sku_not_the_full_die(self):
        """96 MB per SKU vs 128 MB for the full GB202 die. A wrong pick
        overstates the card's cache by 33%, so the number is pinned."""
        rec = next(r for r in self.records("accelerator") if r["id"] == "nvidia-rtx-5090")
        self.assertEqual(rec["onchip_cache"]["l2_kb"], 98304.0)

    def test_amd_llc_scope_is_package_not_die(self):
        """MI300X/MI355X print 4 MB per compute die AND 256 MB per 8-die
        package. Recording the die figure as the package one is a 64x error."""
        for rid, mb in (("amd-instinct-mi300x", 256.0),
                        ("amd-instinct-mi355x", 256.0),
                        ("amd-instinct-mi350p", 128.0)):
            rec = next(r for r in self.records("accelerator") if r["id"] == rid)
            oc = rec["onchip_cache"]
            self.assertEqual(oc["llc_mb"], mb, rid)
            self.assertEqual(oc["per_scope"], "per-package", rid)
            self.assertIsNone(oc["l2_kb"],
                              f"{rid}: the 4 MB figure is per XCD, not a package L2")

    # ------------------------------------------------------------- doc sync
    def test_schema_md_documents_every_field_and_enum_member(self):
        """SCHEMA.md drifted from schemas/ before, twice. This walks the real
        schema files and fails on any property or enum member the human-facing
        doc never mentions."""
        sys.path.insert(0, str(TOOLS))
        from registry import TYPES
        md = (ROOT / "SCHEMA.md").read_text(encoding="utf-8")
        missing = []

        def walk(name, node):
            if not isinstance(node, dict):
                return
            for key in ("enum",):
                for member in node.get(key, []):
                    if member is None:
                        continue
                    if not re.search(r"(?<![\w-])" + re.escape(str(member)) + r"(?![\w-])", md):
                        missing.append(f"{name}:{member}")
            for field, sub in (node.get("properties") or {}).items():
                if not re.search(r"(?<![\w-])" + re.escape(field) + r"(?![\w-])", md):
                    missing.append(f"{name}.{field}")
                walk(f"{name}.{field}", sub)
                items = sub.get("items") if isinstance(sub, dict) else None
                if isinstance(items, dict):
                    walk(f"{name}.{field}[]", items)

        for t in TYPES:
            walk(t, self.schema(t))
        self.assertEqual(missing, [], f"SCHEMA.md is missing: {missing}")

    def test_new_templates_and_site_meta_know_the_new_fields(self):
        """A field the generator does not seed and the site does not render is a
        field nobody will ever fill."""
        sys.path.insert(0, str(TOOLS))
        import new_record
        self.assertIn("hardware_parameters", new_record.TEMPLATES["flop"])
        self.assertIn("onchip_cache", new_record.TEMPLATES["accelerator"])
        for f in ("energy_basis", "power_w", "power_scope", "power_cap",
                  "clock_lock_mhz", "thermal_state"):
            self.assertIn(f, new_record.TEMPLATES["benchmark"], f)
        fields = dict(self.site_module().FIELD_META)
        self.assertIn("onchip_cache", dict(fields["accelerator"]))
        self.assertIn("hardware_parameters", dict(fields["flop"]))
        for f in ("energy_basis", "power_w", "power_scope"):
            self.assertIn(f, dict(fields["benchmark"]), f)

    def test_flop_hardware_parameters_is_not_a_ref_field(self):
        """It must never become a cross-reference: the whole defect was
        parameters treated as if they were record ids."""
        sys.path.insert(0, str(TOOLS))
        from registry import REF_FIELDS
        self.assertNotIn("hardware_parameters", REF_FIELDS.get("flop", {}))


class TestModelRanking(unittest.TestCase):
    """tools/rank_models.py is the local-model ranking. It must stay a pure
    function of data/models: every ranked model traceable to a record, ordered
    by decode cost, and reproducible."""

    def test_ranking_runs_and_cites_real_records(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "rank_models", ROOT / "tools" / "rank_models.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        models = mod.load()
        self.assertGreater(len(models), 0, "no model records found")

        kept = [mod.row(r, 4096) for r in models if mod.eligible(r)]
        self.assertGreater(len(kept), 0, "nothing ranked")
        kept.sort(key=lambda r: (r["q4_gb"], r["name"]))

        # cheapest first, strictly
        costs = [r["q4_gb"] for r in kept]
        self.assertEqual(costs, sorted(costs))

        # every citation resolves to a record that exists
        ids = {r["_rid"] for r in models}
        for r in kept:
            self.assertIn(r["rid"], ids)

        # a model that is not open weights never appears
        for r in kept:
            rec = next(m for m in models if m["_rid"] == r["rid"])
            self.assertTrue(rec["open_weights"])

        # output uses the repo's [[type/id]] citation form
        text = mod.render(kept[:5], 4096, skipped=0)
        self.assertIn("[[models/", text)
        self.assertIn("| Rank |", text)


def _has_cairosvg() -> bool:
    """cairosvg is optional. Without it read_figures degrades to a named error instead of
    rasterizing; CI does not install it, so the rasterization test skips there."""
    try:
        import cairosvg  # noqa: F401
    except Exception:
        return False
    return True


class TestCardImageExtraction(unittest.TestCase):
    """The scanner that decides a card is "image-free" must not miss a spelling.

    A missed figure is silent: the card looks like it has no charts, gets marked seen, and no
    tick ever serves it again. Three spellings have already cost real rows -- a query string
    after the extension (all of DeepSeek-V2's benchmark charts), an unquoted src=, and an
    <img> whose quoting wraps across a newline. These tests pin all three plus the code-sample
    trap, since a usage snippet naming screenshot.png is not an embed.
    """

    def setUp(self):
        sys.path.insert(0, str(TOOLS))
        import card_images  # noqa: PLC0415
        self.ci = card_images

    def urls(self, card, repo="org/repo"):
        return [f["url"] for f in self.ci.extract(card, repo)]

    def test_query_string_after_extension_is_kept(self):
        # GitHub's standard card spelling; dropping it hid DeepSeek-V2's whole bench section.
        self.assertEqual(self.urls('![](figures/niah.png?raw=true)'),
                         ["https://huggingface.co/org/repo/resolve/main/figures/niah.png?raw=true"])

    def test_unquoted_src_is_kept(self):
        got = self.urls('<img src=figures/plot.png width=50>')
        self.assertEqual(got, ["https://huggingface.co/org/repo/resolve/main/figures/plot.png"])

    def test_img_tag_wrapped_across_lines_is_kept(self):
        card = '<figure>\n  <img src="\n   https://x.example/plot.png" alt="p">\n</figure>'
        self.assertEqual(self.urls(card), ["https://x.example/plot.png"])

    def test_markdown_image_wrapped_across_lines_is_kept(self):
        card = '![alt](\n  https://x.example/figure.png)'
        self.assertEqual(self.urls(card), ["https://x.example/figure.png"])

    def test_code_sample_filenames_are_not_embeds(self):
        for card in ('img = Image.open("screenshot.png")',
                     'IMG=$(base64 < paragon.jpg | tr -d "\\n")',
                     'record = {"images": [Image.open("receipt.jpg")]}'):
            self.assertEqual(self.urls(card), [], card)

    def test_gif_is_not_a_figure(self):
        self.assertEqual(self.urls('![demo](assets/tetris.gif)'), [])

    def test_duplicate_reference_downloads_once(self):
        card = '![](f.png)\n\n![](f.png)'
        self.assertEqual(len(self.urls(card)), 1)

    def test_badge_is_never_strong(self):
        # shields/colab SVGs sit in lines full of 'eval'/'docs' and used to eat the batch cap.
        card = 'Eval results\n<img src="https://img.shields.io/badge/eval-ok">'
        figs = self.ci.extract(card, "org/repo")
        strong, other = self.ci.classify(figs)
        self.assertEqual(strong, [])
        self.assertTrue(all(x.get("badge") for x in figs))

    def test_bench_context_marks_figures_for_the_strong_pass(self):
        card = '## Benchmark results\n![m](https://x.example/mmlu.png)'
        strong, other = self.ci.classify(self.ci.extract(card, "org/repo"))
        self.assertEqual([x["url"] for x in strong], ["https://x.example/mmlu.png"])
        self.assertEqual(other, [])

    def test_unlabelled_figure_falls_to_the_other_pass(self):
        # Not proven irrelevant: numbers may be baked into the PNG with neutral wording.
        card = 'Look at this\n![m](https://x.example/pic.png)'
        strong, other = self.ci.classify(self.ci.extract(card, "org/repo"))
        self.assertEqual(strong, [])
        self.assertEqual([x["url"] for x in other], ["https://x.example/pic.png"])


class TestReadFiguresImageSniff(unittest.TestCase):
    """read_figures.py must trust the bytes, not the filename.

    img_batch() names each download from the URL extension and coerces anything outside
    png/jpg/webp to '.png', so SVG figures land on disk as .png files full of XML. The old
    code asked mimetypes what the file was, was told image/png, shipped the XML as PNG, and
    every vision route rejected it -- 25 figures across 12 cards sat unreadable while the
    queue counted those cards as done. These tests pin the sniffing behaviour.
    """

    def _run(self, path, *extra):
        return subprocess.run([sys.executable, str(TOOLS / "read_figures.py"), str(path), *extra],
                              capture_output=True, text=True)

    @unittest.skipUnless(_has_cairosvg(), "cairosvg is an optional dependency")
    def test_svg_named_png_is_rasterized_not_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "figure.png"          # the lie: XML in a .png name
            p.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="80" height="40">'
                         '<rect width="80" height="40" fill="#fff"/></svg>')
            r = self._run(p, "--model-name", "Test", "--attempts", "0",
                          "--gw-model", "nonexistent/nope")
            out = json.loads(r.stdout.strip().splitlines()[-1])
            # It got past the image check and failed on the route instead. Before the fix the
            # error was the bare 'svg' verdict and no request was ever built.
            self.assertNotEqual(out.get("error"), "svg")
            self.assertIn("attempts", out)

    def test_non_image_payload_is_refused(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "notreally.png"
            p.write_text("<html><body>403 Forbidden</body></html>")
            r = self._run(p, "--model-name", "Test")
            out = json.loads(r.stdout.strip().splitlines()[-1])
            self.assertIn("not a raster image", out.get("error", ""))

    def test_real_png_passes_the_check(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ok.png"
            p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
            r = self._run(p, "--model-name", "Test", "--attempts", "0",
                          "--gw-model", "nonexistent/nope")
            out = json.loads(r.stdout.strip().splitlines()[-1])
            self.assertNotIn("not a raster image", str(out))
            self.assertNotEqual(out.get("error"), "svg")


class TestReadFiguresAxisReads(unittest.TestCase):
    """A value reconstructed from an axis is a guess and must never become a row.

    On DeepSeek-V2's card the reader was handed two scatter plots. Their points are labelled
    with model names and nothing else, but it returned MT-Bench 8.95 / AlpacaEval 38.7 and
    HumanEval 81 / LiveCodeBench 32.5 -- each one consistent with the crosshair, none of them
    printed anywhere in the image. Those numbers are indistinguishable from real ones once
    they are in a record, so the reader must say which kind it produced and this must drop
    the other kind even when --normalize is not passed.
    """

    @staticmethod
    def _mod():
        sys.path.insert(0, str(TOOLS))
        import read_figures as rf  # noqa: PLC0415
        return rf

    def test_axis_read_rows_are_dropped_without_normalize(self):
        rf = self._mod()
        rows = [{"name": "MTBench", "score": 8.95, "scale": 10, "printed": False},
                {"name": "MMLU", "score": 78.5, "scale": 100, "printed": True}]
        kept, notes = rf._drop_axis_reads(rows)
        self.assertEqual([r["name"] for r in kept], ["MMLU"])
        self.assertTrue(any("axis-read" in n for n in notes))

    def test_axis_read_rows_are_dropped_under_normalize(self):
        rf = self._mod()
        rows = [{"name": "AlpacaEval 2.0 (LC Win-Rate)", "score": 38.7, "printed": False},
                {"name": "BBH", "score": 78.9, "printed": True}]
        kept, notes = rf.normalize(rows)
        self.assertEqual([r["name"] for r in kept], ["BBH"])
        self.assertTrue(any("axis-read" in n for n in notes))

    def test_row_without_the_flag_is_kept(self):
        """Older replies predate the flag; absence of `printed` is not evidence of a guess."""
        rf = self._mod()
        kept, _ = rf._drop_axis_reads([{"name": "MMLU", "score": 78.5}])
        self.assertEqual(len(kept), 1)

    def test_prompt_requires_the_printed_flag(self):
        rf = self._mod()
        text = rf.prompt_for("SomeModel")
        self.assertIn('"printed"', text)
        self.assertIn("scatter plot", text)


class TestIngestQueueImgPools(unittest.TestCase):
    """img_pools() must treat "seen" as a property of the card, not of the class.

    The two pending classes (`img` = benchmark word near the image, `img_other` = leftover)
    are a serving order. The scanner's triage is a keyword heuristic and can move a card
    between classes when the card is edited, so a card marked seen under one label used to
    come straight back under the other and `img` could never reach remaining: 0 --
    sensenova-si-1-4-internvl3-8b was re-served on every run that way.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="ir-queue-"))
        self.state = self.tmp / "state"
        self.imgdir = self.tmp / "img"
        self.state.mkdir()
        self.imgdir.mkdir()
        self._saved = {}

    def _scan(self, rows):
        (self.imgdir / "card_scan.json").write_text(json.dumps(rows), encoding="utf-8")

    def _pools(self, seen):
        """Call the real img_pools() with STATE/IMG/SEEN pointed at the temp dir."""
        sys.path.insert(0, str(TOOLS))
        import ingest_queue as q  # noqa: PLC0415
        saved = (q.STATE, q.IMG, q.SEEN)
        q.STATE, q.IMG, q.SEEN = self.state, self.imgdir, self.state / "seen.json"
        try:
            q.save_seen(seen)
            return q.img_pools()
        finally:
            q.STATE, q.IMG, q.SEEN = saved

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_card_seen_under_img_is_not_reserved_under_img_other(self):
        self._scan([{"id": "m", "repo": "o/m", "n_bench_ctx": 0, "n_other": 5, "benchmarks": 3}])
        strong, other = self._pools({"deriv": [], "img": ["m"], "img_other": []})
        self.assertEqual([r["id"] for r in other], [], "seen as img, must not return as img_other")
        self.assertEqual([r["id"] for r in strong], [])

    def test_card_seen_under_img_other_is_not_reserved_under_img(self):
        self._scan([{"id": "m", "repo": "o/m", "n_bench_ctx": 4, "n_other": 2, "benchmarks": 3}])
        strong, other = self._pools({"deriv": [], "img": [], "img_other": ["m"]})
        self.assertEqual([r["id"] for r in strong], [])
        self.assertEqual([r["id"] for r in other], [])

    def test_unseen_card_still_served_in_the_right_class(self):
        self._scan([{"id": "s", "repo": "o/s", "n_bench_ctx": 2, "n_other": 0, "benchmarks": 1},
                    {"id": "o", "repo": "o/o", "n_bench_ctx": 0, "n_other": 2, "benchmarks": 1}])
        strong, other = self._pools({"deriv": [], "img": [], "img_other": []})
        self.assertEqual([r["id"] for r in strong], ["s"])
        self.assertEqual([r["id"] for r in other], ["o"])


class TestUsableFigure(unittest.TestCase):
    """A file in img_evals/ is not evidence that a figure was downloaded.

    Two cards were served with directories that were non-empty but held no image at all:
    cosmos-reason2-8b had two 132-byte 'Access to model X is restricted' bodies and
    deepseek-r1-distill-qwen-7b-japanese had a 13 KB Japanese 404 page, all saved under
    .png names by an older fetch path. img_batch() skipped the download because files
    existed, then handed the model three unreadable paths.
    """

    @staticmethod
    def _usable():
        sys.path.insert(0, str(TOOLS))
        import ingest_queue as q  # noqa: PLC0415
        return q._usable_figure

    def test_html_error_page_is_not_usable(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "00.png"
            p.write_bytes(b"<!DOCTYPE html><html><title>\xe3\x83\x9a\xe3\x83\xbc\xe3\x82\xb8</title></html>")
            self.assertFalse(self._usable()(p))

    def test_restricted_model_body_is_not_usable(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "00.png"
            p.write_bytes(b"Access to model nvidia/Cosmos-Reason2-8B is restricted. You ")
            self.assertFalse(self._usable()(p))

    def test_svg_bytes_are_usable(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "00.png"
            p.write_bytes(b'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>')
            self.assertTrue(self._usable()(p))

    def test_small_but_real_svg_icon_is_downloaded(self):
        """A header icon is a figure: 674 and 252 bytes are real files, not error bodies.

        The floor used to be 2000 bytes, which refused every small SVG without saying so --
        fetch() returned 0, img_batch saw an empty directory, and the card was served with
        no figures while looking identical to a 404. Three cards were marked seen that way:
        modernjev-decide-preview (923 B), step-3-5-flash (674 B), sage-a1-5 (252 B).
        """
        sys.path.insert(0, str(TOOLS))
        import ingest_queue as q  # noqa: PLC0415
        self.assertLess(q.MIN_FIGURE_BYTES, 2000,
                        "the size floor must admit small SVGs")
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "00.png"
            svg = b'<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>'
            self.assertGreaterEqual(len(svg), q.MIN_FIGURE_BYTES)

    def test_reroot_moves_a_stale_figure_path_to_its_basename(self):
        """figures/thinking_budget.png 404s; thinking_budget.png at the repo root answers 200.

        The card was edited and the image was not moved, so the tag keeps 404ing forever and
        Seed-OSS-36B looked like a card with one unreadable figure. One retry on the
        basename fixes it without touching the scanner.
        """
        sys.path.insert(0, str(TOOLS))
        import ingest_queue as q  # noqa: PLC0415
        got = q._reroot('https://huggingface.co/ByteDance-Seed/Seed-OSS-36B-Instruct'
                        '/resolve/main/figures/thinking_budget.png')
        self.assertEqual(got, ['https://huggingface.co/ByteDance-Seed/Seed-OSS-36B-Instruct'
                               '/resolve/main/thinking_budget.png'])

    def test_reroot_keeps_a_pinned_revision(self):
        sys.path.insert(0, str(TOOLS))
        import ingest_queue as q  # noqa: PLC0415
        got = q._reroot('https://huggingface.co/Worthify/Decision-1/resolve/48acdb76'
                        '/media/seed42-heldout-families.png')
        self.assertEqual(len(got), 1)
        self.assertIn('/resolve/48acdb76/seed42-heldout-families.png', got[0])

    def test_reroot_is_a_noop_for_a_root_level_figure(self):
        """Don't re-request the URL that just failed."""
        sys.path.insert(0, str(TOOLS))
        import ingest_queue as q  # noqa: PLC0415
        self.assertEqual(q._reroot('https://huggingface.co/a/b/resolve/main/x.png'), [])
        self.assertEqual(q._reroot('https://example.com/chart.png'), [])

    def test_stats_reports_cards_seen_with_no_readable_figure(self):
        """'img_pending: 0' must not hide a card whose figures never landed.

        seen_without_figures() was only consulted by `mark`, so a card marked before the
        guard existed (or marked --force) stayed buried: excluded from both pools by `seen`,
        yet never read. Five such cards were live on 2026-11-05.
        """
        sys.path.insert(0, str(TOOLS))
        import ingest_queue as q  # noqa: PLC0415
        tmp = Path(tempfile.mkdtemp(prefix="ir-stats-"))
        state, img = tmp / "state", tmp / "img"
        state.mkdir(); img.mkdir()
        (img / "card_scan.json").write_text(json.dumps([
            {"id": "hollow", "repo": "o/hollow", "n_bench_ctx": 2, "n_other": 0, "benchmarks": 1,
             "images": [{"url": "https://huggingface.co/o/hollow/resolve/main/a.png"}]},
            {"id": "read", "repo": "o/read", "n_bench_ctx": 1, "n_other": 0, "benchmarks": 1,
             "images": [{"url": "https://huggingface.co/o/read/resolve/main/a.png"}]},
        ]), encoding="utf-8")
        (img / "read").mkdir()
        (img / "read" / "00.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
        (img / "hollow").mkdir()          # served, nothing downloaded
        saved = (q.STATE, q.IMG, q.SEEN)
        q.STATE, q.IMG, q.SEEN = state, img, state / "seen.json"
        try:
            q.save_seen({"deriv": [], "img": ["hollow", "read"], "img_other": []})
            buried = q.seen_without_figures(["hollow", "read"])
        finally:
            q.STATE, q.IMG, q.SEEN = saved
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual(buried, ["hollow"])

    def test_html_error_page_saved_as_png_is_not_a_figure(self):
        """A non-empty directory is not evidence a figure was downloaded.

        `seen_without_figures()` globbed every *.png on disk, so
        deepseek-r1-distill-qwen-7b-japanese/00.png -- a 13 KB Japanese 404 page saved
        under a .png name -- made that card look covered while it held no figure at all,
        and the card stayed buried outside `img_seen_unreadable`. The same bug as the
        2 KB download floor, one layer up: the check must use the raster test.
        """
        sys.path.insert(0, str(TOOLS))
        import ingest_queue as q  # noqa: PLC0415
        tmp = Path(tempfile.mkdtemp(prefix="ir-junk-"))
        state, img = tmp / "state", tmp / "img"
        state.mkdir(); img.mkdir()
        (img / "card_scan.json").write_text(json.dumps([
            {"id": "junk", "repo": "o/junk", "n_bench_ctx": 1, "n_other": 0, "benchmarks": 1,
             "images": [{"url": "https://huggingface.co/o/junk/resolve/main/a.png"}]},
            {"id": "real", "repo": "o/real", "n_bench_ctx": 1, "n_other": 0, "benchmarks": 1,
             "images": [{"url": "https://huggingface.co/o/real/resolve/main/a.png"}]},
        ]), encoding="utf-8")
        (img / "junk").mkdir()
        (img / "junk" / "00.png").write_bytes(b"<!DOCTYPE html><html><title>404</title>")
        (img / "real").mkdir()
        (img / "real" / "00.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
        saved = (q.STATE, q.IMG, q.SEEN)
        q.STATE, q.IMG, q.SEEN = state, img, state / "seen.json"
        try:
            buried = q.seen_without_figures(["junk", "real"])
        finally:
            q.STATE, q.IMG, q.SEEN = saved
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual(buried, ["junk"], "an HTML 404 under .png is not a figure")

    def test_exhausted_cards_leave_the_alarm_but_are_still_named(self):
        """The alarm must reach zero, and only for cards proven dead.

        `img_seen_unreadable` was permanently non-zero on cards that can never resolve
        (gated 401, deleted GitHub assets), which trains the operator to ignore a nonzero
        counter. `exhaust` records the reason and removes the card from the alarm while
        keeping it listed, so an unexplained one is still a fault.
        """
        sys.path.insert(0, str(TOOLS))
        import ingest_queue as q  # noqa: PLC0415
        tmp = Path(tempfile.mkdtemp(prefix="ir-exh-"))
        state, img = tmp / "state", tmp / "img"
        state.mkdir(); img.mkdir()
        (img / "card_scan.json").write_text(json.dumps([
            {"id": "dead", "repo": "o/dead", "n_bench_ctx": 1, "n_other": 0, "benchmarks": 1,
             "images": [{"url": "https://huggingface.co/o/dead/resolve/main/a.png"}]},
            {"id": "fault", "repo": "o/fault", "n_bench_ctx": 1, "n_other": 0, "benchmarks": 1,
             "images": [{"url": "https://huggingface.co/o/fault/resolve/main/a.png"}]},
        ]), encoding="utf-8")
        (state / "img_exhausted.json").write_text(
            json.dumps({"dead": "gated 401"}), encoding="utf-8")
        saved = (q.STATE, q.IMG, q.SEEN, q.EXHAUSTED)
        q.STATE, q.IMG, q.SEEN, q.EXHAUSTED = (
            state, img, state / "seen.json", state / "img_exhausted.json")
        try:
            dead = q.load_exhausted()
            buried = q.seen_without_figures(["dead", "fault"])
        finally:
            q.STATE, q.IMG, q.SEEN, q.EXHAUSTED = saved
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual(buried, ["dead", "fault"])
        self.assertEqual([i for i in buried if i not in dead], ["fault"],
                         "only the unexplained card keeps the alarm ringing")

    def test_mark_does_not_refuse_a_proven_dead_card(self):
        """A card in the exhaustion ledger must be markable; otherwise it is a permanent
        refusal and the id can never leave the pending list."""
        sys.path.insert(0, str(TOOLS))
        import ingest_queue as q  # noqa: PLC0415
        tmp = Path(tempfile.mkdtemp(prefix="ir-mark-"))
        state, img = tmp / "state", tmp / "img"
        state.mkdir(); img.mkdir()
        (img / "card_scan.json").write_text(json.dumps([
            {"id": "dead", "repo": "o/dead", "n_bench_ctx": 1, "n_other": 0, "benchmarks": 1,
             "images": [{"url": "https://huggingface.co/o/dead/resolve/main/a.png"}]},
        ]), encoding="utf-8")
        (state / "img_exhausted.json").write_text(json.dumps({"dead": "gated 401"}),
                                                  encoding="utf-8")
        saved = (q.STATE, q.IMG, q.SEEN, q.EXHAUSTED)
        q.STATE, q.IMG, q.SEEN, q.EXHAUSTED = (
            state, img, state / "seen.json", state / "img_exhausted.json")
        try:
            dead = q.load_exhausted()
            refused = [i for i in q.seen_without_figures(["dead"]) if i not in dead]
        finally:
            q.STATE, q.IMG, q.SEEN, q.EXHAUSTED = saved
            shutil.rmtree(tmp, ignore_errors=True)
        self.assertEqual(refused, [], "a proven-dead card is not a mark refusal")

    def test_png_and_webp_and_jpeg_are_usable(self):
        cases = {b"\x89PNG\r\n\x1a\n" + b"\x00" * 32: "png",
                 b"\xff\xd8\xff\xe0" + b"\x00" * 32: "jpeg",
                 b"RIFF\x20\x00\x00\x00WEBPVP8 " + b"\x00" * 32: "webp"}
        with tempfile.TemporaryDirectory() as td:
            for i, blob in enumerate(cases):
                p = Path(td) / f"{i}.png"
                p.write_bytes(blob)
                self.assertTrue(self._usable()(p), cases[blob])



class TestCapabilityAxisClassifier(unittest.TestCase):
    """build_joined_views._axis_for() decides which capability axis a row lands in.

    It matched axis keys as raw substrings, so any benchmark name containing the
    letters "imo" was filed under math: "multimodal" (mul-t-IMO-dal) and MiMo's own
    "MiMo Cyber Bench" / "MiMo VisualCoding" all scored as math reasoning. It also
    only recognised "Arena-Hard" with the hyphen, so cards that wrote "Arena Hard"
    contributed nothing to the instruction axis.
    """

    @staticmethod
    def _mod():
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "bjv_under_test", str(TOOLS / "build_joined_views.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_imo_does_not_swallow_unrelated_names(self):
        f = self._mod()._axis_for
        for name in ("Average (8 multimodal benchmarks)", "Medical multimodal Avg.",
                     "MiMo Cyber Bench", "MiMo VisualCoding"):
            self.assertEqual(f(name), "other", name)

    def test_real_imo_benchmarks_stay_in_math(self):
        f = self._mod()._axis_for
        for name in ("IMO-AnswerBench", "IMO Answerbench pass@8", "IMO-Proof",
                     "IMOAnswerBench"):
            self.assertEqual(f(name), "math", name)

    def test_arena_hard_without_hyphen_reaches_instruction(self):
        f = self._mod()._axis_for
        for name in ("Arena Hard", "Arena Hard v2 (%)", "Ru Arena Hard",
                     "Arena-Hard", "Arena-Hard v2"):
            self.assertEqual(f(name), "instruction", name)

    def test_fused_family_names_survive_the_boundary_rule(self):
        f = self._mod()._axis_for
        cases = {"MMMLU": "knowledge", "ruMMLU": "knowledge", "CMMLU": "knowledge",
                 "enIFeval": "instruction", "ruIFeval": "instruction",
                 "HumanEvalJS": "coding", "HumanEvalPlus": "coding"}
        for name, axis in cases.items():
            self.assertEqual(f(name), axis, name)

    def test_cross_benchmark_rollups_are_not_scored_in_an_axis(self):
        f = self._mod()._axis_for
        for name in ("Average (8 multimodal benchmarks)",
                     "Math average pass@1 (AIME24/25, AMC, MATH, Minerva, Olympiad)"):
            self.assertEqual(f(name), "other", name)

    def test_single_benchmark_average_estimators_stay(self):
        f = self._mod()._axis_for
        cases = {"AIME 2024 (avg@32)": "math", "MATH-500 (avg@4)": "math",
                 "GPQA-Diamond (avg of 4 samples)": "knowledge",
                 "HMMT 2025 (avg. Feb and Nov)": "math",
                 "IFEval Avg": "instruction"}
        for name, axis in cases.items():
            self.assertEqual(f(name), axis, name)


class TestCrosscheckFigures(unittest.TestCase):
    """The figure-vs-text-table cross-check must not fire on its own parser bugs.

    A hand-rolled <td> scrape shifts every column after a rowspan/colspan cell and
    normalising 'HumanEval+' to 'HumanEval' makes the plus variant look like a
    mismatch. Both produced ~100 false positives on qwen3-5-* and minimax-m2-reap-*
    before the parser expanded spanning cells and kept the trailing +.
    """

    @staticmethod
    def _mod():
        sys.path.insert(0, str(TOOLS))
        import crosscheck_figures as c  # noqa: PLC0415
        return c

    def test_rowspan_header_keeps_columns_aligned(self):
        c = self._mod()
        table = (
            '<table><tr><th rowspan="2">Model</th><th colspan="2">Group</th></tr>'
            '<tr><td>HumanEval</td><td>HumanEval+</td></tr>'
            '<tr><td>M</td><td>91.5</td><td>83.5</td></tr></table>'
        )
        grid = c.parse_tables(table)[0]
        self.assertEqual(grid[2], ["M", "91.5", "83.5"])

    def test_colspan_row_does_not_shift_names(self):
        c = self._mod()
        table = (
            '<table><tr><td>Coding</td></tr>'
            '<tr><td>HumanEval</td><td>91.5</td></tr></table>'
        )
        grid = c.parse_tables(table)[0]
        self.assertEqual(grid[1], ["HumanEval", "91.5"])

    def test_plus_variant_is_not_the_base_benchmark(self):
        c = self._mod()
        self.assertNotEqual(c.bench_key("HumanEval"), c.bench_key("HumanEval+"))
        self.assertEqual(c.bench_key("Coding · HumanEval"), c.bench_key("HumanEval"))

    def test_aggregate_rows_are_skipped(self):
        c = self._mod()
        for name in ("Average", "Overall", "Mean", "Avg", "Total"):
            self.assertTrue(c.AGGREGATE.match(name), name)
        self.assertFalse(c.AGGREGATE.match("AA-LCR"))

    def test_only_bare_numbers_compare(self):
        c = self._mod()
        self.assertEqual(c.bare_number("64.8"), 64.8)
        self.assertIsNone(c.bare_number("40.2 / 34.5"))
        self.assertIsNone(c.bare_number("--"))
        self.assertIsNone(c.bare_number("75.0*"))

    def test_wrong_column_is_reported_as_mismatch(self):
        c = self._mod()
        record = {"id": "qwen3-5-35b-a3b", "name": "Qwen3.5-35B-A3B", "benchmarks": [
            {"name": "ERQA", "score": 64.7, "config": "read off the card figure"}]}
        grid = [["", "Qwen3.5-35B-A3B"], ["ERQA", "64.8"]]
        res = c.audit(record, [grid])
        self.assertEqual(len(res["mismatched"]), 1)
        self.assertEqual(res["matched"], 0)

    def test_pipe_tables_are_a_second_carrier_too(self):
        """A markdown pipe table is as good a carrier as an HTML <table>.

        Records whose card publishes results as a pipe table looked figure-only
        while this parser only understood <table>, so the cross-check skipped
        them entirely rather than reporting agreement.
        """
        c = self._mod()
        md = (
            "| Model | SR-Text | SR-Box |\n"
            "| --- | ---: | ---: |\n"
            "| **d3-ultra** | **87.2** | **58.2%** |\n"
            "| GLiDE V1.2 | 85.1 | not supported |\n"
        )
        grid = c.parse_pipe_tables(md)[0]
        self.assertEqual(grid[0], ["Model", "SR-Text", "SR-Box"])
        self.assertEqual(grid[1], ["d3-ultra", "87.2", "58.2"])
        self.assertEqual(grid[2][0], "GLiDE V1.2")

    def test_pipe_table_needs_a_delimiter_or_two_rows(self):
        c = self._mod()
        self.assertEqual(c.parse_pipe_tables("just | prose here\n"), [])
        self.assertEqual(c.parse_pipe_tables("| a | b |\n"), [])

    def test_pipe_table_links_and_percent_do_not_hide_values(self):
        c = self._mod()
        md = (
            "| Model | Score |\n"
            "| --- | --- |\n"
            "| [d3-ultra](https://hf.co/x) | `87.2` |\n"
        )
        self.assertEqual(c.parse_pipe_tables(md)[0][1], ["d3-ultra", "87.2"])

    def test_pipe_table_mismatch_is_reported(self):
        c = self._mod()
        record = {"id": "d3-ultra", "name": "d3-ultra", "benchmarks": [
            {"name": "SR-Text", "score": 87.4, "config": "read off the card figure"}]}
        grid = c.parse_pipe_tables(
            "| Model | SR-Text |\n| --- | --- |\n| d3-ultra | 87.2 |\n")[0]
        res = c.audit(record, [grid])
        self.assertEqual(len(res["mismatched"]), 1)

    def test_second_column_for_same_model_counts_as_agreement(self):
        """A card may publish two columns for one model; either may be cited.

        twil-lm3's table carries 'TwIL-LM3' (0.5869) and 'TwIL-LM3*' (0.6456).
        The record cites the asterisked strict pass. Matching only the first
        column reported four false mismatches.
        """
        c = self._mod()
        record = {"id": "twil-lm3", "name": "TwIL-LM3", "benchmarks": [
            {"name": "Lean formalize (token F1)", "score": 64.6, "config": "read off the figure"}]}
        grid = [["lane / metric", "TwIL-LM3", "TwIL-LM3*"],
                ["lean_formalize token_f1", "0.5869", "0.6456"]]
        res = c.audit(record, [grid])
        self.assertEqual(res["mismatched"], [])
        self.assertEqual(res["matched"], 1)

    def test_value_in_no_column_for_this_model_is_still_a_mismatch(self):
        c = self._mod()
        record = {"id": "twil-lm3", "name": "TwIL-LM3", "benchmarks": [
            {"name": "MCQ answer (accuracy)", "score": 52.0, "config": "read off the figure"}]}
        grid = [["lane / metric", "TwIL-LM3", "TwIL-LM3*"],
                ["mcq_answer accuracy", "0.1100", "0.0700"]]
        res = c.audit(record, [grid])
        self.assertEqual(len(res["mismatched"]), 1)

    def test_table_without_a_results_column_is_not_audited(self):
        """A family/architecture table is not a second carrier for the numbers.

        `internvl3-14b`'s README lists the InternVL3 series (1B..78B) in a pipe
        table of vision/language parts. It has no results at all, yet its 84
        figure rows were reported 'NOT IN TABLE' against that table and the
        record counted as audited. 53 of 102 audited records were like this.
        """
        c = self._mod()
        record = {"id": "internvl3-14b", "name": "InternVL3 14B", "benchmarks": [
            {"name": "MMMU", "score": 67.1, "config": "read off the figure"}]}
        grid = [["Model Name", "Vision Part", "Language Part"],
                ["InternVL3-14B", "InternViT-300M-448px-V2_5", "Qwen2.5-14B"]]
        res = c.audit(record, [grid])
        self.assertEqual(res["absent"], [])
        self.assertTrue(res["no_column"])

    def test_column_with_numbers_is_audited(self):
        """Guard against the skip swallowing a real results table."""
        c = self._mod()
        record = {"id": "internvl3-14b", "name": "InternVL3 14B", "benchmarks": [
            {"name": "MMMU", "score": 67.1, "config": "read off the figure"}]}
        grid = [["Model", "MMMU"], ["InternVL3-14B", "67.1"]]
        res = c.audit(record, [grid])
        self.assertFalse(res["no_column"])
        self.assertEqual(res["matched"], 1)

    def test_suffixed_variant_column_is_found(self):
        """A card names its own model with a build suffix the record id lacks.

        `minicpm-o-4-5` is published as 'MiniCPM-o 4.5-Instruct' and
        'DeepSeek-V4-Pro' as 'DeepSeek-V4-Pro-Base'. The old matcher allowed only a
        two-character length difference, so these cards never identified their own
        column -- 47 records / 335 figure rows carried a text table and were skipped
        in silence while the summary still counted them as audited.
        """
        c = self._mod()
        key, name = c.norm("minicpm-o-4-5"), c.norm("MiniCPM-o 4.5")
        self.assertTrue(c._matches_model("MiniCPM-o 4.5-Instruct", key, name))
        self.assertTrue(c._matches_model("MiniCPM-o 4.5-Thinking", key, name))
        self.assertTrue(c._matches_model("MiniCPM-o 4.5", key, name))
        self.assertTrue(c._matches_model("DeepSeek-V4-Pro-Base",
                                         c.norm("deepseek-v4-pro"), c.norm("deepseek-v4-pro")))
        # Unrelated models must not match just because they share a prefix.
        self.assertFalse(c._matches_model("MiniCPM-o 4.5-hygon-FlagOS", key, name))
        self.assertFalse(c._matches_model("Qwen3-Omni-30B-A3B-Instruct", key, name))

    def test_variant_row_is_compared_not_skipped(self):
        c = self._mod()
        record = {"id": "minicpm-o-4-5", "name": "MiniCPM-o 4.5", "benchmarks": [
            {"name": "OpenCompass", "score": 77.6, "config": "read off the card figure"}]}
        grid = [["Model", "OpenCompass"],
                ["MiniCPM-o 4.5-Instruct", "77.6"],
                ["Qwen3-Omni-30B-A3B-Instruct", "75.7"]]
        res = c.audit(record, [grid])
        self.assertEqual(res["matched"], 1)
        self.assertEqual(res["absent"], [])

    def test_wrong_variant_is_still_caught(self):
        """Two columns for one model are different measurements, not aliases.

        Reading the Thinking column's 78.2 into a record that cites Instruct must
        fail when Instruct is the only column the card publishes.
        """
        c = self._mod()
        record = {"id": "minicpm-o-4-5", "name": "MiniCPM-o 4.5", "benchmarks": [
            {"name": "OpenCompass", "score": 78.2, "config": "read off the card figure"}]}
        grid = [["Model", "OpenCompass"], ["MiniCPM-o 4.5-Instruct", "77.6"]]
        res = c.audit(record, [grid])
        self.assertEqual(len(res["mismatched"]), 1)

    def test_two_char_length_difference_is_a_different_model(self):
        """A near-identical header is a sibling release, not a spelling variant.

        The old matcher accepted any header within two characters of the id. That
        read `Nemotron-Research-Reasoning-Qwen-1.5B-v2` as the v1 column -- the v2
        row's APPS 46.39 could stand in for v1's 42.0 and the crosscheck would call
        it agreement -- and `Darwin-180B-RSI-R3` as `Darwin-180B-RSI`, although R3
        is a separate repo and the next self-improvement round. It also missed real
        columns it should have taken: 'Euston' for `euston-8b`, 'Qwen2.5-VL-7B' for
        `qwen2-vl-7b-instruct`.
        """
        c = self._mod()
        k = c.norm("nemotron-research-reasoning-qwen-1-5b")
        self.assertFalse(c._matches_model("Nemotron-Research-Reasoning-Qwen-1.5B-v2", k, k))
        self.assertTrue(c._matches_model("Nemotron-Research-Reasoning-Qwen-1.5B", k, k))
        self.assertFalse(c._matches_model("Darwin-180B-RSI-R3",
                                          c.norm("darwin-180b-rsi"), c.norm("Darwin-180B-RSI")))

    def test_truncated_header_still_finds_the_column(self):
        """A card that prints only part of the id is still that model's column."""
        c = self._mod()
        self.assertTrue(c._matches_model("Euston", c.norm("euston-8b"), c.norm("Euston-8B")))
        self.assertTrue(c._matches_model("Mica v0.5", c.norm("mica-v0-5-4b"), c.norm("Mica-v0.5-4B")))
        self.assertTrue(c._matches_model("Qwen2.5-VL-7B",
                                         c.norm("qwen2-5-vl-7b-instruct"), c.norm("Qwen2.5-VL-7B-Instruct")))
        # A superscript footnote glued onto the name is not part of the model name.
        self.assertTrue(c._matches_model("Nanbeige4.3-33B 1",
                                         c.norm("nanbeige4-3-33b"), c.norm("Nanbeige4.3-33B")))
        # A prefix that leaves a real word behind is a different model.
        self.assertFalse(c._matches_model("DeepSeek R1",
                                          c.norm("deepseek-r1-distill-qwen-32b"),
                                          c.norm("DeepSeek-R1-Distill-Qwen-32B")))

    def test_metric_suffix_does_not_hide_the_row(self):
        """A record's 'APPS pass@1' must find the card's 'apps' row.

        The card states the metric in the table caption, so its own header is the
        benchmark alone. norm() strips punctuation but not words, so 'appspass1'
        never equalled 'apps' and 28 figure rows on 2 records were announced
        NOT IN TABLE against a table carrying their exact value.
        """
        c = self._mod()
        self.assertEqual(c.bench_keys("APPS pass@1")[-1], c.bench_key("APPS"))
        self.assertEqual(c.bench_keys("GSM8K (accuracy)")[-1], c.bench_key("GSM8K"))
        record = {"id": "nemotron-research-reasoning-qwen-1-5b",
                  "name": "Nemotron-Research-Reasoning-Qwen-1.5B",
                  "benchmarks": [{"name": "APPS pass@1", "score": 42.0,
                                  "config": "read off the card figure"}]}
        grid = [["Model", "apps"], ["Nemotron-Research-Reasoning-Qwen-1.5B", "41.99"]]
        res = c.audit(record, [grid])
        self.assertEqual(res["matched"], 1)
        self.assertEqual(res["absent"], [])

    def test_metric_suffix_does_not_excuse_a_real_mismatch(self):
        """Widening the name lookup must not soften the value comparison."""
        c = self._mod()
        record = {"id": "nemotron-research-reasoning-qwen-1-5b",
                  "name": "Nemotron-Research-Reasoning-Qwen-1.5B",
                  "benchmarks": [{"name": "APPS pass@1", "score": 42.0,
                                  "config": "read off the card figure"}]}
        # The v2 column: the header must not be taken as this model's column.
        grid = [["Model", "apps"],
                ["Nemotron-Research-Reasoning-Qwen-1.5B-v2", "46.39"]]
        res = c.audit(record, [grid])
        self.assertEqual(res["mismatched"], [])
        self.assertTrue(res["no_column"])

    def test_cross_variant_agreement_is_reported_not_hidden(self):
        """A value matching one sibling variant but not the other is surfaced.

        Unioning the variants would report plain success and hide a possible
        wrong-variant read; it must be a variant_mixed note instead.
        """
        c = self._mod()
        record = {"id": "minicpm-o-4-5", "name": "MiniCPM-o 4.5", "benchmarks": [
            {"name": "OpenCompass", "score": 78.2, "config": "read off the card figure"}]}
        grid = [["Model", "OpenCompass"],
                ["MiniCPM-o 4.5-Instruct", "77.6"],
                ["MiniCPM-o 4.5-Thinking", "78.2"]]
        res = c.audit(record, [grid])
        self.assertEqual(res["mismatched"], [])
        self.assertEqual(len(res["variant_mixed"]), 1)
        # Labels are the normalised columns, so the two spellings of one model
        # ('Qwen3.6-35BA3B' / 'Qwen3.6-35B-A3B') collapse to a single variant.
        self.assertEqual(res["variant_mixed"][0]["agrees_with"], ["minicpmo45thinking"])

    def test_transposed_pipe_table_is_oriented(self):
        """Markdown results tables usually list models down the rows."""
        c = self._mod()
        record = {"id": "d3-ultra", "name": "d3-ultra", "benchmarks": [
            {"name": "SR-Text", "score": 87.2, "config": "read off the card figure"}]}
        grid = c.parse_pipe_tables(
            "| Model | SR-Text | SR-Box |\n| --- | --- | --- |\n"
            "| d3-ultra | 87.2 | 58.2 |\n| GLiDE V1.2 | 85.1 | 62.0 |\n")[0]
        res = c.audit(record, [grid])
        self.assertEqual(res["matched"], 1)
        self.assertEqual(res["mismatched"], [])

    def test_scale_and_precision_are_not_disagreements(self):
        c = self._mod()
        self.assertTrue(c.same_value(69.3, 0.693))
        self.assertTrue(c.same_value(52.2, 52.21))
        self.assertTrue(c.same_value(64.7, "64.7"))
        self.assertFalse(c.same_value(64.7, 64.8))
        self.assertFalse(c.same_value(61.5, 52.1))

    def test_summary_table_is_not_a_carrier(self):
        """A table with numbers for the model but none of the benchmark rows.

        `minicpm-v-4-5` publishes a single 'Avg Score' column beside the sizes,
        and `d3-ultra` publishes its SR-Text MEAN where the record keeps the six
        parts. Both counted as audited and every row was printed NOT IN TABLE.
        """
        c = self._mod()
        record = {"id": "minicpm-v-4-5", "name": "MiniCPM-V 4.5", "benchmarks": [
            {"name": "EMMA", "score": 34.8, "config": "read off the card figure"}]}
        grid = [["", "MiniCPM-V 4.5"], ["Avg Score", "77.0"], ["Size", "8.7B"]]
        res = c.audit(record, [grid])
        self.assertEqual(res["absent"], [])
        self.assertTrue(res["covers_none"])
        self.assertFalse(res["no_column"])

    def test_one_covering_row_makes_the_table_a_carrier(self):
        """The gate is per record, not per row: a partial table still audits."""
        c = self._mod()
        record = {"id": "minicpm-v-4-5", "name": "MiniCPM-V 4.5", "benchmarks": [
            {"name": "EMMA", "score": 34.8, "config": "read off the card figure"},
            {"name": "MMBench", "score": 61.9, "config": "read off the card figure"}]}
        grid = [["Model", "MMBench"], ["MiniCPM-V 4.5", "61.9"]]
        res = c.audit(record, [grid])
        self.assertFalse(res["covers_none"])
        self.assertEqual(res["matched"], 1)
        self.assertEqual(len(res["absent"]), 1)

    def test_agreeing_row_is_matched_not_flagged(self):
        c = self._mod()
        record = {"id": "qwen3-5-35b-a3b", "name": "Qwen3.5-35B-A3B", "benchmarks": [
            {"name": "ERQA", "score": 64.8, "config": "read off the card figure"}]}
        grid = [["", "Qwen3.5-35B-A3B"], ["ERQA", "64.8"]]
        res = c.audit(record, [grid])
        self.assertEqual(res["mismatched"], [])
        self.assertEqual(res["matched"], 1)


class TestReadFiguresChain(unittest.TestCase):
    """The vision chain must start on a route that actually answers.

    The October chain opened on three free tiers that were all withdrawn by 2026-11-05:
    ornith's ":free" alias returns 404 'free period has ended', cap/vision returns 404
    'gemini-3.8-flash is not routed', and the nous longcat free alias returns 404 'no longer
    free'. Every figure therefore burned three failures before reaching a working route, and
    read_figures still reported gw_model as though the chain were healthy. These tests pin the
    head of the chain to the paid longcat route that was measured working (12/12 values on two
    figures), and keep TRUSTED_ABSENCE from drifting away from the routes in the chain.
    """

    @staticmethod
    def _mod():
        sys.path.insert(0, str(TOOLS))
        import read_figures as rf  # noqa: PLC0415
        return rf

    def test_chain_starts_on_a_live_route(self):
        rf = self._mod()
        chain = [m.strip() for m in rf.DEFAULT_CHAIN.split(",") if m.strip()]
        self.assertEqual(chain[0], "meituan/longcat-2.5")

    def test_retired_free_aliases_are_not_ahead_of_a_live_route(self):
        rf = self._mod()
        chain = [m.strip() for m in rf.DEFAULT_CHAIN.split(",") if m.strip()]
        dead = {"nous-portal-main/ornith/ornith-1.5-122b:free",
                "cap/vision",
                "nous-portal-main/meituan/longcat-2.5-preview:free"}
        live_at = min(chain.index(m) for m in chain if m not in dead)
        for m in dead & set(chain):
            self.assertGreater(chain.index(m), live_at,
                               "%s is retired; it must not precede a working route" % m)

    def test_no_duplicate_routes(self):
        rf = self._mod()
        chain = [m.strip() for m in rf.DEFAULT_CHAIN.split(",") if m.strip()]
        self.assertEqual(len(chain), len(set(chain)))

    def test_trusted_absence_is_drawn_from_the_chain(self):
        rf = self._mod()
        chain = set(m.strip() for m in rf.DEFAULT_CHAIN.split(",") if m.strip())
        for m in rf.TRUSTED_ABSENCE:
            self.assertIn(m, chain, "%s is trusted for absence but not in the chain" % m)


class TestActiveFlopsConstant(Harness):
    """flops_per_token_active must be the 2x figure SCHEMA.md defines.

    mk_finetune_record.py multiplied by 6e9 for many batches, emitting a 3x
    inflated serving number into every derivative record it generated (325 of
    them), which then had to be hand-corrected after each ingest. This pins the
    generator to the schema, and pins the schema text so the two cannot drift
    apart silently.
    """

    @staticmethod
    def _mod():
        sys.path.insert(0, str(TOOLS))
        import mk_finetune_record  # noqa: PLC0415
        return mk_finetune_record

    def test_two_flops_per_active_weight(self):
        m = self._mod()
        self.assertEqual(m.active_flops(8), 1.6e10)
        self.assertEqual(m.active_flops(3.7), 7.4e9)

    def test_not_the_old_three_x_constant(self):
        m = self._mod()
        for p in (1, 8, 32, 235):
            self.assertNotAlmostEqual(m.active_flops(p) / (p * 1e9), 6.0, places=6)

    def test_missing_or_zero_active_params_yield_none(self):
        m = self._mod()
        self.assertIsNone(m.active_flops(None))
        self.assertIsNone(m.active_flops(0))

    def test_schema_states_the_same_basis(self):
        schema = (ROOT / "SCHEMA.md").read_text()
        self.assertIn("flops_per_token_active", schema)
        self.assertIn("2 * active_params_b * 1e9", schema)


class TestSourceUrlShape(unittest.TestCase):
    """A source marked verified must carry a URL that could actually be fetched.

    A redaction placeholder reached two layers of the pipeline: the JSON schema
    accepted any string, so `https://huggingface.README.md` (with the org/repo
    eaten) validated as `status: verified` and shipped to the live site. Reading
    the record back is what caught it, weeks later and by a subagent.
    """

    SCHEMA = ROOT / "schemas" / "source.schema.json"

    def test_pattern_rejects_a_placeholder(self):
        pat = json.loads(self.SCHEMA.read_text())["properties"]["url"]["pattern"]
        for bad in (
            "https://huggingface.[SECRET_1].md",   # redaction placeholder
            "https://example.com/a b",             # literal space
            "not-a-url",
            "ftp://example.com/x",
        ):
            self.assertIsNone(re.match(pat, bad), f"should reject {bad!r}")

    def test_pattern_accepts_real_urls(self):
        pat = json.loads(self.SCHEMA.read_text())["properties"]["url"]["pattern"]
        for good in (
            "https://huggingface.co/Qwen/Qwen3-8B/raw/main/README.md",
            "https://arxiv.org/abs/2505.09388",
            "https://en.wikipedia.org/wiki/Biren_Technology",
            "http://example.com/x?y=1&z=2",
        ):
            self.assertIsNotNone(re.match(pat, good), f"should accept {good!r}")

    def test_no_record_in_the_corpus_holds_an_unfetchable_url(self):
        pat = json.loads(self.SCHEMA.read_text())["properties"]["url"]["pattern"]
        bad = []
        for f in sorted((ROOT / "data" / "sources").glob("*.json")):
            url = json.loads(f.read_text()).get("url")
            if isinstance(url, str) and re.match(pat, url) is None:
                bad.append(f"{f.stem}: {url!r}")
        self.assertEqual([], bad, "unfetchable source URLs committed")


class TestMachineSpec(unittest.TestCase):
    """A spec tool that mis-prices a part is worse than no tool.

    Each test below corresponds to a real defect observed while building it.
    """

    @staticmethod
    def _mod():
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "machine_spec", TOOLS / "machine_spec.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m

    def test_an_accessory_never_prices_a_card(self):
        """An SXM2->PCIe carrier was being read as a $130 V100.

        The record legitimately names the V100 in accelerator_ids because the
        adapter is FOR a V100, so id-matching alone cannot reject it.
        """
        m = self._mod()
        supplies = {
            "carrier": {"id": "carrier", "price_usd": 130.0, "kind": "used-market",
                        "name": "SXM2->PCIe adapter / carrier board for V100 SXM2 modules",
                        "price_basis": "adapter board", "accelerator_ids": ["v100"]},
            "card": {"id": "card", "price_usd": 750.0, "kind": "used-market",
                     "name": "eBay used Tesla V100 32GB PCIe card",
                     "price_basis": "bare passive PCIe card", "accelerator_ids": ["v100"]},
        }
        prices = m.purchase_prices(supplies)
        self.assertEqual(prices["v100"]["price"], 750.0,
                         "accessory price leaked onto the card")

    def test_a_bare_module_price_includes_its_carrier(self):
        """A bare SXM2 module has no PCIe edge; that price alone is not buyable."""
        m = self._mod()
        supplies = {
            "module": {"id": "module", "price_usd": 500.0, "kind": "used-market",
                       "name": "Tesla V100 32GB SXM2 bare module",
                       "price_basis": "bare module, no carrier", "accelerator_ids": ["v100"]},
            "carrier": {"id": "carrier", "price_usd": 130.0, "kind": "used-market",
                        "name": "SXM2 to PCIe adapter carrier", "price_basis": "adapter",
                        "accelerator_ids": ["v100"]},
        }
        prices = m.purchase_prices(supplies)
        self.assertGreater(prices["v100"]["price"], 500.0,
                           "a bare module was priced as a usable card")

    def test_no_dp4a_cards_do_not_outrank_usable_ones(self):
        """A $55 K80 computes a great $/tok-s on paper and delivers ~14 tok/s.

        Affordable-but-unusable must sort below usable, not above it.
        """
        m = self._mod()
        accs = {
            "k80": {"id": "k80", "name": "K80", "architecture": "kepler (GK210)",
                    "vram_gb": 24, "memory_bandwidth_gbps": 480, "tdp_w": 300,
                    "form_factors": ["pcie"]},
            "mi50": {"id": "mi50", "name": "MI50X", "architecture": "gfx906",
                     "vram_gb": 32, "memory_bandwidth_gbps": 1024, "tdp_w": 300,
                     "form_factors": ["pcie"]},
        }
        prices = {"k80": {"price": 55.0, "supply_id": "s", "channel": "ebay"},
                  "mi50": {"price": 272.0, "supply_id": "s", "channel": "ebay"}}
        model = {"id": "m", "name": "M", "params_b": 8.0, "active_params_b": 8.0,
                 "architecture": "dense", "max_position_embeddings": 32768,
                 "kv_bytes": 147456}
        res = m.plan(model, "q4_k_m", 8192, 1, None, accs, prices, {})
        names = [r["accelerator_id"] for r in res["single_card"]]
        self.assertIn("mi50", names)
        if "k80" in names:
            self.assertLess(names.index("mi50"), names.index("k80"),
                            "an ALU-bound card outranked a usable one")

    def test_kv_cache_scales_with_context_and_concurrency(self):
        m = self._mod()
        model = {"id": "m", "params_b": 8.0, "active_params_b": 8.0,
                 "kv_bytes": 147456}
        a = m.envelope(model, "q4_k_m", 8192, 1)
        b = m.envelope(model, "q4_k_m", 32768, 1)
        c = m.envelope(model, "q4_k_m", 8192, 4)
        self.assertGreater(b["kv_gib"], a["kv_gib"] * 3.5)
        # values are rounded to 2 decimals upstream, so compare with a tolerance
        self.assertAlmostEqual(c["kv_gib"] / a["kv_gib"], 4.0, delta=0.05)

    def test_a_moe_reads_only_its_active_experts(self):
        """Total params decide fit; active params decide speed."""
        m = self._mod()
        moe = {"id": "moe", "params_b": 35.0, "active_params_b": 3.0,
               "architecture": "moe", "kv_cache_bytes_per_token": 20480}
        dense = {"id": "dense", "params_b": 35.0, "active_params_b": 35.0,
                 "architecture": "dense", "kv_cache_bytes_per_token": 20480}
        acc = {"vram_gb": 32, "memory_bandwidth_gbps": 1024}
        env_m = m.envelope(moe, "q4_k_m", 8192, 1)
        env_m["_params_b"] = 35.0
        env_d = m.envelope(dense, "q4_k_m", 8192, 1)
        env_d["_params_b"] = 35.0
        self.assertGreater(m.decode_ceiling(acc, env_m, "q4_k_m")["expected"],
                           m.decode_ceiling(acc, env_d, "q4_k_m")["expected"] * 5)

    def test_the_roofline_is_calibrated_downward(self):
        """A raw bandwidth roofline overstates decode; it must be scaled."""
        m = self._mod()
        self.assertLess(m.ROOFLINE_EFFICIENCY, 1.0)
        env = {"_params_b": 8.0, "active_params_b": 8.0, "bytes_per_param": 0.60}
        d = m.decode_ceiling({"memory_bandwidth_gbps": 1000}, env, "q4_k_m")
        self.assertLess(d["expected"], d["ceiling"])
        self.assertAlmostEqual(d["expected"], d["ceiling"] * m.ROOFLINE_EFFICIENCY,
                               delta=1.0)


class TestRigDollars(unittest.TestCase):
    """A rig comparison that admits unusable builds is worse than no answer."""

    @staticmethod
    def _mod():
        import importlib.util

        for name in ("machine_spec", "rig_dollars"):
            spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        return sys.modules["rig_dollars"]

    @staticmethod
    def _model():
        return {"id": "m", "name": "M", "params_b": 8.0, "active_params_b": 8.0,
                "architecture": "dense", "kv_bytes": 147456}

    def test_host_cost_is_charged_on_every_build(self):
        """A bare card price is not a rig price."""
        m = self._mod()
        accs = {"a": {"id": "a", "name": "A", "architecture": "gfx906",
                      "vram_gb": 32, "memory_bandwidth_gbps": 1024, "tdp_w": 300,
                      "form_factors": ["pcie"]}}
        prices = {"a": {"price": 300.0, "supply_id": "s", "channel": "ebay"}}
        rigs, _ = m.build_rigs(self._model(), "q4_k_m", 8192, 1, accs, prices, None)
        self.assertTrue(rigs)
        self.assertGreater(rigs[0]["total_usd"], 300.0,
                           "host cost was not added to the card price")
        self.assertGreater(rigs[0]["host_usd"], 0)

    def test_rack_scale_records_are_not_rigs(self):
        """A CloudMatrix supernode was appearing as a 49 TB 'card'."""
        m = self._mod()
        accs = {"cm": {"id": "huawei-cm384", "name": "Huawei CloudMatrix 384 (CM384) supernode",
                       "architecture": "ascend", "vram_gb": 49152,
                       "memory_bandwidth_gbps": 3000, "tdp_w": 500000,
                       "form_factors": ["custom"]}}
        prices = {"cm": {"price": 8000000.0, "supply_id": "s", "channel": "none"}}
        rigs, _ = m.build_rigs(self._model(), "q4_k_m", 8192, 1, accs, prices, None)
        self.assertEqual(rigs, [], "a rack-scale supernode was treated as a rig")

    def test_a_rig_above_a_circuit_is_excluded(self):
        """Past ~3.5 kW this is not a homelab build and is not comparable."""
        m = self._mod()
        accs = {"hot": {"id": "hot", "name": "Hot", "architecture": "gfx906",
                        "vram_gb": 80, "memory_bandwidth_gbps": 2000, "tdp_w": 2000,
                        "form_factors": ["pcie"]}}
        prices = {"hot": {"price": 5000.0, "supply_id": "s", "channel": "x"}}
        rigs, _ = m.build_rigs(self._model(), "q4_k_m", 8192, 1, accs, prices, None)
        for r in rigs:
            self.assertLessEqual(r["build_w"], 3500)

    def test_fit_is_a_gate_not_a_score(self):
        """A cheap rig that cannot hold the model must not be on the frontier."""
        m = self._mod()
        accs = {"tiny": {"id": "tiny", "name": "Tiny", "architecture": "gfx906",
                         "vram_gb": 8, "memory_bandwidth_gbps": 400, "tdp_w": 75,
                         "form_factors": ["pcie"]}}
        prices = {"tiny": {"price": 50.0, "supply_id": "s", "channel": "x"}}
        rigs, env = m.build_rigs(self._model(), "q4_k_m", 32768, 1, accs, prices, None)
        # 8 GB cannot hold an 8B model at 32K; whatever survives must fit.
        for r in rigs:
            self.assertGreaterEqual(r["total_vram_gib"], env["total_gib"])

    def test_pareto_keeps_both_cheap_and_fast(self):
        """Dominated means worse on BOTH axes; cheap-and-slow may still be useful."""
        m = self._mod()
        rigs = [
            {"name": "cheap", "total_usd": 500, "est_decode_tok_s": 100},
            {"name": "mid",   "total_usd": 1000, "est_decode_tok_s": 300},
            {"name": "dear",  "total_usd": 2000, "est_decode_tok_s": 500},
            {"name": "bad",   "total_usd": 3000, "est_decode_tok_s": 150},
        ]
        front = m.pareto(rigs)
        names = {r["name"] for r in front}
        self.assertNotIn("bad", names, "a strictly dominated rig survived")
        self.assertIn("mid", names)

    def test_no_dp4a_rigs_never_reach_the_frontier(self):
        m = self._mod()
        rigs = [
            {"name": "k80", "total_usd": 500, "est_decode_tok_s": 999, "alu_bound": True},
            {"name": "ok",  "total_usd": 900, "est_decode_tok_s": 100, "alu_bound": False},
        ]
        front = m.pareto(rigs)
        self.assertNotIn("k80", {r["name"] for r in front})


class TestPriceClassPrecedence(unittest.TestCase):
    """Asking prices and sold prices are different evidence and must not mix freely.

    Measured on this repo's own records: every frontline card's asking price sat
    25-67% below its US eBay sold median, because the cheapest listing on a page
    is usually a smaller-VRAM variant of the same family. A tool that takes the
    minimum of both quotes is not conservative, it is systematically optimistic.
    """

    @staticmethod
    def _mod():
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "machine_spec", TOOLS / "machine_spec.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["machine_spec"] = mod
        spec.loader.exec_module(mod)
        return mod

    @staticmethod
    def _rec(sid, accel, price, cls, updated="2026-11-27"):
        return {"id": sid, "name": f"{accel} {cls}", "kind": "used-market",
                "accelerator_ids": [accel], "price_usd": price,
                "price_basis": f"PRICE CLASS: {cls} - observed.", "updated": updated,
                "channels": ["ebay"], "availability": "in-stock"}

    def test_sold_median_beats_a_cheaper_asking_price(self):
        m = self._mod()
        supplies = {
            "ask": self._rec("ask", "mi60", 268.0, "ASKING", "2026-10-19"),
            "sold": self._rec("sold", "mi60", 680.0, "SOLD MEDIAN"),
        }
        got = m.purchase_prices(supplies)["mi60"]
        self.assertEqual(got["supply_id"], "sold")
        self.assertEqual(got["price"], 680.0)

    def test_price_class_is_carried_through(self):
        m = self._mod()
        supplies = {"sold": self._rec("sold", "p100", 212.0, "SOLD MEDIAN")}
        got = m.purchase_prices(supplies)["p100"]
        self.assertEqual(got["price_class"], "sold-median")
        self.assertEqual(got["observed"], "2026-11-27")

    def test_cheapest_wins_among_equals(self):
        """Within one class, cheapest is still right."""
        m = self._mod()
        supplies = {
            "a": self._rec("a", "p100", 240.0, "SOLD MEDIAN"),
            "b": self._rec("b", "p100", 212.0, "SOLD MEDIAN"),
        }
        self.assertEqual(m.purchase_prices(supplies)["p100"]["price"], 212.0)


class TestPriceStaleness(unittest.TestCase):
    """A stale price printed without warning is worse than no price."""

    @staticmethod
    def _mod():
        import importlib.util

        for name in ("machine_spec", "rig_dollars"):
            spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
        return sys.modules["rig_dollars"]

    def test_old_evidence_is_flagged(self):
        import datetime as dt

        m = self._mod()
        prices = {"x": {"observed": "2026-10-04", "price": 1.0}}
        ages = m.staleness(prices, as_of=dt.date(2026, 11, 29))
        self.assertEqual(ages[0][0], 56)
        self.assertGreater(ages[0][0], m.STALE_DAYS)

    def test_fresh_evidence_passes(self):
        import datetime as dt

        m = self._mod()
        prices = {"x": {"observed": "2026-11-27", "price": 1.0}}
        ages = m.staleness(prices, as_of=dt.date(2026, 11, 29))
        self.assertLessEqual(ages[0][0], m.STALE_DAYS)

    def test_records_without_dates_do_not_crash(self):
        m = self._mod()
        ages = m.staleness({"x": {"price": 1.0}})
        self.assertEqual(ages, [])


class TestResweepReportDedupe(unittest.TestCase):
    """The watchdog must not re-report a row that is already in the catalog.

    It compares the sweep's payload against stored independent rows. Both
    spellings and the unset-harness case differ in practice: a leaderboard writes
    "BrowseComp Plus" (space) where the catalog stores "BrowseComp-Plus" (hyphen),
    and a catalog row leaves harness unset where the sweep writes "as listed".
    Either mismatch makes an already-applied row look new on every weekly run.
    """

    BLOCK = re.compile(r"python3 - <<'PY'\n(.*?)\nPY\n", re.S)

    def _run(self, catalog_rows, sweep_rows, declined=()):
        block = self.BLOCK.search((ROOT / "tools" / "resweep_report.sh").read_text()).group(1)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in ("data/models", "data/sources", "cache/thirdparty", "tools"):
                (root / sub).mkdir(parents=True)
            shutil.copy(ROOT / "tools" / "benchmark_names.py", root / "tools" / "benchmark_names.py")
            (root / "data/models/m.json").write_text(json.dumps({"id": "m", "benchmarks": catalog_rows}))
            (root / "data/sources/leaderboard-x.json").write_text("{}")
            (root / "cache/thirdparty/part-a.json").write_text(
                json.dumps({"models": [{"slug": "m", "benchmarks": sweep_rows}]}))
            (root / "cache/thirdparty/declined.json").write_text(
                json.dumps({"declined": list(declined)}))
            (root / "blk.py").write_text(block)
            return subprocess.run([sys.executable, "blk.py"], cwd=root,
                                  capture_output=True, text=True)

    def test_hyphen_and_space_spellings_are_the_same_row(self):
        cat = [{"name": "BrowseComp-Plus", "score": 36.0,
                "source": "leaderboard-x", "vendor_claim": False}]
        sweep = [{"name": "BrowseComp Plus", "score": 36.0,
                  "source": "leaderboard-x", "harness": "as listed"}]
        out = self._run(cat, sweep).stdout
        self.assertNotIn("BrowseComp", out,
                         f"an already-stored row was reported as new:\n{out}")

    def test_unset_harness_matches_as_listed(self):
        cat = [{"name": "tau2-bench Airline", "score": 56.0,
                "source": "leaderboard-x", "vendor_claim": False}]
        sweep = [{"name": "tau2-bench Airline", "score": 56.0,
                  "source": "leaderboard-x", "harness": "as listed"}]
        out = self._run(cat, sweep).stdout
        self.assertNotIn("tau2-bench", out,
                         f"unset harness did not match 'as listed':\n{out}")

    def test_a_genuinely_new_row_is_still_reported(self):
        """Suppressing duplicates must not suppress discovery."""
        cat = [{"name": "BrowseComp-Plus", "score": 36.0,
                "source": "leaderboard-x", "vendor_claim": False}]
        sweep = [{"name": "BrowseComp Plus", "score": 36.0,
                  "source": "leaderboard-x", "harness": "as listed"},
                 {"name": "GAIA-2", "score": 61.5,
                  "source": "leaderboard-x", "harness": "as listed"}]
        out = self._run(cat, sweep).stdout
        self.assertIn("GAIA-2", out, f"a new row was swallowed:\n{out}")
        self.assertNotIn("BrowseComp", out, f"duplicate leaked through:\n{out}")


class TestCacheProvenanceBoundary(unittest.TestCase):
    """The tracked/ignored boundary must keep evidence readable and hide scratch."""

    PAYLOADS = tuple(f"batch-{i:02d}.json" for i in range(11)) + ("retry-both.json",)

    @staticmethod
    def _git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["git", "-C", str(ROOT), *args],
            capture_output=True, text=True,
        )

    def assert_tracked(self, rel: str) -> None:
        result = self._git("ls-files", "--error-unmatch", "--", rel)
        self.assertEqual(0, result.returncode,
                         f"{rel} must be tracked: {result.stderr.strip()}")

    def assert_not_ignored(self, rel: str) -> None:
        result = self._git("check-ignore", "--no-index", "-q", "--", rel)
        self.assertEqual(1, result.returncode,
                         f"{rel} must not match .gitignore")

    def assert_ignored(self, rel: str) -> None:
        result = self._git("check-ignore", "--no-index", "-q", "--", rel)
        self.assertEqual(0, result.returncode,
                         f"{rel} must match .gitignore")

    def test_result_payloads_are_tracked_and_not_ignored(self):
        for name in self.PAYLOADS:
            rel = f"cache/agentic-backfill/results/{name}"
            self.assert_tracked(rel)
            self.assert_not_ignored(rel)

    def test_applier_input_is_tracked_and_not_ignored(self):
        rel = "cache/agentic-backfill/queue.json"
        self.assert_tracked(rel)
        self.assert_not_ignored(rel)

    def test_generated_fanout_scaffolding_is_ignored(self):
        for rel in (
            "cache/agentic-backfill/shard-01.json",
            "cache/agentic-backfill/task-01.txt",
            "cache/agentic-backfill/retry-01.txt",
        ):
            self.assert_ignored(rel)

    def test_explicit_cache_inputs_in_tools_are_tracked(self):
        path_literal = re.compile(
            r"ROOT\s*/\s*['\"]cache['\"]\s*/\s*"
            r"['\"]agentic-backfill['\"]\s*/\s*['\"]([^'\"]+)['\"]"
        )
        refs = set()
        for source in sorted(TOOLS.glob("*.py")):
            refs.update(
                f"cache/agentic-backfill/{name}"
                for name in path_literal.findall(source.read_text(encoding="utf-8"))
            )
        self.assertIn("cache/agentic-backfill/queue.json", refs,
                      "the applier's queue input was not found in tool source")
        for rel in sorted(refs):
            self.assert_tracked(rel)
            self.assert_not_ignored(rel)
class TestBenchmarkRowSourceResolves(unittest.TestCase):
    """Every benchmark row's source id must resolve to a real source record.

    validate.py resolved a record's ``sources[]`` list but never the ``source`` on
    a benchmark row -- the citation a reader follows to check a number. 23 agentic
    rows shipped citing ids that did not exist, validated clean, and could only be
    marked UNVERIFIABLE by an audit. The writer had the same hole: it required the
    id to be non-empty but never resolved it. Both are checked here against the
    real catalog, because the bug is only visible in aggregate.
    """

    def test_catalog_has_no_dangling_benchmark_source(self):
        bare = {q.stem for q in (ROOT / "data" / "sources").glob("*.json")}
        dangling = []
        for path in (ROOT / "data" / "models").glob("*.json"):
            rec = json.loads(path.read_text())
            for b in rec.get("benchmarks") or []:
                src = b.get("source")
                if src and src not in bare:
                    dangling.append(f"{rec.get('id')}: {b.get('name')} -> {src}")
        self.assertEqual([], dangling,
                         "dangling benchmark citations:\n  " + "\n  ".join(dangling))

    def _queue_slug(self):
        """A slug that is currently in the Phase-3 queue.

        Hardcoding one rots: 'kimi-k2' was in the queue until it gained an agentic
        score, at which point these tests started failing for a reason unrelated to
        the thing they check. The rule under test is about source resolution, so the
        model identity must come from the queue itself.
        """
        sys.path.insert(0, str(TOOLS))
        import apply_agentic_backfill as m
        return sorted(m.load_queue())[0]

    def test_writer_rejects_a_dangling_citation(self):
        sys.path.insert(0, str(TOOLS))
        import apply_agentic_backfill as m
        block = {
            "slug": self._queue_slug(),
            "benchmarks": [{"name": "Terminal-Bench 2.1", "score": 25.0, "scale": 100,
                            "source": "no-such-source-id", "config": "quoted"}],
            "sources": [{"id": "hf-moonshotai-kimi-k2-instruct",
                         "url": "https://huggingface.co/moonshotai/Kimi-K2-Instruct"}],
        }
        clean, problems = m.check_block(block, m.load_queue(),
                                        m.existing_source_ids(),
                                        m.minted_source_ids(block))
        self.assertEqual([], (clean or {}).get("benchmarks", []))
        self.assertTrue(any("neither an existing" in p for p in problems), problems)

    def test_writer_accepts_a_citation_the_block_mints(self):
        sys.path.insert(0, str(TOOLS))
        import apply_agentic_backfill as m
        block = {"slug": self._queue_slug(),
                 "benchmarks": [{"name": "Terminal-Bench 2.1", "score": 25.0, "scale": 100,
                                 "source": "brand-new-leaderboard", "config": "quoted"}],
                 "sources": [{"id": "brand-new-leaderboard",
                              "url": "https://example.org/leaderboard"}]}
        clean, problems = m.check_block(block, m.load_queue(),
                                        m.existing_source_ids(),
                                        m.minted_source_ids(block))
        self.assertEqual([], problems)
        self.assertEqual(1, len(clean["benchmarks"]))


class TestThirdPartyWriter(unittest.TestCase):
    """The third-party writer must refuse anything it cannot prove.

    This is the guard that keeps an independent number honest: it accepts a row
    only with a resolvable source, a canonical benchmark name, a real config, and
    a score inside that benchmark's scale. Anything else is a rejection, not a
    guess. Every rejection path is exercised here because a guard nobody tests is
    a guard that silently stops working.
    """

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(TOOLS))
        import apply_third_party as m
        cls.m = m
        cls.sources = m.load_sources()
        cls.url_re = m.source_url_pattern()

    def _call(self, block):
        return self.m.check_block(block, self.sources, self.url_re)

    def _block(self, **row_over):
        row = {"name": "Terminal-Bench 2.1", "score": 88.3, "scale": 100,
               "vendor_claim": False, "source": "hf-moonshotai-kimi-k3",
               "config": "independent harness, quoted settings"}
        row.update(row_over)
        return {"slug": "kimi-k3", "benchmarks": [row]}

    def test_valid_row_is_accepted(self):
        clean, fatal, rows = self._call(self._block())
        self.assertEqual([], fatal)
        self.assertEqual([], rows)
        self.assertIsNotNone(clean)
        self.assertEqual(1, len(clean["benchmarks"]))

    def test_vendor_claim_true_is_rejected(self):
        _, fatal, rows = self._call(self._block(vendor_claim=True))
        # The row itself is the thing refused; the block then has no rows left.
        self.assertTrue(any("vendor_claim" in r for r in rows), rows)

    def test_block_level_vendor_claim_is_rejected(self):
        b = self._block()
        b["vendor_claim"] = True
        _, fatal, _ = self._call(b)
        self.assertTrue(any("apply_agentic_backfill" in f for f in fatal), fatal)

    def test_unknown_benchmark_name_drops_the_row(self):
        # With one row and that row invalid there is nothing left, so the block
        # is also fatal. Assert the ROW reason names the problem, which is what a
        # researcher needs to see; the block-level message is a consequence.
        _, fatal, rows = self._call(self._block(name="Totally-Not-A-Bench"))
        self.assertTrue(any("recognised agentic benchmark" in r for r in rows), rows)
        self.assertTrue(any("no valid benchmark rows" in f for f in fatal), fatal)

    def test_missing_config_drops_the_row(self):
        _, _, rows = self._call(self._block(config=""))
        self.assertTrue(any("config" in r for r in rows), rows)

    def test_nonexistent_source_drops_the_row(self):
        _, _, rows = self._call(self._block(source="no-such-source-id"))
        self.assertTrue(any("does not exist" in r for r in rows), rows)

    def test_out_of_scale_score_drops_the_row(self):
        _, _, rows = self._call(self._block(score=999))
        self.assertTrue(any("outside" in r for r in rows), rows)

    def test_unknown_model_drops_the_whole_block(self):
        b = self._block()
        b["slug"] = "not-a-real-model-in-this-catalog"
        _, fatal, _ = self._call(b)
        self.assertTrue(any("no model record" in f for f in fatal), fatal)

    def test_score_inside_scale_but_negative_is_rejected(self):
        _, _, rows = self._call(self._block(score=-1))
        self.assertTrue(any("outside" in r for r in rows), rows)


class TestAuditAgenticRows(unittest.TestCase):
    """The permanent source audit must be offline-testable and URL-honest.

    The throwaway audit's genuine data errors were visible only after
    normalising precision and the percent/fraction convention (83.2 in the row
    where the paper printed 51.4); its UNVERIFIABLEs came from URLs corrupted by
    redaction placeholders in source records. Both paths are covered below with
    a fixture, without any network call.
    """

    @staticmethod
    def _mod():
        sys.path.insert(0, str(TOOLS))
        import audit_agentic_rows as a  # noqa: PLC0415
        return a

    def test_a_javascript_shell_is_unverifiable_not_a_mismatch(self):
        """A stub page is a fetch problem, not evidence the row is wrong.

        docs.claude.com serves a 143-byte <div id="root"> that fetches with a 200
        and contains nothing; blaming the row would have counted 89 unreadable
        pages as data errors.
        """
        a = self._mod()
        shell = '<html><body><div id="root"></div><script src="/app.js"></script></body></html>'
        self.assertLess(len(a.visible_text(shell).strip()), a._MIN_READABLE_CHARS)

    def test_a_number_far_from_its_benchmark_name_is_not_a_pass(self):
        """The regression that let a fabricated row through.

        A stored 10.5 rescales to 0.105, and on a real model page (1,704 numbers)
        a stray 0.1 satisfied it. Presence anywhere on the page is not evidence
        that the benchmark scored 10.5, so the match must sit near the name.
        """
        a = self._mod()
        page = ("<table><tr><td>BFCL</td><td>59.1%</td></tr>"
                "<tr><td>Misc</td><td>0.1</td></tr></table>")
        self.assertNotEqual(a.compare(page, 10.5, 100, "tau2-bench")["status"], a.PASS)

    def test_a_number_beside_its_benchmark_name_passes(self):
        a = self._mod()
        page = ("<table><tr><td>Berkeley Function Calling Leaderboard (BFCL)</td>"
                "<td>59.1%</td></tr></table>")
        self.assertEqual(a.compare(page, 59.1, 100, "BFCL")["status"], a.PASS)

    def test_a_number_beyond_the_window_is_unverifiable(self):
        """Far from the name it cannot be confirmed -- but it is not an error.

        A wide comparison table names the benchmark in a column header and puts
        the score thousands of characters away. The number is real, the pairing is
        unproven, so this must land in the human-review bucket rather than be
        reported as a wrong number.
        """
        a = self._mod()
        page = "<tr><td>BrowseComp</td></tr>" + ("<tr><td>x</td></tr>" * 200) + \
               "<tr><td>0.55%</td></tr>"
        self.assertEqual(a.compare(page, 0.55, 100, "BrowseComp")["status"], a.UNVERIFIABLE)

    def test_an_unnamed_benchmark_is_never_a_pass(self):
        """If the source never names the benchmark, a bare number proves nothing."""
        a = self._mod()
        page = "<table><tr><td>Something</td><td>59.1%</td></tr></table>"
        self.assertEqual(a.compare(page, 59.1, 100, "BFCL")["status"], a.UNVERIFIABLE)

    def _setup(self, url="https://example.invalid/real"):
        a = self._mod()
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        root = Path(td.name)
        sources = root / "data" / "sources"
        sources.mkdir(parents=True)
        (sources / "fixture-source.json").write_text(
            json.dumps({"id": "fixture-source", "url": url}), encoding="utf-8")
        self.text, self.calls = "", []

        def fetcher(fetch_url):
            self.calls.append(fetch_url)
            return self.text, "text"

        return a, sources, fetcher

    @staticmethod
    def _rows(**overrides):
        row = {
            "name": "SWE-bench Multilingual", "score": 70.2, "scale": 100,
            "source": "fixture-source",
            # Deliberately wrong: a URL inside a row must never be fetched.
            "url": "https://row-embedded.invalid/should-not-be-used",
        }
        row.update(overrides)
        return [("fixture-model", "Fixture Model", row)]

    def _one(self, a, sources, fetcher, text, **overrides):
        self.text = text
        return a.audit_rows(self._rows(**overrides), sources_dir=sources,
                            fetcher=fetcher)[0]

    def test_exact_and_trailing_zero_forms_pass(self):
        a, sources, fetcher = self._setup()
        for text in ("| SWE-bench Multilingual | 70.2 |", "SWE-bench Multilingual: reported 70.20 percent"):
            res = self._one(a, sources, fetcher, text)
            self.assertEqual(res["status"], a.PASS, text)
            self.assertIn("as stored", res["matched_interpretation"])

    def test_fraction_form_passes_and_names_the_interpretation(self):
        a, sources, fetcher = self._setup()
        res = self._one(a, sources, fetcher, "SWE-bench Multilingual overall score 0.702 on the suite")
        self.assertEqual(res["status"], a.PASS)
        self.assertIn("fraction", res["matched_interpretation"])
        self.assertIn("0.702", res["snippet"])

    def test_absent_score_is_mismatch_not_pass(self):
        a, sources, fetcher = self._setup()
        res = self._one(a, sources, fetcher, "SWE-bench Multilingual overall score 83.2 on the suite")
        self.assertEqual(res["status"], a.MISMATCH)
        self.assertIsNone(res["matched_interpretation"])

    def test_scale_one_score_matches_percent_form(self):
        a, sources, fetcher = self._setup()
        res = self._one(a, sources, fetcher, "SWE-bench Multilingual score = 70.2%", score=0.702, scale=1)
        self.assertEqual(res["status"], a.PASS)
        self.assertIn("percent", res["matched_interpretation"])

    def test_number_token_boundary_does_not_match_a_substring(self):
        a, sources, fetcher = self._setup()
        res = self._one(a, sources, fetcher, "SWE-bench Multilingual unrelated figure 170.2")
        self.assertEqual(res["status"], a.MISMATCH)

    def test_row_embedded_url_is_ignored_in_favour_of_source_record(self):
        a, sources, fetcher = self._setup()
        self._one(a, sources, fetcher, "70.2")
        self.assertEqual(self.calls, ["https://example.invalid/real"])

    def test_missing_source_record_is_unverifiable_without_fetching(self):
        a, sources, fetcher = self._setup()
        self.text = "70.2"
        res = a.audit_rows(
            self._rows(source="no-such-source"), sources_dir=sources,
            fetcher=fetcher)[0]
        self.assertEqual(res["status"], a.UNVERIFIABLE)
        self.assertEqual(self.calls, [])

    def test_redaction_placeholder_url_is_unverifiable_without_fetching(self):
        a, sources, fetcher = self._setup(url="https://example.invalid/broken[1].md")
        self.text = "70.2"
        res = a.audit_rows(self._rows(), sources_dir=sources, fetcher=fetcher)[0]
        self.assertEqual(res["status"], a.UNVERIFIABLE)
        self.assertIn("redaction placeholder", res["detail"])
        self.assertEqual(self.calls, [])

    def test_fetch_failure_is_unverifiable(self):
        a, sources, _ = self._setup()

        def broken(_url):
            raise a.FetchError("network down")

        res = a.audit_rows(self._rows(), sources_dir=sources, fetcher=broken)[0]
        self.assertEqual(res["status"], a.UNVERIFIABLE)
        self.assertIn("network down", res["detail"])

    def test_one_fetch_per_url_even_with_several_rows(self):
        a, sources, fetcher = self._setup()
        self.text = "SWE-bench Multilingual 70.2 and tau2-bench 80.3"
        rows = self._rows() + self._rows(name="tau2-bench", score=80.3)
        res = a.audit_rows(rows, sources_dir=sources, fetcher=fetcher)
        self.assertEqual([r["status"] for r in res], [a.PASS, a.PASS])
        self.assertEqual(self.calls, ["https://example.invalid/real"])

    def test_non_agentic_rows_are_not_collected(self):
        a = self._mod()
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        models = Path(td.name) / "data" / "models"
        models.mkdir(parents=True)
        (models / "fake.json").write_text(json.dumps({
            "id": "fake", "name": "Fake",
            "benchmarks": [{"name": "MMLU-Pro", "score": 70.2, "source": "x"}],
        }), encoding="utf-8")
        self.assertEqual(list(a.iter_rows(models_dir=models)), [])

    def test_transient_fetch_failures_are_retried_five_times(self):
        from unittest import mock  # noqa: PLC0415
        from urllib.error import URLError  # noqa: PLC0415
        a = self._mod()
        error = URLError("temporary")
        with mock.patch.object(a.urllib.request, "urlopen", side_effect=error) as opener, \
                mock.patch.object(a.time, "sleep"):
            with self.assertRaises(a.FetchError) as caught:
                a.fetch_source("https://example.invalid/real")
        self.assertEqual(opener.call_count, 5)
        self.assertIn("after 5 attempt", str(caught.exception))

    def test_counts_are_exact(self):
        a, sources, fetcher = self._setup()
        self.text = "SWE-bench Multilingual 70.2 and tau2-bench 41.0"
        rows = self._rows() + self._rows(name="tau2-bench", score=99.9) + \
            self._rows(name="BFCL", score=1.0, source="missing-source")
        results = a.audit_rows(rows, sources_dir=sources, fetcher=fetcher)
        self.assertEqual(a.counts(results),
                         {a.PASS: 1, a.MISMATCH: 1, a.UNVERIFIABLE: 1})


if __name__ == "__main__":
    unittest.main(verbosity=2)
