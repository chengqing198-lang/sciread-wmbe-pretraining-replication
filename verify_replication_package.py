
"""Verify the frozen Phase 3 release without network access."""
import csv
import hashlib
import json
import re
import sys
import tomllib
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent
FIGURES = ("Fig1", "Fig2", "Fig3", "Fig4", "FigS1", "FigS2")
TABLE_NAMES = (
    "table1_eyetracking_and_peer_review.csv",
    "table2_sciread_bench_verification.csv",
    "table3_pretraining_collapse_and_recursive_cpt.csv",
)


BRIDGED_PROSE = """Quartz crystals accumulated in the sediment column during cooling. The quartz crystals formed a permeable layer. Because this layer admitted groundwater, mineral transport accelerated through the sediment column. The groundwater carried silica into fractures. Silica accumulated along the fractures as the groundwater cooled. These silica deposits record groundwater transport through the sediment column.

Silica deposits also altered the permeability of the sediment column. The deposits narrowed pores and changed the flow of groundwater. As groundwater slowed, silica accumulated along the same fractures. Those fractures retained silica through subsequent cooling. The retained silica preserves the groundwater signal. Together, the silica deposits connect fracture transport to the permeability of the sediment column."""
HOLLOW_TAIL_PROSE = """Quartz accumulated. Copper dissolved. Feldspar fractured. Mica settled. Sodium precipitated. Overall, these findings highlight the importance of future research.

Calcite weathered. Basalt cooled. Chloride diffused. Magnesium precipitated. Nickel oxidized. Overall, these findings highlight the importance of future research."""


# Assemble scanner fixtures from fragments so the verifier can scan its own source.
RESTRICTED = (
    "Anti" + "gravity", "Co" + "dex", "Clau" + "de", "Cur" + "sor",
    "Gemini " + "CLI", "gpt" + "-6", "OpenAI." + "Co" + "dex",
    "Variant " + "A", "Variant " + "B", "Visual " + "Jury", "HAR" + "King",
)
HOST_ID = "93" + "122"
HOST = (
    "/Us" + "ers/", "/ho" + "me/" + "chen" + "chen",
    "spark" + "-04", "100.71." + "19.90", HOST_ID,
)
LEAK = re.compile(
    r"(?<![A-Za-z])[CD]:[\\/]|"
    + "|".join(re.escape(term) for term in HOST)
    + r"|\b(?:" + "|".join(re.escape(term) for term in RESTRICTED) + r")\b",
    re.IGNORECASE,
)
# These exact audited CSV cells happen to contain the account digits.
AUDITED_CELLS = {
    "sciread_bench/harbor_v1_eval/external_rows.csv":
        "93e2f27fdef79bbe64d8392c449812a6f20e89794aa745bd9360af2e043" + HOST_ID,
    "tables/tableS3_harbor_gate_breakdown_and_paired_diffs.csv":
        "93e2f27fdef79bbe64d8392c449812a6f20e89794aa745bd9360af2e043" + HOST_ID,
    "scripts_figures/table_inputs/pretraining/table6_seed_paired_causal_contrasts.csv":
        "0.41775903" + HOST_ID + "947",
    "tables/tableS8_causal_contrasts_paired_and_welch.csv":
        "0.41775903" + HOST_ID + "947",
}
BINARY_SUFFIXES = {".npz", ".pdf", ".png"}
BAD_PARTS = {"__pycache__", ".git"}
BAD_SUFFIXES = {".pyc", ".pyo"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def check_inventory():
    manifest = read_json(ROOT / "SHA256SUMS.json")
    require(list(manifest) == sorted(manifest), "SHA-256 manifest keys are out of order")
    paths = {}
    for path in ROOT.rglob("*"):
        relative = path.relative_to(ROOT)
        require(not path.is_symlink(), f"Unexpected symlink: {relative}")
        require(not BAD_PARTS.intersection(p.lower() for p in relative.parts)
                and path.suffix.lower() not in BAD_SUFFIXES, f"Unexpected artifact: {relative}")
        if path.is_file() and relative.as_posix() != "SHA256SUMS.json":
            paths[relative.as_posix()] = path
    require(set(paths) == set(manifest),
            f"Manifest differs from inventory: missing {sorted(manifest.keys() - paths.keys())}, "
            f"extra {sorted(paths.keys() - manifest.keys())}")
    for name, path in sorted(paths.items()):
        require(digest(path) == manifest[name], f"SHA-256 mismatch: {name}")
    return paths


def check_hygiene(paths):
    for name, path in sorted({**paths, "SHA256SUMS.json": ROOT / "SHA256SUMS.json"}.items()):
        if path.suffix.lower() in BINARY_SUFFIXES:
            continue
        text = path.read_text(encoding="utf-8-sig")
        if name in AUDITED_CELLS:
            # Check every cell independently and allow exactly one whole-cell match.
            exempted = 0
            with path.open(encoding="utf-8-sig", newline="") as stream:
                for line, row in enumerate(csv.reader(stream), 1):
                    for cell in row:
                        if cell == AUDITED_CELLS[name]:
                            exempted += 1
                        else:
                            require(not LEAK.search(cell.replace("\\", "/")),
                                    f"Restricted text in {name}, CSV record {line}")
            require(exempted == 1, f"Expected one audited cell in {name}")
        else:
            for line, value in enumerate(text.splitlines(), 1):
                require(not LEAK.search(value.replace("\\", "/")),
                        f"Restricted text in {name}, line {line}")


def check_reader():
    from wmbe_v1.dualscale_wmbe import DualScaleWMBE

    reader = DualScaleWMBE()
    bridged = reader.evaluate(BRIDGED_PROSE)
    hollow = reader.evaluate(HOLLOW_TAIL_PROSE)
    require(bridged["wmbe_v1_clarity_score"] > hollow["wmbe_v1_clarity_score"] + 0.15,
            "Clarity separation is too small")
    require(bridged["wmbe_v1_regression_risk"] < hollow["wmbe_v1_regression_risk"],
            "Regression risk must be lower for the bridged prose")
    require((bridged["dag_sink_grounding"], hollow["dag_sink_grounding"]) == (1.0, 0.0),
            "Expected full grounding for bridged prose and zero grounding for the hollow tail")
    return bridged, hollow


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_row(rows, selectors, values):
    matches = [row for row in rows if all(row[key] == value for key, value in selectors.items())]
    require(len(matches) == 1, f"Expected one headline row for {selectors}")
    for key, value in values.items():
        require(matches[0][key] == value, f"Unexpected {key} for {selectors}")


def check_tables():
    audit = read_json(ROOT / "tables/TABLES_AUDIT_RECEIPT.json")
    tables = {path.name: path for path in (ROOT / "tables").glob("*.csv")}
    require(len(tables) == 11 and tables.keys() == audit["tables"].keys(), "Expected 11 audited tables")
    require(len(audit["upstream_sources"]) == 23, "Expected 23 audited table inputs")
    for name, sha in audit["upstream_sources"].items():
        require(digest(ROOT / name) == sha, f"Table input differs from audit: {name}")
    for name, spec in audit["tables"].items():
        path = tables[name]
        rows = read_csv(path)
        require(digest(path) == spec["sha256"] and len(rows) == spec["rows"]
                and len(rows[0]) == spec["columns"], f"Table differs from audit: {name}")

    eye, bench, cpt = (read_csv(tables[name]) for name in TABLE_NAMES)
    check_row(eye, dict(dataset="OneStop", outcome="regressions", model="plus_head"),
              dict(n="324", delta_r2="0.008121733082063489",
                   low="-0.027472591872056272", high="0.03648080070362419"))
    check_row(eye, dict(dataset="OneStop", outcome="gaze_ms_word", model="plus_head"),
              dict(n="324", delta_r2="-0.0063456356409366844"))
    check_row(eye, dict(dataset="PoTeC", outcome="regressions", model="transfer"),
              dict(n="12", pearson="-0.032170060756066016"))
    for model, delta in (("abstract v1", "-0.0037813389219414286"),
                         ("full v1", "0.000868922631087858"),
                         ("full machine", "0.13084003822941792")):
        check_row(eye, dict(dataset="ICLR matched coverage", outcome="clarity", model=model),
                  dict(n="496", delta_r2=delta))
    for system, passed in (("oracle", "24"), ("chopper_bot", "0"),
                           ("buzzword_stripper_bot", "0"), ("fact_dropper_bot", "0")):
        check_row(bench, dict(dataset="Harbor", system=system), dict(n="24", passed=passed))
    for dataset, system, passed in (("Beemo", "sciedit_arm3_edits", "48"),
                                     ("Beemo", "human_edits", "30"),
                                     ("IteraTeR", "sciedit_arm3_edits", "24"),
                                     ("IteraTeR", "after", "28")):
        check_row(bench, dict(dataset=dataset, system=system), dict(n="120", passed=passed))
    check_row(bench, dict(dataset="Beemo", contrast="Arm 3 minus Qwen4"),
              dict(pairs="120", change="0.14166666666666666",
                   low="0.016666666666666666", high="0.25833333333333336"))
    check_row(bench, dict(dataset="IteraTeR", contrast="Arm 3 minus Qwen4"),
              dict(pairs="120", clusters="96", change="0.008333333333333333",
                   low="-0.09734513274336283", high="0.12399276859504119"))
    group = "Cosmopedia (Stanford+OpenStax) vs Pre-2022 STEM Human"
    for metric, estimate in (("wmbe_v1_clarity_score", "-0.11718610081980738"),
                             ("unbridged_transition_rate", "0.15863060083591846"),
                             ("dag_sink_grounding", "-0.5179139225857337")):
        check_row(cpt, dict(analysis="corpus", group=group, metric=metric), dict(estimate=estimate))
    for group, synthesis, lookback in (
        ("Arm_S1_RawSynthetic", "0.3847136216504233", "0.28944507741547226"),
        ("Arm_S2_RecursiveUncurated", "0.3142339933486212", "0.2424007621370292"),
        ("Arm_R2_RecursiveCurated", "0.3052531990266982", "0.23929186079641107"),
    ):
        for metric, estimate in (("long_range_synthesis_gain", synthesis),
                                 ("l3_entity_lookback_ratio", lookback)):
            check_row(cpt, dict(analysis="checkpoint", group=group, metric=metric), dict(estimate=estimate))


def check_tasks():
    tasks = ROOT / "sciread_bench/harbor_tasks"
    expected = {f"sciread_{number:03}" for number in range(1, 13)}
    require({path.name for path in tasks.glob("sciread_*") if path.is_dir()} == expected,
            "Expected task directories sciread_001 through sciread_012")
    for name in sorted(expected):
        task = tasks / name
        for entry in ("task.toml", "instruction.md", "tests/test.sh", "tests/grade.py", "tests/ledger.json",
                      "environment/Dockerfile", "environment/workspace/draft.md",
                      "environment/workspace/anchors.json", "solution/solve.sh"):
            path = task / entry
            require(path.is_file() and path.stat().st_size > 0, f"Missing task component: {name}/{entry}")
        with (task / "task.toml").open("rb") as stream:
            tomllib.load(stream)
        read_json(task / "tests/ledger.json")


def check_figures():
    paths = sorted((ROOT / "figures").glob("Fig*.pdf"))
    require({path.stem for path in paths} == set(FIGURES), "Expected six publication PDFs")
    require({path.stem for path in (ROOT / "figures").glob("Fig*.png")} == set(FIGURES),
            "Expected six publication PNGs")
    try:
        import pymupdf
    except ModuleNotFoundError as error:
        if error.name != "pymupdf":
            raise
        print("PDF geometry check skipped (PyMuPDF is unavailable).")
        return
    for path in paths:
        with pymupdf.open(path) as doc:
            require(len(doc) == 1, f"Expected one page in {path.name}")
            page = doc[0]
            require(len(page.get_images()) == 0 and len(page.get_image_info()) == 0,
                    f"Raster image found in {path.name}")
            require(abs(page.rect.width - 451.276) <= 0.6, f"Unexpected width for {path.name}")


def main():
    paths = check_inventory()
    check_hygiene(paths)
    check_reader()
    check_tables()
    check_tasks()
    check_figures()
    print("ALL_REPLICATION_CHECKS_PASS")


if __name__ == "__main__":
    main()
