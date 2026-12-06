"""Assemble exact source fields with explicit record types for heterogeneous tables."""
import argparse
import csv
import hashlib
import json
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "tables/TABLES_AUDIT_RECEIPT.json"
names = """1_eyetracking_and_peer_review
2_sciread_bench_verification
3_pretraining_collapse_and_recursive_cpt
S1_onestop_and_potec_full_metrics
S2_fullpaper_surface_and_scale_ablations
S3_harbor_gate_breakdown_and_paired_diffs
S4_pretraining_18cohorts_wmbe_summary
S5_pretraining_28_controlled_contrasts
S6_curation_and_terminal_gradients
S7_checkpoint_19_lineage_seed_metrics
S8_causal_contrasts_paired_and_welch""".splitlines()


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source(pattern, audit):
    name, = (name for name in audit["upstream_sources"] if Path(name).match(pattern))
    path = ROOT / name
    if digest(path) != audit["upstream_sources"][name]:
        raise ValueError(f"Audited input digest differs for {name}")
    if path.suffix == ".json":
        return json.loads(path.read_bytes(), parse_float=str)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def tagged(kind, rows):
    return [dict(record_type=kind, **r) for r in rows]


def write(key, rows, out, audit):
    name, = [n for n in names if n.split("_")[0] == key]
    path = out / ("table" + name + ".csv")
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        w = csv.DictWriter(stream, fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with path.open(encoding="utf-8", newline="") as stream:
        restored = list(csv.DictReader(stream))
    assert len(rows) == len(restored)
    assert all(all(str(v) == q[k] for k,v in r.items()) for r,q in zip(rows, restored))
    actual = dict(sha256=digest(path), rows=len(rows), columns=len(fields))
    if actual != audit["tables"][path.name]:
        raise ValueError(f"Rebuilt output differs from the audited table: {path.name}")


def build(out):
    audit = json.loads(AUDIT.read_bytes())
    out.mkdir(parents=True, exist_ok=True)
    eye = source("eye_metrics.csv", audit)
    potec = source("potec_transfer.csv", audit)
    shifts = source("paired_reading_contrasts.csv", audit)
    peer = source("table_fullpaper_vs_abstract_clarity.csv", audit)
    paired = source("paired_contrasts.csv", audit)
    receipt = source("PHASE1B_VERIFICATION_RECEIPT.json", audit)
    design = [dict(dataset=k, metric=m, value=v) for k,section in
              (("OneStop","eye"),("PoTeC","potec"),("Calibration","calibration"))
              for m,v in receipt[section].items() if type(v) is int]
    selected = source("calibration.json", audit)
    for outcome,params in selected.items():
        if isinstance(params,dict) and "memory" in params:
            design.extend(dict(dataset=outcome,metric=k,value=v) for k,v in zip(
                ("micro_decay","macro_decay","slots"),params["memory"],strict=True))
    write("S1",tagged("OneStop",eye)+tagged("PoTeC",potec)+tagged("paired",shifts)+tagged("design",design), out, audit)
    write("S2",tagged("model",peer)+tagged("paired",paired), out, audit)
    summary = [dict(dataset="OneStop", outcome=r["outcome"], model=r["model"], n=receipt["eye"]["versions"],
                    pearson=r["pearson"], partial_r=r["partial_r"], r2=r["r2"], delta_r2=r["delta_r2"],
                    low=r["delta_lo"], high=r["delta_hi"], p=r["paired_loss_p"], interval_for="delta_r2")
               for r in eye if r["comparison"]=="surfaces" and r["model"] in ("head","plus_head")]
    summary.extend(dict(dataset="PoTeC", outcome=r["target"], model="transfer", n=r["texts"],
                        pearson=r["r"], low=r["low"], high=r["high"], p=r["p_domain_permutation"], interval_for="pearson") for r in potec)
    for r in peer:
        if r["cohort"] not in ("ICLR 2024","PeerRead","ICLR matched coverage") or r["predictor"] not in ("v1","machine"):
            continue
        summary.append(dict(dataset=r["cohort"], outcome=r["outcome"], model=r["scale"]+" "+r["predictor"], n=r["n"],
                            pearson=r["pearson"], partial_spearman=r["partial_spearman"], delta_r2=r["delta_r2"],
                            low=r["delta_lo"], high=r["delta_hi"], p=r["paired_loss_p"], interval_for="delta_r2"))
    write("1",summary, out, audit)
    fixture = source("fixture_summary.csv", audit)
    ranks = source("external_ranking.csv", audit)
    diffs = source("paired_policy_pass_differences.csv", audit)
    write("S3",tagged("fixture",source("fixture_runs.csv", audit))+tagged("fixture summary",fixture)+tagged("external",source("external_rows.csv", audit))+tagged("ranking",ranks)+tagged("paired",diffs), out, audit)
    summaries = [dict(dataset="Harbor",system=r["system"],n=r["n"],passed=r["strict_passed"],
                      pass_rate=Decimal(r["strict_passed"])/Decimal(r["n"])) for r in fixture]
    summaries.extend({k:r[k] for k in ("dataset","system","n","passed","pass_rate","mean_clarity","mean_gain")} for r in ranks)
    write("2",tagged("system",summaries)+tagged("paired",diffs), out, audit)
    cohorts = source("table1_*.csv", audit)
    contrasts = source("table2_*.csv", audit)
    grads = source("table3_*.csv", audit)
    runs = source("stageC_cpt_receipts.json", audit)
    curation = source("stageA_curation_summary.json", audit)
    checkpoints = source("table4_*.csv", audit)
    arms = source("table5_*.csv", audit)
    write("S4",cohorts, out, audit)
    write("S5",contrasts, out, audit)
    write("S6",tagged("curation",[curation])+tagged("recursive curation",[dict(lineage=k,**v) for k,v in runs["gen2_curation"].items()])+tagged("gradient",grads)+tagged("paired",source("table3b_*.csv", audit)), out, audit)
    index = {(r["arm"],str(r["seed"])):r for r in runs["runs"]}
    evaluation = source("stageD_checkpoint_evaluations.json", audit)
    for row in checkpoints:
        row["base_model"]=evaluation["base_model"]
        row.update({"items_"+k:v for k,v in evaluation["benchmark_sizes"].items()})
        if row["arm"] != "Base_Gen0":
            row.update({k:v for k,v in index.pop((row["arm"],row["cpt_training_seed"])).items() if k not in ("arm","seed")})
    assert not index
    write("S7",checkpoints, out, audit)
    write("S8",source("table6_*.csv", audit), out, audit)
    selected = [r for r in contrasts if (r["contrast_id"].startswith("H1_") and r["metric"] in
                ("wmbe_v1_clarity_score","dag_sink_grounding","unbridged_transition_rate")) or
                (r["contrast_id"].startswith("H4_") and r["metric"]=="sent_len_iqr")]
    rows = [dict(analysis="corpus",group=r["description"],metric=r["metric"],estimate=r["ols_full_hc3_beta"],
                 low=r["ols_full_hc3_ci_low"],high=r["ols_full_hc3_ci_high"],p=r["ols_full_hc3_p"]) for r in selected]
    rows.extend(dict(analysis="gradient",group=r["arm"],metric=r["metric"],estimate=r["mean"],low=r["ci_low"],high=r["ci_high"])
                for r in grads if r["metric"]=="l3_to_l1_grad_ratio")
    for r in arms:
        for field in r:
            if field in {k+"_mean" for k in ("short_64tok_nll","local_cloze_acc","long_range_synthesis_gain",
                         "gen_sent_len_iqr","gen_wmbe_v1_clarity","l3_entity_lookback_ratio")}:
                metric=field.removesuffix("_mean")
                rows.append(dict(analysis="checkpoint",group=r["arm"],metric=metric,estimate=r[field],low=r[metric+"_ci_low"],high=r[metric+"_ci_high"]))
    write("3",rows, out, audit)
    source("PHASE2_VERIFICATION_RECEIPT.json", audit)
    print(f"Rebuilt {len(audit['tables'])} byte-identical audited tables in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reproduced/tables")
    args = parser.parse_args()
    if args.output_dir.resolve() == AUDIT.parent:
        parser.error("Choose a separate output directory for rebuilt tables")
    build(args.output_dir)
