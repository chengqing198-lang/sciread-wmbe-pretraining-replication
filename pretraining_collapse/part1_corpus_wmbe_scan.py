"""Part 1: DualScaleWMBE v1 working-memory bottleneck scan across N = 12,177 pretraining documents.

Reads (strictly read-only):
  - Pilot metrics and raw texts from the directory configured by SCIREAD_PILOT_DIR
  - Phase 1B audited `DualScaleWMBE` (`wmbe_v1/dualscale_wmbe.py`)

Produces (inside `pretraining_collapse/tables/` and `data/`):
  - `data/pretraining_12177_wmbe_v1_metrics.parquet`
  - `tables/table1_pretraining_wmbe_cohort_summary.csv`
  - `tables/table2_pretraining_wmbe_controlled_contrasts.csv`
  - `data/staged_cpt_corpora.jsonl` (matched training & held-out evaluation slices for continued pretraining)
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import hashlib
import json
import os
import re
import sys

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
P7_PILOT = Path(os.environ.get("SCIREAD_PILOT_DIR", HERE / "data" / "pilot"))

sys.path.insert(0, str(ROOT))
from wmbe_v1.dualscale_wmbe import DualScaleWMBE  # noqa: E402
from wmbe.classical_baselines import sentences as split_sents  # noqa: E402

_WORKER_READER = None


def standardize_doc_window(text: str, max_paras: int = 16, max_sents: int = 48) -> str:
    """Standardize whole-book/long-paper window to first 16 paragraphs / 48 sentences (8 x W2=6 chunks)."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()][:max_paras]
    kept_paras = []
    total_s = 0
    for p in paras:
        ps = [s.strip() for s in split_sents(p) if s.strip()]
        if not ps:
            continue
        take = ps[: max(0, max_sents - total_s)]
        if take:
            kept_paras.append(" ".join(take))
            total_s += len(take)
        if total_s >= max_sents:
            break
    return "\n\n".join(kept_paras) if kept_paras else text[:8000]


def _score_chunk(texts: list[str]) -> list[dict]:
    global _WORKER_READER
    if _WORKER_READER is None:
        _WORKER_READER = DualScaleWMBE()
    out = []
    for t in texts:
        res = _WORKER_READER.evaluate(standardize_doc_window(t))
        out.append({k: float(res[k]) for k in WMBE_COLS})
    return out

WMBE_COLS = [
    "wmbe_v1_clarity_score",
    "wmbe_v1_regression_risk",
    "wmbe_v1_gaze_duration_load",
    "unbridged_transition_rate",
    "anaphoric_ambiguity_rate",
    "micro_staccato_burst",
    "micro_rhythm_alternation",
    "intra_sentence_decoding_load",
    "macro_retrieval_surprise",
    "recency_slot_pollution",
    "macro_block_continuity",
    "dag_sink_grounding",
]


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    u_stat, _ = mannwhitneyu(x, y, alternative="two-sided")
    return float(2.0 * u_stat / (len(x) * len(y)) - 1.0)


def hc3_ols(df: pd.DataFrame, target: str, treat_col: str, covars: list[str]) -> dict:
    sub = df[[target, treat_col, *covars]].dropna()
    y = sub[target].astype(float)
    if float(np.std(y)) < 1e-12:
        return {"n": int(len(sub)), "beta": 0.0, "se": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0}
    X = sm.add_constant(sub[[treat_col, *covars]].astype(float), has_constant="add")
    res = sm.OLS(y, X).fit(cov_type="HC3")
    ci = res.conf_int().loc[treat_col]
    return {
        "n": int(len(sub)),
        "beta": float(res.params[treat_col]),
        "se": float(res.bse[treat_col]),
        "ci_low": float(ci.iloc[0]),
        "ci_high": float(ci.iloc[1]),
        "p_value": float(res.pvalues[treat_col]),
    }


def cem_diff(df: pd.DataFrame, target: str, treat_col: str) -> tuple[float, int]:
    work = df[[target, treat_col, "n_sent", "flesch_kincaid_grade"]].dropna().copy()
    work["sent_bin"] = pd.cut(work["n_sent"], bins=[4, 8, 12, 18, 28, 50, 1000], labels=False)
    work["fk_bin"] = pd.cut(work["flesch_kincaid_grade"], bins=[-10, 8, 11, 13, 15, 17, 20, 100], labels=False)
    diffs, matched_n = [], 0
    weights = []
    for _, cell in work.groupby(["sent_bin", "fk_bin"], observed=True):
        t = cell.loc[cell[treat_col] == 1, target]
        c = cell.loc[cell[treat_col] == 0, target]
        if len(t) >= 1 and len(c) >= 1:
            diffs.append(float(t.mean() - c.mean()))
            weights.append(len(t))
            matched_n += len(t) + len(c)
    if not weights:
        return float("nan"), 0
    return float(np.average(diffs, weights=weights)), int(matched_n)


def stage_cpt_slices(joined: pd.DataFrame, out_jsonl: Path) -> dict:
    """Deterministically stage balanced training (600/arm) and held-out eval slices for continued pretraining."""
    rng = np.random.default_rng(20261206)

    def pick(mask, n_train: int, n_eval: int, tag: str):
        pool = joined.loc[mask & (joined["n_sent"] >= 6) & (joined["n_words"] >= 90)].copy()
        pool["text"] = pool["text"].map(lambda s: standardize_doc_window(s, max_paras=10, max_sents=28))
        pool["doc_sha256"] = pool["text"].map(lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest())
        pool = pool.drop_duplicates("doc_sha256").sort_values("doc_sha256").reset_index(drop=True)
        if len(pool) < n_train + n_eval:
            raise ValueError(f"Insufficient pool for {tag}: {len(pool)} < {n_train + n_eval}")
        order = rng.permutation(len(pool))
        tr = pool.iloc[order[:n_train]].assign(split="train", cpt_arm=tag)
        ev = pool.iloc[order[n_train : n_train + n_eval]].assign(split="eval", cpt_arm=tag)
        return pd.concat([tr, ev], ignore_index=True)

    # Arm H: High-structure pre-2023 STEM & academic human texts
    arm_h = pick(
        joined["cohort"].isin(["A1_Pre2022_STEM_arXiv_Human", "A2_SlimPajama_Raw_ArXiv", "A5_Agentlans_Human_Wiki_ArXiv"]),
        n_train=600,
        n_eval=200,
        tag="arm_H_human",
    )
    # Arm S: Raw synthetic textbook passages (Cosmopedia Stanford + OpenStax + WebSamplesV2)
    arm_s = pick(
        joined["cohort"].isin(["C1_Cosmopedia_Stanford", "C2_Cosmopedia_OpenStax", "C3_Cosmopedia_WebSamplesV2"]),
        n_train=600,
        n_eval=120,
        tag="arm_S_synthetic",
    )
    # Arm M: Full-window LLM readability judge highest-rated pool (Meta-rater Score 4-5)
    arm_m = pick(
        joined["cohort"].isin(["B1_MetaRater_ArXiv", "B2_MetaRater_Book", "B3_MetaRater_Web"])
        & (joined["judge_score"] >= 4.0),
        n_train=600,
        n_eval=120,
        tag="arm_M_metarater",
    )

    staged = pd.concat([arm_h, arm_s, arm_m], ignore_index=True)
    keep_cols = [
        "cpt_arm", "split", "cohort", "idx", "doc_sha256", "n_sent", "n_words",
        "flesch_kincaid_grade", "sent_len_iqr", "para_terminal_disconnected",
        "wmbe_v1_clarity_score", "unbridged_transition_rate", "recency_slot_pollution", "text",
    ]
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for rec in staged[keep_cols].to_dict(orient="records"):
            clean = {k: (None if isinstance(v, float) and not np.isfinite(v) else v) for k, v in rec.items()}
            fh.write(json.dumps(clean, ensure_ascii=False, allow_nan=False) + "\n")

    return {
        "total_records": int(len(staged)),
        "counts": {
            f"{arm}_{sp}": int(len(g))
            for (arm, sp), g in staged.groupby(["cpt_arm", "split"])
        },
        "sha256": hashlib.sha256(out_jsonl.read_bytes()).hexdigest(),
    }


def main():
    metrics = pd.read_parquet(P7_PILOT / "pretraining_collapse_doc_metrics.parquet")
    raw = pd.read_parquet(P7_PILOT / "work" / "streamed_raw_cohorts_v2.parquet")
    joined = metrics.merge(
        raw[["cohort", "idx", "text"]],
        on=["cohort", "idx"],
        how="inner",
        validate="one_to_one",
    )
    if len(joined) != 12177:
        raise RuntimeError(f"Expected 12,177 joined pretraining documents, got {len(joined)}")

    data_dir = HERE / "data"
    tab_dir = HERE / "tables"
    data_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)

    parquet_out = data_dir / "pretraining_12177_wmbe_v1_metrics.parquet"
    if parquet_out.is_file():
        cached_df = pd.read_parquet(parquet_out)
        if len(cached_df) == 12177 and all(c in cached_df.columns for c in WMBE_COLS):
            full = cached_df.merge(
                raw[["cohort", "idx", "text"]],
                on=["cohort", "idx"],
                how="inner",
                validate="one_to_one",
            )
        else:
            full = None
    else:
        full = None

    if full is None:
        texts_all = joined["text"].tolist()
        chunks = [texts_all[i : i + 400] for i in range(0, len(texts_all), 400)]
        wmbe_rows = []
        with ProcessPoolExecutor(max_workers=8) as pool:
            for batch_res in pool.map(_score_chunk, chunks):
                wmbe_rows.extend(batch_res)
        wmbe_df = pd.DataFrame(wmbe_rows)
        full = pd.concat([joined.reset_index(drop=True), wmbe_df], axis=1)
        full.drop(columns=["text"]).to_parquet(parquet_out, index=False)

    # Table 1: Cohort-level summary across all 18 cohorts
    summary_cols = [
        "n_sent", "n_words", "flesch_kincaid_grade", "sent_len_iqr",
        "para_terminal_disconnected", *WMBE_COLS,
    ]
    cohort_rows = []
    for (arm_group, cohort), grp in full.groupby(["arm_group", "cohort"], sort=True):
        row = {"arm_group": arm_group, "cohort": cohort, "n_docs": int(len(grp))}
        for col in summary_cols:
            vals = grp[col].dropna().to_numpy(dtype=float)
            row[f"{col}_mean"] = float(np.mean(vals))
            row[f"{col}_sd"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        cohort_rows.append(row)
    pd.DataFrame(cohort_rows).to_csv(tab_dir / "table1_pretraining_wmbe_cohort_summary.csv", index=False)

    # Table 2: Confounder-controlled WMBE v1 contrasts (H1..H4)
    full["log_n_sent"] = np.log(full["n_sent"].astype(float))
    contrasts = []

    def run_contrast(cid: str, label: str, sub: pd.DataFrame):
        for metric in [
            "wmbe_v1_clarity_score",
            "wmbe_v1_regression_risk",
            "unbridged_transition_rate",
            "recency_slot_pollution",
            "macro_retrieval_surprise",
            "dag_sink_grounding",
            "sent_len_iqr",
        ]:
            t_vals = sub.loc[sub["treat"] == 1, metric].dropna().to_numpy(dtype=float)
            c_vals = sub.loc[sub["treat"] == 0, metric].dropna().to_numpy(dtype=float)
            _, mw_p = mannwhitneyu(t_vals, c_vals, alternative="two-sided")
            cd = cliffs_delta(t_vals, c_vals)
            cem_d, cem_n = cem_diff(sub, metric, "treat")
            ols1 = hc3_ols(sub, metric, "treat", ["log_n_sent", "flesch_kincaid_grade"])
            ols2 = hc3_ols(sub, metric, "treat", ["log_n_sent", "flesch_kincaid_grade", "mean_sent_words"])
            contrasts.append({
                "contrast_id": cid,
                "description": label,
                "metric": metric,
                "n_treat": int(len(t_vals)),
                "n_ctrl": int(len(c_vals)),
                "mean_treat": float(np.mean(t_vals)),
                "mean_ctrl": float(np.mean(c_vals)),
                "raw_diff": float(np.mean(t_vals) - np.mean(c_vals)),
                "mannwhitney_p": float(mw_p),
                "cliffs_delta": cd,
                "cem_diff": cem_d,
                "cem_matched_n": cem_n,
                "ols_fk_len_beta": ols1["beta"],
                "ols_fk_len_ci_low": ols1["ci_low"],
                "ols_fk_len_ci_high": ols1["ci_high"],
                "ols_fk_len_p": ols1["p_value"],
                "ols_full_hc3_beta": ols2["beta"],
                "ols_full_hc3_ci_low": ols2["ci_low"],
                "ols_full_hc3_ci_high": ols2["ci_high"],
                "ols_full_hc3_p": ols2["p_value"],
            })

    # H1: Cosmopedia Textbook (Stanford + OpenStax) vs Pre-2022 STEM Human
    h1 = full.loc[full["cohort"].isin(["C1_Cosmopedia_Stanford", "C2_Cosmopedia_OpenStax", "A1_Pre2022_STEM_arXiv_Human"])].copy()
    h1["treat"] = h1["cohort"].str.startswith("C").astype(int)
    run_contrast("H1_Cosmopedia_Textbook_vs_STEM_Human", "Cosmopedia (Stanford+OpenStax) vs Pre-2022 STEM Human", h1)

    # H2: All Cosmopedia (Stanford+OpenStax+WebSamplesV2) vs Unfiltered Human Pool (STEM + SlimPajama Web + FineWeb Score3 Pre2023)
    h2 = full.loc[full["cohort"].isin([
        "C1_Cosmopedia_Stanford", "C2_Cosmopedia_OpenStax", "C3_Cosmopedia_WebSamplesV2",
        "A1_Pre2022_STEM_arXiv_Human", "A4_SlimPajama_Raw_Web", "D_FineWebEdu_Score3_Pre2023",
    ])].copy()
    h2["treat"] = h2["cohort"].str.startswith("C").astype(int)
    run_contrast("H2_All_Cosmopedia_vs_Human_Pool", "All Cosmopedia cohorts vs Human Reference Pool", h2)

    # H3: Meta-rater LLM Judge Score 5 vs Score 1-3 within Web
    h3 = full.loc[(full["cohort"] == "B3_MetaRater_Web") & (full["judge_score"].isin([1, 2, 3, 5]))].copy()
    h3["treat"] = (h3["judge_score"] == 5).astype(int)
    run_contrast("H3_MetaRater_Web_Score5_vs_Score1to3", "Meta-rater Web Score 5 vs Score 1-3", h3)

    # H4: FineWeb-Edu 2025 Crawl vs Pre-2023 Crawls
    h4 = full.loc[full["cohort"].str.startswith("D_FineWebEdu_")].copy()
    h4["treat"] = h4["cohort"].str.endswith("Post2025").astype(int)
    run_contrast("H4_FineWebEdu_2025_vs_Pre2023", "FineWeb-Edu 2025 Crawl vs Pre-2023 Crawls", h4)

    pd.DataFrame(contrasts).to_csv(tab_dir / "table2_pretraining_wmbe_controlled_contrasts.csv", index=False)

    stage_meta = stage_cpt_slices(full, data_dir / "staged_cpt_corpora.jsonl")
    (data_dir / "part1_scan_receipt.json").write_text(
        json.dumps(
            {
                "n_documents": int(len(full)),
                "parquet_sha256": hashlib.sha256(parquet_out.read_bytes()).hexdigest(),
                "staged_cpt": stage_meta,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Part 1 complete:", len(full), "docs scored; staged CPT:", stage_meta["counts"])


if __name__ == "__main__":
    main()
