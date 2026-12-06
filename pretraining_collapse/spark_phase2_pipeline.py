"""Phase 2 Causal Pipeline: Synthetic Pretraining Collapse, Gradient Starvation & SciEdit-RLVR Curation.

Author: Chenchen Wang (ORCID: 0009-0005-4884-3861, wangchengzhi22@mails.ucas.ac.cn)

Supports two deterministic execution modes:
  - `--mode smoke`: Fast (<60 s) local verification on a tiny synthetic Qwen2 causal LM and toy rewriter.
  - `--mode full`: Production causal mid-training / continued pretraining on `Qwen/Qwen2.5-1.5B` with
    authentic `SciEdit-RLVR Arm 3` (`Qwen/Qwen2.5-7B-Instruct` + trained `arm3` LoRA) corpus curation,
    3 independent seeds (`42, 137, 2026`), recursive Generation-2 (`Gen 1 -> Gen 2`) synthesis,
    short-vs-long structural dissociation benchmarks, and exact `eager`-attention `L2/L3` probing.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Initialize CUDA visibility before importing CPU-only WMBE modules that clear CUDA_VISIBLE_DEVICES
_ORIG_CUDA_ENV = os.environ.get("CUDA_VISIBLE_DEVICES")
_PREINIT_CUDA = torch.cuda.is_available()

HERE = Path(__file__).resolve().parent


ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from wmbe_v1.dualscale_wmbe import DualScaleWMBE, EXCLUDED  # noqa: E402
from wmbe.classical_baselines import WORD, sentences as split_sents  # noqa: E402
from pretraining_collapse import gate0_invariants as gate0_mod
if _ORIG_CUDA_ENV is None:
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)
else:
    os.environ["CUDA_VISIBLE_DEVICES"] = _ORIG_CUDA_ENV

GENERIC_RE = re.compile(
    r"\b(?:overall|taken together|collectively|in summary|in conclusion|crucial|essential|vital|pivotal)\b"
    r"|,\s*highlighting\b",
    re.I,
)
SEEDS_FULL = (42, 137, 2026)
SEEDS_SMOKE = (42, 137)


def sanitize_json(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    return obj


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(sanitize_json(payload), ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        tmp.write(text)
        tmp.flush()
        os.fsync(tmp.fileno())
    tmp_path.replace(path)


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
        for row in rows:
            tmp.write(json.dumps(sanitize_json(row), ensure_ascii=False, allow_nan=False) + "\n")
        tmp.flush()
        os.fsync(tmp.fileno())
    tmp_path.replace(path)


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def content_entities(sent: str) -> set[str]:
    words = WORD.findall(sent.lower())
    return {w for w in words if len(w) >= 4 and w not in EXCLUDED and any(c.isalpha() for c in w)}


class DiscourseJudge:
    """Deterministic evaluator combining 1D prose rhythm, paragraph DAG closure, and DualScaleWMBE v1."""

    def __init__(self, calibration_path: Path | None = None):
        cal = json.loads(calibration_path.read_bytes()) if calibration_path is not None else None
        self.wmbe = DualScaleWMBE(cal)

    def score(self, text: str) -> dict:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
        all_sents: list[str] = []
        para_ungrounded = []
        for para in paragraphs:
            ps = [s.strip() for s in split_sents(para) if WORD.findall(s)]
            all_sents.extend(ps)
            if len(ps) >= 4:
                earlier = set().union(*(content_entities(s) for s in ps[:-1]))
                last = content_entities(ps[-1])
                para_ungrounded.append(0.0 if (earlier & last) else 1.0)
        if not para_ungrounded and len(all_sents) >= 4:
            earlier = set().union(*(content_entities(s) for s in all_sents[:-1]))
            last = content_entities(all_sents[-1])
            para_ungrounded.append(0.0 if (earlier & last) else 1.0)

        lens = [len(WORD.findall(s)) for s in all_sents]
        n_sent = len(lens)
        n_words = int(sum(lens))
        if n_sent >= 2:
            q75, q25 = np.percentile(lens, [75, 25])
            iqr = float(q75 - q25)
        else:
            iqr = 0.0
        short_share = float(np.mean([w <= 16 for w in lens])) if lens else 0.0
        if n_sent >= 3:
            in_band = [20 <= w <= 32 for w in lens]
            run3 = float(np.mean([in_band[i] and in_band[i + 1] and in_band[i + 2] for i in range(n_sent - 2)]))
        else:
            run3 = 0.0
        ungrounded = float(np.mean(para_ungrounded)) if para_ungrounded else 0.0

        wm = self.wmbe.evaluate(text)
        return {
            "n_sent": int(n_sent),
            "n_words": n_words,
            "sent_len_iqr": iqr,
            "short_le16_share": short_share,
            "monotone_run3_rate": run3,
            "para_terminal_disconnected": ungrounded,
            "wmbe_v1_clarity_score": float(wm["wmbe_v1_clarity_score"]),
            "wmbe_v1_regression_risk": float(wm["wmbe_v1_regression_risk"]),
            "wmbe_v1_gaze_duration_load": float(wm["wmbe_v1_gaze_duration_load"]),
            "unbridged_transition_rate": float(wm["unbridged_transition_rate"]),
            "anaphoric_ambiguity_rate": float(wm["anaphoric_ambiguity_rate"]),
            "recency_slot_pollution": float(wm["recency_slot_pollution"]),
            "macro_retrieval_surprise": float(wm["macro_retrieval_surprise"]),
            "dag_sink_grounding": float(wm["dag_sink_grounding"]),
        }


def anchors_conserved(source: str, candidate: str) -> bool:
    """Strict Gate-0 multiset conservation of numbers, bound units, statistical relations, and citations."""
    if not candidate.strip():
        return False
    if gate0_mod.WRAPPER.search(candidate) and not gate0_mod.WRAPPER.search(source):
        return False
    a = gate0_mod.extract_invariants(source)
    b = gate0_mod.extract_invariants(candidate)
    if a["word_count"] > 0:
        ratio = b["word_count"] / a["word_count"]
        if not (0.62 <= ratio <= 1.48):
            return False
    return all(a[k] == b[k] for k in ("numbers", "units", "statistics", "citations"))


def editing_messages(text: str) -> list[dict]:
    return [
        {
            "role": "user",
            "content": (
                "Edit this scientific passage for clear discourse and natural sentence rhythm. "
                "Preserve every claim, quantity, unit, statistical relation and citation. "
                "Return only the edited passage.\n\n" + text
            ),
        }
    ]


def curation_objective(metrics: dict) -> float:
    return (
        metrics["wmbe_v1_clarity_score"]
        + 0.012 * min(metrics["sent_len_iqr"], 24.0)
        + 0.14 * metrics["dag_sink_grounding"]
        - 0.16 * metrics["para_terminal_disconnected"]
        - 0.12 * metrics["monotone_run3_rate"]
        - 0.10 * metrics["recency_slot_pollution"]
    )


def deterministic_smoke_rewrite(text: str) -> str:
    """Fast CPU-safe structural rewrite used solely in `--mode smoke` unit verification."""
    sents = [s.strip() for s in split_sents(text) if s.strip()]
    if len(sents) < 4:
        return text
    roots = sorted(content_entities(sents[0]), key=len, reverse=True)
    anchor_term = roots[0] if roots else "mechanism"
    # Break a monotone run safely and ground the closing sentence on the opening entity without touching digits
    out = list(sents)
    if len(WORD.findall(out[1])) > 22 and "," in out[1] and not re.search(r"\d", out[1]):
        left, right = out[1].split(",", 1)
        if len(WORD.findall(left)) >= 6 and len(WORD.findall(right)) >= 6:
            out[1] = left.strip() + "."
            out.insert(2, "Consequently, " + right.strip())
    last = out[-1]
    last = re.sub(r"^(?:Overall|In summary|Taken together),\s*", "Specifically, ", last, flags=re.I)
    if anchor_term.lower() not in last.lower() and last.endswith("."):
        last = last[:-1] + f" regarding {anchor_term}."
    out[-1] = last
    return " ".join(out)


def curate_passages_with_arm3(
    records: list[dict],
    judge: DiscourseJudge,
    mode: str,
    arm3_adapter_dir: Path | None,
    out_jsonl: Path,
    batch_size: int = 48,
    single_greedy_pass: bool = False,
) -> dict:
    """Curate synthetic passages with SciEdit-RLVR Arm 3 + Gate-0 & DualScaleWMBE verifier selection."""
    if out_jsonl.is_file():
        cached = read_jsonl(out_jsonl)
        if len(cached) == len(records) and [r["doc_sha256"] for r in cached] == [r["doc_sha256"] for r in records]:
            return summarize_curation(cached)

    if mode == "smoke":
        curated = []
        for rec in records:
            src = rec["text"]
            base_m = judge.score(src)
            cand = deterministic_smoke_rewrite(src)
            ok = anchors_conserved(src, cand)
            cand_m = judge.score(cand) if ok else base_m
            use_cand = ok and (curation_objective(cand_m) > curation_objective(base_m))
            chosen = cand if use_cand else src
            chosen_m = cand_m if use_cand else base_m
            curated.append({
                **rec,
                "source_text": src,
                "text": chosen,
                "accepted_edit": bool(use_cand),
                "gate0_conserved": anchors_conserved(src, chosen),
                "before_iqr": base_m["sent_len_iqr"],
                "after_iqr": chosen_m["sent_len_iqr"],
                "before_wmbe": base_m["wmbe_v1_clarity_score"],
                "after_wmbe": chosen_m["wmbe_v1_clarity_score"],
                "before_ungrounded": base_m["para_terminal_disconnected"],
                "after_ungrounded": chosen_m["para_terminal_disconnected"],
            })
        atomic_jsonl(out_jsonl, curated)
        return summarize_curation(curated)

    # Full mode on NVIDIA GB10: load Qwen2.5-7B-Instruct + trained Arm 3 LoRA and merge
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if arm3_adapter_dir is None or not (arm3_adapter_dir / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Trained Arm 3 adapter not found at {arm3_adapter_dir}")

    rewriter_model = os.environ.get("SCIREAD_REWRITER_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    tok = AutoTokenizer.from_pretrained(rewriter_model, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = sorted({i for i in (tok.eos_token_id, im_end) if isinstance(i, int) and i >= 0})
    base = AutoModelForCausalLM.from_pretrained(
        rewriter_model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": "cuda:0"},
    )
    peft_m = PeftModel.from_pretrained(base, str(arm3_adapter_dir))
    model = peft_m.merge_and_unload().eval()

    order = sorted(range(len(records)), key=lambda i: len(records[i]["text"]))
    candidates_by_idx: list[list[str]] = [[] for _ in records]

    for b_num, start in enumerate(range(0, len(order), batch_size), 1):
        chunk = order[start : start + batch_size]
        texts = [records[i]["text"] for i in chunk]
        prompts = [
            tok.apply_chat_template(editing_messages(t), tokenize=False, add_generation_prompt=True)
            for t in texts
        ]
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
        max_words = max(len(t.split()) for t in texts)
        budget = min(448 if single_greedy_pass else 640, max(180, int(1.40 * max_words) + 48))
        with torch.inference_mode():
            out_g = model.generate(
                **enc,
                do_sample=False,
                max_new_tokens=budget,
                eos_token_id=eos_ids,
                pad_token_id=tok.pad_token_id,
            )
            dec_g = tok.batch_decode(out_g[:, enc.input_ids.shape[1] :], skip_special_tokens=True)
            if single_greedy_pass:
                for idx, g_txt in zip(chunk, dec_g, strict=True):
                    candidates_by_idx[idx] = [g_txt.strip()]
            else:
                torch.manual_seed(20261206 + start)
                out_s = model.generate(
                    **enc,
                    do_sample=True,
                    temperature=0.58,
                    top_p=0.92,
                    max_new_tokens=budget,
                    eos_token_id=eos_ids,
                    pad_token_id=tok.pad_token_id,
                )
                dec_s = tok.batch_decode(out_s[:, enc.input_ids.shape[1] :], skip_special_tokens=True)
                for idx, g_txt, s_txt in zip(chunk, dec_g, dec_s, strict=True):
                    candidates_by_idx[idx] = [g_txt.strip(), s_txt.strip()]
        print(f"  [Arm3 Curation] batch {b_num}/{math.ceil(len(order)/batch_size)} ({start+len(chunk)}/{len(order)}) done", flush=True)

    del model, peft_m, base
    gc.collect()
    torch.cuda.empty_cache()

    curated = []
    for rec, cands in zip(records, candidates_by_idx, strict=True):
        src = rec["text"]
        base_m = judge.score(src)
        best_txt = src
        best_m = base_m
        best_obj = curation_objective(base_m)
        accepted = False
        for cand in cands:
            if not cand or cand == src:
                continue
            if not anchors_conserved(src, cand):
                continue
            cm = judge.score(cand)
            obj = curation_objective(cm)
            if obj > best_obj + 1e-6:
                best_txt = cand
                best_m = cm
                best_obj = obj
                accepted = True
        curated.append({
            **rec,
            "source_text": src,
            "text": best_txt,
            "accepted_edit": accepted,
            "gate0_conserved": anchors_conserved(src, best_txt),
            "before_iqr": base_m["sent_len_iqr"],
            "after_iqr": best_m["sent_len_iqr"],
            "before_wmbe": base_m["wmbe_v1_clarity_score"],
            "after_wmbe": best_m["wmbe_v1_clarity_score"],
            "before_ungrounded": base_m["para_terminal_disconnected"],
            "after_ungrounded": best_m["para_terminal_disconnected"],
        })
    atomic_jsonl(out_jsonl, curated)
    return summarize_curation(curated)


def summarize_curation(curated: list[dict]) -> dict:
    return {
        "n_passages": len(curated),
        "accepted_rate": float(np.mean([r["accepted_edit"] for r in curated])),
        "gate0_conservation_rate": float(np.mean([r["gate0_conserved"] for r in curated])),
        "mean_before_iqr": float(np.mean([r["before_iqr"] for r in curated])),
        "mean_after_iqr": float(np.mean([r["after_iqr"] for r in curated])),
        "mean_before_wmbe": float(np.mean([r["before_wmbe"] for r in curated])),
        "mean_after_wmbe": float(np.mean([r["after_wmbe"] for r in curated])),
        "mean_before_ungrounded": float(np.mean([r["before_ungrounded"] for r in curated])),
        "mean_after_ungrounded": float(np.mean([r["after_ungrounded"] for r in curated])),
    }


def conditional_span_nll(model: nn.Module, prefix_ids: list[int], target_ids: list[int], device: torch.device) -> float:
    """Exact per-token negative log-likelihood (nats) on `target_ids` conditioned on `prefix_ids`."""
    seq = prefix_ids + target_ids
    x = torch.tensor([seq], dtype=torch.long, device=device)
    logits = model(input_ids=x).logits[0]
    start = max(0, len(prefix_ids) - 1)
    end = len(seq) - 1
    pred_logits = logits[start:end].float()
    gold = x[0, start + 1 : end + 1]
    # If prefix_ids was empty, first token has no predictor; here prefix_ids is always non-empty
    if len(prefix_ids) == 0:
        return float(F.cross_entropy(logits[:-1].float(), x[0, 1:], reduction="mean").item())
    return float(F.cross_entropy(pred_logits, gold, reduction="mean").item())


def measure_gradient_starvation(
    model: nn.Module,
    tokenizer,
    corpora: dict[str, list[dict]],
    max_docs_per_arm: int,
    device: torch.device,
) -> dict:
    """Measure long-range NLL credit assignment & upper-QK vs lower-MLP terminal gradient ratio."""
    model.eval()
    layers = list(model.model.layers)
    n_layers = len(layers)
    bot_idx = list(range(0, max(1, n_layers // 3)))
    top_idx = list(range(n_layers - max(1, n_layers // 3), n_layers))

    for p in model.parameters():
        p.requires_grad_(False)
    tracked_top: list[nn.Parameter] = []
    tracked_bot: list[nn.Parameter] = []
    for i in top_idx:
        for proj in ("q_proj", "k_proj"):
            w = getattr(layers[i].self_attn, proj).weight
            w.requires_grad_(True)
            tracked_top.append(w)
    for i in bot_idx:
        for proj in ("gate_proj", "up_proj", "down_proj"):
            w = getattr(layers[i].mlp, proj).weight
            w.requires_grad_(True)
            tracked_bot.append(w)

    rows = []
    summary = {}
    for arm_name, docs in corpora.items():
        eligible = []
        for d in docs:
            sents = [s.strip() for s in split_sents(d["text"]) if len(WORD.findall(s)) >= 4]
            if len(sents) >= 6:
                eligible.append((d["doc_sha256"], sents))
            if len(eligible) >= max_docs_per_arm:
                break

        arm_gains, arm_ratios, arm_top, arm_bot = [], [], [], []
        for doc_hash, sents in eligible:
            full_prefix = " ".join(sents[:-1]) + " "
            local_prefix = " ".join(sents[-3:-1]) + " "
            closing = sents[-1]
            p_full = tokenizer.encode(full_prefix, add_special_tokens=False)[-768:]
            p_loc = tokenizer.encode(local_prefix, add_special_tokens=False)[-256:]
            t_ids = tokenizer.encode(closing, add_special_tokens=False)[:128]
            if len(p_full) < 8 or len(p_loc) < 4 or len(t_ids) < 4:
                continue

            with torch.no_grad():
                nll_loc = conditional_span_nll(model, p_loc, t_ids, device)

            model.zero_grad(set_to_none=True)
            seq = p_full + t_ids
            x = torch.tensor([seq], dtype=torch.long, device=device)
            logits = model(input_ids=x).logits[0]
            s_idx = len(p_full) - 1
            e_idx = len(seq) - 1
            loss_full = F.cross_entropy(logits[s_idx:e_idx].float(), x[0, s_idx + 1 : e_idx + 1], reduction="mean")
            loss_full.backward()

            top_sq = sum(float(w.grad.float().pow(2).sum().item()) for w in tracked_top if w.grad is not None)
            bot_sq = sum(float(w.grad.float().pow(2).sum().item()) for w in tracked_bot if w.grad is not None)
            top_norm = math.sqrt(top_sq)
            bot_norm = math.sqrt(bot_sq)
            ratio = top_norm / (bot_norm + 1e-12)
            gain = float(nll_loc - loss_full.item())

            arm_gains.append(gain)
            arm_ratios.append(ratio)
            arm_top.append(top_norm)
            arm_bot.append(bot_norm)
            rows.append({
                "arm": arm_name,
                "doc_sha256": doc_hash,
                "nll_full": float(loss_full.item()),
                "nll_local2": nll_loc,
                "long_range_nll_gain": gain,
                "upper_qk_grad_norm": top_norm,
                "lower_mlp_grad_norm": bot_norm,
                "l3_to_l1_grad_ratio": ratio,
            })
        summary[arm_name] = {
            "n_passages": len(arm_gains),
            "long_range_nll_gain_mean": float(np.mean(arm_gains)),
            "long_range_nll_gain_se": float(np.std(arm_gains, ddof=1) / math.sqrt(max(1, len(arm_gains)))),
            "l3_to_l1_grad_ratio_mean": float(np.mean(arm_ratios)),
            "l3_to_l1_grad_ratio_se": float(np.std(arm_ratios, ddof=1) / math.sqrt(max(1, len(arm_ratios)))),
            "upper_qk_grad_norm_mean": float(np.mean(arm_top)),
            "lower_mlp_grad_norm_mean": float(np.mean(arm_bot)),
        }

    model.zero_grad(set_to_none=True)
    for p in model.parameters():
        p.requires_grad_(False)
    return {"summary": summary, "rows": rows}


def pack_exact_token_blocks(texts: list[str], tokenizer, seq_len: int, total_tokens: int, seed: int) -> torch.Tensor:
    """Pack shuffled document token streams into an exact number of fixed-length blocks for strict budget parity."""
    rng = np.random.default_rng(seed)
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    n_blocks = max(2, total_tokens // seq_len)
    needed = n_blocks * seq_len
    stream: list[int] = []
    epoch = 0
    while len(stream) < needed:
        perm = rng.permutation(len(texts))
        for idx in perm:
            ids = tokenizer.encode(texts[int(idx)], add_special_tokens=False)
            if ids:
                stream.extend(ids)
                stream.append(eos)
            if len(stream) >= needed:
                break
        epoch += 1
        if epoch > 50 and not stream:
            raise ValueError("Empty token stream during block packing")
    arr = np.asarray(stream[:needed], dtype=np.int64).reshape(n_blocks, seq_len)
    return torch.from_numpy(arr)


from types import SimpleNamespace


class TinySelfAttn(nn.Module):
    def __init__(self, hidden: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)

    def forward(self, x: torch.Tensor):
        b, t, h = x.shape
        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        causal = torch.triu(torch.ones(t, t, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal, -1e9)
        att = F.softmax(scores, dim=-1)
        ctx = (att @ v).transpose(1, 2).contiguous().view(b, t, h)
        return self.o_proj(ctx), att


class TinyMLP(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyBlock(nn.Module):
    def __init__(self, hidden: int, inter: int, n_heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden)
        self.self_attn = TinySelfAttn(hidden, n_heads)
        self.ln2 = nn.LayerNorm(hidden)
        self.mlp = TinyMLP(hidden, inter)

    def forward(self, x: torch.Tensor):
        a_out, att = self.self_attn(self.ln1(x))
        x = x + a_out
        x = x + self.mlp(self.ln2(x))
        return x, att


class TinyQwen2Fallback(nn.Module):
    """Pure-PyTorch causal Transformer matching Qwen2 module layout for offline smoke testing."""

    def __init__(self, vocab_size: int = 2048, hidden: int = 64, inter: int = 128, n_layers: int = 6, n_heads: int = 4):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=vocab_size, hidden_size=hidden, num_hidden_layers=n_layers)
        self.embed = nn.Embedding(vocab_size, hidden)
        self.model = SimpleNamespace()
        self._layers = nn.ModuleList([TinyBlock(hidden, inter, n_heads) for _ in range(n_layers)])
        self.model.layers = self._layers
        self.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, labels=None, output_attentions: bool = False, output_hidden_states: bool = False, use_cache: bool = False):
        h = self.embed(input_ids)
        h_list = [h] if output_hidden_states else None
        a_list = [] if output_attentions else None
        for blk in self._layers:
            h, att = blk(h)
            if output_hidden_states:
                h_list.append(h)
            if output_attentions:
                a_list.append(att)
        logits = self.lm_head(self.norm(h))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))
        return SimpleNamespace(logits=logits, loss=loss, attentions=a_list, hidden_states=h_list)

    @torch.inference_mode()
    def generate(self, input_ids: torch.Tensor, attention_mask=None, do_sample: bool = True, temperature: float = 0.7, top_p: float = 0.9, repetition_penalty: float = 1.0, max_new_tokens: int = 32, pad_token_id: int = 0):
        cur = input_ids.clone()
        for _ in range(max_new_tokens):
            logits = self.forward(cur[:, -256:]).logits[:, -1, :] / max(temperature, 1e-4)
            if do_sample:
                probs = F.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
            else:
                nxt = logits.argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
        return cur


class NativeLoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, r: int, alpha: int):
        super().__init__()
        self.base = base_linear
        self.base.weight.requires_grad_(False)
        self.scale = alpha / r
        self.lora_a = nn.Parameter(torch.randn(r, base_linear.in_features, device=base_linear.weight.device) * 0.02)
        self.lora_b = nn.Parameter(torch.zeros(base_linear.out_features, r, device=base_linear.weight.device))

    @property
    def weight(self):
        return self.base.weight

    def merge(self) -> nn.Linear:
        out = nn.Linear(self.base.in_features, self.base.out_features, bias=False, device=self.base.weight.device, dtype=self.base.weight.dtype)
        with torch.no_grad():
            out.weight.copy_(self.base.weight + (self.lora_b @ self.lora_a) * self.scale)
        return out

    def forward(self, x: torch.Tensor):
        return self.base(x) + (x @ self.lora_a.T @ self.lora_b.T) * self.scale


def inject_native_lora(model: TinyQwen2Fallback, r: int, alpha: int) -> TinyQwen2Fallback:
    for p in model.parameters():
        p.requires_grad_(False)
    for blk in model._layers:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(blk.self_attn, name, NativeLoRALinear(getattr(blk.self_attn, name), r, alpha))
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(blk.mlp, name, NativeLoRALinear(getattr(blk.mlp, name), r, alpha))
    return model


def save_native_lora(model: TinyQwen2Fallback, save_dir: Path, r: int) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    state = {k: v.cpu() for k, v in model.state_dict().items() if "lora_" in k}
    torch.save(state, save_dir / "native_lora.pt")
    atomic_json(save_dir / "adapter_config.json", {"backend": "native_lora", "r": r, "alpha": 2 * r})


def load_native_lora_merged(base: TinyQwen2Fallback, ckpt_dir: Path) -> TinyQwen2Fallback:
    cfg = json.loads((ckpt_dir / "adapter_config.json").read_text(encoding="utf-8"))
    inject_native_lora(base, cfg["r"], cfg["alpha"])
    state = torch.load(ckpt_dir / "native_lora.pt", map_location="cpu", weights_only=True)
    base.load_state_dict(state, strict=False)
    for blk in base._layers:
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(blk.self_attn, name, getattr(blk.self_attn, name).merge())
        for name in ("gate_proj", "up_proj", "down_proj"):
            setattr(blk.mlp, name, getattr(blk.mlp, name).merge())
    return base.eval()


def train_cpt_lora(
    base_model_factory,
    tokenizer,
    texts: list[str],
    seed: int,
    seq_len: int,
    token_budget: int,
    batch_size: int,
    lr: float,
    lora_r: int,
    device: torch.device,
    save_dir: Path,
) -> dict:
    """Train all-linear LoRA continued pretraining under exact token-budget parity."""
    if (save_dir / "cpt_receipt.json").is_file() and (save_dir / "adapter_config.json").is_file():
        return json.loads((save_dir / "cpt_receipt.json").read_text(encoding="utf-8"))

    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    blocks = pack_exact_token_blocks(texts, tokenizer, seq_len=seq_len, total_tokens=token_budget, seed=seed)
    base = base_model_factory(attn_impl="sdpa" if device.type == "cuda" else "eager")
    use_native = isinstance(base, TinyQwen2Fallback)
    if use_native:
        peft_model = inject_native_lora(base, r=lora_r, alpha=2 * lora_r)
    else:
        from peft import LoraConfig, get_peft_model
        cfg = LoraConfig(
            r=lora_r,
            lora_alpha=2 * lora_r,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            task_type="CAUSAL_LM",
        )
        peft_model = get_peft_model(base, cfg)
    peft_model.train()

    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    n_blocks = blocks.size(0)
    n_steps = math.ceil(n_blocks / batch_size)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps), eta_min=lr * 0.1)

    t0 = time.perf_counter()
    losses = []
    for start in range(0, n_blocks, batch_size):
        batch = blocks[start : start + batch_size].to(device)
        opt.zero_grad(set_to_none=True)
        out = peft_model(input_ids=batch, labels=batch)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
        opt.step()
        sched.step()
        losses.append(float(loss.item()))

    save_dir.mkdir(parents=True, exist_ok=True)
    if use_native:
        save_native_lora(peft_model, save_dir, lora_r)
    else:
        peft_model.save_pretrained(str(save_dir))
    receipt = {
        "seed": seed,
        "n_blocks": int(n_blocks),
        "seq_len": int(seq_len),
        "exact_tokens_trained": int(n_blocks * seq_len),
        "optimizer_steps": int(n_steps),
        "initial_loss": float(np.mean(losses[: max(1, len(losses) // 5)])),
        "final_loss": float(np.mean(losses[-max(1, len(losses) // 5) :])),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }
    atomic_json(save_dir / "cpt_receipt.json", receipt)
    del peft_model, base, opt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return receipt


def generate_continuations(
    model: nn.Module,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int,
    seed: int,
    batch_size: int,
    device: torch.device,
) -> list[str]:
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    outputs: list[str] = []
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start : start + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        torch.manual_seed(seed + start)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed + start)
        with torch.inference_mode():
            gen = model.generate(
                **enc,
                do_sample=True,
                temperature=0.68,
                top_p=0.92,
                repetition_penalty=1.06,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
            )
        dec = tokenizer.batch_decode(gen[:, enc.input_ids.shape[1] :], skip_special_tokens=True)
        for p, cont in zip(chunk, dec, strict=True):
            full_txt = (p.rstrip() + " " + cont.strip()).strip()
            outputs.append(full_txt)
    tokenizer.padding_side = orig_side
    return outputs


def build_eval_benchmarks(eval_docs: list[dict], seed: int = 20261206) -> dict:
    """Build deterministic short-range vs long-range dissociation benchmarks from held-out STEM passages."""
    rng = np.random.default_rng(seed)
    all_entities = sorted({
        ent
        for d in eval_docs
        for s in split_sents(d["text"])
        for ent in content_entities(s)
        if 5 <= len(ent) <= 14 and ent.isalpha()
    })

    short_spans: list[str] = []
    local_cloze: list[dict] = []
    long_synth: list[dict] = []
    distal_cloze: list[dict] = []
    gen_prompts: list[str] = []
    probe_texts: list[str] = []

    for d in eval_docs:
        sents = [s.strip() for s in split_sents(d["text"]) if len(WORD.findall(s)) >= 5]
        if len(sents) < 6:
            continue
        short_spans.append(" ".join(sents[:3]))
        if len(gen_prompts) < 80:
            gen_prompts.append(" ".join(sents[:2]))
        if len(probe_texts) < 64 and len(sents) >= 6:
            probe_texts.append(" ".join(sents[: min(10, len(sents))]))

        # Local within-sentence cloze: predict final content noun inside a single sentence
        s_mid = sents[min(2, len(sents) - 1)]
        m_words = list(re.finditer(r"\b[a-zA-Z]{5,14}\b", s_mid))
        cand_matches = [m for m in m_words if m.group(0).lower() not in EXCLUDED and m.start() > 20]
        if cand_matches:
            m = cand_matches[-1]
            target_w = m.group(0)
            prefix = s_mid[: m.start()]
            suffix = s_mid[m.end() :]
            pool = [w for w in all_entities if w != target_w.lower() and abs(len(w) - len(target_w)) <= 2]
            if len(pool) >= 3:
                distractors = rng.choice(pool, size=3, replace=False).tolist()
                if target_w[0].isupper():
                    distractors = [w.capitalize() for w in distractors]
                local_cloze.append({
                    "prefix": prefix,
                    "suffix": suffix,
                    "gold": target_w,
                    "choices": [target_w, *distractors],
                })

        # Long-range synthesis & distal root-entity retrieval across >= 5 intervening sentences
        if len(sents) >= 7:
            early_ents = content_entities(sents[0]) | content_entities(sents[1])
            mid_ents = set().union(*(content_entities(s) for s in sents[-3:-1]))
            last_sent = sents[-1]
            last_ents = content_entities(last_sent)
            grounded_roots = sorted((early_ents & last_ents) - mid_ents, key=len, reverse=True)
            long_synth.append({
                "full_prefix": " ".join(sents[:-1]) + " ",
                "local_prefix": " ".join(sents[-3:-1]) + " ",
                "closing": last_sent,
            })
            if grounded_roots:
                gold_ent = grounded_roots[0]
                pat = re.search(rf"\b({re.escape(gold_ent)})\b", last_sent, flags=re.I)
                other_early = [
                    w for w in all_entities
                    if w != gold_ent.lower() and w not in last_ents and abs(len(w) - len(gold_ent)) <= 3
                ]
                if pat and len(other_early) >= 3:
                    actual_tok = pat.group(1)
                    distractors = rng.choice(other_early, size=3, replace=False).tolist()
                    if actual_tok[0].isupper():
                        distractors = [w.capitalize() for w in distractors]
                    distal_cloze.append({
                        "prefix": " ".join(sents[:-1]) + " " + last_sent[: pat.start()],
                        "suffix": last_sent[pat.end() :],
                        "gold": actual_tok,
                        "choices": [actual_tok, *distractors],
                    })

    return {
        "short_spans": short_spans[:160],
        "local_cloze": local_cloze[:140],
        "long_synth": long_synth[:140],
        "distal_cloze": distal_cloze[:120],
        "gen_prompts": gen_prompts[:80],
        "probe_texts": probe_texts[:64],
    }


@torch.inference_mode()
def probe_l2_l3_mechanisms(model: nn.Module, tokenizer, texts: list[str], device: torch.device) -> dict:
    """Measure exact eager-attention L3 terminal entity lookback ratio and L2 sentence-boundary state reset."""
    model.eval()
    n_layers = model.config.num_hidden_layers
    top_start = n_layers - max(1, n_layers // 3)
    mid_slice = slice(max(1, n_layers // 3), top_start)

    l3_ratios, l3_roots, l3_generics, l2_resets = [], [], [], []
    for text in texts:
        sents = [s.strip() for s in split_sents(text) if WORD.findall(s)]
        if len(sents) < 4:
            continue
        enc = tokenizer(text, add_special_tokens=True, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        ids = enc["input_ids"]
        if len(ids) > 768:
            continue

        def span_tokens(left: int, right: int) -> list[int]:
            return [i for i, (a, b) in enumerate(offsets) if b > left and a < right and b > a]

        sent_toks = []
        offset = 0
        ok = True
        for s in sents:
            pos = text.find(s, offset)
            if pos < 0:
                ok = False
                break
            offset = pos + len(s)
            st = span_tokens(pos, offset)
            if not st:
                ok = False
                break
            sent_toks.append(st)
        if not ok or len(sent_toks) < 4:
            continue

        term_start = sent_toks[-1][0]
        root_set = set(sent_toks[0])
        generic_idx = {0}  # BOS / initial sink token
        for m in GENERIC_RE.finditer(text):
            generic_idx.update(span_tokens(*m.span()))

        roots_idx, body_idx = set(), set()
        for m in WORD.finditer(text):
            w = m.group(0).lower()
            if len(w) >= 4 and w not in EXCLUDED and any(c.isalpha() for c in w):
                for ti in span_tokens(*m.span()):
                    if ti < term_start and ti not in generic_idx:
                        (roots_idx if ti in root_set else body_idx).add(ti)
        if not roots_idx or not body_idx:
            continue

        x = torch.tensor([ids], dtype=torch.long, device=device)
        out = model(input_ids=x, output_attentions=True, output_hidden_states=True, use_cache=False)

        # L3: Upper-third attention from terminal sentence tokens to root/body concrete entities vs generic sinks
        r_list = sorted(roots_idx)
        b_list = sorted(body_idx)
        g_list = sorted(i for i in generic_idx if i < term_start) or [0]
        t_list = sent_toks[-1]

        doc_roots, doc_body, doc_gen = [], [], []
        for l_idx in range(top_start, n_layers):
            att = out.attentions[l_idx][0, :, t_list, :].float()
            doc_roots.append(float(att[..., r_list].sum(-1).mean().item()))
            doc_body.append(float(att[..., b_list].sum(-1).mean().item()))
            doc_gen.append(float(att[..., g_list].sum(-1).mean().item()))
        rm = float(np.mean(doc_roots))
        bm = float(np.mean(doc_body))
        gm = float(np.mean(doc_gen))
        tot = rm + bm + gm
        if tot > 0:
            l3_ratios.append((rm + bm) / tot)
            l3_roots.append(rm)
            l3_generics.append(gm)

        # L2: Middle-layer sentence-boundary pooled representation cosine reset
        layer_resets = []
        for h_state in out.hidden_states[mid_slice]:
            pooled = torch.stack([h_state[0, st].float().mean(0) for st in sent_toks])
            normed = F.normalize(pooled, dim=-1)
            cos_adj = (normed[:-1] * normed[1:]).sum(-1)
            layer_resets.append(float((1.0 - cos_adj).mean().item()))
        if layer_resets:
            l2_resets.append(float(np.mean(layer_resets)))

    return {
        "n_probed": len(l3_ratios),
        "l3_entity_lookback_ratio": float(np.mean(l3_ratios)) if l3_ratios else 0.0,
        "l3_root_entity_mass": float(np.mean(l3_roots)) if l3_roots else 0.0,
        "l3_generic_sink_mass": float(np.mean(l3_generics)) if l3_generics else 0.0,
        "l2_boundary_cosine_reset": float(np.mean(l2_resets)) if l2_resets else 0.0,
    }


@torch.inference_mode()
def evaluate_checkpoint(
    model_sdpa: nn.Module,
    model_eager: nn.Module,
    tokenizer,
    bench: dict,
    judge: DiscourseJudge,
    seed: int,
    mode: str,
    device: torch.device,
) -> dict:
    """Evaluate short-range fluency/cloze, long-range synthesis/retrieval, generation WMBE, and L2/L3 probes."""
    model_sdpa.eval()

    # 1. Short-window (<=64 tok) NLL
    short_nlls = []
    for sp in bench["short_spans"]:
        ids = tokenizer.encode(sp, add_special_tokens=False)[:64]
        if len(ids) >= 8:
            x = torch.tensor([ids], dtype=torch.long, device=device)
            logits = model_sdpa(input_ids=x).logits[0]
            short_nlls.append(float(F.cross_entropy(logits[:-1].float(), x[0, 1:], reduction="mean").item()))

    # 2. Local 4-way cloze accuracy
    def score_cloze(items: list[dict], max_prefix: int) -> float:
        hits = []
        for it in items:
            p_ids = tokenizer.encode(it["prefix"], add_special_tokens=False)[-max_prefix:]
            if not p_ids:
                continue
            scores = []
            for ch in it["choices"]:
                c_ids = tokenizer.encode(" " + ch.lstrip(), add_special_tokens=False)
                if not c_ids:
                    scores.append(-1e9)
                    continue
                scores.append(-conditional_span_nll(model_sdpa, p_ids, c_ids, device))
            hits.append(1.0 if int(np.argmax(scores)) == 0 else 0.0)
        return float(np.mean(hits)) if hits else 0.0

    local_acc = score_cloze(bench["local_cloze"], max_prefix=96)
    distal_acc = score_cloze(bench["distal_cloze"], max_prefix=640)

    # 3. Long-range synthesis NLL gain
    long_gains = []
    for item in bench["long_synth"]:
        p_full = tokenizer.encode(item["full_prefix"], add_special_tokens=False)[-640:]
        p_loc = tokenizer.encode(item["local_prefix"], add_special_tokens=False)[-192:]
        t_ids = tokenizer.encode(item["closing"], add_special_tokens=False)[:112]
        if len(p_full) >= 8 and len(p_loc) >= 4 and len(t_ids) >= 4:
            nll_f = conditional_span_nll(model_sdpa, p_full, t_ids, device)
            nll_l = conditional_span_nll(model_sdpa, p_loc, t_ids, device)
            long_gains.append(nll_l - nll_f)

    # 4. Open-ended scientific continuation structure
    n_gen = 6 if mode == "smoke" else len(bench["gen_prompts"])
    max_new = 28 if mode == "smoke" else 210
    bs = 6 if mode == "smoke" else 20
    continuations = generate_continuations(
        model_sdpa, tokenizer, bench["gen_prompts"][:n_gen], max_new_tokens=max_new, seed=seed + 900, batch_size=bs, device=device
    )
    gen_scores = [judge.score(txt) for txt in continuations]

    # 5. Internal L2/L3 mechanistic attention & boundary reset probing
    n_probe = 4 if mode == "smoke" else len(bench["probe_texts"])
    probes = probe_l2_l3_mechanisms(model_eager, tokenizer, bench["probe_texts"][:n_probe], device=device)

    return {
        "short_64tok_nll": float(np.mean(short_nlls)) if short_nlls else 0.0,
        "local_cloze_acc": local_acc,
        "long_range_synthesis_gain": float(np.mean(long_gains)) if long_gains else 0.0,
        "distal_entity_acc": distal_acc,
        "gen_sent_len_iqr": float(np.mean([g["sent_len_iqr"] for g in gen_scores])),
        "gen_monotone_run3_rate": float(np.mean([g["monotone_run3_rate"] for g in gen_scores])),
        "gen_para_ungrounded": float(np.mean([g["para_terminal_disconnected"] for g in gen_scores])),
        "gen_wmbe_v1_clarity": float(np.mean([g["wmbe_v1_clarity_score"] for g in gen_scores])),
        "gen_unbridged_rate": float(np.mean([g["unbridged_transition_rate"] for g in gen_scores])),
        "gen_recency_pollution": float(np.mean([g["recency_slot_pollution"] for g in gen_scores])),
        "gen_dag_sink_grounding": float(np.mean([g["dag_sink_grounding"] for g in gen_scores])),
        **probes,
    }


class WhitespaceBPEStub:
    """Offline character/word hybrid tokenizer used only if HuggingFace cache is offline in `--mode smoke`."""

    def __init__(self, vocab_size: int = 4096):
        self.vocab_size = vocab_size
        self.eos_token = "<eos>"
        self.pad_token = "<pad>"
        self.eos_token_id = 1
        self.pad_token_id = 0
        self.padding_side = "left"

    def _tok_id(self, piece: str) -> int:
        return 2 + (int(hashlib.md5(piece.encode("utf-8")).hexdigest()[:8], 16) % (self.vocab_size - 2))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = [self._tok_id(m.group(0)) for m in re.finditer(r"\S+", text)]
        return ([1] + ids) if add_special_tokens else ids

    def __call__(self, texts, return_tensors=None, padding: bool = False, add_special_tokens: bool = False, return_offsets_mapping: bool = False):
        if isinstance(texts, str):
            spans = [(m.start(), m.end(), self._tok_id(m.group(0))) for m in re.finditer(r"\S+", texts)]
            ids = ([1] if add_special_tokens else []) + [s[2] for s in spans]
            offs = ([(0, 0)] if add_special_tokens else []) + [(s[0], s[1]) for s in spans]
            out = {"input_ids": ids}
            if return_offsets_mapping:
                out["offset_mapping"] = offs
            return out
        rows = [self.encode(t, add_special_tokens=add_special_tokens) or [2] for t in texts]
        max_l = max(len(r) for r in rows) if padding else 0
        padded, masks = [], []
        for r in rows:
            pad_n = max_l - len(r) if padding else 0
            if self.padding_side == "left":
                padded.append([0] * pad_n + r)
                masks.append([0] * pad_n + [1] * len(r))
            else:
                padded.append(r + [0] * pad_n)
                masks.append([1] * len(r) + [0] * pad_n)
        if return_tensors == "pt":
            class BatchDict(dict):
                @property
                def input_ids(self):
                    return self["input_ids"]

                def to(self, dev):
                    return BatchDict({k: v.to(dev) for k, v in self.items()})

            return BatchDict(
                input_ids=torch.tensor(padded, dtype=torch.long),
                attention_mask=torch.tensor(masks, dtype=torch.long),
            )
        return {"input_ids": padded, "attention_mask": masks}

    def batch_decode(self, token_ids, skip_special_tokens: bool = True) -> list[str]:
        out = []
        words = ["quartz", "lattice", "flux", "gradient", "membrane", "catalyst", "equilibrium", "Therefore,"]
        for row in token_ids:
            seq = [words[int(t) % len(words)] for t in row if int(t) > 1]
            text = " ".join(seq)
            # Break into sentences deterministically
            toks = text.split()
            sents = [" ".join(toks[i : i + 9]) + "." for i in range(0, max(1, len(toks)), 9)]
            out.append(" ".join(sents))
        return out


def load_merged_checkpoint(load_base_fn, ckpt_dir: Path, attn_impl: str):
    base = load_base_fn(attn_impl)
    if isinstance(base, TinyQwen2Fallback):
        return load_native_lora_merged(base, ckpt_dir)
    from peft import PeftModel
    return PeftModel.from_pretrained(base, str(ckpt_dir)).merge_and_unload().eval()


def run_pipeline(args: argparse.Namespace) -> dict:
    work_dir = Path(args.work_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    staged = read_jsonl(Path(args.staged_jsonl))
    judge = DiscourseJudge()

    arm_h_train = [r for r in staged if r["cpt_arm"] == "arm_H_human" and r["split"] == "train"]
    arm_h_eval = [r for r in staged if r["cpt_arm"] == "arm_H_human" and r["split"] == "eval"]
    arm_s_train = [r for r in staged if r["cpt_arm"] == "arm_S_synthetic" and r["split"] == "train"]
    arm_m_train = [r for r in staged if r["cpt_arm"] == "arm_M_metarater" and r["split"] == "train"]

    if args.mode == "smoke":
        arm_h_train, arm_h_eval = arm_h_train[:16], arm_h_eval[:20]
        arm_s_train, arm_m_train = arm_m_train[:16], arm_m_train[:16]
        arm_s_train = [r for r in staged if r["cpt_arm"] == "arm_S_synthetic" and r["split"] == "train"][:16]
        device = torch.device("cuda:0" if (torch.cuda.is_available() and not args.cpu_only) else "cpu")
        tok = WhitespaceBPEStub(vocab_size=2048)
        init_pt = work_dir / "smoke_base_init.pt"
        if not init_pt.is_file():
            torch.manual_seed(2026)
            m0 = TinyQwen2Fallback(vocab_size=2048, hidden=64, inter=128, n_layers=6, n_heads=4)
            torch.save(m0.state_dict(), init_pt)

        def load_base(attn_impl: str = "eager"):
            m = TinyQwen2Fallback(vocab_size=2048, hidden=64, inter=128, n_layers=6, n_heads=4)
            m.load_state_dict(torch.load(init_pt, map_location="cpu", weights_only=True))
            return m.to(device).eval()

        seeds = SEEDS_SMOKE
        seq_len, token_budget, batch_size, lr, lora_r = 64, 1024, 4, 3e-4, 8
        grad_docs = 8
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for `--mode full`")
        device = torch.device("cuda:0")
        base_id = args.base_model
        tok = AutoTokenizer.from_pretrained(base_id)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token

        def load_base(attn_impl: str = "sdpa"):
            return AutoModelForCausalLM.from_pretrained(
                base_id,
                torch_dtype=torch.bfloat16,
                attn_implementation=attn_impl,
                device_map={"": "cuda:0"},
            )

        seeds = SEEDS_FULL
        seq_len, token_budget, batch_size, lr, lora_r = 512, 240_000, 8, 1.5e-4, 32
        grad_docs = 120

    print(f"[Stage A] Curating {len(arm_s_train)} Cosmopedia synthetic passages via SciEdit-RLVR Arm 3 ({args.mode})...")
    curated_r1_path = work_dir / "arm_R1_curated_train.jsonl"
    curation_r1_summary = curate_passages_with_arm3(
        arm_s_train,
        judge=judge,
        mode=args.mode,
        arm3_adapter_dir=Path(args.arm3_adapter) if args.arm3_adapter else None,
        out_jsonl=curated_r1_path,
    )
    arm_r1_train = read_jsonl(curated_r1_path)
    atomic_json(out_dir / "stageA_curation_summary.json", curation_r1_summary)

    print("[Stage B] Measuring terminal-sentence long-range NLL credit assignment & L3/L1 gradient starvation...")
    grad_out = out_dir / "stageB_gradient_starvation.json"
    if grad_out.is_file():
        grad_res = json.loads(grad_out.read_text(encoding="utf-8"))
    else:
        base_grad = load_base(attn_impl="eager")
        grad_res = measure_gradient_starvation(
            base_grad,
            tok,
            corpora={
                "Arm_H_Human": arm_h_train,
                "Arm_M_MetaRater": arm_m_train,
                "Arm_S1_RawSynthetic": arm_s_train,
                "Arm_R1_CuratedSynthetic": arm_r1_train,
            },
            max_docs_per_arm=grad_docs,
            device=device,
        )
        atomic_json(grad_out, grad_res)
        del base_grad
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"[Stage C] Running token-matched Continued Pretraining across {len(seeds)} seeds + Recursive Gen-2...")
    gen2_prompts = []
    for d in arm_h_train + arm_m_train:
        sents = [s.strip() for s in split_sents(d["text"]) if len(WORD.findall(s)) >= 5]
        if len(sents) >= 3:
            gen2_prompts.append(" ".join(sents[:2]))
    gen2_prompts = gen2_prompts[: (12 if args.mode == "smoke" else 288)]

    cpt_receipts: list[dict] = []
    gen2_curation_summaries = {}

    arm_corpora_gen1 = {
        "Arm_H_Human": [r["text"] for r in arm_h_train],
        "Arm_M_MetaRater": [r["text"] for r in arm_m_train],
        "Arm_S1_RawSynthetic": [r["text"] for r in arm_s_train],
        "Arm_R1_CuratedSynthetic": [r["text"] for r in arm_r1_train],
    }

    for seed in seeds:
        for arm_name, texts in arm_corpora_gen1.items():
            ckpt_dir = work_dir / "checkpoints" / f"{arm_name}_seed{seed}"
            rec = train_cpt_lora(
                load_base, tok, texts, seed=seed, seq_len=seq_len, token_budget=token_budget,
                batch_size=batch_size, lr=lr, lora_r=lora_r, device=device, save_dir=ckpt_dir,
            )
            print(f"  [CPT] {arm_name} seed={seed} steps={rec['optimizer_steps']} loss={rec['initial_loss']:.3f}->{rec['final_loss']:.3f} ({rec['wall_seconds']}s)", flush=True)
            cpt_receipts.append({"arm": arm_name, **rec})

        # Synthesize Gen-2 corpus from trained Arm_S1 (uncurated recursive) and Arm_R1 (curated recursive)
        s2_jsonl = work_dir / f"gen2_raw_seed{seed}.jsonl"
        if not s2_jsonl.is_file():
            m_s1 = load_merged_checkpoint(
                load_base,
                work_dir / "checkpoints" / f"Arm_S1_RawSynthetic_seed{seed}",
                "sdpa" if device.type == "cuda" else "eager",
            )
            s2_texts = generate_continuations(
                m_s1, tok, gen2_prompts, max_new_tokens=(64 if args.mode == "smoke" else 240),
                seed=seed + 5000, batch_size=(6 if args.mode == "smoke" else 24), device=device,
            )
            del m_s1
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            atomic_jsonl(s2_jsonl, [
                {"doc_sha256": hashlib.sha256(f"s2|{seed}|{i}|{t}".encode()).hexdigest(), "text": t}
                for i, t in enumerate(s2_texts)
            ])
        s2_records = read_jsonl(s2_jsonl)

        r1_gen_jsonl = work_dir / f"gen2_r1_raw_seed{seed}.jsonl"
        if not r1_gen_jsonl.is_file():
            m_r1 = load_merged_checkpoint(
                load_base,
                work_dir / "checkpoints" / f"Arm_R1_CuratedSynthetic_seed{seed}",
                "sdpa" if device.type == "cuda" else "eager",
            )
            r1_texts = generate_continuations(
                m_r1, tok, gen2_prompts, max_new_tokens=(64 if args.mode == "smoke" else 240),
                seed=seed + 6000, batch_size=(6 if args.mode == "smoke" else 24), device=device,
            )
            del m_r1
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            atomic_jsonl(r1_gen_jsonl, [
                {"doc_sha256": hashlib.sha256(f"r2|{seed}|{i}|{t}".encode()).hexdigest(), "text": t}
                for i, t in enumerate(r1_texts)
            ])

        r2_curated_jsonl = work_dir / f"gen2_r2_curated_seed{seed}.jsonl"
        gen2_curation_summaries[f"seed_{seed}"] = curate_passages_with_arm3(
            read_jsonl(r1_gen_jsonl),
            judge=judge,
            mode=args.mode,
            arm3_adapter_dir=Path(args.arm3_adapter) if args.arm3_adapter else None,
            out_jsonl=r2_curated_jsonl,
            batch_size=48,
            single_greedy_pass=True,
        )
        r2_records = read_jsonl(r2_curated_jsonl)

        for arm_name, recs in [("Arm_S2_RecursiveUncurated", s2_records), ("Arm_R2_RecursiveCurated", r2_records)]:
            ckpt_dir = work_dir / "checkpoints" / f"{arm_name}_seed{seed}"
            rec = train_cpt_lora(
                load_base, tok, [r["text"] for r in recs], seed=seed + 10, seq_len=seq_len,
                token_budget=token_budget, batch_size=batch_size, lr=lr, lora_r=lora_r,
                device=device, save_dir=ckpt_dir,
            )
            print(f"  [CPT] {arm_name} seed={seed} steps={rec['optimizer_steps']} loss={rec['initial_loss']:.3f}->{rec['final_loss']:.3f} ({rec['wall_seconds']}s)", flush=True)
            cpt_receipts.append({"arm": arm_name, **rec})

    atomic_json(out_dir / "stageC_cpt_receipts.json", {
        "runs": cpt_receipts,
        "gen2_curation": gen2_curation_summaries,
    })

    print("[Stage D] Evaluating Base Gen-0 + all trained checkpoints on dissociation benchmarks & L2/L3 probes...")
    bench = build_eval_benchmarks(arm_h_eval)
    eval_rows: list[dict] = []
    eval_cache_dir = work_dir / "eval_cache"
    eval_cache_dir.mkdir(parents=True, exist_ok=True)

    # 1. Base Gen-0 reference
    base_cache = eval_cache_dir / "Base_Gen0.json"
    if base_cache.is_file():
        eval_rows.append(json.loads(base_cache.read_text(encoding="utf-8")))
    else:
        b_sdpa = load_base("sdpa" if device.type == "cuda" else "eager")
        b_eager = load_base("eager")
        res0 = {"arm": "Base_Gen0", "seed": 0, **evaluate_checkpoint(
            b_sdpa, b_eager, tok, bench, judge, seed=42, mode=args.mode, device=device
        )}
        atomic_json(base_cache, res0)
        eval_rows.append(res0)
        del b_sdpa, b_eager
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 2. All 6 causal arms x seeds
    all_arms = [
        "Arm_H_Human",
        "Arm_M_MetaRater",
        "Arm_S1_RawSynthetic",
        "Arm_R1_CuratedSynthetic",
        "Arm_S2_RecursiveUncurated",
        "Arm_R2_RecursiveCurated",
    ]
    for arm_name in all_arms:
        for seed in seeds:
            tag = f"{arm_name}_seed{seed}"
            c_file = eval_cache_dir / f"{tag}.json"
            if c_file.is_file():
                eval_rows.append(json.loads(c_file.read_text(encoding="utf-8")))
                continue
            ckpt_dir = work_dir / "checkpoints" / tag
            m_sdpa = load_merged_checkpoint(load_base, ckpt_dir, "sdpa" if device.type == "cuda" else "eager")
            m_eager = load_merged_checkpoint(load_base, ckpt_dir, "eager")
            res = {"arm": arm_name, "seed": seed, **evaluate_checkpoint(
                m_sdpa, m_eager, tok, bench, judge, seed=seed, mode=args.mode, device=device
            )}
            atomic_json(c_file, res)
            print(f"  [Eval] {tag}: local={res['local_cloze_acc']:.3f} distal={res['distal_entity_acc']:.3f} long_gain={res['long_range_synthesis_gain']:+.3f} wmbe={res['gen_wmbe_v1_clarity']:.3f} l3={res['l3_entity_lookback_ratio']:.4f}", flush=True)
            eval_rows.append(res)
            del m_sdpa, m_eager
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    atomic_json(out_dir / "stageD_checkpoint_evaluations.json", {
        "mode": args.mode,
        "base_model": "smoke_synthetic_qwen2" if args.mode == "smoke" else args.base_model,
        "seeds": list(seeds),
        "n_checkpoints_evaluated": len(eval_rows),
        "benchmark_sizes": {k: len(v) for k, v in bench.items()},
        "evaluations": eval_rows,
    })
    receipt = {
        "status": "COMPLETE",
        "mode": args.mode,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "n_checkpoints_evaluated": len(eval_rows),
        "stageA_curation": curation_r1_summary,
        "stageB_gradient_summary": grad_res["summary"],
    }
    atomic_json(out_dir / "PHASE2_SPARK_COMPLETE_RECEIPT.json", receipt)
    print("[COMPLETE] Phase 2 pipeline finished:", len(eval_rows), "models evaluated.")
    return receipt


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("smoke", "full"), default="smoke")
    p.add_argument("--staged-jsonl", default=str(HERE / "data" / "staged_cpt_corpora.jsonl"))
    p.add_argument("--work-dir", default=str(HERE / "work_smoke"))
    p.add_argument("--out-dir", default=str(HERE / "results_smoke"))
    p.add_argument("--base-model", default=os.environ.get("SCIREAD_BASE_MODEL", "Qwen/Qwen2.5-1.5B"))
    p.add_argument("--arm3-adapter", default="")
    p.add_argument("--cpu-only", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    run_pipeline(parse_args())
