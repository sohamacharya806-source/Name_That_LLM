#!/usr/bin/env python3
"""Generate 5 controlled permutation notebooks from the existing V27/Orig components.

Preserves all original notebooks untouched. Writes:
  - perm1_repaired_anchor.ipynb
  - perm2_anchor_bagged_pb115_glmpair.ipynb
  - perm3_anchor_atlas_repaired.ipynb
  - perm4_anchor_b_consensus_pair.ipynb
  - perm5_full_repaired_synergy.ipynb
"""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

ROOT = Path("/home/dominator069/Name_That_LLM")
BASE_B = ROOT / "gpt-consensus-v4-0-737-glm-pair.ipynb"
ORIG_2 = ROOT / "0-730-glm-queue-ramp-tiebreak-cl6-cl5 (2).ipynb"


def get_src(cell: dict) -> str:
    src = cell.get("source", [])
    return "".join(src) if isinstance(src, list) else str(src)


def set_src(cell: dict, text: str) -> None:
    lines = text.splitlines(keepends=True)
    cell["source"] = lines
    if cell.get("cell_type") == "code":
        cell["outputs"] = []
        cell["execution_count"] = None


def make_code_cell(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def make_md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


NTL_DIAG_CODE = '''%%writefile ntl_diag.py
"""Lightweight stage diagnostics, state synchronization, and CPU OOF checks."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


class StageTracker:
    def __init__(self, exp_name: str, expected_ids: list[str], valid_labels: list[str]):
        self.exp_name = exp_name
        self.expected_ids = list(expected_ids)
        self.valid_labels = list(valid_labels)
        self.stages: list[dict] = []
        self.prev_preds: np.ndarray | None = None
        self.base_preds: np.ndarray | None = None
        self.oof_results: dict = {}

    def _read_preds(self, out_path: str) -> np.ndarray:
        df = pd.read_parquet(out_path)
        assert list(df.columns) == ["id", "model"], f"Bad columns: {df.columns.tolist()}"
        assert df.id.astype(str).tolist() == self.expected_ids, "Row ID alignment mismatch"
        assert df.model.isin(self.valid_labels).all(), "Invalid model labels in output"
        return df.model.astype(str).to_numpy()

    def record(
        self,
        stage: str,
        status: str,
        seconds: float = 0.0,
        reason: str = "",
        out_path: str | None = None,
        logits_path: str | None = None,
        extra: dict | None = None,
    ) -> dict:
        entry = {
            "stage": stage,
            "status": status,
            "seconds": round(float(seconds), 2),
            "reason": str(reason)[:240],
            "rows_changed_vs_prev": 0,
            "rows_changed_vs_stage1": 0,
            "row_alignment_ok": None,
            "class_order_ok": None,
            "nan_inf_ok": None,
        }
        if out_path and Path(out_path).is_file():
            preds = self._read_preds(out_path)
            entry["row_alignment_ok"] = True
            if self.base_preds is None:
                self.base_preds = preds.copy()
            if self.prev_preds is not None:
                entry["rows_changed_vs_prev"] = int((preds != self.prev_preds).sum())
            entry["rows_changed_vs_stage1"] = int((preds != self.base_preds).sum())
            self.prev_preds = preds
            counts = pd.Series(preds).value_counts().to_dict()
            entry["class_distribution"] = {str(k): int(v) for k, v in sorted(counts.items())}
        if logits_path and Path(logits_path).is_file():
            with np.load(logits_path, allow_pickle=False) as z:
                lbls = z["labels"].astype(str).tolist()
                mat = z["logits"]
                entry["class_order_ok"] = lbls == self.valid_labels
                entry["nan_inf_ok"] = bool(np.isfinite(mat).all())
        if extra:
            entry["extra"] = extra
        self.stages.append(entry)
        return entry

    def finalize(self, out_path: str, work_dir: str = "/kaggle/working") -> dict:
        work = Path(work_dir)
        work.mkdir(parents=True, exist_ok=True)
        final_preds = None
        if Path(out_path).is_file():
            df = pd.read_parquet(out_path)
            final_preds = df.model.astype(str).to_numpy()
            df.to_parquet(work / f"preds_{self.exp_name}.parquet", index=False)
        summary = {
            "experiment": self.exp_name,
            "timestamp_unix": round(time.time(), 1),
            "stages": self.stages,
            "oof_validation": self.oof_results,
            "final_class_distribution": (
                {str(k): int(v) for k, v in sorted(pd.Series(final_preds).value_counts().items())}
                if final_preds is not None
                else {}
            ),
        }
        (work / f"diag_{self.exp_name}.json").write_text(json.dumps(summary, indent=2))
        pd.DataFrame(
            [{k: v for k, v in s.items() if k not in ("class_distribution", "extra")} for s in self.stages]
        ).to_csv(work / f"diag_{self.exp_name}_stages.csv", index=False)
        return summary


def save_stage_state(
    path: str,
    ids: list[str],
    labels: list[str],
    logits: np.ndarray,
    protected: np.ndarray,
) -> None:
    arr = np.asarray(logits, dtype=np.float64)
    prot = np.asarray(protected, dtype=bool)
    assert arr.shape == (len(ids), len(labels)) and np.isfinite(arr).all()
    assert prot.shape == (len(ids),)
    tmp = Path(path).with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        ids=np.asarray(ids, dtype=str),
        labels=np.asarray(labels, dtype=str),
        logits=arr,
        protected=prot,
    )
    tmp.replace(path)


def load_stage_state(path: str, expected_ids: list[str], expected_labels: list[str]) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        assert z["ids"].astype(str).tolist() == list(expected_ids), "Stage state IDs mismatch"
        lbls = z["labels"].astype(str).tolist()
        assert set(lbls) == set(expected_labels) and len(lbls) == len(expected_labels)
        perm = [lbls.index(c) for c in expected_labels]
        logits = np.asarray(z["logits"], dtype=np.float64)[:, perm]
        prot = np.asarray(z["protected"], dtype=bool)
        assert np.isfinite(logits).all()
        return logits, prot


def run_pb115_cpu_oof(pb115_dir: str, train_csv: str, use_glm_pair: bool = False, glm_pair_share: float = 0.30) -> dict:
    """Fast 5-fold prompt-grouped CPU OOF check on PB-115 (115 features, 2,699 rows)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, recall_score
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
    import v1_stage as vs

    pb_dir = Path(pb115_dir)
    if not (pb_dir / "spec.json").is_file() or not Path(train_csv).is_file():
        return {"status": "skipped", "reason": "PB115_DIR or train.csv unavailable"}
    spec = json.loads((pb_dir / "spec.json").read_text())
    tr = pd.read_csv(train_csv, dtype={"id": str})
    labels = sorted(tr.model.unique())
    l2i = {l: i for i, l in enumerate(labels)}
    y = tr.model.map(l2i).to_numpy(dtype=np.int64)
    ids = tr.id.tolist()
    feats = {
        t: pd.read_csv(pb_dir / f"{t}_features.csv", dtype={"id": str}).set_index("id").loc[ids]
        for t in ("flash", "glm53")
    }
    X54 = vs.build_54_matrix(feats, ids, spec["features_54"], spec["diff_features"])
    X61 = pd.read_parquet(pb_dir / "paired_token_features.parquet").loc[ids][spec["features_61"]].to_numpy(np.float64)
    X = np.hstack([X54, X61])

    oof_single = np.zeros((len(tr), len(labels)), dtype=np.float64)
    oof_bagged = np.zeros((len(tr), len(labels)), dtype=np.float64)
    oof_pair = np.zeros((len(tr), len(labels)), dtype=np.float64)
    g53, gf = l2i["glm-5.3"], l2i["glm-5.3-flash"]

    for tr_idx, va_idx in GroupKFold(5).split(X, y, tr.prompt_id):
        sc = StandardScaler().fit(X[tr_idx])
        Xtr, Xva = sc.transform(X[tr_idx]), sc.transform(X[va_idx])
        ytr = y[tr_idx]

        p_lr1 = LogisticRegression(C=0.025, max_iter=1000).fit(Xtr, ytr).predict_proba(Xva)
        p_lgb3 = [
            lgb.LGBMClassifier(
                objective="multiclass", num_class=len(labels), n_estimators=220, learning_rate=0.03,
                num_leaves=15, min_child_samples=25, subsample=0.8, colsample_bytree=0.7,
                reg_alpha=1.0, reg_lambda=5.0, random_state=sd, verbose=-1, n_jobs=4,
            ).fit(Xtr, ytr).predict_proba(Xva)
            for sd in (42, 1042, 2042)
        ]
        oof_single[va_idx] = np.log(np.clip(0.55 * p_lr1 + 0.45 * np.mean(p_lgb3, axis=0), 1e-8, 1.0))

        p_lr_bag = np.zeros((len(va_idx), len(labels)), dtype=np.float64)
        for c_lr, w_lr in ((0.015, 0.25), (0.025, 0.50), (0.050, 0.25)):
            p_lr_bag += w_lr * LogisticRegression(C=c_lr, max_iter=1000).fit(Xtr, ytr).predict_proba(Xva)
        p_lgb5 = p_lgb3 + [
            lgb.LGBMClassifier(
                objective="multiclass", num_class=len(labels), n_estimators=220, learning_rate=0.03,
                num_leaves=15, min_child_samples=25, subsample=0.8, colsample_bytree=0.7,
                reg_alpha=1.0, reg_lambda=5.0, random_state=sd, verbose=-1, n_jobs=4,
            ).fit(Xtr, ytr).predict_proba(Xva)
            for sd in (3042, 4042)
        ]
        ll_bag = np.log(np.clip(0.55 * p_lr_bag + 0.45 * np.mean(p_lgb5, axis=0), 1e-8, 1.0))
        oof_bagged[va_idx] = ll_bag

        if use_glm_pair and glm_pair_share > 0:
            mask = (ytr == g53) | (ytr == gf)
            sc_p = StandardScaler().fit(X[tr_idx][mask])
            reg = LogisticRegression(C=0.025, max_iter=1000, class_weight="balanced").fit(
                np.clip(sc_p.transform(X[tr_idx][mask]), -6, 6), (ytr[mask] == g53).astype(int)
            )
            spec_d = reg.decision_function(np.clip(sc_p.transform(X[va_idx]), -6, 6))
            margin = ll_bag[:, g53] - ll_bag[:, gf]
            updated = margin + (glm_pair_share * np.clip(spec_d - margin, -2, 2)) / (1 + (margin / 2) ** 2)
            mass = np.logaddexp(ll_bag[:, g53], ll_bag[:, gf])
            ll_p = ll_bag.copy()
            ll_p[:, g53] = mass - np.logaddexp(0, -updated)
            ll_p[:, gf] = mass - np.logaddexp(0, updated)
            oof_pair[va_idx] = ll_p

    def _stats(name: str, pred_lp: np.ndarray, ref_lp: np.ndarray | None = None) -> dict:
        p = pred_lp.argmax(1)
        rec = recall_score(y, p, labels=[g53, gf], average=None)
        res = {
            "balanced_accuracy": round(float(balanced_accuracy_score(y, p)), 5),
            "glm53_recall": round(float(rec[0]), 5),
            "flash_recall": round(float(rec[1]), 5),
        }
        if ref_lp is not None:
            r = ref_lp.argmax(1)
            w2c = int(((r != y) & (p == y)).sum())
            c2w = int(((r == y) & (p != y)).sum())
            res.update({"w2c_vs_single": w2c, "c2w_vs_single": c2w, "net_vs_single": w2c - c2w})
        return res

    out = {
        "status": "ok",
        "single_lr_lgb3": _stats("single", oof_single),
        "bagged_lr3_lgb5": _stats("bagged", oof_bagged, oof_single),
    }
    if use_glm_pair and glm_pair_share > 0:
        out["bagged_plus_glmpair"] = _stats("pair", oof_pair, oof_single)
    return out
'''


def patch_config_cell(src: str, cfg: dict) -> str:
    header = (
        f"# === EXPERIMENT: {cfg['name']} ===\n"
        f"# {cfg['desc']}\n"
        f"EXP_NAME = {cfg['name']!r}\n"
        f"RUN_SUBMISSION = True   # True: competition submission | False: non-submission OOF/diagnostics only\n"
        f"FORCE_FULL_TEST = False # Set True only if running full GPU inference in non-submission mode\n"
        f"USE_CLM = {cfg['use_clm']!r}\n"
        f"USE_STAGE3_REPAIR = True\n"
        f"STAGE_STATE_NPZ = '/kaggle/temp/stage-state.npz'\n\n"
    )
    src = src.replace("ADAPTIVE_GROUPS = True", f"ADAPTIVE_GROUPS = {cfg['adaptive_groups']!r}")
    src = src.replace("STYLE_TRANSFER = True", f"STYLE_TRANSFER = {cfg['style_transfer']!r}")
    src = src.replace("MIX_FROM = 8 if ADAPTIVE_GROUPS else 10", f"MIX_FROM = {cfg['mix_from']} if ADAPTIVE_GROUPS else 10")
    src = src.replace("USE_KIMI = True", f"USE_KIMI = {cfg['use_kimi']!r}")
    src = src.replace("USE_ATLAS = True", f"USE_ATLAS = {cfg['use_atlas']!r}")

    guard = """if not RUN_SUBMISSION and os.environ.get("KAGGLE_IS_COMPETITION_RERUN") is not None:
    raise RuntimeError("RUN_SUBMISSION is False during competition rerun; set RUN_SUBMISSION = True before submitting.")
"""
    src = src.replace("FAST_COMMIT = is_public_preview(TEST_CSV)\n", "FAST_COMMIT = is_public_preview(TEST_CSV)\n" + guard)
    src = src.replace(
        'OUT = "/kaggle/working/submission.parquet"',
        'OUT = "/kaggle/working/submission.parquet" if RUN_SUBMISSION else "/kaggle/working/non_sub_preview.parquet"',
    )
    src = src.replace(
        "def validate_submission(path):",
        "from ntl_diag import StageTracker, save_stage_state, load_stage_state, run_pb115_cpu_oof\n\ndef validate_submission(path):",
    )
    footer = "\nDIAG = StageTracker(EXP_NAME, EXPECTED_IDS, VALID_LABELS)\n"
    if "if not RUN_SUBMISSION and not FORCE_FULL_TEST:" not in src:
        footer += "RUN_FULL_PIPELINE = (not FAST_COMMIT) and (RUN_SUBMISSION or FORCE_FULL_TEST)\n"
    return header + src + footer


def patch_pngy_residual(src: str) -> str:
    return src.replace('"*", "", "**"', '"*", "**"')


def patch_v1_stage_bagged(src: str) -> str:
    old = """    lr18 = LogisticRegression(C=0.025, max_iter=1000).fit(X_tr_s, y)
    p18_lr = lr18.predict_proba(X_te_s)
    p18_lgb_list = []
    for sd in (42, 1042, 2042):"""
    new = """    p18_lr = np.zeros((len(X_te_s), classes), dtype=np.float64)
    for _c_lr, _w_lr in ((0.015, 0.25), (0.025, 0.50), (0.050, 0.25)):
        p18_lr += _w_lr * LogisticRegression(C=_c_lr, max_iter=1000).fit(X_tr_s, y).predict_proba(X_te_s)
    p18_lgb_list = []
    for sd in (42, 1042, 2042, 3042, 4042):"""
    assert old in src, "predict_pb115 target missing"
    src = src.replace(old, new, 1)

    conf_fn = '''def confidence_multipliers(logp):
    """Center PB-115 top-class confidence on its batch mean and clip scaling to [0.85, 1.15] (Exp 89)."""
    shifted = np.exp(logp - logp.max(axis=1, keepdims=True))
    conf = shifted.max(axis=1) / shifted.sum(axis=1)
    return np.clip(1.0 + 0.5 * (conf - conf.mean()), 0.85, 1.15)


def compute_hybrid_delta('''
    assert "def compute_hybrid_delta(" in src
    src = src.replace("def compute_hybrid_delta(", conf_fn, 1)

    old_ramp = """    if np.any(ramp):
        marginal = ll_m3_override if ll_m3_override is not None else marginal_logodds(ll, labels)
        evidence_delta = cal_info["w3"] * marginal - cal_info["w18"] * ll
        delta += 0.10 * ramp[:, None] * evidence_delta
    zl_post = zl.copy()"""
    new_ramp = """    if np.any(ramp):
        marginal = ll_m3_override if ll_m3_override is not None else marginal_logodds(ll, labels)
        evidence_delta = cal_info["w3"] * marginal - cal_info["w18"] * ll
        delta += 0.10 * ramp[:, None] * evidence_delta
    delta *= confidence_multipliers(ll)[:, None]
    zl_post = zl.copy()"""
    assert old_ramp in src, "ramp target missing"
    return src.replace(old_ramp, new_ramp, 1)


def patch_paired_reader(src: str, glm_pair_share: float) -> str:
    assert "GLM_PAIR_SHARE = 0.30" in src
    return src.replace("GLM_PAIR_SHARE = 0.30", f"GLM_PAIR_SHARE = {glm_pair_share}")


def patch_run_infer(src: str) -> str:
    src = src.replace("if not FAST_COMMIT:", "if RUN_FULL_PIPELINE:\n    _s1_t0 = time.monotonic()")
    tail = """    shutil.rmtree("/kaggle/working/deberta_v3_large", ignore_errors=True)
    DIAG.record(
        "stage1_infer",
        "applied",
        seconds=time.monotonic() - _s1_t0,
        out_path=OUT,
        logits_path=FINAL_LOGITS,
        extra={"style_transfer": STYLE_TRANSFER, "mix_from": MIX_FROM},
    )
elif not FAST_COMMIT:
    DIAG.record("stage1_infer", "skipped", reason="RUN_SUBMISSION=False & FORCE_FULL_TEST=False")"""
    return src.replace('    shutil.rmtree("/kaggle/working/deberta_v3_large", ignore_errors=True)', tail)


def patch_v1_driver(src: str) -> str:
    src = src.replace("if not FAST_COMMIT:", "if RUN_FULL_PIPELINE:")
    old_end = """        report["s10_s"] = _s10_s
        (V1_OUT / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)"""
    new_end = """        report["s10_s"] = _s10_s
        (V1_OUT / "report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)
        DIAG.record(
            "stage2_glm_pb115",
            report.get("status", "unknown"),
            seconds=report.get("total_s", 0.0),
            reason=report.get("reason", ""),
            out_path=OUT,
            logits_path="/kaggle/temp/prefix-votes.npz" if report.get("status") == "applied" else FINAL_LOGITS,
            extra={"member_mode": report.get("member_mode"), "n_blended": report.get("n_blended")},
        )
elif not FAST_COMMIT:
    DIAG.record("stage2_glm_pb115", "skipped", reason="RUN_SUBMISSION=False & FORCE_FULL_TEST=False")"""
    assert old_end in src
    return src.replace(old_end, new_end, 1)


def patch_stage3_cell(src: str) -> str:
    new_cell = '''if RUN_FULL_PIPELINE:
    _s3_t0 = time.monotonic()
    print("Checking sibling models and typography (synchronized state)", flush=True)
    from pngy_residual import Residual

    query_df = pd.read_csv(V1_TEST_CSV, dtype={"id": str})
    train_df = pd.read_csv(os.path.join(DATA, "train.csv"))
    labels = sorted(train_df.model.unique())

    if os.path.exists(FINAL_LOGITS):
        z_raw = np.load(FINAL_LOGITS)
        key = "logits" if "logits" in z_raw else "logp" if "logp" in z_raw else list(z_raw.keys())[0]
        base_lp = np.asarray(z_raw[key], dtype=np.float64)
        if "labels" in z_raw:
            z_labels = list(z_raw["labels"])
            base_lp = base_lp[:, [z_labels.index(l) for l in labels]]
    else:
        base_lp = np.log(1.0 / 18.0 * np.ones((len(query_df), 18)))

    post_model = Residual(labels).fit(train_df.text.fillna("").astype(str), train_df.model)
    refined_lp = post_model.predict_log_probability(base_lp, query_df.text.fillna("").astype(str))

    current_sub = pd.read_parquet(OUT)
    current_preds = current_sub.model.to_numpy(dtype=object, copy=True)

    _v1_glm_mask = np.isin(current_preds, ["glm-5.3", "glm-5.3-flash"])
    _protect = np.zeros(len(query_df), dtype=bool)
    _v1_sel_mask = np.zeros(len(query_df), dtype=bool)
    _report = json.loads((V1_OUT / "report.json").read_text()) if (V1_OUT / "report.json").is_file() else {}

    logp_final = refined_lp.copy()
    if _report.get("status") == "applied":
        with np.load("/kaggle/temp/prefix-votes.npz", allow_pickle=False) as _v:
            assert _v["ids"].tolist() == query_df.id.astype(str).tolist() == current_sub.id.astype(str).tolist()
            assert set(_v["labels"].tolist()) == set(labels)
            _post = _v["logits"][:, [_v["labels"].tolist().index(c) for c in labels]]
            _v1_sel_mask = (
                _v["sel_mask"].astype(bool)
                if "sel_mask" in _v
                else ~np.isclose(_post, base_lp, atol=1e-5).all(axis=1)
            )
        assert np.array_equal(np.asarray(labels)[_post.argmax(1)], current_preds)
        from prefix_decisions import fable_return

        _protect = fable_return(base_lp, _post, labels)
        try:
            delta = _post - base_lp
            adjusted = refined_lp.copy()
            for prefix in ("claude-", "gpt-", "gemini-"):
                group = np.flatnonzero([l.startswith(prefix) for l in labels])
                within = delta[:, group]
                adjusted[:, group] += 0.55 * np.clip(within - within.mean(axis=1, keepdims=True), -3.0, 3.0)
            win = refined_lp.argmax(1)
            other = adjusted.argmax(1)
            family = np.asarray([l.split("-")[0] for l in labels])
            top = np.sort(refined_lp, axis=1)
            keep = (family[win] == family[other]) & ((top[:, -1] - top[:, -2]) < 0.8) & (~_v1_glm_mask) & (~_protect)
            logp_final[keep] = adjusted[keep]
            print("sibling odds: logp synchronized on", int(keep.sum()), "rows", flush=True)
        except Exception as _e_sib:
            print("sibling odds left out:", repr(_e_sib), flush=True)
        logp_final[_v1_sel_mask] = _post[_v1_sel_mask]

    _prot = _v1_glm_mask | _protect | _v1_sel_mask
    logp_final -= logp_final.max(1, keepdims=True)
    P_final = np.exp(logp_final)
    P_final /= P_final.sum(1, keepdims=True)
    current_preds = np.where(_prot, current_preds, np.asarray(labels)[P_final.argmax(1)])

    _typo_fixed = 0
    _SPACED_ALLOWED = {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}
    _SPACED_FORBIDDEN = np.array([l not in _SPACED_ALLOWED for l in labels])
    _NO_CURLY = np.array([l.startswith("claude-") or l.startswith("glm-") for l in labels])
    _NO_GEMINI = np.array([l.startswith("gemini-") for l in labels])

    for _i, _t in enumerate(query_df.text.fillna("").astype(str)):
        if _prot[_i]:
            continue
        _has_spaced = " — " in _t
        _has_curly = any(c in _t for c in ("’", "‘", "“", "”"))
        _has_em = "—" in _t
        _violates = (
            (_has_spaced and current_preds[_i] not in _SPACED_ALLOWED)
            or (_has_curly and (current_preds[_i].startswith("claude-") or current_preds[_i].startswith("glm-")))
            or (_has_em and current_preds[_i].startswith("gemini-"))
        )
        if not _violates:
            continue
        _masked = P_final[_i].copy()
        if _has_spaced:
            _masked[_SPACED_FORBIDDEN] = 0.0
        if _has_curly:
            _masked[_NO_CURLY] = 0.0
        if _has_em:
            _masked[_NO_GEMINI] = 0.0
        if _masked.sum() == 0:
            _masked = P_final[_i].copy()
            if _has_spaced:
                _masked[_SPACED_FORBIDDEN] = 0.0
            elif _has_curly:
                _masked[_NO_CURLY] = 0.0
            elif _has_em:
                _masked[_NO_GEMINI] = 0.0
        if _masked.sum() > 0:
            P_final[_i] = _masked / _masked.sum()
            logp_final[_i] = np.log(np.clip(P_final[_i], 1e-12, 1.0))
            current_preds[_i] = labels[P_final[_i].argmax()]
            _typo_fixed += 1

    logp_final -= logp_final.max(1, keepdims=True)
    save_stage_state(STAGE_STATE_NPZ, query_df.id.astype(str).tolist(), labels, logp_final, _prot)
    current_sub["model"] = current_preds
    assert current_sub["model"].isin(labels).all() and len(current_sub) == len(query_df)
    candidate_path = V1_OUT / "style.parquet"
    current_sub.to_parquet(candidate_path, index=False)
    checked = validate_submission(candidate_path)
    assert checked.model.tolist() == current_preds.tolist()
    os.replace(candidate_path, OUT)
    print(f"Typography changes = {_typo_fixed} | protected = {int(_prot.sum())}", flush=True)
    DIAG.record(
        "stage3_residual_typo",
        "applied",
        seconds=time.monotonic() - _s3_t0,
        out_path=OUT,
        logits_path=STAGE_STATE_NPZ,
        extra={"typo_fixed": int(_typo_fixed), "protected_rows": int(_prot.sum())},
    )
elif not FAST_COMMIT:
    DIAG.record("stage3_residual_typo", "skipped", reason="RUN_SUBMISSION=False & FORCE_FULL_TEST=False")
'''
    return new_cell


def patch_kimi_apply(src: str, enable_pair_hint: bool) -> str:
    src = src.replace(
        "scores, locked = plan.decision_scores(refined, base, labels, posterior)",
        "from ntl_diag import load_stage_state\n        scores, locked = load_stage_state(STAGE_STATE_NPZ, frame.id.astype(str).tolist(), labels)",
    )
    if enable_pair_hint:
        src = src.replace(
            '        pred = plan.update(\n            frame, labels, scores, previous, locked, idx, z["probe"], z["shift"], compare\n        )\n    changed = pred != previous',
            '        pred = plan.update(\n            frame, labels, scores, previous, locked, idx, z["probe"], z["shift"], compare\n        )\n        hint = (tuple(frame.id), tuple(labels), previous.copy(), idx.copy(), z["probe"].copy())\n    changed = pred != previous',
        )
        src = src.replace(
            'return pred, dict(read=len(idx), paired=int(compare.sum()), changed=int(changed.sum()))',
            'return pred, dict(read=len(idx), paired=int(compare.sum()), changed=int(changed.sum())), hint',
        )
        src = src.replace(
            '    report = {"status": "skipped"}',
            '    plan.PAIR_HINT = None\n    report = {"status": "skipped"}',
        )
        src = src.replace(
            'chosen, counts = apply_vote(result, frame, labels, scores, locked, current, ref)',
            'chosen, counts, hint = apply_vote(result, frame, labels, scores, locked, current, ref)',
        )
        src = src.replace(
            'report.update(status="applied", **counts)',
            'report.update(status="applied", **counts)\n            plan.PAIR_HINT = hint',
        )
    return src


def patch_kimi_driver(src: str) -> str:
    return '''if RUN_FULL_PIPELINE:
    kimi_report = {"status": "disabled", "seconds": 0.0}
    if USE_KIMI:
        from kimi_apply import run as run_kimi

        kimi_report = run_kimi(
            V1_TEST_CSV,
            OUT,
            labels,
            base_lp,
            refined_lp,
            _post if _report.get("status") == "applied" else None,
            NB_T0,
            validate_submission,
            root=Path("/kaggle/input"),
            scratch=Path("/kaggle/temp"),
        )
    DIAG.record(
        "stage4_kimi",
        kimi_report.get("status", "unknown"),
        seconds=kimi_report.get("seconds", 0.0),
        reason=kimi_report.get("reason", ""),
        out_path=OUT,
        extra={k: v for k, v in kimi_report.items() if k not in ("status", "seconds", "reason")},
    )
elif not FAST_COMMIT:
    kimi_report = {"status": "skipped"}
    DIAG.record("stage4_kimi", "skipped", reason="RUN_SUBMISSION=False & FORCE_FULL_TEST=False")'''


def patch_clm_driver(src: str, use_sibling_consensus: bool) -> str:
    src = src.replace("if not FAST_COMMIT:", "if RUN_FULL_PIPELINE:")
    old_logits = """            _v1 = (
                json.loads((Path(v1_out) / "report.json").read_text())
                if v1_out is not None and (Path(v1_out) / "report.json").is_file()
                else {}
            )
            _src = CLM_POST if _v1.get("status") == "applied" else final_logits
            with np.load(_src, allow_pickle=False) as _z:
                assert _z["ids"].astype(str).tolist() == _q.id.tolist(), (
                    "logits order differs from test.csv"
                )
                _lab = _z["labels"].astype(str).tolist()
                _L = _z["logits"][:, [_lab.index(c) for c in CLM_GPT4]].astype(np.float64)"""
    new_logits = """            _stage_lp, _stage_prot = load_stage_state(STAGE_STATE_NPZ, _q.id.tolist(), sorted(_labels))
            _src = STAGE_STATE_NPZ
            _cols = [sorted(_labels).index(c) for c in CLM_GPT4]
            _L = _stage_lp[:, _cols].astype(np.float64)"""
    assert old_logits in src, "clm logits block missing"
    src = src.replace(old_logits, new_logits, 1)

    if use_sibling_consensus:
        # Since _L is now synchronized stage3-logits (already includes Residual + Odds), pass base=refined=_L so sibling_consensus does not double-shift
        src = src.replace(
            "_pool = sibling_consensus(_L[_ix], _pp, base_lp[np.ix_(_ix, _cols)],\n                                      refined_lp[np.ix_(_ix, _cols)], CLM_W)",
            "_pool = sibling_consensus(_L[_ix], _pp, _L[_ix], _L[_ix], CLM_W)",
        )
    else:
        old_sc = """            _cols = [labels.index(c) for c in CLM_GPT4]
            _pool = sibling_consensus(_L[_ix], _pp, base_lp[np.ix_(_ix, _cols)],
                                      refined_lp[np.ix_(_ix, _cols)], CLM_W)
            _reference = (_L[_ix] + CLM_W * np.log(_pp + 1e-9)).argmax(1)
            _clm_rep["different_from_product"] = int((_pool.argmax(1) != _reference).sum())
            _new = np.asarray(CLM_GPT4)[_pool.argmax(1)]"""
        new_sc = """            _new = np.asarray(CLM_GPT4)[(_L[_ix] + CLM_W * np.log(_pp + 1e-9)).argmax(1)]"""
        assert old_sc in src, "clm sibling_consensus call missing"
        src = src.replace(old_sc, new_sc, 1)

    old_tail = """    _clm_report = _clm_member(OUT, V1_TEST_CSV, V1_OUT, FINAL_LOGITS, NB_T0, CLM_DIR)"""
    new_tail = """    if USE_CLM:
        _clm_report = _clm_member(OUT, V1_TEST_CSV, V1_OUT, FINAL_LOGITS, NB_T0, CLM_DIR)
    else:
        _clm_report = {"status": "disabled", "seconds": 0.0}
    DIAG.record(
        "stage5_clm",
        _clm_report.get("status", "unknown"),
        seconds=_clm_report.get("seconds", 0.0),
        reason=_clm_report.get("reason", ""),
        out_path=OUT,
        extra={k: v for k, v in _clm_report.items() if k not in ("status", "seconds", "reason")},
    )
elif not FAST_COMMIT:
    _clm_report = {"status": "skipped"}
    DIAG.record("stage5_clm", "skipped", reason="RUN_SUBMISSION=False & FORCE_FULL_TEST=False")"""
    assert old_tail in src
    return src.replace(old_tail, new_tail, 1)


def patch_duel_apply(src: str, enable_pair_fusion: bool) -> str:
    src = src.replace(
        "logits, locked = kimi_plan.decision_scores(refined, base, labels, posterior)",
        "from ntl_diag import load_stage_state\n        logits, locked = load_stage_state(STAGE_STATE_NPZ, frame.id.astype(str).tolist(), labels)",
    )
    if enable_pair_fusion:
        fuse_code = '''PAIR_FUSION = True


def fuse_pair(frame, labels, logits, current, locked, keep_kimi):
    hint = getattr(kimi_plan, "PAIR_HINT", None)
    if not PAIR_FUSION or not keep_kimi or hint is None:
        return logits
    ids, names, previous, rows, probe = hint
    if ids != tuple(frame.id) or names != tuple(labels):
        return logits
    merged = logits.copy()
    ranks = np.argsort(-logits[rows], axis=1, kind="stable")[:, :2]
    for r, i in enumerate(rows):
        a, b = ranks[r]
        if locked[i] or previous[i] != a or current[i] not in (a, b):
            continue
        if any(labels[j].startswith(("kimi-", "gpt-", "glm-")) for j in (a, b)):
            continue
        margin = logits[i, a] - logits[i, b] + kimi_plan.PROBE_WEIGHT * (
            float(probe[r, a]) - float(probe[r, b])
        )
        if not np.isfinite(margin) or abs(margin) < 1e-7:
            continue
        if current[i] != (a if margin > 0 else b):
            continue
        merged[i, current[i]] = logits[i, b] + abs(margin)
        merged[i, b if margin > 0 else a] = logits[i, b]
    return merged


def propose('''
        src = src.replace("def propose(", fuse_code, 1)
        src = src.replace(
            "current = np.array([labels.index(x) for x in baseline.model])\n",
            "current = np.array([labels.index(x) for x in baseline.model])\n    logits = fuse_pair(frame, labels, logits, current, locked, keep_kimi)\n",
            1,
        )
    return src


def patch_atlas_driver(src: str) -> str:
    return '''if RUN_FULL_PIPELINE:
    atlas_report = {"status": "disabled", "seconds": 0.0}
    if USE_ATLAS:
        from duel_apply import run as compare_final_pairs

        atlas_report = compare_final_pairs(
            V1_TEST_CSV,
            OUT,
            labels,
            base_lp,
            refined_lp,
            _post if _report.get("status") == "applied" else None,
            kimi_report.get("status") == "applied",
            NB_T0,
            validate_submission,
            root=Path("/kaggle/input"),
            scratch=Path("/kaggle/temp"),
        )
    DIAG.record(
        "stage6_atlas",
        atlas_report.get("status", "unknown"),
        seconds=atlas_report.get("seconds", 0.0),
        reason=atlas_report.get("reason", ""),
        out_path=OUT,
        extra={k: v for k, v in atlas_report.items() if k not in ("status", "seconds", "reason")},
    )
elif not FAST_COMMIT:
    atlas_report = {"status": "skipped"}
    DIAG.record("stage6_atlas", "skipped", reason="RUN_SUBMISSION=False & FORCE_FULL_TEST=False")'''


def patch_final_cell(src: str, cfg: dict) -> str:
    return f'''# === CPU OOF VALIDATION & DIAGNOSTICS EXPORT ===
_pb_dirs = sorted(Path("/kaggle/input").glob("**/paired_token_features.parquet"))
if _pb_dirs:
    DIAG.oof_results["pb115_5fold_oof"] = run_pb115_cpu_oof(
        str(_pb_dirs[0].parent),
        str(Path(DATA) / "train.csv"),
        use_glm_pair={cfg['glm_pair_share'] > 0!r},
        glm_pair_share={cfg['glm_pair_share']!r},
    )
else:
    DIAG.oof_results["pb115_5fold_oof"] = {{"status": "skipped", "reason": "PB115 dataset not mounted"}}

diag_summary = DIAG.finalize(OUT, "/kaggle/working")
print("Diagnostics written:", f"/kaggle/working/diag_{{EXP_NAME}}.json", flush=True)
print("OOF summary:", json.dumps(DIAG.oof_results, indent=2), flush=True)

result = None
if Path(OUT).is_file():
    result = validate_submission(OUT)
    fingerprint = hashlib.sha256(Path(OUT).read_bytes()).hexdigest()
    if FAST_COMMIT:
        print("Public example only (RUN_SUBMISSION=" + str(RUN_SUBMISSION) + ").", flush=True)
    elif RUN_FULL_PIPELINE:
        print("Rows changed since base ensemble:", int((result.model != base_predictions.model).sum()), flush=True)
        print("Stage statuses:", {{s["stage"]: s["status"] for s in DIAG.stages}}, flush=True)
    print("Verified rows", len(result), "SHA-256", fingerprint)
    display(result.head())
else:
    print("Non-submission dry run complete (no prediction file written at OUT=" + OUT + ").", flush=True)'''


PERMS = [
    {
        "file": "perm1_repaired_anchor.ipynb",
        "name": "perm1_repaired_anchor",
        "desc": "Repaired Common Anchor: Stage-1 (MIX_FROM=19, no shape_vote) + Stage-2 paired_reader (GLM_PAIR_SHARE=0) + Repaired Stage-3 unified state. No Kimi/CLM/ATLAS.",
        "adaptive_groups": False,
        "mix_from": 19,
        "style_transfer": False,
        "bagged_pb115": False,
        "glm_pair_share": 0.0,
        "use_kimi": False,
        "use_clm": False,
        "use_sibling_consensus": False,
        "use_atlas": False,
        "pair_fusion": False,
    },
    {
        "file": "perm2_anchor_bagged_pb115_glmpair.ipynb",
        "name": "perm2_anchor_bagged_pb115_glmpair",
        "desc": "Anchor + MIX_FROM=8 adaptive groups + Orig bagged 3-C LR/5-seed LGB + Exp 89 Conf + B's glm_pair (0.30). No Kimi/CLM/ATLAS.",
        "adaptive_groups": True,
        "mix_from": 8,
        "style_transfer": False,
        "bagged_pb115": True,
        "glm_pair_share": 0.30,
        "use_kimi": False,
        "use_clm": False,
        "use_sibling_consensus": False,
        "use_atlas": False,
        "pair_fusion": False,
    },
    {
        "file": "perm3_anchor_atlas_repaired.ipynb",
        "name": "perm3_anchor_atlas_repaired",
        "desc": "Repaired Anchor + ATLAS pairwise duel (WEIGHT=0.40) reading synchronized Stage-3 logits & _prot mask. No Kimi/CLM.",
        "adaptive_groups": False,
        "mix_from": 19,
        "style_transfer": False,
        "bagged_pb115": False,
        "glm_pair_share": 0.0,
        "use_kimi": False,
        "use_clm": False,
        "use_sibling_consensus": False,
        "use_atlas": True,
        "pair_fusion": False,
    },
    {
        "file": "perm4_anchor_b_consensus_pair.ipynb",
        "name": "perm4_anchor_b_consensus_pair",
        "desc": "Repaired Anchor + B's intra-family bundle: shape_vote (STYLE_TRANSFER=True) + glm_pair (0.30) + repaired CLM sibling_consensus. No Kimi/ATLAS.",
        "adaptive_groups": False,
        "mix_from": 19,
        "style_transfer": True,
        "bagged_pb115": False,
        "glm_pair_share": 0.30,
        "use_kimi": False,
        "use_clm": True,
        "use_sibling_consensus": True,
        "use_atlas": False,
        "pair_fusion": False,
    },
    {
        "file": "perm5_full_repaired_synergy.ipynb",
        "name": "perm5_full_repaired_synergy",
        "desc": "Full Repaired Synergy: MIX_FROM=8 + shape_vote + Orig bagged PB-115/Exp89 + glm_pair (0.30) + Kimi (PAIR_HINT) + repaired CLM sibling_consensus + PAIR_FUSION ATLAS on unified state.",
        "adaptive_groups": True,
        "mix_from": 8,
        "style_transfer": True,
        "bagged_pb115": True,
        "glm_pair_share": 0.30,
        "use_kimi": True,
        "use_clm": True,
        "use_sibling_consensus": True,
        "use_atlas": True,
        "pair_fusion": True,
    },
]


def build_notebook(base_nb: dict, cfg: dict) -> dict:
    nb = copy.deepcopy(base_nb)
    cells = nb["cells"]

    # Patch key cells by index in B (95 cells)
    set_src(cells[2], patch_config_cell(get_src(cells[2]), cfg))
    set_src(cells[20], patch_pngy_residual(get_src(cells[20])))
    set_src(cells[35], patch_run_infer(get_src(cells[35])))
    set_src(cells[54], patch_paired_reader(get_src(cells[54]), cfg["glm_pair_share"]))
    if cfg["bagged_pb115"]:
        set_src(cells[56], patch_v1_stage_bagged(get_src(cells[56])))
    set_src(cells[63], patch_v1_driver(get_src(cells[63])))
    set_src(cells[66], patch_stage3_cell(get_src(cells[66])))
    set_src(cells[72], patch_kimi_apply(get_src(cells[72]), cfg["pair_fusion"]))
    set_src(cells[73], patch_kimi_driver(get_src(cells[73])))
    set_src(cells[77], patch_clm_driver(get_src(cells[77]), cfg["use_sibling_consensus"]))
    set_src(cells[88], patch_duel_apply(get_src(cells[88]), cfg["pair_fusion"]))
    set_src(cells[89], patch_atlas_driver(get_src(cells[89])))
    set_src(cells[91], patch_final_cell(get_src(cells[91]), cfg))

    # Insert ntl_diag.py writer cell BEFORE config cell (index 2) so Cell 3 can import ntl_diag
    md_header = (
        f"# {cfg['name']}\n\n"
        f"**Experiment:** {cfg['desc']}\n\n"
        f"- **Run mode toggle:** edit `RUN_SUBMISSION` / `FORCE_FULL_TEST` in Cell 4.\n"
        f"- **Diagnostics:** writes `/kaggle/working/diag_{cfg['name']}.json`, "
        f"`diag_{cfg['name']}_stages.csv`, and `preds_{cfg['name']}.parquet`.\n"
    )
    cells[0] = make_md_cell(md_header)
    cells.insert(2, make_code_cell(NTL_DIAG_CODE))
    return nb


def validate_notebook(path: Path) -> int:
    data = json.loads(path.read_text(encoding="utf-8"))
    parsed = 0
    for idx, cell in enumerate(data["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = get_src(cell)
        lines = src.splitlines()
        if lines and lines[0].startswith("%%writefile"):
            if not lines[0].endswith(".py"):
                continue
            code = "\n".join(lines[1:])
        else:
            code = src
        ast.parse(code, filename=f"{path.name}:cell_{idx}")
        parsed += 1
    return parsed


def main() -> None:
    base_nb = json.loads(BASE_B.read_text(encoding="utf-8"))
    for cfg in PERMS:
        out_path = ROOT / cfg["file"]
        nb = build_notebook(base_nb, cfg)
        out_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        n_cells = validate_notebook(out_path)
        print(f"OK {out_path.name}: {len(nb['cells'])} cells, {n_cells} python cells AST-verified")


if __name__ == "__main__":
    main()
