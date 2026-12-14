# Name_That_LLM

Competition workspace for **Name That LLM** (18-class LLM authorship attribution across `claude`, `gpt`, `gemini`, `glm`, `kimi`, and `qwen`).

---

## Repository Notebooks Overview

| File | Role | Cells |
|---|---|---:|
| `0-730-glm-queue-ramp-tiebreak-cl6-cl5.ipynb` | Original baseline + `cl6/cl5` tie-break (`--sinkhorn 0.30`, single LR+3xLGB) | 41 |
| `0-730-glm-queue-ramp-tiebreak-cl6-cl5 (2).ipynb` | Updated `v115` baseline (`--sinkhorn 0.35`, bagged LR+5xLGB, Exp 89, Exp 79 PA) | 45 |
| `0-730-glm-queue-ramp-tiebreak-cl6-cl5 copy.ipynb` | `(2).ipynb` + inline Stage-3 4-view `LinearSVC` (`w=0.10`) | 45 |
| `adaptive-prompts-v1-0-737-kimi-atlas.ipynb` | V27 Fork A (`MIX_FROM=8` JSD blend, Kimi `PAIR_HINT` -> ATLAS `fuse_pair`) | 93 |
| `gpt-consensus-v4-0-737-glm-pair.ipynb` | V27 Fork B (`shape_vote`, `glm_pair`, `sibling_consensus` CLM) | 95 |
| `perm1_repaired_anchor.ipynb` | Perm 1: Repaired Anchor (`MIX_FROM=19`, `paired_reader`, repaired Stage 3) | 96 |
| `perm2_anchor_bagged_pb115_glmpair.ipynb` | Perm 2: Anchor + `MIX_FROM=8` + Bagged PB-115/Exp 89 + `glm_pair` | 96 |
| `perm3_anchor_atlas_repaired.ipynb` | Perm 3: Anchor + Repaired `ATLAS` (`WEIGHT=0.40`) | 96 |
| `perm4_anchor_b_consensus_pair.ipynb` | Perm 4: Anchor + `shape_vote` + `glm_pair` + Repaired `CLM sibling_consensus` | 96 |
| `perm5_full_repaired_synergy.ipynb` | Perm 5: Full Repaired Synergy (Anchor + Bagged PB-115 + `shape_vote` + `glm_pair` + `Kimi` + `CLM` + `ATLAS`) | 96 |
| `ntl_svc_data_source_benchmark_final.ipynb` | External pool & Stamatatos `SVC4` / `DV-MA` / `DV-SA` benchmark | 29 |
| `ntl_bottleneck_diagnostics_cpu.ipynb` | CPU topic-blinded diagnostics, learning curves & leakage audit | 19 |
| `ntl_lora_finetune_honest_validation.ipynb` | Prompt-grouped LoRA fine-tuning & unseen-set evaluation | 25 |
| `ntl-0662-augmented-eval-and-safety.ipynb` | Separate augmented ensemble eval harness | — |

---

## Architecture Diagrams by Notebook

### 1. `0-730-glm-queue-ramp-tiebreak-cl6-cl5.ipynb` (41 cells)

```mermaid
flowchart TD
    A["Cells 03-06: Bootstrap & KaggleInputs\nNB_T0 starts before background wait"] --> B["Cells 07-10: Background Workers\ncl6 (olmo2_7b) GPU0 + cl5 (4x5 folds) GPU1"]
    B --> C["Cell 28: Wait Gate\nKills unfinished workers at CL6_LIMIT_MIN=40 min"]
    C --> D["Cell 29 Stage 1: infer.py\nPREFIT (svc4=12, tfidf=0.25, distort=0.10)\n+ 5x L24 + DeB + GSQ-27B + Native Q8\nSinkhorn 0.30/0.35 (comp_stack skipped)"]
    D --> E["Cells 32-34 Stage 2: prefix_variant_stage.py\nIQ3 GLM-5.3 & Flash (160 tok, max-cover=0.40)\nSingle LR(0.025) + 3-seed LGB, ramp 0.50->0.60"]
    E --> F["Cells 35-36 Stage 3\nfable_return + Residual + Sibling Odds (gap<0.8, clip+-3)\n+ 3 Hard Typo Vetoes (with else fallback)"]
    F --> G["Cell 37: HOUSE_ZERO='stack' (4/7/7)\n+ cl6/cl5 Tie-Break (M=0.30, C=0.70)"]
```

### 2. `0-730-glm-queue-ramp-tiebreak-cl6-cl5 (2).ipynb` & `copy.ipynb` (45 cells)

```mermaid
flowchart TD
    A["Cells 03-04: pinned_assets.py & Bootstrap\nFilters open_pool (unused by infer.py)"] --> B["Cells 05-08: Background cl6/cl5 Workers\n40-min wait gate at Cell 28"]
    B --> C["Cell 29 Stage 1: infer.py\n5x L24 + DeB + PREFIT + GSQ-27B + Native Q8\nSinkhorn 0.35/0.35 + exports assignment-readers.npz"]
    C --> D["Cells 37-40 Stage 2: v1_stage.py\nBagged 3-C LR + 5-seed LGB\nRamp 0.50->0.62 + Exp 89 Conf [0.85,1.15]"]
    D --> E["Cell 42 Stage 3\nResidual (MARKERS '' bug) + Sibling Odds (gap<0.60, clip+-2.5)\n(Desync: P_final left unadjusted)"]
    E --> F{"copy.ipynb only?"}
    F -- "Yes (copy.ipynb)" --> G["Inline 4-View LinearSVC (w=0.10)\nUnfiltered pools, T=1.0, double-counts svc4"]
    F -- "No ((2).ipynb)" --> H["Cell 42: 3 Hard Typo Vetoes (no else fallback)\n+ Exp 79 PromptConflicts PA (3 L24 heads)"]
    G --> H
    H --> I["Cell 43: HOUSE_ZERO='stack' + cl6/cl5 (M=0.15, C=0.75)"]
```

### 3. `adaptive-prompts-v1-0-737-kimi-atlas.ipynb` (Fork A, 93 cells)

```mermaid
flowchart TD
    A["Cells 02-13: Config (MIX_FROM=8)\nprompt_dp.py (n_exact=5) + gauss.py (JSD posterior_blend)\n+ qwen_groups.py (sim=0.70, cap=18)"] --> B["Cells 14-34: Stage 1 (infer.py)\nPREFIT + 5x L24 + DeB + GSQ-27B + Native Q8\nSinkhorn 0.30/0.35 -> OUT & FINAL_LOGITS"]
    B --> C["Cells 36-62: Stage 2 (paired_reader.py -> v1_stage.py)\nStreamed INT4 GLM-5.3 + IQ3 Flash (512 tok)\nSingle LR + 3-seed LGB, GLM_ALPHA=0.55"]
    C --> D["Cells 64-65: Stage 3\nfable_return + Residual + Sibling Odds (gap<0.8)\n+ 3 Hard Typo Vetoes (logits not saved)"]
    D --> E["Cells 67-72: Stage 4 (Kimi-K3 INT3)\nLayer-69 probe (0.10) + contrast_shift\nExports PAIR_HINT (reads stale decision_scores)"]
    E --> F["Cells 74-75: Stage 5 (clm_member.py)\nQwen3-4B class-LM on CLM_GPT4 (CLM_W=0.60)\nPlain product pooling"]
    F --> G["Cells 78-87: Stage 6 (duel_apply.py ATLAS)\nfuse_pair(PAIR_HINT) + 2-condition duel (WEIGHT=0.40)"]
```

### 4. `gpt-consensus-v4-0-737-glm-pair.ipynb` (Fork B, 95 cells)

```mermaid
flowchart TD
    A["Cells 02-15: Config (ADAPTIVE_GROUPS=True, STYLE_TRANSFER=True)\nshape_vote.py (hashed shape/function vs Qwen OOF)\n+ prompt_dp.py + gauss.py (MIX_FROM=8)"] --> B["Cells 16-35: Stage 1 (infer.py)\nPREFIT + 5x L24 + DeB + GSQ-27B + Native Q8\n+ postprocess() shape_vote -> OUT & FINAL_LOGITS"]
    B --> C["Cells 37-63: Stage 2 (paired_reader.py + glm_pair)\nBinary LR(C=0.025) GLM-5.3 vs Flash (GLM_PAIR_SHARE=0.30)\n+ Single LR/3xLGB PB-115"]
    C --> D["Cells 65-66: Stage 3\nfable_return + Residual + Sibling Odds + 3 Typo Vetoes"]
    D --> E["Cells 68-73: Stage 4 (Kimi-K3 INT3)\nPAIR_HINT removed"]
    E --> F["Cells 75-77: Stage 5 (clm_member.py + sibling_consensus)\nClipped +-0.35 style step + 8-46% overlap hedge"]
    F --> G["Cells 80-89: Stage 6 (duel_apply.py ATLAS)\nPAIR_FUSION removed, WEIGHT=0.40"]
```

### 5. `perm1_repaired_anchor.ipynb` (Perm 1, 96 cells)

```mermaid
flowchart TD
    A["Cells 02-03: ntl_diag.py + Toggle\nRUN_SUBMISSION / FORCE_FULL_TEST + MIX_FROM=19"] --> B["Cells 04-36: Stage 1 (infer.py)\nSHAPE_TRANSFER=False, MIX_FROM=19\nLogs stage1_infer -> DIAG"]
    B --> C["Cells 37-64: Stage 2 (paired_reader + v1_stage)\nGLM_PAIR_SHARE=0.0, single LR + 3-seed LGB\nLogs stage2_glm_pb115 -> DIAG"]
    C --> D["Cells 65-67: Repaired Stage 3\nResidual ('' fixed) + Sibling Odds + _prot Typo Guard\nWrites synchronized stage-state.npz -> DIAG"]
    D --> E["Cells 68-90: Stages 4-6 Disabled\nUSE_KIMI=False, USE_CLM=False, USE_ATLAS=False"]
    E --> F["Cells 91-95: CPU 5-Fold PB-115 OOF\n+ DIAG.finalize() -> diag_perm1.json/csv"]
```

### 6. `perm2_anchor_bagged_pb115_glmpair.ipynb` (Perm 2, 96 cells)

```mermaid
flowchart TD
    A["Cells 02-14: ntl_diag.py + Toggle\nADAPTIVE_GROUPS=True (MIX_FROM=8 JSD blend)"] --> B["Cells 15-36: Stage 1 (infer.py)\nMIX_FROM=8, STYLE_TRANSFER=False -> DIAG"]
    B --> C["Cells 37-64: Upgraded Stage 2\npaired_reader (glm_pair=0.30) + Orig Bagged 3-C LR\n+ 5-seed LGB + Exp 89 Conf -> DIAG"]
    C --> D["Cells 65-67: Repaired Stage 3\nSynchronized stage-state.npz + _prot -> DIAG"]
    D --> E["Cells 68-90: Stages 4-6 Disabled"] --> F["Cells 91-95: CPU 5-Fold OOF (single vs bagged vs glm_pair)\n+ DIAG.finalize() -> diag_perm2.json/csv"]
```

### 7. `perm3_anchor_atlas_repaired.ipynb` (Perm 3, 96 cells)

```mermaid
flowchart TD
    A["Cells 02-36: Stage 1 (MIX_FROM=19, STYLE_TRANSFER=False)"] --> B["Cells 37-64: Stage 2 (paired_reader, GLM_PAIR_SHARE=0.0)"]
    B --> C["Cells 65-67: Repaired Stage 3\nWrites stage-state.npz + _prot"]
    C --> D["Cells 68-78: Stages 4-5 Disabled (Kimi=False, CLM=False)"]
    D --> E["Cells 79-90: Stage 6 ATLAS (duel_apply.py, WEIGHT=0.40)\nReads synchronized stage-state.npz + _prot (no stale logits)\nLogs stage6_atlas -> DIAG"]
    E --> F["Cells 91-95: CPU OOF + DIAG.finalize() -> diag_perm3.json/csv"]
```

### 8. `perm4_anchor_b_consensus_pair.ipynb` (Perm 4, 96 cells)

```mermaid
flowchart TD
    A["Cells 02-36: Stage 1 (MIX_FROM=19, STYLE_TRANSFER=True)\ninfer.py + shape_vote.postprocess() -> DIAG"] --> B["Cells 37-64: Stage 2 (paired_reader, GLM_PAIR_SHARE=0.30)\nSingle LR + 3-seed LGB -> DIAG"]
    B --> C["Cells 65-67: Repaired Stage 3\nWrites stage-state.npz + _prot -> DIAG"]
    C --> D["Cells 68-74: Stage 4 Disabled (USE_KIMI=False)"]
    D --> E["Cells 75-78: Repaired Stage 5 CLM (USE_CLM=True)\nsibling_consensus reads stage-state.npz (base=refined=_L)\nLogs stage5_clm -> DIAG"]
    E --> F["Cells 79-90: Stage 6 Disabled (USE_ATLAS=False)"] --> G["Cells 91-95: CPU OOF + DIAG.finalize() -> diag_perm4.json/csv"]
```

### 9. `perm5_full_repaired_synergy.ipynb` (Perm 5, 96 cells)

```mermaid
flowchart TD
    A["Cells 02-36: Stage 1 (MIX_FROM=8, STYLE_TRANSFER=True)\ninfer.py + JSD posterior_blend + shape_vote -> DIAG"] --> B["Cells 37-64: Upgraded Stage 2\nglm_pair=0.30 + Orig Bagged LR/5xLGB + Exp 89 -> DIAG"]
    B --> C["Cells 65-67: Repaired Stage 3\nUnified stage-state.npz + _prot -> DIAG"]
    C --> D["Cells 68-74: Repaired Stage 4 Kimi (USE_KIMI=True)\nReads stage-state.npz + exports PAIR_HINT -> DIAG"]
    D --> E["Cells 75-78: Repaired Stage 5 CLM (USE_CLM=True)\nsibling_consensus on stage-state.npz -> DIAG"]
    E --> F["Cells 79-90: Repaired Stage 6 ATLAS (USE_ATLAS=True)\nfuse_pair(PAIR_HINT) + stage-state.npz + _prot -> DIAG"]
    F --> G["Cells 91-95: CPU OOF + DIAG.finalize() -> diag_perm5.json/csv"]
```

### 10. Validation & Diagnostic Notebooks (`ntl_svc_data_source_benchmark_final.ipynb`, `ntl_bottleneck_diagnostics_cpu.ipynb`, `ntl_lora_finetune_honest_validation.ipynb`)

```mermaid
flowchart LR
    D1["ntl_bottleneck_diagnostics_cpu.ipynb (19 cells)\nTopic-aware vs topic-blinded views (shape/function/distort/pos),\nlearning curve, within-family error share, leakage test"] --> S1["Diagnostic Verdict\n+ structural_member_probs.csv"]
    D2["ntl_svc_data_source_benchmark_final.ipynb (29 cells)\n20% sealed prompt holdout + 2x5 StratifiedGroupKFold,\nSVC4 vs DV-MA/DV-SA, source transfer & addition ablations"] --> S2["Source Quality Report\n(Note: Cell 21 KeyError pending fix)"]
    D3["ntl_lora_finetune_honest_validation.ipynb (25 cells)\nPrompt-grouped Qwen3 4B/8B/14B LoRA fine-tuning,\nshuffled-label control & unseen-prompt eval"] --> S3["Honest LoRA OOF\n+ train vs unseen gap"]
```
