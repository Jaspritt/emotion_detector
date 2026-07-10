"""
ab_comparison.py
================
Compares two models using the EXACT same sentiment_layer.py pipeline.

Both models go through:
  1. check_safety() - safety layer
  2. run_model() - emotion model
  3. check_hopelessness() - keyword post-processing
  4. detect_emotion() - full combined pipeline

Model A - SamLowe/roberta-base-go_emotions   (pre-trained, off-the-shelf)
Model B - sentiment-detector-emotion-model-final          (fine-tuned on GoEmotions + dair-ai) + synthetic data (v5)

Run:
    python ab_comparison.py

Output:
    - Side-by-side results printed to terminal
    - Full report saved to ab_comparison_report.txt
"""

import json
import os
import datetime

# --- Import the full sentiment_layer pipeline ----------
import sentiment_layer as sl

# --- Paths ------------------------------------------------
SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
TEST_DATASET = os.path.join(SCRIPT_DIR, "test_dataset.json")
REPORT_PATH  = os.path.join(SCRIPT_DIR, "ab_comparison_report.txt")


# ----------------------------------------------------
# MODEL SWITCHING
# ----------------------------------------------------

def switch_model(model_key: str):
    """
    Switches the active model in sentiment_layer's CONFIG.
    Resets MODEL_PIPELINE to None so the new model loads on next call.

    sentiment_layer uses a global MODEL_PIPELINE that loads lazily.
    By setting it to None, we force it to reload when detect_emotion()
    is called next - picking up the new active_model from CONFIG.

    Args:
        model_key: key from config.json available_models
                   e.g. "goemotions" or "sentiment-detector_finetuned"
    """
    sl.CONFIG["active_model"] = model_key
    sl.MODEL_PIPELINE = None   # force reload on next call
    print(f"  Switched to: {model_key} ({sl.get_active_model_config()['name']})")


# ----------------------------------------------------
# METRICS
# ----------------------------------------------------

def compute_metrics(true_labels: list, pred_labels: list, all_labels: list) -> dict:
    """Accuracy, per-class P/R/F1, macro averages."""
    total    = len(true_labels)
    accuracy = sum(t == p for t, p in zip(true_labels, pred_labels)) / max(total, 1)

    per_class = {}
    for label in all_labels:
        tp = sum(1 for t, p in zip(true_labels, pred_labels) if t == label and p == label)
        fp = sum(1 for t, p in zip(true_labels, pred_labels) if t != label and p == label)
        fn = sum(1 for t, p in zip(true_labels, pred_labels) if t == label and p != label)
        support = sum(1 for t in true_labels if t == label)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        per_class[label] = {
            "precision": prec, "recall": rec,
            "f1": f1, "support": support
        }

    active   = [c for c in per_class if per_class[c]["support"] > 0]
    macro_p  = sum(per_class[c]["precision"] for c in active) / max(len(active), 1)
    macro_r  = sum(per_class[c]["recall"]    for c in active) / max(len(active), 1)
    macro_f1 = sum(per_class[c]["f1"]        for c in active) / max(len(active), 1)

    return {
        "accuracy":        accuracy,
        "per_class":       per_class,
        "macro_precision": macro_p,
        "macro_recall":    macro_r,
        "macro_f1":        macro_f1,
    }


# ----------------------------------------------------
# RUN PREDICTIONS FOR ONE MODEL
# ----------------------------------------------------

def run_predictions(test_cases: list, model_label: str) -> list:
    """
    Runs all test cases through the full sentiment_layer pipeline.

    Uses detect_emotion() which internally calls:
      check_safety() -> run_model() -> check_hopelessness()

    This is IDENTICAL to how the live sentiment-detector pipeline processes messages.

    Args:
        test_cases:  list of test case dicts from test_dataset.json
        model_label: short name for logging ("Model A" or "Model B")

    Returns:
        list of predicted emotion strings, one per test case
    """
    predictions = []
    total = len(test_cases)

    for i, case in enumerate(test_cases):
        msg = case["message"]

        # Step 1 - Safety check (same as live pipeline)
        safety = sl.check_safety(msg)
        if safety["safety_triggered"]:
            predictions.append("safety")
            continue

        # Step 2+3+4 - Full emotion detection pipeline
        # detect_emotion() = run_model() + check_hopelessness()
        try:
            result = sl.detect_emotion(msg)
            predictions.append(result["emotion"])
        except Exception as e:
            print(f"  Warning: prediction failed for case {i}: {e}")
            predictions.append("uncertain")

        # Progress indicator
        if (i + 1) % 20 == 0 or (i + 1) == total:
            print(f"  {model_label}: {i + 1}/{total} done...")

    return predictions


# ----------------------------------------------------
# MAIN COMPARISON
# ----------------------------------------------------

def run_comparison():
    lines = []
    def p(text=""):
        print(text)
        lines.append(text)

    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    p("=" * 72)
    p("  sentiment-detector SENTIMENT LAYER - A/B MODEL COMPARISON")
    p(f"  Generated  : {now}")
    p(f"  Dataset    : test_dataset.json  (95 messages)")
    p(f"  Pipeline   : sentiment_layer.py  (identical for both models)")
    p()

    # Read comparison model name from config for display
    _comp_key  = sl.CONFIG.get("comparison_model", "goemotions")
    _comp_name = sl.CONFIG["available_models"].get(_comp_key, {}).get("name", _comp_key)

    p(f"  Model A - {_comp_name}")
    p(f" GoEmotion + dair-ai + shreyaspullehf + Anthropic synthetic dataset.")
    p(f"  Model B - sentiment-detector-emotion-model-final  (GoEmotion + dair-ai + shreyaspullehf + Anthropic synthetic + Empatic Twitter dataset)")
    p()
    p("  Pipeline applied to both models:")
    p("    1. check_safety()       - safety layer")
    p("    2. run_model()          - emotion classification")
    p("    3. check_hopelessness() - keyword post-processing")
    p("=" * 72)

    # --- Load test cases ---------------------
    with open(TEST_DATASET) as f:
        d = json.load(f)
    test_cases  = d["test_cases"]
    true_labels = [c["expected_emotion"] for c in test_cases]
    messages    = [c["message"]          for c in test_cases]
    all_labels  = sorted(set(true_labels))

    p(f"\n  Test cases : {len(test_cases)}")
    p(f"  Labels     : {', '.join(all_labels)}")


    # ── Read comparison model from config ─────────────────────
    # To swap Model A: change "comparison_model" in config.json
    # To add a new model: add it to available_models + add a label map

    comparison_key  = sl.CONFIG.get("comparison_model", "goemotions")
    comparison_cfg  = sl.CONFIG["available_models"].get(comparison_key, {})
    comparison_name = comparison_cfg.get("name", comparison_key)

    # ── Run Model A (comparison baseline) ─────────────────────
    p("\n" + "-" * 72)
    p(f"  MODEL A - {comparison_name}")
    p(f" GoEmotion + dair-ai + shreyaspullehf + Anthropic synthetic dataset. ")
    p(f"  To swap: change 'comparison_model' in config.json")
    p("-" * 72)
    switch_model(comparison_key)
    preds_a = run_predictions(test_cases, "Model A")
    m_a     = compute_metrics(true_labels, preds_a, all_labels)
    p(f"  Model A complete - Macro F1: {m_a['macro_f1']:.4f}")

    # ── Run Model B (your fine-tuned model - always fixed) ────
    p("\n" + "-" * 72)
    p("  MODEL B - sentiment-detector-emotion-model-final  (GoEmotion + dair-ai + shreyaspullehf + Anthropic synthetic + Empatic Twitter dataset)")
    p("-" * 72)
    switch_model("sentiment-detector_finetuned")
    preds_b = run_predictions(test_cases, "Model B")
    m_b     = compute_metrics(true_labels, preds_b, all_labels)
    p(f"  Model B complete - Macro F1: {m_b['macro_f1']:.4f}")

    # ── Format change helper ───────────────────────────────────
    def fmt_change(a, b):
        diff  = b - a
        sign  = "+" if diff >= 0 else ""
        arrow = "↑" if diff > 0.005 else ("↓" if diff < -0.005 else "=")
        return f"{arrow} {sign}{diff:.3f}"

    # ── Overall comparison ─────────────────────────────────────
    p()
    p("=" * 72)
    p("  OVERALL RESULTS")
    p("=" * 72)
    p(f"  {'Metric':22}  {'Model A':>18}  {'Model B':>18}  {'Change':>10}")
    p("  " + "-" * 70)
    p(f"  {'Accuracy':22}  {m_a['accuracy']*100:>17.1f}%  {m_b['accuracy']*100:>17.1f}%  {fmt_change(m_a['accuracy'], m_b['accuracy']):>10}")
    p(f"  {'Macro Precision':22}  {m_a['macro_precision']:>18.3f}  {m_b['macro_precision']:>18.3f}  {fmt_change(m_a['macro_precision'], m_b['macro_precision']):>10}")
    p(f"  {'Macro Recall':22}  {m_a['macro_recall']:>18.3f}  {m_b['macro_recall']:>18.3f}  {fmt_change(m_a['macro_recall'], m_b['macro_recall']):>10}")
    p(f"  {'Macro F1':22}  {m_a['macro_f1']:>18.3f}  {m_b['macro_f1']:>18.3f}  {fmt_change(m_a['macro_f1'], m_b['macro_f1']):>10}")
    p()

    if m_b["macro_f1"] > m_a["macro_f1"]:
        p("  ✓  [B] - (GoEmotion + dair-ai + shreyaspullehf + Anthropic synthetic + Empatic Twitter dataset) outperforms [A] - (GoEmotion + dair-ai + shreyaspullehf + Anthropic synthetic dataset)")
    elif m_b["macro_f1"] < m_a["macro_f1"]:
        p("  ⚠ 4-dataset model (A) outperforms 5-dataset model (B)")
    else:
        p("  = Models perform equally")

    # ── Per-emotion F1 comparison ──────────────────────────────
    p()
    p("=" * 72)
    p("  PER-EMOTION F1 COMPARISON")
    p("=" * 72)
    p(f"  {'Emotion':15}  {'Model A F1':>12}  {'Model B F1':>12}  {'Change':>10}  {'n':>5}")
    p("  " + "─" * 58)

    for label in sorted(all_labels):
        fa     = m_a["per_class"].get(label, {})
        fb     = m_b["per_class"].get(label, {})
        f1_a   = fa.get("f1", 0.0)
        f1_b   = fb.get("f1", 0.0)
        sup    = fa.get("support", 0)
        change = fmt_change(f1_a, f1_b)
        p(f"  {label:15}  {f1_a:>12.3f}  {f1_b:>12.3f}  {change:>10}  {sup:>5}")

    # ── Detailed metrics Model A ───────────────────────────────
    p()
    p("=" * 72)
    p(f"  DETAILED - MODEL A  ({comparison_name})")
    p("=" * 72)
    p(f"  {'Emotion':15}  {'Precision':>10}  {'Recall':>8}  {'F1':>8}  {'n':>5}")
    p("  " + "-" * 50)
    for label in sorted(all_labels):
        m = m_a["per_class"].get(label, {})
        if m.get("support", 0) == 0:
            continue
        flag = "  ⚠ low" if m["f1"] < 0.40 else ""
        p(f"  {label:15}  {m['precision']:>10.3f}  {m['recall']:>8.3f}  {m['f1']:>8.3f}  {m['support']:>5}{flag}")

    # ── Detailed metrics Model B ───────────────────────────────
    p()
    p("=" * 72)
    p("  DETAILED - MODEL B  (sentiment-detector-emotion-model-final)")
    p("=" * 72)
    p(f"  {'Emotion':15}  {'Precision':>10}  {'Recall':>8}  {'F1':>8}  {'n':>5}")
    p("  " + "─" * 50)
    for label in sorted(all_labels):
        m = m_b["per_class"].get(label, {})
        if m.get("support", 0) == 0:
            continue
        flag = "  ⚠ low" if m["f1"] < 0.40 else ""
        p(f"  {label:15}  {m['precision']:>10.3f}  {m['recall']:>8.3f}  {m['f1']:>8.3f}  {m['support']:>5}{flag}")

    # ── Where fine-tuning helped and hurt ─────────────────────
    b_fixes = [
        (c, pa, pb)
        for c, pa, pb in zip(test_cases, preds_a, preds_b)
        if c["expected_emotion"] != pa and c["expected_emotion"] == pb
    ]
    a_wins = [
        (c, pa, pb)
        for c, pa, pb in zip(test_cases, preds_a, preds_b)
        if c["expected_emotion"] == pa and c["expected_emotion"] != pb
    ]
    both_wrong = [
        (c, pa, pb)
        for c, pa, pb in zip(test_cases, preds_a, preds_b)
        if c["expected_emotion"] != pa and c["expected_emotion"] != pb
    ]
    both_right = sum(
        1 for c, pa, pb in zip(test_cases, preds_a, preds_b)
        if c["expected_emotion"] == pa and c["expected_emotion"] == pb
    )

    p()
    p("=" * 72)
    p("  PREDICTION ANALYSIS")
    p("=" * 72)
    p(f"  Both correct          : {both_right}")
    p(f"  Fine-tuning fixed     : {len(b_fixes)}  (A wrong -> B correct)")
    p(f"  Fine-tuning regressed : {len(a_wins)}   (A correct -> B wrong)")
    p(f"  Both wrong            : {len(both_wrong)}")
    p(f"  Net improvement       : {len(b_fixes) - len(a_wins):+d} predictions")

    p()
    p(f"  WHERE FINE-TUNING FIXED THE PREDICTION ({len(b_fixes)}):")
    p("  " + "─" * 68)
    for case, pa, pb in b_fixes:
        p(f"  [{case['expected_emotion']}]  {case['message'][:65]}")
        p(f"    A said: {pa}  ->  B said: {pb}  ✓")
        p()

    p(f"  WHERE FINE-TUNING REGRESSED ({len(a_wins)}):")
    p("  " + "─" * 68)
    for case, pa, pb in a_wins:
        p(f"  [{case['expected_emotion']}]  {case['message'][:65]}")
        p(f"    A said: {pa}  ✓  ->  B said: {pb}  ✗")
        p()

    # ── Academic summary ───────────────────────────────────────
    p("=" * 72)
    p("  END OF REPORT")
    p("=" * 72)

    # ── Save report ────────────────────────────────────────────
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\n  Full report saved to: ab_comparison_report.txt")


if __name__ == "__main__":
    run_comparison()