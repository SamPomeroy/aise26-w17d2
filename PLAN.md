# PLAN — W17D2 Fine-Tuning Run

## Model choice
- distilbert-base-uncased
- Chosen for speed, simplicity, and as a standard baseline model

## Fine-tuning strategy
- Full fine-tune (no LoRA)
- Reason: small model + small task + simplest setup for a clean, reviewable baseline

## Evaluation slices
1. Negation-heavy sentences (e.g., "not good", "didn't like it")
2. Very short inputs (1–3 words)
3. Mixed sentiment sentences ("good but...", "bad yet...")

## Success metric
- Primary metric: validation accuracy
- Target: ≥ 85%

