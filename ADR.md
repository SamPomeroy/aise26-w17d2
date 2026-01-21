# ADR — Full Fine-Tune vs LoRA

## Context
This assignment required a single fine-tuning run that could be reviewed quickly, with clear configuration, evidence, and limitations.

## Decision
I chose a full fine-tune instead of LoRA.

## Rationale
The model is small and the task is simple, so full fine-tuning avoids additional complexity and keeps the setup easy to audit.

## Consequences
Pros:
- Straightforward configuration
- Easy to reproduce and review

Cons:
- More trainable parameters than LoRA
- Slower than parameter-efficient approaches

## Follow-up
- Compare against a LoRA run for larger models or constrained environments
