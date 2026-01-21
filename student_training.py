#!/usr/bin/env python3
"""
W17D2: SST-2 Fine-Tuning - Student Template
"""

# =============================================================================
# SECTION 0: SETUP (don't modify)
# =============================================================================

import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import time
import torch
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from sklearn.metrics import accuracy_score, f1_score

DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
print(f"Using device: {DEVICE}")

# =============================================================================
# SECTION 1: YOUR INFO
# =============================================================================

STUDENT_NAME = "Sam Pomeroy"

# =============================================================================
# SECTION 2: MODEL & TRAINING CONFIG
# =============================================================================

MODEL_NAME = "distilbert-base-uncased"

training_args = TrainingArguments(
    output_dir="./results",
    eval_strategy="epoch",
    save_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=32,
    num_train_epochs=1,
    weight_decay=0.01,
    warmup_ratio=0.1,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    logging_steps=100,
    fp16=False,
    report_to="none",
)

# =============================================================================
# SECTION 3: LoRA CONFIG (not used)
# =============================================================================

USE_LORA = False

LORA_CONFIG = {
    "r": 16,
    "lora_alpha": 32,
    "target_modules": ["q_lin", "v_lin"],
    "lora_dropout": 0.05,
    "bias": "none",
}

# =============================================================================
# SECTION 4: TRAINING CODE
# =============================================================================

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return {
        "accuracy": accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, average="binary"),
    }

def main():
    print("=" * 60)
    print(f"SST-2 Training - {STUDENT_NAME}")
    print("=" * 60)
    print(f"Model: {MODEL_NAME}")
    print(f"Strategy: {'LoRA' if USE_LORA else 'Full Fine-Tune'}")
    print("=" * 60)

    print("\n[1/5] Loading dataset...")
    dataset = load_dataset("glue", "sst2")

    print("\n[2/5] Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={0: "negative", 1: "positive"},
        label2id={"negative": 0, "positive": 1},
    )

    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {trainable:,} trainable / {total:,} total")

    print("\n[3/5] Tokenizing...")
    def tokenize(examples):
        return tokenizer(examples["sentence"], truncation=True, max_length=128)

    tokenized_train = dataset["train"].map(
        tokenize, batched=True, remove_columns=["sentence", "idx"]
    )
    tokenized_val = dataset["validation"].map(
        tokenize, batched=True, remove_columns=["sentence", "idx"]
    )

    print("\n[4/5] Setting up trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )

    print("\n[5/5] Training...")
    start = time.time()
    trainer.train()
    elapsed = time.time() - start

    print("\nEvaluating...")
    results = trainer.evaluate()

    minutes, seconds = divmod(int(elapsed), 60)

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Student:       {STUDENT_NAME}")
    print(f"Model:         {MODEL_NAME}")
    print(f"Strategy:      Full Fine-Tune")
    print(f"Training Time: {minutes}m {seconds}s")
    print(f"Accuracy:      {results['eval_accuracy']*100:.2f}%")
    print(f"F1 Score:      {results['eval_f1']:.4f}")
    print("=" * 60)

    submission = (
        f"| {STUDENT_NAME} | {results['eval_accuracy']*100:.2f}% | "
        f"{MODEL_NAME} | Full | {minutes}m {seconds}s |"
    )

    print("\nLEADERBOARD SUBMISSION:")
    print(submission)

    print("\nSaving model to ./my_model...")
    trainer.save_model("./my_model")
    tokenizer.save_pretrained("./my_model")
    print("Done.")

    return results

# =============================================================================
# SECTION 5: RUN
# =============================================================================

if __name__ == "__main__":
    main()
