import transformers, datasets, accelerate, evaluate
print("Transformers:", transformers.__version__)
print("Datasets:", datasets.__version__)
print("Accelerate:", accelerate.__version__)
print("Evaluate:", evaluate.__version__)
from google.colab import files
# =====================
# 1. Install/Imports
# =====================


import pandas as pd
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
import evaluate

# =====================
# 2. Load Data
# =====================
uploaded = files.upload()

train_df = pd.read_csv("train.csv")   # update filename if needed
test_df = pd.read_csv("test.csv")

print(train_df.head())
print(train_df.columns)
print(test_df.head())
print(test_df.columns)

# Rename for consistency
train_df = train_df.rename(columns={"message": "text", "label": "label"})
test_df = test_df.rename(columns={"message": "text"})

# Convert to Hugging Face dataset
train_dataset = Dataset.from_pandas(train_df[["text", "label"]])
test_dataset = Dataset.from_pandas(test_df[["text"]])

# ===================== 
# 3. Tokenizer
# =====================
model_checkpoint = "microsoft/deberta-v3-base"
tokenizer = AutoTokenizer.from_pretrained(model_checkpoint)

def tokenize(batch):
    return tokenizer(batch["text"], padding="max_length", truncation=True)

train_dataset = train_dataset.map(tokenize, batched=True)
test_dataset = test_dataset.map(tokenize, batched=True)

# =====================
# 4. Metrics
# =====================
accuracy = evaluate.load("accuracy")
f1 = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = logits.argmax(axis=-1)
    acc = accuracy.compute(predictions=predictions, references=labels)
    f1_score = f1.compute(predictions=predictions, references=labels, average="weighted")
    return {"accuracy": acc["accuracy"], "f1": f1_score["f1"]}

# =====================
# 5. Model
# =====================
model = AutoModelForSequenceClassification.from_pretrained(model_checkpoint, num_labels=2)

# =====================
# 6. Training Setup
# =====================
training_args = TrainingArguments(
    output_dir="./results",
    evaluation_strategy="epoch",   # ✅ FIXED
    save_strategy="epoch",         # ✅ FIXED
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=8,            # you can try 8–10 for higher accuracy
    weight_decay=0.01,
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    logging_dir="./logs",
    logging_steps=100,
    report_to="none"
)

# =====================
# 7. Trainer
# =====================
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=train_dataset.shuffle(seed=42).select(range(8000)), # small validation split
    tokenizer=tokenizer,
    compute_metrics=compute_metrics,
)

# =====================
# 8. Train
# =====================
trainer.train()

# =====================
# 9. Save Model & Predictions
# =====================
trainer.save_model("./best_model")

preds = trainer.predict(test_dataset)
test_df["label"] = preds.predictions.argmax(axis=-1)
test_df.to_csv("submission.csv", index=False)

print("✅ Training complete! Predictions saved to submission.csv")

from google.colab import files

# Download the predictions
files.download("submission.csv")

# Zip and download the model folder
!zip -r best_model.zip best_model
files.download("best_model.zip")