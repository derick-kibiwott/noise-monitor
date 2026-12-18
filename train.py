import numpy as np
from datasets import Audio, load_dataset
from transformers import (
    ASTFeatureExtractor,
    ASTForAudioClassification,
    Trainer,
    TrainingArguments,
)

MODEL_ID = "MIT/ast-finetuned-audioset-10-10-0.4593"
OUTPUT_DIR = "./my-urban-noise-model"

# 1. Load your folders automatically as labeled classes
dataset = load_dataset("audiofolder", data_dir="dataset", split="train")
dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))
dataset = dataset.train_test_split(test_size=0.2, seed=42)

labels = dataset["train"].features["label"].names
label2id = {label: i for i, label in enumerate(labels)}
id2label = {i: label for i, label in enumerate(labels)}

# 2. Convert raw audio waves into spectrograms for the model
feature_extractor = ASTFeatureExtractor.from_pretrained(MODEL_ID)


def preprocess(batch):
    audio_arrays = [x["array"][: 16000 * 5] for x in batch["audio"]]  # max 5s
    inputs = feature_extractor(audio_arrays, sampling_rate=16000)
    return inputs


encoded_dataset = dataset.map(preprocess, remove_columns=["audio"], batched=True)

# 3. Load pretrained model and swap the output layer for your custom classes
model = ASTForAudioClassification.from_pretrained(
    MODEL_ID,
    num_labels=len(labels),
    label2id=label2id,
    id2label=id2label,
    ignore_mismatched_sizes=True,
)

# 4. Configure fast CPU training (5 passes over your dataset)
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=4,
    num_train_epochs=5,
    learning_rate=3e-5,
    save_strategy="no",
    logging_steps=2,
    use_cpu=True,
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=encoded_dataset["train"],
    eval_dataset=encoded_dataset["test"],
)

print(f"Training custom model on classes: {labels}...")
trainer.train()

# 5. Save your finished custom model & feature extractor locally
trainer.save_model(OUTPUT_DIR)
feature_extractor.save_pretrained(OUTPUT_DIR)
print(f"✅ Done! Your custom model is saved in {OUTPUT_DIR}")
