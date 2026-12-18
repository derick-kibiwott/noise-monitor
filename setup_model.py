import os
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

MODEL_DIR = "./models/urban-noise-ast-v1"
BASE_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"


def build_model():
  if os.path.exists(MODEL_DIR):
    print(f"---Model already exists at {MODEL_DIR}---")
    return

  print(f"Downloading and building local model in {MODEL_DIR}...")
  AutoModelForAudioClassification.from_pretrained(BASE_MODEL).save_pretrained(
      MODEL_DIR
  )
  AutoFeatureExtractor.from_pretrained(BASE_MODEL).save_pretrained(MODEL_DIR)
  print("✅ Custom model folder created successfully!")


if __name__ == "__main__":
  build_model()
