# Use a pipeline as a high-level helper
from transformers import pipeline

pipe = pipeline("text-generation", model="Bateesa/Qwen2.5-Agricultural-Reasoning")
messages = [
    {"role": "user", "content": "Who are you?"},
]
pipe(messages)