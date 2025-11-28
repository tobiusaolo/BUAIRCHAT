"""
Simple script to test direct model loading and generation speed.
"""
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

print("=" * 70)
print("Testing Direct Model Loading and Generation")
print("=" * 70)

# Load model directly
print("\n1. Loading tokenizer...")
start = time.time()
tokenizer = AutoTokenizer.from_pretrained("Bateesa/Qwen2.5-Agricultural-Reasoning", trust_remote_code=True)
print(f"Tokenizer loaded in {time.time() - start:.2f}s")

print("\n2. Loading model...")
start = time.time()

# Handle CPU loading - disable quantization config
if torch.cuda.is_available():
    model = AutoModelForCausalLM.from_pretrained(
        "Bateesa/Qwen2.5-Agricultural-Reasoning",
        trust_remote_code=True,
        device_map="auto",
        low_cpu_mem_usage=True,
    )
else:
    # CPU: Load config and disable quantization
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(
        "Bateesa/Qwen2.5-Agricultural-Reasoning",
        trust_remote_code=True
    )
    if hasattr(config, 'quantization_config'):
        config.quantization_config = None
    
    model = AutoModelForCausalLM.from_pretrained(
        "Bateesa/Qwen2.5-Agricultural-Reasoning",
        config=config,
        trust_remote_code=True,
        device_map=None,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model = model.to("cpu")

model.eval()
print(f"Model loaded in {time.time() - start:.2f}s")

# Test queries
test_queries = [
    "How to improve soil fertility?",
    "What are the best methods to prevent soil erosion?",
    "How to control pests in organic farming?"
]

print("\n" + "=" * 70)
print("Testing Generation Speed")
print("=" * 70)

for i, query in enumerate(test_queries, 1):
    print(f"\nTest {i}: {query}")
    
    messages = [
        {"role": "user", "content": query},
    ]
    
    start = time.time()
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    
    if torch.cuda.is_available():
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
    else:
        inputs = {k: v.to("cpu") for k, v in inputs.items()}
    
    tokenize_time = time.time() - start
    
    start = time.time()
    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            num_beams=1,
            use_cache=True,
        )
    generation_time = time.time() - start
    
    start = time.time()
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)
    decode_time = time.time() - start
    
    total_time = tokenize_time + generation_time + decode_time
    word_count = len(response.split())
    
    print(f"  Tokenize: {tokenize_time:.3f}s")
    print(f"  Generate: {generation_time:.3f}s")
    print(f"  Decode: {decode_time:.3f}s")
    print(f"  Total: {total_time:.3f}s")
    print(f"  Words: {word_count}")
    print(f"  Response: {response[:150]}...")
    
    if total_time <= 2.0:
        print(f"  ✅ Within 2s target!")
    else:
        print(f"  ⚠️  Exceeded 2s target")

print("\n" + "=" * 70)
print("Test Complete")
print("=" * 70)

