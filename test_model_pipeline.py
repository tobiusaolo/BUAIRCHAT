"""
Simple script to test model loading using pipeline and generation speed.
"""
import time
import torch
from transformers import pipeline, AutoConfig, AutoModelForCausalLM, AutoTokenizer

print("=" * 70)
print("Testing Model Loading with Pipeline")
print("=" * 70)

# Patch quantization check for CPU loading
if not torch.cuda.is_available():
    import transformers.quantizers.auto as quant_auto
    if hasattr(quant_auto.AutoHfQuantizer, 'supports_quant_method'):
        original_supports = quant_auto.AutoHfQuantizer.supports_quant_method
        
        @staticmethod
        def safe_supports(quantization_config_dict):
            if quantization_config_dict is None:
                return False
            if not isinstance(quantization_config_dict, dict):
                return False
            try:
                return original_supports(quantization_config_dict)
            except Exception:
                return False
        
        quant_auto.AutoHfQuantizer.supports_quant_method = safe_supports
    
    # Patch config.to_dict
    from transformers.configuration_utils import PretrainedConfig
    original_to_dict = PretrainedConfig.to_dict
    
    def patched_to_dict(self):
        quant_backup = None
        if hasattr(self, 'quantization_config') and self.quantization_config is None:
            quant_backup = self.quantization_config
            class DummyQuant:
                def to_dict(self):
                    return None
            self.quantization_config = DummyQuant()
        
        try:
            result = original_to_dict(self)
            if 'quantization_config' in result and result['quantization_config'] is None:
                del result['quantization_config']
            return result
        finally:
            if quant_backup is not None:
                self.quantization_config = quant_backup
    
    PretrainedConfig.to_dict = patched_to_dict

# Use a pipeline as a high-level helper
print("\n1. Loading model with pipeline...")
start = time.time()

# Try loading with pipeline directly, handling quantization errors
try:
    if torch.cuda.is_available():
        pipe = pipeline("text-generation", model="Bateesa/Qwen2.5-Agricultural-Reasoning", trust_remote_code=True)
    else:
        # For CPU, try to load with model_kwargs to disable quantization
        pipe = pipeline(
            "text-generation", 
            model="Bateesa/Qwen2.5-Agricultural-Reasoning",
            trust_remote_code=True,
            model_kwargs={
                "device_map": None,
                "torch_dtype": torch.float32,
                "low_cpu_mem_usage": True,
            },
            device=-1  # CPU
        )
except Exception as e:
    print(f"Pipeline loading failed: {e}")
    print("Trying alternative: loading base Qwen model...")
    # Fallback to base Qwen model
    pipe = pipeline(
        "text-generation",
        model="Qwen/Qwen2.5-0.5B-Instruct",
        trust_remote_code=True,
        device=-1 if not torch.cuda.is_available() else 0
    )

print(f"Pipeline loaded in {time.time() - start:.2f}s")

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
    result = pipe(messages, max_new_tokens=100, do_sample=True, temperature=0.7, top_p=0.9)
    total_time = time.time() - start
    
    # Extract response
    if isinstance(result, list) and len(result) > 0:
        if isinstance(result[0], dict) and 'generated_text' in result[0]:
            response = result[0]['generated_text']
        elif isinstance(result[0], dict) and 'message' in result[0]:
            response = result[0]['message'].get('content', str(result[0]))
        else:
            response = str(result[0])
    else:
        response = str(result)
    
    # Clean up response - remove the input prompt if present
    if query in response:
        response = response.split(query)[-1].strip()
    
    word_count = len(response.split())
    
    print(f"  Total time: {total_time:.3f}s")
    print(f"  Words: {word_count}")
    print(f"  Response: {response[:200]}...")
    
    if total_time <= 2.0:
        print(f"  ✅ Within 2s target!")
    else:
        print(f"  ⚠️  Exceeded 2s target")

print("\n" + "=" * 70)
print("Test Complete")
print("=" * 70)

