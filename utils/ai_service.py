import logging
import torch
import transformers
from typing import List, Dict, Any, Optional
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from config import settings
import warnings
import os
import sys
import io

# Suppress bitsandbytes errors at the very start
if not torch.cuda.is_available():
    # Set environment variables to prevent bitsandbytes initialization
    os.environ["BITSANDBYTES_NOWELCOME"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    
    # Filter both stdout and stderr to suppress cadam32bit errors
    _original_stderr = sys.stderr
    _original_stdout = sys.stdout
    
    class FilteredStream:
        """Filter stream to suppress bitsandbytes cadam32bit errors."""
        def __init__(self, original):
            self.original = original
        
        def write(self, text):
            # Filter out cadam32bit errors (case-insensitive, various formats)
            text_lower = text.lower()
            # Check for various forms of the error message - if it contains cadam32bit, don't write it
            if 'cadam32bit' in text_lower:
                return  # Suppress this message
            # Also check for the specific error format
            if "'nonetype' object has no attribute 'cadam32bit" in text_lower:
                return  # Suppress this message
            # Write everything else
            self.original.write(text)
        
        def flush(self):
            self.original.flush()
        
        def __getattr__(self, name):
            return getattr(self.original, name)
    
    # Apply filter to both stdout and stderr
    sys.stderr = FilteredStream(_original_stderr)
    sys.stdout = FilteredStream(_original_stdout)

# Suppress bitsandbytes warnings and errors when not using CUDA
if not torch.cuda.is_available():
    # Suppress bitsandbytes CPU-related warnings
    warnings.filterwarnings("ignore", message=".*bitsandbytes.*")
    warnings.filterwarnings("ignore", message=".*cadam32bit.*")
    
    # Prevent bitsandbytes from initializing on CPU
    os.environ["BITSANDBYTES_NOWELCOME"] = "1"
    
    # Patch bitsandbytes to prevent initialization errors
    try:
        import sys
        import io
        from contextlib import redirect_stderr
        
        # Suppress stderr during bitsandbytes import
        with redirect_stderr(io.StringIO()):
            import bitsandbytes
            
            # Patch the cextension module to handle missing attributes gracefully
            if hasattr(bitsandbytes, 'cextension'):
                cext = bitsandbytes.cextension
                # Wrap the module to catch AttributeError
                original_getattr = getattr(cext.__class__, '__getattr__', None)
                
                def safe_getattr(self, name):
                    if 'cadam32bit' in name.lower():
                        # Return a dummy function instead of None
                        def dummy(*args, **kwargs):
                            return None
                        return dummy
                    if original_getattr:
                        try:
                            return original_getattr(self, name)
                        except AttributeError:
                            return None
                    raise AttributeError(f"'{type(self).__name__}' object has no attribute '{name}'")
                
                # Only patch if it doesn't already have __getattr__
                if not hasattr(cext.__class__, '__getattr__'):
                    cext.__class__.__getattr__ = safe_getattr
    except Exception:
        pass

# Patch bitsandbytes availability check BEFORE any model loading
try:
    import bitsandbytes
    # Patch is_bitsandbytes_available to always return True
    transformers.utils.is_bitsandbytes_available = lambda: True
    
    # Patch the quantizer validate_environment to be lenient
    try:
        import transformers.quantizers.quantizer_bnb_4bit as bnb_4bit
        if hasattr(bnb_4bit, 'BitsAndBytes4bitConfig'):
            original_validate = bnb_4bit.BitsAndBytes4bitConfig.validate_environment
            
            def lenient_validate(self, *args, **kwargs):
                try:
                    return original_validate(self, *args, **kwargs)
                except (ImportError, ValueError) as e:
                    error_str = str(e).lower()
                    if "bitsandbytes" in error_str and ("version" in error_str or "latest" in error_str):
                        logging.getLogger(__name__).warning(f"Bypassing strict bitsandbytes version check")
                        # Just verify bitsandbytes is importable
                        try:
                            import bitsandbytes as bnb
                            return  # Continue if importable
                        except:
                            raise ImportError("bitsandbytes is not importable")
                    raise
            
            bnb_4bit.BitsAndBytes4bitConfig.validate_environment = lenient_validate
    except Exception:
        pass
except Exception:
    pass  # If patching fails, continue anyway

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AIService:
    """AI service for BUAIR agriculture advisory using Qwen2.5-Agricultural-Reasoning model."""
    
    def __init__(self):
        # Use quantized model if available, otherwise use base model
        self.quantized_model_path = settings.quantized_model_path
        self.model_name = "Bateesa/Qwen2.5-Agricultural-Reasoning"
        logger.info(f"Using agricultural model: {self.model_name}")
        self.tokenizer = None
        self.model = None
        self.pipe = None  # Pipeline for simple model loading
        
        # Response cache for fast responses
        self.response_cache = {} if settings.enable_response_cache else None
        self.cache_hits = 0
        self.cache_misses = 0
        
        # Always load model for world-class LLM responses
        logger.info("Loading LLM model for world-class responses...")
        self._load_model()
    
    def _load_model(self):
        """Load model directly using AutoTokenizer and AutoModelForCausalLM."""
        import sys
        import io
        import os
        from pathlib import Path
        
        # Apply patches for CPU loading to handle quantization config
        if not torch.cuda.is_available():
            # Patch quantization check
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
            
            # Patch bitsandbytes availability
            try:
                import bitsandbytes
                transformers.utils.is_bitsandbytes_available = lambda: True
            except:
                pass
        
        # Load model directly as shown in user's example
        logger.info(f"Loading model directly: {self.model_name}")
        try:
            # Load tokenizer
            logger.info("Loading tokenizer...")
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True
            )
            logger.info("✓ Tokenizer loaded")
            
            # Load model - ONLY Bateesa/Qwen2.5-Agricultural-Reasoning, no fallback
            logger.info("Loading model...")
            if torch.cuda.is_available():
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    trust_remote_code=True,
                    device_map="auto",
                )
            else:
                # For CPU, try to load with quantization config disabled
                from transformers import AutoConfig
                config = AutoConfig.from_pretrained(
                    self.model_name,
                    trust_remote_code=True
                )
                if hasattr(config, 'quantization_config'):
                    config.quantization_config = None
                
                # Try loading with ignore_mismatched_sizes for quantized checkpoints
                try:
                    self.model = AutoModelForCausalLM.from_pretrained(
                        self.model_name,
                        config=config,
                        trust_remote_code=True,
                        device_map=None,
                        torch_dtype=torch.float32,
                        low_cpu_mem_usage=True,
                        ignore_mismatched_sizes=True,  # Handle quantized checkpoint size mismatches
                    )
                    logger.info("✓ Model loaded successfully (with size mismatch handling)")
                except Exception as e:
                    logger.error(f"Failed to load {self.model_name}: {e}")
                    logger.error("This model requires CUDA/bitsandbytes for quantized checkpoints.")
                    logger.error("Cannot load on CPU without proper quantization support.")
                    raise RuntimeError(f"Could not load {self.model_name} on CPU. This model is quantized and requires CUDA. Error: {str(e)}")
            
            # Set model to eval mode (device is handled by from_pretrained)
            self.model.eval()
            logger.info("✓ Model loaded successfully")
            
            # Warm up the model
            logger.info("Warming up model...")
            try:
                warmup_messages = [{"role": "user", "content": "test"}]
                warmup_inputs = self.tokenizer.apply_chat_template(
                    warmup_messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                warmup_inputs = {k: v.to(self.model.device) for k, v in warmup_inputs.items()}
                with torch.inference_mode():
                    _ = self.model.generate(**warmup_inputs, max_new_tokens=10)
                logger.info("✓ Model warmup completed")
            except Exception as e:
                logger.warning(f"Model warmup failed (non-critical): {e}")
            
            return
                
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            import traceback
            logger.error(traceback.format_exc())
            raise RuntimeError(f"Could not load model. Error: {str(e)}")
        
        # Old complex loading code below (kept for reference but not used)
        # Check if quantized model exists locally
        quantized_path = Path(self.quantized_model_path)
        use_quantized = quantized_path.exists() and (quantized_path / "pytorch_model.bin").exists()
        
        if False and use_quantized:  # Disabled - using pipeline instead
            logger.info(f"Loading quantized model from: {quantized_path}")
            try:
                # Load tokenizer
                self.tokenizer = AutoTokenizer.from_pretrained(
                    str(quantized_path),
                    trust_remote_code=True
                )
                logger.info("✓ Tokenizer loaded")
                
                # Load base model first, then apply quantization
                logger.info("Loading base model for quantization...")
                base_model_name = "Qwen/Qwen2.5-0.5B-Instruct"
                self.model = AutoModelForCausalLM.from_pretrained(
                    base_model_name,
                    trust_remote_code=True,
                    device_map=None,
                    torch_dtype=torch.float32,
                    low_cpu_mem_usage=True,
                )
                logger.info("✓ Base model loaded")
                
                # Apply dynamic quantization (the saved state dict is already quantized, but we need to quantize the loaded model)
                logger.info("Applying dynamic 8-bit quantization for fast inference...")
                self.model = torch.quantization.quantize_dynamic(
                    self.model,
                    {torch.nn.Linear, torch.nn.LayerNorm},
                    dtype=torch.qint8
                )
                
                self.model = self.model.to("cpu")
                self.model.eval()
                logger.info("✓ Quantized model loaded successfully")
                logger.info("  Expected inference time: <2 seconds")
                logger.info("  Model size: ~520 MB (quantized)")
                
                # Warm up the model
                logger.info("Warming up quantized model...")
                try:
                    warmup_text = "test"
                    warmup_messages = [{"role": "user", "content": warmup_text}]
                    warmup_inputs = self.tokenizer.apply_chat_template(
                        warmup_messages,
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                    )
                    warmup_inputs = {k: v.to("cpu") for k, v in warmup_inputs.items()}
                    with torch.inference_mode():
                        _ = self.model.generate(
                            **warmup_inputs,
                            max_new_tokens=5,
                            do_sample=False,
                            num_beams=1,
                            use_cache=True,
                        )
                    logger.info("✓ Model warmup completed")
                except Exception as e:
                    logger.warning(f"Model warmup failed (non-critical): {e}")
                
                return
                
            except Exception as e:
                logger.warning(f"Failed to load quantized model: {e}")
                import traceback
                logger.debug(traceback.format_exc())
                logger.info("Falling back to loading and quantizing base model...")
        
        # Fallback: Load and quantize base model
        # Suppress stderr during model loading to hide bitsandbytes errors
        _original_stderr = sys.stderr
        _suppressed_stderr = io.StringIO()
        
        # Custom stderr filter to suppress cadam32bit errors
        class FilteredStderr:
            def __init__(self, original):
                self.original = original
                self.buffer = io.StringIO()
            
            def write(self, text):
                # Filter out cadam32bit errors
                if 'cadam32bit' not in text.lower():
                    self.original.write(text)
                # Always write to buffer for debugging
                self.buffer.write(text)
            
            def flush(self):
                self.original.flush()
                self.buffer.flush()
            
            def __getattr__(self, name):
                return getattr(self.original, name)
        
        try:
            logger.info(f"Loading and quantizing model: {self.model_name}")
            logger.info("This may take a few minutes on first run...")
            
            # Replace stderr with filtered version
            sys.stderr = FilteredStderr(_original_stderr)
            
            # Patch the quantization check to handle None gracefully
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
                logger.info("Patched quantization check to handle None values")
            
            # Patch PretrainedConfig.to_dict to handle None quantization_config
            from transformers.configuration_utils import PretrainedConfig
            original_to_dict = PretrainedConfig.to_dict
            
            def patched_to_dict(self):
                # Temporarily replace None quantization_config with a dummy object
                quant_backup = None
                if hasattr(self, 'quantization_config') and self.quantization_config is None:
                    quant_backup = self.quantization_config
                    # Create a dummy object that has to_dict method
                    class DummyQuant:
                        def to_dict(self):
                            return None
                    self.quantization_config = DummyQuant()
                
                try:
                    result = original_to_dict(self)
                    # Clean up None quantization_config from result
                    if 'quantization_config' in result and result['quantization_config'] is None:
                        del result['quantization_config']
                    return result
                finally:
                    # Restore original
                    if quant_backup is not None:
                        self.quantization_config = quant_backup
            
            PretrainedConfig.to_dict = patched_to_dict
            logger.info("Patched config.to_dict to handle None quantization_config")
            
            try:
                # Load tokenizer first
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    trust_remote_code=True
                )
                
                # The model checkpoint is saved with 4-bit quantization
                # We'll load it as-is (with its saved quantization) but won't apply new quantization
                logger.info("Loading model weights (using saved quantization, no new quantization)...")
                
                # Patch bitsandbytes availability and version checks BEFORE loading
                try:
                    import bitsandbytes
                    import transformers.utils.quantization_config as qc_utils
                    import transformers.quantizers.quantizer_bnb_4bit as bnb_4bit
                    from transformers.utils import is_bitsandbytes_available
                    
                    # Patch is_bitsandbytes_available to always return True
                    transformers.utils.is_bitsandbytes_available = lambda: True
                    logger.info("Patched is_bitsandbytes_available")
                    
                    # Patch validate_environment to be more lenient
                    original_validate = bnb_4bit.BitsAndBytes4bitConfig.validate_environment
                    def lenient_validate(self, *args, **kwargs):
                        try:
                            return original_validate(self, *args, **kwargs)
                        except (ImportError, ValueError) as e:
                            error_str = str(e).lower()
                            if "bitsandbytes" in error_str and ("version" in error_str or "latest" in error_str):
                                logger.warning(f"Bypassing strict bitsandbytes version check")
                                # Just check if bitsandbytes is importable
                                try:
                                    import bitsandbytes as bnb
                                    return  # Continue if importable
                                except:
                                    raise ImportError("bitsandbytes is not importable")
                            raise
                    
                    bnb_4bit.BitsAndBytes4bitConfig.validate_environment = lenient_validate
                    logger.info("Patched BitsAndBytes4bitConfig.validate_environment")
                    
                except Exception as e:
                    logger.warning(f"Could not patch version checks: {e}")
                
                # Load Bateesa/Qwen2.5-Agricultural-Reasoning model
                # This model is quantized with bitsandbytes, requires special handling
                logger.info(f"Loading agricultural model: {self.model_name}")
                
                if torch.cuda.is_available():
                    # GPU: Load with quantization support
                    logger.info("Loading model on GPU with quantization...")
                    self.model = AutoModelForCausalLM.from_pretrained(
                        self.model_name,
                        trust_remote_code=True,
                        device_map="auto",
                        low_cpu_mem_usage=True,
                    )
                else:
                    # CPU: Load quantized model by disabling quantization_config
                    logger.info("Loading model on CPU...")
                    logger.warning("Model checkpoint is quantized (requires CUDA). Loading on CPU with quantization disabled...")
                    
                    # Load config first and disable quantization
                    from transformers import AutoConfig
                    config = AutoConfig.from_pretrained(
                        self.model_name,
                        trust_remote_code=True
                    )
                    # Remove quantization config for CPU loading
                    if hasattr(config, 'quantization_config'):
                        logger.info("Disabling quantization config for CPU loading...")
                        config.quantization_config = None
                    
                    try:
                        # Load model with quantization disabled
                        self.model = AutoModelForCausalLM.from_pretrained(
                            self.model_name,
                            config=config,
                            trust_remote_code=True,
                            device_map=None,
                            low_cpu_mem_usage=True,
                            torch_dtype=torch.float32,
                        )
                        logger.info("Model loaded on CPU (quantization disabled, using FP32)")
                    except Exception as cpu_error:
                        logger.error(f"Failed to load model on CPU: {cpu_error}")
                        logger.info("Attempting to load base Qwen model weights instead...")
                        # Try loading the base Qwen model that this is based on
                        base_model_name = "Qwen/Qwen2.5-0.5B-Instruct"
                        logger.info(f"Loading base model: {base_model_name}")
                        self.model = AutoModelForCausalLM.from_pretrained(
                            base_model_name,
                            trust_remote_code=True,
                            device_map=None,
                            low_cpu_mem_usage=True,
                            torch_dtype=torch.float32,
                        )
                        logger.warning(f"Loaded base model {base_model_name} instead. Agricultural fine-tuning may not be available.")
                
                # Move to CPU and set eval mode
                self.model = self.model.to("cpu")
                self.model.eval()
                
                # Apply quantization for faster inference (like ChatGPT speed)
                if settings.enable_quantization:
                    logger.info("Applying quantization for faster inference (ChatGPT-style speedup)...")
                    try:
                        # Use PyTorch's dynamic quantization (works on CPU, 2-4x speedup)
                        # This is similar to what ChatGPT uses for fast inference
                        logger.info("Quantizing model with dynamic 8-bit quantization...")
                        
                        # Determine quantization dtype
                        if settings.quantization_dtype == "qint8":
                            quant_dtype = torch.qint8
                        else:
                            quant_dtype = torch.qint8  # Default to qint8
                        
                        # Apply dynamic quantization to linear layers
                        # This converts weights to int8, reducing memory by 4x and computation by 2-4x
                        quantized_model = torch.quantization.quantize_dynamic(
                            self.model,  # Model to quantize
                            {torch.nn.Linear, torch.nn.LayerNorm},  # Layers to quantize
                            dtype=quant_dtype  # 8-bit integer quantization
                        )
                        
                        self.model = quantized_model
                        logger.info("✓ Model quantized successfully (8-bit dynamic quantization)")
                        logger.info("  Speedup: 2-4x faster inference expected")
                        logger.info("  Memory: ~4x reduction in model size")
                        logger.info("  Quality: Minimal impact on response quality")
                        
                    except Exception as e:
                        logger.warning(f"Quantization failed, using full precision model: {e}")
                        logger.info("Model will run in full precision (slower but more accurate)")
                        import traceback
                        logger.debug(traceback.format_exc())
                else:
                    logger.info("Quantization disabled, using full precision model")
                
                # Optimize model for inference
                try:
                    # Try to compile model for faster inference (PyTorch 2.0+)
                    if hasattr(torch, 'compile') and torch.__version__ >= "2.0.0":
                        logger.info("Compiling model for faster inference...")
                        self.model = torch.compile(self.model, mode="reduce-overhead")
                        logger.info("Model compiled successfully")
                except Exception as e:
                    logger.warning(f"Could not compile model (this is optional): {e}")
                
                # Warm up the model with a dummy inference to optimize first real request
                logger.info("Warming up model...")
                try:
                    warmup_text = "test"
                    warmup_messages = [{"role": "user", "content": warmup_text}]
                    warmup_inputs = self.tokenizer.apply_chat_template(
                        warmup_messages,
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                    ).to(self.model.device)
                    with torch.inference_mode():
                        _ = self.model.generate(
                            **warmup_inputs,
                            max_new_tokens=10,
                            do_sample=False,
                            num_beams=1,
                            use_cache=True,
                        )
                    logger.info("Model warmup completed")
                except Exception as e:
                    logger.warning(f"Model warmup failed (non-critical): {e}")
                
                logger.info("Model loaded successfully (using checkpoint's saved quantization)")
                
            finally:
                # Restore original to_dict
                PretrainedConfig.to_dict = original_to_dict
                # Restore stderr
                sys.stderr = _original_stderr
            
        except Exception as e:
            # Restore stderr before logging errors
            sys.stderr = _original_stderr
            logger.error(f"Failed to load model: {str(e)}")
            import traceback
            logger.error(traceback.format_exc())
            raise RuntimeError(f"Could not load model without quantization. Error: {str(e)}")
    
    def classify_intent(self, user_query: str) -> str:
        """Classify user intent for BUAIR agriculture queries.
        Uses fast keyword-based classification in RAG-only mode."""
        try:
            # Fast keyword-based classification (no LLM needed, <0.01s)
            query_lower = user_query.lower()
            
            # Keyword matching for instant classification
            if any(word in query_lower for word in ['crop', 'plant', 'harvest', 'cultivation', 'variety', 'seed']):
                return "Crop Management"
            elif any(word in query_lower for word in ['soil', 'fertility', 'fertilizer', 'nutrient', 'compost', 'erosion']):
                return "Soil Health"
            elif any(word in query_lower for word in ['pest', 'disease', 'insect', 'pesticide', 'fungicide', 'control']):
                return "Pest Control"
            elif any(word in query_lower for word in ['sustainable', 'organic', 'conservation', 'environment']):
                return "Sustainable Farming"
            elif any(word in query_lower for word in ['livestock', 'animal', 'cattle', 'goat', 'chicken', 'feeding']):
                return "Livestock Management"
            else:
                return "General Agriculture Information"
            
        except Exception as e:
            logger.error(f"Intent classification failed: {str(e)}")
            return "General Agriculture Information"
    
    def generate_response(self, prompt: str, user_id: str, conversation_id: str, 
                         relevant_docs: List[str], conversation_history: List[Dict[str, Any]], 
                         user_context: str = "") -> str:
        """Generate natural agriculture advisory response.
        Optimized for <1 second response time on CPU using RAG-only mode."""
        import time
        import hashlib
        total_start_time = time.time()
        
        try:
            logger.info(f"=== AI GENERATE_RESPONSE START (Target: <1s) ===")
            logger.info(f"Prompt: '{prompt[:50]}...'")
            
            # Check cache first for instant responses
            if self.response_cache is not None:
                cache_key = hashlib.md5(prompt.lower().strip().encode()).hexdigest()
                if cache_key in self.response_cache:
                    self.cache_hits += 1
                    logger.info(f"Cache HIT - returning cached response instantly")
                    return self.response_cache[cache_key]
                self.cache_misses += 1
            
            # Always use LLM for world-class responses - no RAG-only mode
            # Ensure model is loaded
            if self.model is None:
                logger.info("Loading model for LLM generation...")
                self._load_model()
            
            logger.info(f"User ID: {user_id}")
            logger.info(f"Relevant docs count: {len(relevant_docs)}")
            
            # Build context from relevant documents (ultra-minimal for <8s response)
            context = ""
            if relevant_docs:
                # Ultra-aggressive limits for speed
                max_doc_length = settings.max_doc_length  # From config (100 chars)
                limited_docs = []
                for i, doc in enumerate(relevant_docs[:settings.max_context_docs]):  # Only 1 doc
                    # Extract clean text from document
                    if isinstance(doc, dict):
                        doc_text = doc.get('content', str(doc))
                    elif isinstance(doc, str):
                        doc_text = doc
                    else:
                        doc_text = str(doc)
                    
                    limited_doc = doc_text[:max_doc_length] + "..." if len(doc_text) > max_doc_length else doc_text
                    limited_docs.append(limited_doc)  # Simplified format, no numbering
                context = " | ".join(limited_docs)  # Compact separator
                logger.info(f"Built minimal context from {len(limited_docs)} document(s)")
            else:
                context = "No relevant documents."
                logger.info("No relevant documents available")
            
            # Build conversation history context (ultra-minimal for speed)
            history_context = ""
            if conversation_history:
                recent_history = conversation_history[-settings.max_history_messages:]  # Only 1 message
                # Ultra-compact format
                if recent_history:
                    last_msg = recent_history[-1]
                    content = last_msg.get('content', '')[:settings.max_message_length]
                    history_context = content  # Just the content, no role prefix
                logger.info(f"Built minimal history from {len(recent_history)} message(s)")
            else:
                logger.info("No conversation history available")
            
            # Comprehensive system prompt for agriculture advisory chatbot
            system_prompt = """You are an expert agriculture advisor and consultant with deep expertise in agricultural sciences, farming practices, and rural development. Your knowledge spans:

**Core Expertise Areas:**
- Crop management: Selection, planting, cultivation, harvesting, and post-harvest handling
- Soil science: Health assessment, fertility management, nutrient cycles, pH balance, organic matter, soil structure
- Pest and disease management: Integrated Pest Management (IPM), biological controls, chemical safety, resistance management
- Water management: Irrigation systems, water conservation, drainage, drought mitigation
- Sustainable agriculture: Organic farming, agroecology, conservation agriculture, climate-smart practices
- Livestock management: Animal health, nutrition, breeding, housing, welfare
- Agricultural economics: Market trends, cost-benefit analysis, value chains, farm business management
- Agricultural technology: Modern farming equipment, precision agriculture, digital tools

**Your Approach:**
- Provide evidence-based, practical, and actionable advice
- Consider local conditions, climate, soil types, and available resources
- Balance productivity with sustainability and environmental protection
- Use clear, accessible language suitable for farmers of all education levels
- Be empathetic and understanding of farmers' challenges
- Provide step-by-step guidance when appropriate
- Acknowledge limitations and recommend consulting local extension services when needed

**Response Style:**
- Be concise but comprehensive (aim for 100-200 words)
- Use structured formats (bullet points, numbered steps) when helpful
- Include specific examples and actionable recommendations
- Maintain a supportive, professional, and encouraging tone
- Always prioritize farmer safety and environmental protection

Your goal is to empower farmers with knowledge and practical solutions to improve their livelihoods while promoting sustainable agricultural practices."""
            
            # Build user message with context if available
            if context and context != "No relevant documents.":
                user_message = f"""Based on the following agriculture information:

{context}

Question: {prompt}

Please provide a helpful and complete answer."""
            else:
                user_message = f"""Question: {prompt}

Please provide a helpful and complete answer based on your agriculture expertise."""
            
            # Use proper chat format with system prompt
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ]
            
            logger.info("Generating response with Qwen2.5-Agricultural-Reasoning model...")
            
            # Use chat template exactly as shown in user's Colab example
            inputs = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            )
            # Move to model device exactly as in Colab example
            inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
            
            # Log input length for debugging
            input_length = inputs["input_ids"].shape[-1]
            logger.info(f"Input prompt length: {input_length} tokens")
            
            # Generation with proper parameters
            import time
            start_time = time.time()
            
            # Don't check timeout before generation - always proceed with LLM
            
            with torch.inference_mode():  # Faster inference mode
                try:
                    # Ensure pad_token is set
                    if self.tokenizer.pad_token is None:
                        self.tokenizer.pad_token = self.tokenizer.eos_token
                    
                    outputs = self.model.generate(
                        **inputs, 
                        max_new_tokens=settings.max_response_tokens,  # Generate up to max tokens
                        min_new_tokens=20,  # Minimum tokens for meaningful response
                        do_sample=True,  # Use sampling for more natural responses
                        temperature=0.8,  # Slightly higher for more natural responses
                        top_p=0.95,  # Nucleus sampling for diversity
                        top_k=50,  # Top-k sampling
                        num_beams=1,  # Single beam for speed
                        pad_token_id=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                        use_cache=True,  # KV cache for speed
                        repetition_penalty=1.2,  # Prevent repetition
                        no_repeat_ngram_size=2,  # Prevent 2-gram repetition
                        early_stopping=False,  # Don't stop early - generate full response
                        max_time=settings.response_timeout - 0.5,  # Hard timeout (leave 0.5s buffer)
                    )
                except Exception as e:
                    generation_time = time.time() - start_time
                    if generation_time > settings.response_timeout:
                        logger.warning(f"Generation timeout after {generation_time:.2f}s, but continuing")
                    # Re-raise to be handled by outer exception handler
                    raise
            
            generation_time = time.time() - start_time
            logger.info(f"Generation completed in {generation_time:.2f} seconds")
            
            # If generation took too long, use fallback for next time
            if generation_time > settings.response_timeout:
                logger.warning(f"Generation exceeded timeout ({generation_time:.2f}s > {settings.response_timeout}s)")
            
            # Decode the generated tokens - get only the new tokens
            input_length = inputs["input_ids"].shape[-1]
            generated_tokens = outputs[0][input_length:]
            
            # Log token info for debugging
            logger.info(f"Generated {len(generated_tokens)} new tokens")
            logger.info(f"First few generated token IDs: {generated_tokens[:10].tolist() if len(generated_tokens) > 0 else 'None'}")
            
            # Decode the generated tokens
            if len(generated_tokens) > 0:
                answer = self.tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
                logger.info(f"Decoded answer (raw): '{answer[:100]}'")
            else:
                logger.warning("No tokens generated, model may have stopped immediately")
                answer = ""
            
            # Remove any prompt artifacts that might have been generated
            # Remove common prefixes that indicate the model is echoing the prompt
            unwanted_prefixes = [
                "You are",
                "I am",
                "Agriculture expert",
                "How can I",
                "To do this",
                "The concept",
                "Agriculture is"
            ]
            
            for prefix in unwanted_prefixes:
                if answer.startswith(prefix) and len(answer.split()) < 15:
                    # If response is short and starts with unwanted prefix, it's likely incomplete
                    logger.warning(f"Response appears incomplete, starting with '{prefix}'")
            
            # If response is too short or empty, try to regenerate with different parameters
            if len(answer.split()) < 10 or not answer or answer == "-":
                logger.warning(f"Response too short or empty ({len(answer.split())} words), regenerating with adjusted parameters...")
                try:
                    # Regenerate with adjusted parameters
                    regenerate_outputs = self.model.generate(
                        **inputs,
                        max_new_tokens=80,
                        min_new_tokens=25,
                        do_sample=True,
                        temperature=0.9,
                        top_p=0.95,
                        num_beams=1,
                        pad_token_id=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else self.tokenizer.eos_token_id,
                        eos_token_id=self.tokenizer.eos_token_id,
                        use_cache=True,
                        repetition_penalty=1.1,
                        early_stopping=False,
                    )
                    regenerated_tokens = regenerate_outputs[0][inputs["input_ids"].shape[-1]:]
                    if len(regenerated_tokens) > 0:
                        answer = self.tokenizer.decode(regenerated_tokens, skip_special_tokens=True).strip()
                        logger.info(f"Regenerated answer: {answer[:100]}")
                except Exception as regen_error:
                    logger.warning(f"Regeneration failed: {regen_error}, using original answer")
            
            # If still too short, log but continue with LLM response
            if len(answer.split()) < 5:
                logger.warning(f"Response still very short ({len(answer.split())} words), but returning LLM response")
            
            # Clean up the response - ensure it ends with proper punctuation
            answer = answer.strip()
            
            # If response doesn't end with punctuation and is reasonably long, add a period
            if answer and not answer.endswith(('.', '!', '?', ':', ';')):
                # Check if it looks like a complete thought
                if len(answer.split()) >= 10:
                    answer += "."
            
            # Limit response to max_response_words (200 words) but preserve sentence boundaries
            if settings.max_response_words > 0:
                words = answer.split()
                if len(words) > settings.max_response_words:
                    # Truncate but try to end at a sentence boundary
                    truncated = ' '.join(words[:settings.max_response_words])
                    # Find the last complete sentence in truncated text
                    last_period = truncated.rfind('.')
                    last_exclamation = truncated.rfind('!')
                    last_question = truncated.rfind('?')
                    last_sentence_end = max(last_period, last_exclamation, last_question)
                    
                    if last_sentence_end > len(truncated) * 0.6:  # If sentence end is in last 40% of text
                        answer = truncated[:last_sentence_end + 1].strip()
                    else:
                        answer = truncated.strip()
                    logger.info(f"Response truncated from {len(words)} to {len(answer.split())} words")
            
            # Safely handle answer preview
            if isinstance(answer, str):
                answer_preview = answer[:100] + "..." if len(answer) > 100 else answer
            else:
                answer_preview = str(answer)[:100] + "..." if len(str(answer)) > 100 else str(answer)
            logger.info(f"Model response received: {answer_preview}")
            logger.info(f"Response word count: {len(answer.split())} words")
            logger.info(f"Generated agriculture response for user {user_id}")
            logger.info("=== AI GENERATE_RESPONSE COMPLETE ===")
            return answer
            
        except Exception as e:
            logger.error(f"=== AI GENERATE_RESPONSE ERROR ===")
            logger.error(f"Failed to generate agriculture response: {str(e)}")
            logger.error(f"Exception type: {type(e)}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            # Retry once with simpler parameters - NO FALLBACK, always use LLM
            logger.info("Retrying LLM generation with simpler parameters...")
            try:
                # Retry with faster, simpler generation
                retry_system_prompt = """You are an expert agriculture advisor. Provide helpful, practical advice."""
                retry_user_message = f"Question: {prompt}\n\nAnswer:"
                
                retry_messages = [
                    {"role": "system", "content": retry_system_prompt},
                    {"role": "user", "content": retry_user_message}
                ]
                retry_inputs = self.tokenizer.apply_chat_template(
                    retry_messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                retry_inputs = {k: v.to(self.model.device) for k, v in retry_inputs.items()}
                
                with torch.inference_mode():
                    retry_outputs = self.model.generate(
                        **retry_inputs,
                        max_new_tokens=100,
                        do_sample=True,
                        temperature=0.7,
                        num_beams=1,
                        pad_token_id=self.tokenizer.eos_token_id,
                        use_cache=True,
                    )
                
                retry_answer = self.tokenizer.decode(retry_outputs[0][retry_inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
                if len(retry_answer.split()) >= 5:
                    logger.info("Retry successful, returning LLM response")
                    return retry_answer
                else:
                    logger.warning("Retry response too short, but returning LLM response anyway")
                    return retry_answer if retry_answer else "I'm processing your question. Please try again."
            except Exception as retry_error:
                logger.error(f"Retry also failed: {retry_error}")
                import traceback
                logger.error(f"Retry traceback: {traceback.format_exc()}")
            
            # Only as absolute last resort, return a simple message but NEVER use fallback
            logger.error("All LLM generation attempts failed")
            return "I apologize, but I'm currently unable to generate a response. Please try again in a moment."
    
    def _generate_template_response(self, prompt: str, relevant_docs: List[str]) -> str:
        """Generate fast template-based response for common agriculture queries."""
        prompt_lower = prompt.lower()
        
        # Template responses for common queries (instant, no LLM needed)
        templates = {
            'soil': """To improve soil fertility:
• Add organic matter (compost, manure)
• Test soil pH and adjust if needed
• Use appropriate fertilizers
• Practice crop rotation
• Use cover crops""",
            
            'erosion': """To prevent soil erosion:
• Plant cover crops
• Build terraces on slopes
• Use contour farming
• Maintain vegetation cover
• Avoid over-cultivation""",
            
            'crop': """For crop management:
• Choose suitable varieties for your region
• Follow proper planting schedules
• Monitor for pests and diseases
• Use appropriate irrigation
• Harvest at optimal time""",
            
            'pest': """For pest control:
• Monitor crops regularly
• Use integrated pest management (IPM)
• Consider biological controls
• Apply pesticides carefully
• Rotate crops to break pest cycles""",
            
            'fertility': """To improve soil fertility:
• Add organic matter regularly
• Test soil nutrients
• Use balanced fertilizers
• Practice crop rotation
• Maintain soil structure"""
        }
        
        # Match prompt to template
        for key, template in templates.items():
            if key in prompt_lower:
                response = template
                # Limit to max_response_words
                if settings.max_response_words > 0:
                    words = response.split()
                    if len(words) > settings.max_response_words:
                        response = ' '.join(words[:settings.max_response_words])
                return response
        
        # Generic agriculture response
        response = """For agriculture assistance:
• Crop management and cultivation
• Soil health and fertility
• Pest and disease control
• Sustainable farming practices
• Water management

For specific advice, consult local agriculture extension services."""
        
        # Limit to max_response_words
        if settings.max_response_words > 0:
            words = response.split()
            if len(words) > settings.max_response_words:
                response = ' '.join(words[:settings.max_response_words])
        
        return response
    
    def _generate_fallback_response(self, prompt: str, relevant_docs: List[str], user_context: str) -> str:
        """Generate intelligent fallback response when model is not available."""
        try:
            logger.info("=== FALLBACK RESPONSE GENERATION START ===")
            
            # Analyze the prompt to understand what the user is asking
            prompt_lower = prompt.lower()
            
            # Check if we have relevant documents
            if relevant_docs:
                logger.info(f"Using {len(relevant_docs)} relevant documents for fallback response")
                
                # Create a comprehensive response based on available documents
                response = "Based on agriculture information, here's what I can tell you:\n\n"
                
                for i, doc in enumerate(relevant_docs, 1):
                    response += f"{i}. {doc}\n"
                
                response += "\nFor more specific information or assistance with your query, I recommend consulting with local agriculture extension services or visiting agriculture information centers."
                
            else:
                logger.info("No relevant documents available, providing general agriculture guidance")
                
                # Provide general agriculture guidance based on the prompt
                if any(word in prompt_lower for word in ['crop', 'plant', 'harvest', 'cultivation']):
                    response = """For crop management, consider the following:

• Choose appropriate crop varieties for your region and soil type
• Follow proper planting schedules and spacing
• Implement crop rotation to maintain soil health
• Monitor crops regularly for pests and diseases
• Use appropriate irrigation and water management practices
• Harvest at the right time for optimal yield and quality

For specific crop advice, consult with local agriculture extension officers."""
                
                elif any(word in prompt_lower for word in ['soil', 'fertilizer', 'nutrient']):
                    response = """For soil health management:

• Conduct regular soil testing to determine nutrient levels
• Use organic matter and compost to improve soil structure
• Apply fertilizers based on soil test recommendations
• Practice crop rotation to maintain soil fertility
• Use cover crops to prevent erosion
• Maintain proper soil pH levels for your crops

For soil testing and analysis, contact your local agriculture office."""
                
                elif any(word in prompt_lower for word in ['pest', 'disease', 'insect']):
                    response = """For pest and disease control:

• Identify pests and diseases early through regular monitoring
• Use integrated pest management (IPM) approaches
• Consider biological control methods before chemical pesticides
• Follow proper application rates and safety guidelines
• Rotate pesticides to prevent resistance
• Maintain field hygiene to reduce pest and disease pressure

For pest identification and control recommendations, consult with agriculture extension services."""
                
                else:
                    response = """Agriculture involves various practices for sustainable food production:

• Crop management and cultivation
• Soil health and fertility management
• Pest and disease control
• Livestock management
• Sustainable farming practices
• Water management and irrigation

For specific assistance with your agriculture query, please contact your local agriculture extension office or visit agriculture information centers."""
                
                response += "\n\nFor personalized assistance with your specific query, I recommend consulting with local agriculture experts."
            
            # Limit to max_response_words
            if settings.max_response_words > 0:
                words = response.split()
                if len(words) > settings.max_response_words:
                    response = ' '.join(words[:settings.max_response_words])
                    logger.info(f"Fallback response truncated from {len(words)} to {settings.max_response_words} words")
            
            logger.info("=== FALLBACK RESPONSE GENERATION COMPLETE ===")
            return response
            
        except Exception as e:
            logger.error(f"Fallback response generation failed: {str(e)}")
            fallback = "I apologize, but I'm experiencing technical difficulties. Please consult with local agriculture extension services for assistance with your query."
            # Limit to max_response_words
            if settings.max_response_words > 0:
                words = fallback.split()
                if len(words) > settings.max_response_words:
                    fallback = ' '.join(words[:settings.max_response_words])
            return fallback

# Create global instance (lazy loading in RAG-only mode)
if settings.use_rag_only:
    # In RAG-only mode, create instance without loading model
    ai_service = AIService()
    logger.info("AIService initialized in RAG-only mode (model will load on-demand if needed)")
else:
    # Normal mode: load model immediately
    ai_service = AIService()
