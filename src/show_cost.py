import torch
from transformers import AutoTokenizer
from model import PolicyModuleFn
import time

def benchmark_model(model_path, quantization_bits, num_runs=50):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # 初始化模型
    model = PolicyModuleFn(
        model_path, 
        tokenizer, 
        use_bf16=True if quantization_bits in [4, 8, 16] else False,
        quantization_bits=quantization_bits
    )
    model.eval()
    
    # 准备测试数据
    test_text = "Your test prompt here Your test prompt here Your test prompt here Your test prompt here Your test prompt here Your test prompt here Your test prompt here Your test prompt here Your test prompt here Your test prompt here Your test prompt here Your test prompt here Your test prompt here Your test prompt here Your test prompt here Your test prompt here Your test prompt here Your test prompt here"
    inputs = tokenizer(test_text, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}
    
    # 预热
    for _ in range(5):
        with torch.no_grad():
            _ = model.base_model(**inputs)
    
    # 测量
    latencies = []
    for _ in range(num_runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        start = time.perf_counter()
        with torch.no_grad():
            _ = model.base_model(**inputs)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        latencies.append((time.perf_counter() - start) * 1000)
    
    avg_latency = sum(latencies) / len(latencies)
    print(f"\n{quantization_bits}-bit量化:")
    print(f"  平均时延: {avg_latency:.2f}ms")
    print(f"  最小时延: {min(latencies):.2f}ms")
    print(f"  最大时延: {max(latencies):.2f}ms")
    
    # 显存占用
    if torch.cuda.is_available():
        print(f"  显存占用: {torch.cuda.max_memory_allocated() / 1024**3:.2f}GB")
    
    return avg_latency

# 测试不同量化配置
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
model_path = "/home/zj-xz/data_trx/Llama-3.2-1B"
for bits in [16, 8, 4]:
    benchmark_model(model_path, bits)
    torch.cuda.empty_cache()