#!/bin/bash
# Post-training: merge LoRA into base, convert to GGUF, quantize IQ3-class.
# Designed to run ON the vast instance (avoids shipping 70GB bf16 weights home).
set -ex
cd /root
# 1. merge adapter into bf16 base weights
/root/venv/bin/python - <<'PY'
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel
base = AutoModelForImageTextToText.from_pretrained(
    "Youssofal/Qwen3.6-35B-A3B-Abliterated-Heretic-BF16",
    torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
model = PeftModel.from_pretrained(base, "/root/out/security-lora")
merged = model.merge_and_unload()
merged.save_pretrained("/root/out/merged", safe_serialization=True)
tok = AutoTokenizer.from_pretrained("Youssofal/Qwen3.6-35B-A3B-Abliterated-Heretic-BF16", trust_remote_code=True)
tok.save_pretrained("/root/out/merged")
print("MERGED-OK")
PY
# 2. GGUF convert + quantize (llama.cpp freshly cloned)
git clone --depth 1 https://github.com/ggml-org/llama.cpp /root/llama.cpp
/root/venv/bin/pip install -r /root/llama.cpp/requirements.txt 2>/dev/null | tail -n1
/root/venv/bin/python /root/llama.cpp/convert_hf_to_gguf.py /root/out/merged --outfile /root/out/merged-f16.gguf --outtype f16
cmake -B /root/llama.cpp/build -S /root/llama.cpp && cmake --build /root/llama.cpp/build -j --target llama-quantize 2>&1 | tail -n2
# imatrix-less IQ3_XS is fine — matches serving quant class of the current offline brain
/root/llama.cpp/build/bin/llama-quantize /root/out/merged-f16.gguf /root/out/qwen36-security-IQ3_XS.gguf IQ3_XS
ls -la /root/out/*.gguf
echo "=== GGUF READY — results in /out ==="
