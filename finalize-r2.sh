#!/bin/bash
# Round-2 finalize: merge (with key diagnostics + binding assertion) -> GGUF -> IQ3_XS
set -ex
cd /root
/root/venv/bin/python - <<'PY'
import torch, json
from transformers import AutoModelForImageTextToText, AutoTokenizer
from peft import PeftModel
from safetensors import safe_open
# DIAGNOSTIC: dump adapter key layout before merge
with safe_open("/root/out/security-lora-r2/adapter_model.safetensors","pt") as f:
    keys = list(f.keys())
print(f"ADAPTER-TENSORS: {len(keys)}")
print("SAMPLE-KEYS:", json.dumps(keys[:6]))
base = AutoModelForImageTextToText.from_pretrained(
    "Youssofal/Qwen3.6-35B-A3B-Abliterated-Heretic-BF16",
    torch_dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
# capture a base weight for binding check
wname = [n for n,_ in base.named_parameters() if "q_proj" in n][0]
w_base = dict(base.named_parameters())[wname].detach().clone()
model = PeftModel.from_pretrained(base, "/root/out/security-lora-r2")
merged = model.merge_and_unload()
w_merged = dict(merged.named_parameters()).get(wname)
assert w_merged is not None, f"binding check: {wname} missing after merge"
diff = (w_base.float() - w_merged.float()).abs().max().item()
print(f"BINDING-CHECK {wname}: max|delta|={diff:.6f}")
assert diff > 1e-6, "MERGE IS A NO-OP — adapter did not bind"
merged.save_pretrained("/root/out/merged", safe_serialization=True)
tok = AutoTokenizer.from_pretrained("Youssofal/Qwen3.6-35B-A3B-Abliterated-Heretic-BF16", trust_remote_code=True)
tok.save_pretrained("/root/out/merged")
print("MERGED-OK")
PY
git clone --depth 1 https://github.com/ggml-org/llama.cpp /root/llama.cpp
/root/venv/bin/pip install -r /root/llama.cpp/requirements.txt 2>/dev/null | tail -n1
/root/venv/bin/python /root/llama.cpp/convert_hf_to_gguf.py /root/out/merged --outfile /root/out/merged-f16.gguf --outtype f16
cmake -B /root/llama.cpp/build -S /root/llama.cpp && cmake --build /root/llama.cpp/build -j --target llama-quantize 2>&1 | tail -n2
/root/llama.cpp/build/bin/llama-quantize /root/out/merged-f16.gguf /root/out/qwen36-sec-r2-IQ3_XS.gguf IQ3_XS
ls -la /root/out/*.gguf
echo "=== GGUF READY ==="
