#!/bin/bash
# Headless security-LoRA run — no SSH needed. Logs visible via `vastai logs`.
exec > /root/run.log 2>&1; set -x
cd /root
export HF_HUB_ENABLE_HF_TRANSFER=1
pip install -q --no-cache-dir hf_transfer bitsandbytes accelerate peft 2>&1 | tail -n1
pip install -q --no-cache-dir "axolotl[flash-attn] @ git+https://github.com/axolotl-ai-cloud/axolotl.git" 2>&1 | tail -n2
mkdir -p /root/data /root/out
git clone --depth 1 https://github.com/AgnusSOCO/distill-sec-payload.git /root/payload
cp /root/payload/train.jsonl /root/data/
cp /root/payload/axolotl.yaml /root/
echo "=== weights download (70GB, fast net) ==="
huggingface-cli download HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive
echo "=== TRAINING START ==="
axolotl train /root/axolotl.yaml
echo "=== TRAINING DONE — packaging ==="
cd /root/out && tar czf adapter.tar.gz security-lora/ && ls -la adapter.tar.gz
echo "=== SERVING RESULTS ON :8080 — fetch and kill ==="
cd /root/out && python3 -m http.server 8080
