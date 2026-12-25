#!/bin/bash
# Headless security-LoRA run — progress fetchable at http://IP:PORT/run.log
exec > /root/run.log 2>&1; set -x
cd /root
mkdir -p /root/data /root/out
# serve /root over the open port from the START — run.log live + results at end
nohup python3 -m http.server 8080 --directory /root > /dev/null 2>&1 &
export HF_HUB_ENABLE_HF_TRANSFER=1
pip install -q --no-cache-dir hf_transfer bitsandbytes accelerate peft 2>&1 | tail -n1
pip install -q --no-cache-dir "axolotl[flash-attn] @ git+https://github.com/axolotl-ai-cloud/axolotl.git" 2>&1 | tail -n2
git clone --depth 1 https://github.com/AgnusSOCO/distill-sec-payload.git /root/payload
cp /root/payload/train.jsonl /root/data/
cp /root/payload/axolotl.yaml /root/
echo "=== weights download ==="
huggingface-cli download HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive
echo "=== TRAINING START ==="
axolotl train /root/axolotl.yaml
echo "=== TRAINING DONE — packaging ==="
cd /root/out && tar czf adapter.tar.gz security-lora/ && ls -la adapter.tar.gz
echo "=== RESULTS READY at /out/adapter.tar.gz ==="
sleep infinity
