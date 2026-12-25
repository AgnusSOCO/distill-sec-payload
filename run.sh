#!/bin/bash
# Headless security-LoRA run — progress at http://IP:PORT/run.log
exec > /root/run.log 2>&1; set -x
cd /root
mkdir -p /root/data /root/out
nohup python3 -m http.server 8080 --directory /root > /dev/null 2>&1 &
export PATH=/usr/local/bin:$PATH
export HF_HUB_ENABLE_HF_TRANSFER=1
apt-get update -qq && apt-get install -y -qq python3-pip git > /dev/null 2>&1
python3 -m pip install -q --no-cache-dir hf_transfer 2>&1 | tail -n1
python3 -m pip install -q --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -n1
python3 -m pip install -q --no-cache-dir "axolotl[flash-attn] @ git+https://github.com/axolotl-ai-cloud/axolotl.git" bitsandbytes accelerate peft deepspeed 2>&1 | tail -n2
python3 -c "import torch, axolotl; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" || echo DEPS-FAILED
git clone --depth 1 https://github.com/AgnusSOCO/distill-sec-payload.git /root/payload
cp /root/payload/train.jsonl /root/data/
cp /root/payload/axolotl.yaml /root/
echo "=== weights download ==="
hf download HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive || huggingface-cli download HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive
echo "=== TRAINING START ==="
axolotl train /root/axolotl.yaml
echo "=== TRAINING DONE — packaging ==="
cd /root/out && tar czf adapter.tar.gz security-lora/ && ls -la adapter.tar.gz
echo "=== RESULTS READY at /out/adapter.tar.gz ==="
sleep infinity
