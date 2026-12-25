#!/bin/bash
# pytorch image variant — torch preinstalled, axolotl pip without flash-attn compile
exec > /root/run.log 2>&1; set -x
cd /root
mkdir -p /root/data /root/out
nohup python3 -m http.server 8080 --directory /root > /dev/null 2>&1 &
export PATH=/usr/local/bin:/opt/conda/bin:$PATH
export HF_HUB_ENABLE_HF_TRANSFER=1
python3 -m pip install -q --no-cache-dir hf_transfer 2>&1 | tail -n1
python3 -m pip install --no-cache-dir "axolotl @ git+https://github.com/axolotl-ai-cloud/axolotl.git" bitsandbytes accelerate peft deepspeed 2>&1 | tail -n5
python3 -c "import torch, axolotl; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" || echo DEPS-FAILED
git clone --depth 1 https://github.com/AgnusSOCO/distill-sec-payload.git /root/payload
cp /root/payload/train.jsonl /root/data/
cp /root/payload/axolotl-sdpa.yaml /root/axolotl.yaml
echo "=== weights download ==="
python3 -m pip install -q --no-cache-dir "huggingface_hub[cli]" 2>&1 | tail -n1
hf download HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive 2>&1 | tail -n3 || huggingface-cli download HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive 2>&1 | tail -n3
echo "=== TRAINING START ==="
axolotl train /root/axolotl.yaml 2>&1 | tail -n 200
echo "=== TRAINING DONE — packaging adapter ==="
cd /root/out && tar czf adapter.tar.gz security-lora/ 2>/dev/null && ls -la adapter.tar.gz
echo "=== MERGE + QUANTIZE ==="
bash /root/payload/finalize.sh 2>&1 | tail -n 100
echo "=== RESULTS READY: /out/adapter.tar.gz + /out/qwen36-security-IQ3_XS.gguf ==="
sleep infinity
