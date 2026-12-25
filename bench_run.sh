#!/bin/bash
# Benchmark instance: env -> base weights -> adapter -> bench -> serve results
exec > /root/bench.log 2>&1; set -x
cd /root
mkdir -p /root/out /root/adapter
nohup python3 -m http.server 8080 --directory /root > /dev/null 2>&1 &
export PATH=/usr/local/bin:/opt/conda/bin:$PATH
export HF_HUB_DISABLE_XET=1
python3 -m pip install -q uv 2>&1 | tail -n1
uv venv /root/venv --python 3.12 --seed 2>&1 | tail -n2
export PATH="/root/venv/bin:$PATH"
pip install -q --no-cache-dir hf_transfer 2>&1 | tail -n1
export HF_HUB_ENABLE_HF_TRANSFER=1
pip install -q --no-cache-dir torch torchvision transformers peft accelerate bitsandbytes "huggingface_hub[cli]" 2>&1 | tail -n3
git clone --depth 1 https://github.com/AgnusSOCO/distill-sec-payload.git /root/payload
SHA=$(curl -sL https://api.github.com/repos/AgnusSOCO/distill-sec-payload/commits/main | python3 -c "import json,sys; print(json.load(sys.stdin)['sha'])")
for f in bench_cwe.jsonl bench_ab.jsonl; do curl -sL "https://raw.githubusercontent.com/AgnusSOCO/distill-sec-payload/$SHA/$f" -o /root/$f; done
# adapter: prefer live old-instance fetch (fast LAN-ish), fallback github
for f in adapter_model.safetensors adapter_config.json; do
  curl -sL --max-time 120 "http://117.18.102.39:33817/out/security-lora/$f" -o /root/adapter/$f || \
  curl -sL "https://raw.githubusercontent.com/AgnusSOCO/distill-sec-payload/$SHA/artifacts/$f" -o /root/adapter/$f
done
ls -la /root/adapter/
echo "=== weights download ==="
hf download Youssofal/Qwen3.6-35B-A3B-Abliterated-Heretic-BF16 2>&1 | tail -n3
echo "=== BENCH START ==="
python3 /root/payload/bench.py 2>&1 | tail -n 60 || { git clone --depth 1 https://github.com/AgnusSOCO/distill-sec-payload.git /root/payload && python3 /root/payload/bench.py 2>&1 | tail -n 60; }
echo "=== BENCH DONE — results in /out ==="
sleep infinity
