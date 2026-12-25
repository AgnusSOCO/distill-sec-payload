#!/bin/bash
# Round 2: same proven pipeline; peft>=0.19 for expert LoRA on transformers-v5 fused experts
exec > /root/run.log 2>&1; set -x
cd /root
mkdir -p /root/data /root/out
nohup python3 -m http.server 8080 --directory /root > /dev/null 2>&1 &
export PATH=/usr/local/bin:/opt/conda/bin:$PATH
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DISABLE_XET=1
export PATH="/root/venv/bin:$PATH"
apt-get update -qq && apt-get install -y -qq build-essential > /dev/null 2>&1 || echo APT-WARN
python3 -m pip install -q uv 2>&1 | tail -n1
uv venv /root/venv --python 3.12 --seed 2>&1 | tail -n2
VPIP="/root/venv/bin/pip"
$VPIP install -q torch --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -n2 || $VPIP install -q torch 2>&1 | tail -n2
$VPIP install --no-cache-dir axolotl bitsandbytes accelerate "peft>=0.19" deepspeed torchvision qwen-vl-utils "huggingface_hub[cli]" 2>&1 | tail -n4
/root/venv/bin/python -c "import torch, axolotl, peft; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'peft', peft.__version__)" || echo DEPS-FAILED
git clone https://github.com/AgnusSOCO/distill-sec-payload.git /root/payload
echo "=== waiting for train_r2.jsonl to land in payload repo (up to 120min) ==="
for i in $(seq 1 120); do
  git -C /root/payload pull -q origin main 2>/dev/null
  [ -f /root/payload/train_r2.jsonl ] && break
  sleep 60
done
[ -f /root/payload/train_r2.jsonl ] || { echo "DATA-TIMEOUT"; sleep infinity; }
cp /root/payload/train_r2.jsonl /root/data/train.jsonl
SHA=$(git -C /root/payload rev-parse HEAD)
curl -sL "https://raw.githubusercontent.com/AgnusSOCO/distill-sec-payload/$SHA/axolotl-r2.yaml" -o /root/axolotl.yaml
echo "=== weights download ==="
/root/venv/bin/hf download Youssofal/Qwen3.6-35B-A3B-Abliterated-Heretic-BF16 2>&1 | tail -n3
echo "=== TRAINING START ==="
/root/venv/bin/axolotl train /root/axolotl.yaml 2>&1 | tail -n 200
if [ ! -f /root/out/security-lora-r2/adapter_config.json ]; then
  echo "=== TRAIN FAILED — retrying with sdpa + no-kernel fallback ==="
  /root/venv/bin/python - <<'PY2'
s = open("/root/axolotl.yaml").read()
s = s.replace("attn_implementation: flash_attention_2", "attn_implementation: sdpa")
lines = s.split("\n")
drop = ("lora_qkv_kernel","lora_o_kernel","lora_mlp_kernel","use_kernels","use_scattermoe",
        "liger_","KernelsPlugin","LigerPlugin","CutCrossEntropyPlugin")
s = "\n".join(l for l in lines if not any(d in l for d in drop))
open("/root/axolotl.yaml","w").write(s)
PY2
  /root/venv/bin/axolotl train /root/axolotl.yaml 2>&1 | tail -n 200
fi
echo "=== TRAINING DONE — packaging adapter ==="
cd /root/out && tar czf adapter-r2.tar.gz security-lora-r2/ 2>/dev/null && ls -la adapter-r2.tar.gz
if [ -f /root/out/security-lora-r2/adapter_config.json ]; then
  echo "=== MERGE + QUANTIZE ==="
  curl -sL "https://raw.githubusercontent.com/AgnusSOCO/distill-sec-payload/$SHA/finalize-r2.sh" -o /root/finalize.sh && PATH="/root/venv/bin:$PATH" bash /root/finalize.sh 2>&1 | tail -n 100
else
  echo "NO ADAPTER — skipping finalize"
fi
echo "=== RESULTS READY: adapter-r2.tar.gz + qwen36-sec-r2-IQ3_XS.gguf ==="
sleep infinity
