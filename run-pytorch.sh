#!/bin/bash
# pytorch image + uv-bootstrapped python3.12 env (axolotl requires >=3.12)
exec > /root/run.log 2>&1; set -x
cd /root
mkdir -p /root/data /root/out
nohup python3 -m http.server 8080 --directory /root > /dev/null 2>&1 &
export PATH=/usr/local/bin:/opt/conda/bin:$PATH
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DISABLE_XET=1
export PATH="/root/venv/bin:$PATH"
python3 -m pip install -q uv 2>&1 | tail -n1
uv venv /root/venv --python 3.12 --seed 2>&1 | tail -n2
VPIP="/root/venv/bin/pip"
$VPIP install -q hf_transfer torch --index-url https://download.pytorch.org/whl/cu124 2>&1 | tail -n2 || $VPIP install -q hf_transfer torch 2>&1 | tail -n2
$VPIP install --no-cache-dir axolotl bitsandbytes accelerate peft deepspeed torchvision qwen-vl-utils "huggingface_hub[cli]" 2>&1 | tail -n4
/root/venv/bin/python -c "import torch, axolotl; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" || echo DEPS-FAILED
git clone --depth 1 https://github.com/AgnusSOCO/distill-sec-payload.git /root/payload
cp /root/payload/train.jsonl /root/data/
SHA=$(git -C /root/payload rev-parse HEAD)
curl -sL "https://raw.githubusercontent.com/AgnusSOCO/distill-sec-payload/$SHA/axolotl-sdpa.yaml" -o /root/axolotl.yaml
echo "=== weights download ==="
/root/venv/bin/hf download Youssofal/Qwen3.6-35B-A3B-Abliterated-Heretic-BF16 2>&1 | tail -n3
echo "=== TRAINING START ==="
/root/venv/bin/axolotl train /root/axolotl.yaml 2>&1 | tail -n 200
if [ ! -f /root/out/security-lora/adapter_config.json ]; then
  echo "=== TRAIN FAILED — retrying with sdpa fallback ==="
  sed -i 's/attn_implementation: flash_attention_2/attn_implementation: sdpa/' /root/axolotl.yaml
  sed -i '/lora_qkv_kernel/d; /lora_o_kernel/d' /root/axolotl.yaml
  /root/venv/bin/axolotl train /root/axolotl.yaml 2>&1 | tail -n 200
fi
echo "=== TRAINING DONE — packaging adapter ==="
cd /root/out && tar czf adapter.tar.gz security-lora/ 2>/dev/null && ls -la adapter.tar.gz
echo "=== MERGE + QUANTIZE ==="
curl -sL "https://raw.githubusercontent.com/AgnusSOCO/distill-sec-payload/$SHA/finalize.sh" -o /root/finalize.sh && PATH="/root/venv/bin:$PATH" bash /root/finalize.sh 2>&1 | tail -n 100
echo "=== RESULTS READY: /out/adapter.tar.gz + /out/qwen36-security-IQ3_XS.gguf ==="
sleep infinity
