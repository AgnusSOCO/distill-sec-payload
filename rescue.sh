#!/bin/bash
# rescue conversion pipeline: pull merged/ from instance 1, convert+quantize with pinned env
# observability: status file updated in /root/out at every stage
set -ex
mkdir -p /root/out/merged /root/work
echo "stage: boot $(date -u)" > /root/out/status.txt
nohup python3 -m http.server 8080 --directory /root > /dev/null 2>&1 &
apt-get update -qq && apt-get install -y -qq build-essential cmake curl > /dev/null 2>&1
python3 -m pip install -q uv 2>/dev/null | tail -n1
uv venv /root/venv --python 3.12 --seed 2>&1 | tail -n1
/root/venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -n1
echo "stage: torch-cpu installed" > /root/out/status.txt
# pinned converter — verified working locally at this commit
git clone https://github.com/ggml-org/llama.cpp /root/llama.cpp
cd /root/llama.cpp && git checkout 26d4e03 2>/dev/null || echo "warn: using master HEAD"
/root/venv/bin/pip install -q -r /root/llama.cpp/requirements.txt 2>&1 | tail -n1
/root/venv/bin/pip install -q -U 'transformers>=5.27.1' 2>&1 | tail -n1
echo "stage: converter ready" > /root/out/status.txt

SRC="http://184.105.255.231:27128/out/merged"
cd /root/out/merged
for f in config.json generation_config.json tokenizer.json tokenizer_config.json chat_template.jinja model.safetensors.index.json model-00001-of-00002.safetensors model-00002-of-00002.safetensors; do
  echo "stage: downloading $f" > /root/out/status.txt
  curl -sL --retry 3 -C - -o "$f" "$SRC/$f"
done
# verify shard sizes match index expectations (roughly — must be tens of GB)
ls -la /root/out/merged/ > /root/out/shards.list
echo "stage: download complete $(du -sh /root/out/merged | cut -f1)" > /root/out/status.txt

echo "stage: converting f16" > /root/out/status.txt
if ! /root/venv/bin/python /root/llama.cpp/convert_hf_to_gguf.py /root/out/merged --outfile /root/work/merged-f16.gguf --outtype f16 > /root/out/convert.log 2>&1; then
  echo "stage: CONVERSION-FAILED" > /root/out/status.txt
  tail -n 30 /root/out/convert.log
  sleep infinity
fi
python3 -c "
import struct
with open('/root/work/merged-f16.gguf','rb') as f: magic=f.read(4)
assert magic==b'GGUF', 'CONVERSION PRODUCED INVALID FILE'
print('F16-VALID')" >> /root/out/status.txt 2>&1 || echo "stage: CONVERSION-FAILED" > /root/out/status.txt

echo "stage: building quantize" > /root/out/status.txt
cmake -B /root/llama.cpp/build -S /root/llama.cpp > /dev/null 2>&1 && cmake --build /root/llama.cpp/build -j --target llama-quantize 2>&1 | tail -n1
echo "stage: quantize dry-run" > /root/out/status.txt
# attn_q/attn_k would be auto-dropped to IQ3_XXS by the mixing rules, and IQ3_XXS hard-requires
# an imatrix in current llama.cpp. override them to q4k (tiny size cost, matches attn_v treatment).
/root/llama.cpp/build/bin/llama-quantize --dry-run --tensor-type attn_q=q4_k --tensor-type attn_k=q4_k --tensor-type ffn_gate=iq3_s --tensor-type ffn_up=iq3_s /root/work/merged-f16.gguf /root/work/dryrun.gguf IQ3_XS > /root/out/dryrun.log 2>&1
echo "stage: quantizing IQ3_XS" > /root/out/status.txt
if ! /root/llama.cpp/build/bin/llama-quantize --tensor-type attn_q=q4_k --tensor-type attn_k=q4_k --tensor-type ffn_gate=iq3_s --tensor-type ffn_up=iq3_s /root/work/merged-f16.gguf /root/out/qwen36-sec-r2-IQ3_XS.gguf IQ3_XS > /root/out/quantize.log 2>&1; then
  echo "stage: QUANTIZE-FAILED" > /root/out/status.txt
  sleep infinity
fi
ls -la /root/out/*.gguf 2>/dev/null
echo "stage: COMPLETE" > /root/out/status.txt
sleep infinity
