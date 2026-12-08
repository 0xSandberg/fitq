#!/bin/bash
# Five tiny Ergo conversions on the CMP 170HX: main, +0001, +0103, +0101 (env off), all three (0101 env on).
set -u
W=<path>
PY=<venv>/bin/python
L=$W/logs; mkdir -p $L
cat > $W/runmod.py <<'EOF'
import atexit, runpy, sys, torch
def _rep():
    if torch.cuda.is_initialized():
        print(f"[cardcheck] torch.cuda.max_memory_allocated={torch.cuda.max_memory_allocated()} bytes "
              f"({torch.cuda.max_memory_allocated()/2**30:.3f} GiB)", flush=True)
atexit.register(_rep)
mod = sys.argv[1]; sys.argv = [mod] + sys.argv[2:]
runpy.run_module(mod, run_name="__main__", alter_sys=True)
EOF
run_one() {
  local name=$1 tree=$2; shift 2
  local out=$W/out/$name log=$L/$name.log
  rm -rf "$out" "$out.work"; mkdir -p $W/out
  echo "$(date -u +%FT%TZ) $name start tree=$tree head=$(git -C $W/$tree rev-parse --short HEAD) extra_env=$*" > $log
  git -C $W/$tree diff --stat >> $log; git -C $W/$tree status --short >> $log
  ( while :; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> $L/$name.vram; sleep 1; done ) &
  local smi=$!
  env "$@" PYTHONPATH=$W/$tree CUDA_VISIBLE_DEVICES=0 \
    PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.85 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    systemd-run --user --scope -q -p MemoryMax=20G nice -n 10 \
    "$PY" $W/runmod.py fitq.convert.driver \
      --model $W/src/tiny-src --text $W/src/tiny-src-calib \
      --bits 4 --format 1.0 --out "$out" --work "$out.work" \
      --device cuda:0 --threads 6 --calib-bs 8 \
      --rounding onesided --protect auto --head plain8 --vision int8row --mtp packed4 \
      --quality-rows 0 --defer-work-cleanup --capture-spill \
      --coverage auto --moe-cover-cap 2 --moe-cover-n 8192 \
      --width-map $W/widthmap-tiny.json \
      --embedding exact --tap-chunk 16 --allow-lowbit --offload-experts always \
      >> $log 2>&1
  local rc=$?
  kill $smi
  echo "$(date -u +%FT%TZ) $name exit=$rc peak_vram_MiB=$(sort -n $L/$name.vram | tail -1)" >> $log
  PYTHONPATH=$W/$tree "$PY" -m fitq.verify "$out" --write-sha256 > $L/$name.verify 2>&1
  echo "verify rc=$?" >> $L/$name.verify
  echo "$name exit=$rc $(tail -1 $L/$name.verify)" >> $L/summary.txt
}
run_one main t-main
grep -q "main exit=0 verify rc=0" $L/summary.txt || { echo "STOP main failed" >> $L/summary.txt; exit 1; }
run_one ret t-ret
run_one p0103 t-p0103
run_one p0101 t-p0101
run_one all t-all FITQ_GC_EACH_TAP=1 FITQ_MEM_LOG=1
echo ALLDONE >> $L/summary.txt
