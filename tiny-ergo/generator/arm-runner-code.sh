ulimit -c 0
W=<work>
cd "$W" || exit 1
TD=${FITQ_TREE:-fitq-src-fold}
PX=${TE_PREFIX:-te}
ERGO_HF="${ERGO_HF:-$W/ergo-meta}"
FOLD_COPY_WSHA="${FOLD_COPY_WSHA:-}"
RIG_BASE=2c957a35b42dfed1fe509b0b91c787f59f9e5e465314359d5973375d647f5169
export CUDA_HOME=$W/py312/lib/python3.12/site-packages/nvidia/cu13
export PYTHONPATH=$W/$TD
export PIP_CACHE_DIR=$W/pip-cache
export HF_HOME=$W/hf-home
export TORCH_EXTENSIONS_DIR=$W/torch-ext   # kernel bytes unchanged by python-only patches

echo "=== TINY SETUP (tree=$TD prefix=$PX) ==="
[ -f ergo-kit/gen_tiny_ergo.py ] || { echo "ABORT: ergo-kit/gen_tiny_ergo.py missing"; exit 1; }
[ -f ergo-kit/widthmap-tiny.json ] || { echo "ABORT: widthmap missing"; exit 1; }
[ -d "$ERGO_HF" ] || { echo "ABORT: ERGO_HF $ERGO_HF not readable"; exit 1; }
for F in config.json tokenizer.model chat_template.jinja model.safetensors.index.json; do
  [ -s "$ERGO_HF/$F" ] || { echo "ABORT: $ERGO_HF/$F missing/empty"; exit 1; }
done
sha256sum "$ERGO_HF/config.json" "$ERGO_HF/tokenizer.model" "$ERGO_HF/chat_template.jinja" \
  "$ERGO_HF/model.safetensors.index.json" | awk '{print substr($1,1,8), $2}'
P=$(sha256sum "$ERGO_HF/config.json" | cut -c1-8);        [ "$P" = "f57d7aae" ] || { echo "ABORT: config.json sha prefix $P"; exit 1; }
P=$(sha256sum "$ERGO_HF/tokenizer.model" | cut -c1-8);    [ "$P" = "8146667a" ] || { echo "ABORT: tokenizer.model sha prefix $P"; exit 1; }
P=$(sha256sum "$ERGO_HF/chat_template.jinja" | cut -c1-8);[ "$P" = "e97f1384" ] || { echo "ABORT: chat_template.jinja sha prefix $P"; exit 1; }
P=$(sha256sum "$ERGO_HF/model.safetensors.index.json" | cut -c1-8); [ "$P" = "ce43e8f1" ] || { echo "ABORT: index.json sha prefix $P"; exit 1; }

[ -d "$W/$TD" ] || { echo "ABORT: tree $W/$TD missing"; exit 1; }
H=$(git -C "$W/$TD" rev-parse --short=7 HEAD)
[ "$H" = "0652918" ] || { echo "ABORT: tree HEAD $H != 0652918"; exit 1; }
grep -q "def mmap_tensor" "$W/$TD/fitq/convert/ckpt.py" || { echo "ABORT: mmap_tensor missing"; exit 1; }
grep -q "def expert_source_names" "$W/$TD/fitq/convert/families/ergo.py" || { echo "ABORT: 0107 missing (ergo)"; exit 1; }
grep -q "expert-source mmap: layer" "$W/$TD/fitq/convert/arch.py" || { echo "ABORT: log line missing"; exit 1; }
[ -f "$W/$TD/tests/test_expert_source_names.py" ] || { echo "ABORT: unit test missing"; exit 1; }
py312/bin/python -m pytest "$W/$TD/tests/test_expert_source_names.py" -q --no-header --import-mode=importlib 2>&1 | tee "t1/$PX-selftest.log" | tail -2
SL=$(tail -1 "t1/$PX-selftest.log")
case "$SL" in *"failed"*|*"error"*) echo "ABORT: selftest line: $SL"; exit 1;; *" passed"*) :;; *) echo "ABORT: selftest did not pass: $SL"; exit 1;; esac

if [ ! -f ergo-tiny/tiny-src/model.safetensors.index.json ]; then
  echo "=== TINY GEN ==="
  py312/bin/python -I ergo-kit/gen_tiny_ergo.py "$W/ergo-tiny/tiny-src" "$ERGO_HF" || { echo GEN_FAIL; exit 1; }
fi
[ -f ergo-tiny/tiny-src-calib/manifest.json ] || { echo "ABORT: calib missing after gen"; exit 1; }

preflight() {
  DF=$(df --output=avail -BG / 2>/dev/null | tail -1 | tr -dc '0-9')
  [ -n "$DF" ] && [ "$DF" -ge 150 ] || { echo "STOP: ext4 ${DF}G <150"; return 1; }
  HF=$(powershell.exe -NoProfile -Command "(Get-PSDrive D).Free" 2>/dev/null | tr -d '\r\n ')
  [ -n "$HF" ] && [ "$HF" -ge 161061273600 ] || { echo "STOP: D: ${HF}B <150GiB"; return 1; }
  FU=$(du -sm "$W" | cut -f1)
  [ "$FU" -le "${TINY_FOLDER_CAP:-255000}" ] || { echo "STOP: folder ${FU}MiB >${TINY_FOLDER_CAP:-255000}"; return 1; }
  echo "preflight: ext4=${DF}G D:=${HF}B folder=${FU}MiB"
}

run_arm() {
  local ARM="$1" SRC="$2"
  preflight || return 1
  echo "=== TINY ARM $ARM (expert-source $SRC) start $(date +%s) ==="
  mkdir -p "t1/$PX-$ARM.work"
  bash t1/spill_guard.sh t1 & SG=$!
  nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw,temperature.gpu,memory.used,utilization.gpu \
    --format=csv -l 1 > "t1/$PX-$ARM.gpu.csv" & MON=$!
  ( while true; do
      RSS=$(ps -e -o pid=,rss=,cmd= 2>/dev/null | grep '[f]itq.convert.driver' | awk '{s+=$2} END{print s+0}')
      echo "$(date +%s) ${RSS:-NA}" >> "t1/$PX-$ARM.rss.csv"; sleep 10
    done ) & SMP=$!
  local T0 RC T1
  T0=$(date +%s)
  env FITQ_DENSE_SERIAL=1 FITQ_PIN_HOST=0 FITQ_GC_EACH_TAP=1 \
    FITQ_EXPERT_LOAD_LOCK="$W/t1/$PX-$ARM.work/expert-load.lock" \
    PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.85 \
    CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_VISIBLE_DEVICES=0 \
    py312/bin/python -m fitq.convert.driver \
    --model "$W/ergo-tiny/tiny-src" --text "$W/ergo-tiny/tiny-src-calib" \
    --bits 4 --format 1.0 --out "t1/$PX-$ARM" --work "t1/$PX-$ARM.work" \
    --device cuda:0 --threads 6 --calib-bs 8 \
    --rounding onesided --protect auto --head plain8 --vision int8row --mtp packed4 \
    --quality-rows 0 --defer-work-cleanup --capture-spill \
    --coverage auto --moe-cover-cap 2 --moe-cover-n 8192 \
    --width-map "$W/ergo-kit/widthmap-tiny.json" \
    --embedding exact --tap-chunk 16 --allow-lowbit \
    --offload-experts always --expert-source "$SRC" \
    </dev/null > "t1/$PX-$ARM.log" 2>&1
  RC=$?
  T1=$(date +%s)
  kill "$MON" "$SG" "$SMP" 2>/dev/null
  echo "=== TINY ARM $ARM rc=$RC wall=$((T1-T0))s ==="
  [ "$RC" -eq 0 ] || { echo "TINY_ARM_FAIL $ARM (tail:)"; tail -8 "t1/$PX-$ARM.log"; return 1; }
  py312/bin/python -m fitq.verify "t1/$PX-$ARM" --write-sha256 > "t1/$PX-$ARM.verify.txt" 2>&1
  grep -iE "weights|tensors checked" "t1/$PX-$ARM.verify.txt" | head -3
  grep -i "weights sha-256" "t1/$PX-$ARM.verify.txt" | grep -io '[0-9a-f]\{64\}' | head -1 > "t1/$PX-$ARM.wsha"
  echo "TINY $ARM wsha: $(cat "t1/$PX-$ARM.wsha")"
  du -sm "t1/$PX-$ARM" "t1/$PX-$ARM.work" 2>/dev/null
  return 0
}

ARMSPEC=""
for TOK in ${FITQ_ARMS:-copy mmap}; do
  case "$TOK" in
    *.*) SRC="${TOK%%.*}"; ARM="${TOK#*.}";;
    *)   SRC="$TOK";       ARM="$TOK";;
  esac
  run_arm "$ARM" "$SRC" || exit 1
  ARMSPEC="$ARMSPEC $ARM:$SRC"
done

for AS in $ARMSPEC; do
  A=${AS%%:*}; S=${AS#*:}
  if [ "$S" = "copy" ]; then
    CC=$(grep -c "expert-source mmap: layer" "t1/$PX-$A.log" 2>/dev/null)
    [ "${CC:-0}" -eq 0 ] || { echo "TINY_COPY_ARM_ANOMALY ($A): ${CC:-0} mmap-source lines"; exit 1; }
  else
    MC=$(grep -cE "expert-source mmap: layer [123]: mapped 2 expert tensors" "t1/$PX-$A.log" 2>/dev/null)
    if [ "$MC" -ne 3 ]; then
      echo "TINY_MMAP_PROOF_FAIL ($A): expected 3 'mapped 2 expert tensors' lines (layers 1-3), got ${MC:-0}"
      grep -E "expert-source mmap" "t1/$PX-$A.log" 2>/dev/null | head -6
      exit 1
    fi
    grep -E "expert-source mmap" "t1/$PX-$A.log" > "t1/$PX-$A.mapped-lines.txt"
  fi
done

REF=""; MATCH=1
for AS in $ARMSPEC; do
  A=${AS%%:*}
  W=$(cat "t1/$PX-$A.wsha" 2>/dev/null)
  if [ -z "$W" ]; then echo "GATE_INCOMPLETE: t1/$PX-$A.wsha missing"; exit 1; fi
  if [ -z "$REF" ]; then REF="$W"; fi
  [ "$W" = "$REF" ] || MATCH=0
done
if [ "$MATCH" -eq 1 ]; then
  echo "=== TINY GATE_MATCH ($PX): all arms equal ($REF) — arms:$ARMSPEC ==="
  if [ -n "$FOLD_COPY_WSHA" ]; then
    [ "$REF" = "$FOLD_COPY_WSHA" ] && echo "  (reproduces the reference copy wsha — fix is a no-op on the copy path, as predicted)" \
                                   || echo "  (NOTE: != reference copy wsha $FOLD_COPY_WSHA — investigate)"
  fi
  [ "$REF" = "$RIG_BASE" ] && echo "  (also equals the rig 0103/0104 baseline)" \
                           || echo "  (note: != rig baseline $RIG_BASE — tree/env differs; internal equality is the gate)"
else
  echo "=== TINY GATE_MISMATCH ($PX) — outputs KEPT, report and keep ==="
  for AS in $ARMSPEC; do
    A=${AS%%:*}
    echo "  $A: $(cat "t1/$PX-$A.wsha" 2>/dev/null)"
  done
  exit 1
fi

mkdir -p "t1/$PX-ev"
EVFILES=""
for AS in $ARMSPEC; do
  A=${AS%%:*}
  EVFILES="$EVFILES t1/$PX-$A.verify.txt t1/$PX-$A.wsha t1/$PX-$A.log t1/$PX-$A.rss.csv t1/$PX-$A.gpu.csv"
  [ -f "t1/$PX-$A.mapped-lines.txt" ] && EVFILES="$EVFILES t1/$PX-$A.mapped-lines.txt"
done
cp -f $EVFILES "t1/$PX-selftest.log" "t1/$PX-ev/" 2>/dev/null
EVOK=1
for F in $EVFILES; do
  B=$(basename "$F")
  [ -s "t1/$PX-ev/$B" ] || { echo "EV_INCOMPLETE: $B"; EVOK=0; }
done
[ "$EVOK" -eq 1 ] || { echo "TINY_EV_INCOMPLETE — outputs KEPT, no deletion"; exit 1; }
ls -la "t1/$PX-ev"

DULIST=""
for AS in $ARMSPEC; do
  A=${AS%%:*}
  DULIST="$DULIST t1/$PX-$A t1/$PX-$A.work"
done
DB=$(du -sm $DULIST 2>/dev/null | awk '{s+=$1} END{print s+0}')
echo "TRIM_NEUTRALIZED (no rm in runner, DR 2026-12-10): outputs KEPT, prefix $PX, arms:$ARMSPEC, du=${DB}MiB; deletion only via DR named list"
du -sm "$W" | cut -f1
echo TINY_DONE
