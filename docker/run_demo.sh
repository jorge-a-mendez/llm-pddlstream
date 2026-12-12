#!/usr/bin/env bash
# Headless demo of LLM-PDDLStream without any LLM API key.
# 1. Runs the paper's non-LLM baselines with the same command line as the paper's sweep
#    (README), for one seed: Adaptive and Bilevel (sesame) on PR2 packed k=3 and blocked,
#    Adaptive on packed k=5 and Turtlebot rovers k=2, k=4.
# 2. Re-analyses the shipped results/ of all 4,874 paper runs (incl. the Gemini 2.5 Flash
#    variants) with results_analyzer.py: success-rate table + success-rate CLD figures.
# Prints "[demo] RESULT: PASS|FAIL".
set -u
cd /llm-pddlstream
SEED="${DEMO_SEED:-0}"
MAX_TIME="${DEMO_MAX_TIME:-300}"
OUT="${DEMO_OUT:-/out}"
mkdir -p "$OUT/runs"
unset GEMINI_API_KEY
fail=0
# "<results-dir name as in the paper sweep>|<module and args>"
RUNS=(
  "adaptiveexamples.pybullet.tamp.run -problem packed -n 3|examples.pybullet.tamp.run -problem packed -n 3 -a adaptive"
  "sesameexamples.pybullet.tamp.run -problem packed -n 3|examples.pybullet.tamp.run -problem packed -n 3 -a sesame"
  "adaptiveexamples.pybullet.tamp.run -problem packed -n 5|examples.pybullet.tamp.run -problem packed -n 5 -a adaptive"
  "adaptiveexamples.pybullet.tamp.run -problem blocked -n 1|examples.pybullet.tamp.run -problem blocked -n 1 -a adaptive"
  "sesameexamples.pybullet.tamp.run -problem blocked -n 1|examples.pybullet.tamp.run -problem blocked -n 1 -a sesame"
  "adaptiveexamples.pybullet.turtlebot_rovers.run -n 2|examples.pybullet.turtlebot_rovers.run -n 2 -a adaptive"
  "adaptiveexamples.pybullet.turtlebot_rovers.run -n 4|examples.pybullet.turtlebot_rovers.run -n 4 -a adaptive"
)
if [[ "${DEMO_SKIP_PLAN:-0}" != "1" ]]; then
  for entry in "${RUNS[@]}"; do
    name="${entry%%|*}"; cmd="${entry#*|}"
    rdir="$OUT/runs/${name}_${SEED}"
    log="$OUT/runs/$(echo "$name" | tr ' ' '_')_${SEED}.log"
    echo "[demo] planning: python -m $cmd -t $MAX_TIME -seed $SEED"
    start=$(date +%s)
    timeout $((MAX_TIME + 300)) python3 -m $cmd -t "$MAX_TIME" -seed "$SEED" -r "$rdir" > "$log" 2>&1
    rc=$?
    echo "[demo]   exit=$rc wall=$(( $(date +%s) - start ))s log=$log"
    grep -E "^Summary" "$log" | tail -1 | sed 's/^/[demo]   /'
    [[ -f "$rdir/store.pkl" ]] || { echo "[demo]   no store.pkl"; fail=1; }
  done
fi
python3 /llm-pddlstream/docker/analyze.py --out "$OUT" --seed "$SEED" || fail=1
if [[ $fail -eq 0 ]]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; exit 1; fi
