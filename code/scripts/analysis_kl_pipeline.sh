#!/bin/bash
# WS-A: all analyses for one sweep LoRA on the E2 pools (CPU). usage: bash scripts/analysis_kl_pipeline.sh <L> [min_lines]
# Checks every E2 sweep member (corridor_members.py p0) has >= min_lines scores (default 2000 = 125 prompts x 16), runs the
# known-answer test, then q1, hybrid, portfolio, portfolio_router, router_v2, pareto_rule. Log: results/e2/geneval200__<L>/pipeline.log
set -u
L=${1:-geneval_kl}; MIN=${2:-2000}
R="${MOSAIC_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$R/code"; export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false; PY="${MOSAIC_PYTHON:-${PYTHON_BIN:-python}}"
D=$R/results/e2/geneval200__$L; mkdir -p $D; LOG=$D/pipeline.log
echo "start $(date) L=$L min_lines=$MIN" > $LOG
bad=0
for spec in $($PY scripts/corridor_members.py --sharp $L --w_rlg 1.4 --group p0 | tr ';' ' '); do
  tag=$($PY -c "import sys; sys.path.insert(0,'.'); from mosaic.tags import member_tag; print(member_tag('$spec'))")
  n=$(wc -l < $R/results/sd35m/$tag/geneval200/scores_geneval.jsonl 2>/dev/null || echo 0)
  echo "$tag $n" >> $LOG; [ "$n" -lt "$MIN" ] && bad=1
done
if [ $bad = 1 ]; then echo "INCOMPLETE SCORES -> stop" >> $LOG; echo PIPELINE_INCOMPLETE; exit 1; fi
$PY scripts/analysis_synthetic_test.py > $R/results/e2/analysis_synthetic_test.log 2>&1; tail -1 $R/results/e2/analysis_synthetic_test.log >> $LOG
grep -q "ALL PASS" $R/results/e2/analysis_synthetic_test.log || { echo "SYNTHETIC TEST FAILED" >> $LOG; echo PIPELINE_TESTFAIL; exit 1; }
$PY scripts/analysis_q1.py --L $L --n 16 --ks 1,2,4,8,16 > $D/analysis_q1.log 2>&1; echo "q1 $?" >> $LOG
$PY scripts/analysis_hybrid.py --L $L --ks 4,8,16 > $D/hybrid.log 2>&1; echo "hybrid $?" >> $LOG
$PY scripts/analysis_portfolio.py --L $L --ks 4,8,16 --B 1000 --H 3 > $D/portfolio.log 2>&1; echo "portfolio $?" >> $LOG
$PY scripts/analysis_portfolio_router.py --L $L --ks 4,8,16 --reps 5 --B 1000 > $D/portfolio_router.log 2>&1; echo "prouter $?" >> $LOG
$PY scripts/analysis_router_v2.py --L $L > $R/results/router/deployable_${L#geneval_}.log 2>&1; echo "router_v2 $?" >> $LOG
$PY scripts/analysis_pareto.py --L $L --ks 4,8,16 --B 1000 --H 3 > $D/pareto_rule.log 2>&1; echo "pareto $?" >> $LOG
echo "done $(date)" >> $LOG; echo PIPELINE_DONE; tail -8 $LOG
