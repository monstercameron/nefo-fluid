. "$(dirname "$0")/common.sh"
cd $P/sim
for a in "--weighted --levels 4,16,64 --coarse-rounds 1 --hz 60,120 --budgets 3,5,8 --max-particles 8000" "--width 48 --weighted --levels 4,16 --coarse-rounds 1 --hz 60,120 --budgets 3,5,8"; do
  T=$(mktemp -d); /root/.venvs/nefo/bin/python train.py $a --steps 3 --output $T/r 2>&1 | grep -E '"parameters"|Error' | cut -c1-200; rm -rf $T
done
# launch quoting: replace ssh with echo
box_ssh() { shift 2; echo "REMOTE: $*"; }
grep -v '^#' $F/jobs.txt | while IFS='|' read -r box name cmd; do
  [ "$box" = 2 ] || continue
  q=$(printf '%q' "$cmd"); box_ssh ip port "cd ~/nefo && setsid nohup bash remote/run_job.sh $name $q > /dev/null 2>&1 < /dev/null &" | cut -c1-160
done
# controller with no boxes: should exit on tick 1
$V show user --raw | python3 -c "import json,sys; print(json.load(sys.stdin)['credit'])" > $F/credit_start.txt
cat $F/credit_start.txt
timeout 150 bash $F/controller.sh; cat $F/status.txt; tail -2 $F/fleet.log
