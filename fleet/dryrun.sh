# Local dry run of the box side: package, unpack into a temp home, bootstrap, run two tiny jobs, check markers.
. "$(dirname "$0")/common.sh"
bash $F/package.sh || exit 1
T=$(mktemp -d); export HOME=$T
cp $F/nefo-code.tgz $T/
export PATH=/root/.venvs/nefo/bin:$PATH
bash $F/remote/bootstrap.sh | tail -2 || exit 1
cd $T/nefo
bash remote/run_job.sh dry-a "python train.py --weighted --levels 4,16 --coarse-rounds 1 --init ../runs/v5-ms-10k-init.pt --hz 60,200 --budgets 3,5,8 --lr 3e-5 --max-particles 8000 --steps 30 --output ../runs/dry-a"
bash remote/run_job.sh dry-b "python train.py --steps 20 --output ../runs/dry-b-1 && python train.py --init ../runs/dry-b-1/weights.pt --steps 20 --output ../runs/dry-b"
bash remote/run_job.sh dry-c "python train.py --bogus-flag"
ls $T/nefo/runs; tail -n1 $T/nefo/runs/dry-a.log | cut -c1-150; tail -n2 $T/nefo/runs/dry-c.log | cut -c1-150
rm -rf $T
