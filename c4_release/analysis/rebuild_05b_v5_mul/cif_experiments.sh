cd /home/alexlitz/c4_wt/v5-mul/c4_release/analysis/rebuild_05b_v5_mul
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONHASHSEED=0
P=~/.pyenv/versions/3.12.6/bin/python3; N=~/c4_runs/v5_mul/v5c_mul.sparse.npz; O=~/c4_runs/v5_mul/cif; mkdir -p $O
$P cif_v5_run.py $N --set divgate --ids chained --rdo eps:2.75e-4 --rdo-online 66 --out $O/exp_chained_k66.json > $O/exp_chained_k66.log 2>&1
$P cif_v5_run.py $N --set divgate --ids chained --rdo eps:2.75e-4 --no-evict --out $O/exp_chained_noevict.json > $O/exp_chained_noevict.log 2>&1
$P cif_v5_run.py $N --set divgate --ids chained --rdo eps:2.75e-4 --rdo-online 16 --out $O/exp_chained_k16.json > $O/exp_chained_k16.log 2>&1
cd /home/alexlitz/c4_wt/v5-mul/c4_release/analysis/rebuild_05b_v5_mul
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONHASHSEED=0
P=~/.pyenv/versions/3.12.6/bin/python3; N=~/c4_runs/v5_mul/v5c_mul.sparse.npz; O=~/c4_runs/v5_mul/cif
while pgrep -f "cif_exp.sh" > /dev/null; do sleep 10; done
for k in 4 8; do $P cif_v5_run.py $N --set divgate --ids chained --rdo eps:2.75e-4 --rdo-online $k --out $O/exp_chained_k$k.json > $O/exp_chained_k$k.log 2>&1; done
