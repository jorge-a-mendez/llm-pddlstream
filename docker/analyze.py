"""Re-analyse the shipped results/ with the authors' results_analyzer.py and compare the
baseline runs made by docker/run_demo.sh against the shipped runs of the same seed."""
import argparse, glob, os, pickle, sys
REPO = '/llm-pddlstream'
sys.path.insert(0, REPO)
os.chdir(REPO)
import pandas as pd
import results_analyzer as ra

p = argparse.ArgumentParser()
p.add_argument('--out', default='/out')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--n_seeds', type=int, default=50)
a = p.parse_args()
ok = True

def clean(s):
    return s.replace('\\makecell{', '').replace('\\\\ ', ' ').replace('}', '')

# 1. Success-rate table over the shipped paper runs
df = ra.success_df_from_dir(os.path.join(REPO, 'results/'), n_seeds=a.n_seeds)
rates = df.T.groupby(level=0).mean().T  # rows: planner config, cols: problem
rates.columns = [clean(c) for c in rates.columns]
rates.index = [' / '.join(str(x) for x in i if isinstance(x, str)) for i in rates.index]
n_runs = len(glob.glob(os.path.join(REPO, 'results', '*', 'store.pkl')))
print(f'[analysis] shipped runs with store.pkl: {n_runs}; seeds used: {a.n_seeds}')
pd.set_option('display.width', 250, 'display.max_columns', 20)
print('[analysis] success rate per planner configuration (rows) and problem (columns):')
print(rates.round(2).to_string())
rates.to_csv(os.path.join(a.out, 'success_rates_shipped.csv'))

# 2. Authors' figure function (writes success_rate_*.pdf into cwd)
os.makedirs(a.out, exist_ok=True)
os.chdir(a.out)
try:
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        ra.success_rate_cld_barchart(results_dir=os.path.join(REPO, 'results/'), n_seeds=a.n_seeds)
    pdfs = sorted(glob.glob('success_rate_*.pdf'))
    print(f'[analysis] success_rate_cld_barchart wrote {len(pdfs)} PDFs: {", ".join(pdfs)}')
    ok &= len(pdfs) >= 8
except Exception as e:
    print('[analysis] success_rate_cld_barchart failed:', repr(e)); ok = False

# 3. Our baseline runs vs the shipped run with the same name/seed
for d in sorted(glob.glob(os.path.join(a.out, 'runs', '*_%d' % a.seed))):
    if not os.path.isdir(d):
        continue
    name = os.path.basename(d)
    with open(os.path.join(d, 'store.pkl'), 'rb') as f:
        ours = pickle.load(f)
    s = ours['summary']
    ship = os.path.join(REPO, 'results', name, 'store.pkl')
    ref = '-'
    if os.path.exists(ship):
        with open(ship, 'rb') as f:
            r = pickle.load(f)['summary']
        ref = f"solved={r.get('solved')} run_time={r.get('run_time')} cost={r.get('solution_cost', r.get('cost'))}"
    print(f"[compare] {name}\n    ours   : solved={s.get('solved')} run_time={s.get('run_time')} "
          f"cost={s.get('solution_cost', s.get('cost'))} plan_len={len(ours['best_plan']) if ours['best_plan'] else None}\n"
          f"    shipped: {ref}")
sys.exit(0 if ok else 1)
