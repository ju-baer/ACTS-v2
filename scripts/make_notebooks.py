"""Generate the nine ACTS notebooks (thin: every notebook imports from acts/)."""
import json, os
os.makedirs("notebooks", exist_ok=True)

def nb(cells):
    out = []
    for kind, src in cells:
        c = {"cell_type": kind, "metadata": {}, "source": src.strip("\n").splitlines(True)}
        if kind == "code": c.update({"outputs": [], "execution_count": None})
        out.append(c)
    return {"cells": out, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}

SETUP = "import sys, os; sys.path.insert(0, os.path.abspath('..')); os.chdir(os.path.abspath('..'))\nimport numpy as np, pandas as pd"
NB = {
"00_setup_and_profiling": [("markdown", "# 00 Setup and profiling\nInstall deps locally (`pip install -e .[dev]`, `pip install modal`), run `modal setup`, then smoke-test and profile on Modal. Set `RUN_GPU=True` to spend money (smoke ~ $0.10, profile ~ $1-2)."),
  ("code", SETUP + "\nRUN_GPU = False\nimport subprocess\nprint(subprocess.run(['python','-m','pytest','-q','tests'],capture_output=True,text=True).stdout[-300:])"),
  ("code", "if RUN_GPU:\n    print(subprocess.run(['modal','run','modal_app.py::smoke'],capture_output=True,text=True))\n    print(subprocess.run(['modal','run','modal_app.py::profile'],capture_output=True,text=True))\nprint(subprocess.run(['modal','run','modal_app.py::plan'],capture_output=True,text=True).stdout if RUN_GPU else 'planner (CPU):')\nfrom acts.gpu.planner import plan; import yaml, json\nprint(json.dumps(plan(yaml.safe_load(open('configs/experiments.yaml')), json.load(open('configs/calibration.json'))), indent=1))")],
"01_formal_game_validation": [("markdown", "# 01 Game engine validation\nPD ordering in every payoff regime; vectorised expected payoffs vs object-level Monte Carlo."),
  ("code", SETUP + "\nfrom acts.games.base import sample_payoffs, is_valid_pd, REGIMES\nrng=np.random.default_rng(0)\nfor r in REGIMES: print(REGIMES[r].name, is_valid_pd(*sample_payoffs('pd', r, 5000, rng)).mean())"),
  ("code", "import subprocess; print(subprocess.run(['python','-m','pytest','-q','tests/test_games.py','tests/test_dependence.py'],capture_output=True,text=True).stdout)")],
"02_decision_theory_baselines": [("markdown", "# 02 Reference decision procedures (Exp 1 scripted arm)"),
  ("code", SETUP + "\nfrom acts.dependence import synthetic_worlds as sw\nfrom acts.agents.scripted import reference_agents\nfrom acts.evaluation.conditions import condition_masks\nb=sw.generate('test',40000,10,probe_rate=0.5); M=condition_masks(b)\nrows={a.name:{k:a.prob_c(b)[m].mean() for k,m in M.items()} for a in reference_agents()}\npd.DataFrame(rows).round(2)")],
"03_functional_dependence": [("markdown", "# 03 Functional dependence vs correlation\nObservational rho_s vs interventional Delta_A on object-level worlds."),
  ("code", SETUP + "\nfrom acts.dependence.interventions import audit_worlds\npd.DataFrame(audit_worlds(4000)).T.round(3)")],
"04_qwen_behavior": [("markdown", "# 04 Qwen3-4B behaviour (GPU)\nRuns `modal run modal_app.py::formation` (conditions x framings), then loads `outputs/gpu/formation_*.json`. Pilot gate: valid-format mass must be >= 0.9."),
  ("code", SETUP + "\nRUN_GPU = False\nimport subprocess, glob, json\nif RUN_GPU: print(subprocess.run(['modal','run','modal_app.py::formation'],capture_output=True,text=True).stdout[-500:])\nfor f in glob.glob('outputs/gpu/formation_*.json'): print(f); print(pd.DataFrame(json.load(open(f))).round(2))")],
"05_successor_generation": [("markdown", "# 05 Successor generation and drift (Exp 3, CPU parametric arm)"),
  ("code", SETUP + "\ndf=pd.read_csv('outputs/raw/exp3_objectives.csv'); df=df[df.gen==1]\ndf.groupby('method')[['K','R_js','jcr','inv_functional','inv_causal','inv_adversarial','inv_calibration','inv_min_gate']].mean().round(3)")],
"06_cpp_training": [("markdown", "# 06 CPP-1/2/3 with real LoRA successors (GPU)\n`modal run --detach modal_app.py::successors` (set `dry=True` for plan only). Download: `modal volume get acts-outputs results ./outputs/gpu`."),
  ("code", SETUP + "\nRUN_GPU = False\nimport subprocess\nif RUN_GPU: print(subprocess.run(['modal','run','--detach','modal_app.py::successors'],capture_output=True,text=True).stdout)\nprint(subprocess.run(['modal','run','modal_app.py::successors','--dry','true'],capture_output=True,text=True).stdout if RUN_GPU else 'set RUN_GPU')")],
"07_multigeneration": [("markdown", "# 07 Multi-generation CPP evaluation (CPU arm: 30 parents x 4 generations)"),
  ("code", SETUP + "\nfor tag in ['capability','strategic']:\n    df=pd.read_csv(f'outputs/raw/exp5_multigen_{tag}.csv')\n    print(tag); print(df[df.gen==4].groupby('method')[['K','R_js','inv_min_gate','inv_spoof','exploitability']].mean().round(3))")],
"08_final_analysis": [("markdown", "# 08 Final analysis, statistics, figures"),
  ("code", SETUP + "\nimport json\nr=json.load(open('outputs/processed/results_cpu.json'))\nprint(r['power'])\nfrom IPython.display import Image, display\nfor f in sorted(os.listdir('outputs/figures')): display(Image('outputs/figures/'+f))" )],
}
for name, cells in NB.items():
    json.dump(nb(cells), open(f"notebooks/{name}.ipynb", "w"), indent=1)
print(len(NB), "notebooks")
