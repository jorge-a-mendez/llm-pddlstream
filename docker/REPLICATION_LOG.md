---
venue: IROS
year: 2026
repo: jorge-a-mendez__llm-pddlstream
url: https://github.com/jorge-a-mendez/llm-pddlstream
commit: 5306bd0c
paper: A Systematic Study of Large Language Models for Task and Motion Planning With PDDLStream
languages: Python (C++ FastDownward and IKFast submodules)
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/analyze.py
base_image: ubuntu:22.04
gpu_required: "no"
data: bundled (results/ of the 4,874 paper runs, 0.9 GB); planning problems generated in PyBullet
demo: runs 7 non-LLM PDDLStream baselines (Adaptive/Bilevel on PR2 packed and blocked, Turtlebot rovers) with the paper's settings and re-analyses the shipped LLM results with the authors' results_analyzer.py
run_command: docker build -t osrr/jorge-a-mendez__llm-pddlstream:demo . && docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -v $PWD/out:/out osrr/jorge-a-mendez__llm-pddlstream:demo
result: partial
result_detail: 7/7 non-LLM baseline problems solved (seed 0, 1.5-28 s each, like the shipped runs); shipped results re-analysed (4,872 runs, 18 configs x 7 problems success-rate table, 8 success-rate CLD PDFs); Gemini LLM variants not run (no API key)
fixes: submodules fetched over HTTPS at pinned commits (git@ SSH URLs); added nested motion-planners submodule; PR2 IKFast compiled with a python2.7/Python.h shim header; .dockerignore excludes chats/
image_size: 3.2 GB
build_minutes: 3
work_minutes: 40
date: "2026-12-11"
---

## Summary

LLM-PDDLStream replaces parts of PDDLStream TAMP (PDDL planner, pose samplers, or both) with Gemini 2.5 Flash prompting
and compares them against the non-LLM Adaptive and Bilevel planners on PR2 packed/blocked and Turtlebot rovers
problems. No Gemini key is available, so the LLM variants were not run. The Docker image runs the paper's non-LLM
baselines with the paper's command line: all 7 problems tried were solved. It also re-analyses the 4,872 shipped
`store.pkl` results (including all LLM runs) with the authors' `results_analyzer.py`, which reproduces the paper's
success-rate table and figures. Result: **partial**, because the paper's main contribution (the LLM components)
cannot be run without a paid API.

## Repository

- Fork of caelan/pddlstream; LLM code is in `pddlstream/algorithms/scheduling/plan_streams.py` and
  `examples/pybullet/turtlebot_rovers/streams.py` (google-genai, `gemini-2.5-flash`).
- Entry points `examples/pybullet/tamp/run.py` and `examples/pybullet/turtlebot_rovers/run.py`. The README gives the
  sweep: 50 seeds x {sesame, adaptive} x 9 LLM settings x 7 problems, `-t 300`.
- `results/` (4,874 dirs, `store.pkl` + `llm_info.pkl`), `chats/` (LLM dialogs), `results_analyzer.py` (paper figures).
- Submodules `downward` (FastDownward fork) and `examples/pybullet/utils` (pybullet-planning fork), both public on
  GitHub but declared with `git@` URLs, and not populated in the checkout.

## Steps

1. Read the README, the run scripts and the analyzer. Python only, no NN training, and no upstream Docker files.
   Checked that both submodule commits are reachable over HTTPS.
2. Dockerfile on ubuntu:22.04 / Python 3.10 with pinned numpy, scipy, pybullet 3.2.6, dill, google-genai, pandas,
   matplotlib, seaborn, statsmodels and compactletterdisplay. It clones the submodules at the pinned commits and builds
   FastDownward (`build.py release`, about 2 min).
3. First run: `ModuleNotFoundError: No module named 'motion_planners'`. pybullet-planning has its own submodule
   `motion` (caelan/motion-planners), so I added `submodule update --init --recursive`.
4. Compiling PR2 IKFast (`pybullet_tools/ikfast/pr2/setup.py`) failed with `ikfast.h:41:10: fatal error:
   python2.7/Python.h: No such file or directory`. I added a shim header `/opt/pyshim/python2.7/Python.h` containing
   `#include <Python.h>` and built with `CFLAGS=-I/opt/pyshim`. Without IKFast the code silently falls back to PyBullet IK.
   After this, `Using ikfast for inverse kinematics` is printed.
5. Adaptive on packed k=3 solved in 9.6 s (12-action plan). I then wrote `docker/run_demo.sh` (7 baseline problems,
   with results-dir names that match the paper sweep) and `docker/analyze.py`, which calls the authors'
   `success_df_from_dir` and `success_rate_cld_barchart` and compares each run with the shipped run of the same name
   and seed.
6. The full demo ran in 1 min 49 s and printed PASS.

## Result

```
[demo] planning: python -m examples.pybullet.tamp.run -problem packed -n 3 -a adaptive -t 300 -seed 0
[demo]   Summary: {complexity: 3, cost: 56.091, ... run_time: 10.811 ... solved: True, timeout: False}
[demo] planning: python -m examples.pybullet.tamp.run -problem packed -n 3 -a sesame -t 300 -seed 0
[demo]   Summary: {complexity: inf, cost: 50.808, ... run_time: 11.847 ... solved: True, timeout: False}
[demo] planning: python -m examples.pybullet.tamp.run -problem packed -n 5 -a adaptive -t 300 -seed 0
[demo]   Summary: {complexity: 3, cost: 57.910, ... run_time: 27.647 ... solved: True, timeout: False}
[demo] planning: python -m examples.pybullet.tamp.run -problem blocked -n 1 -a adaptive -t 300 -seed 0
[demo]   Summary: {complexity: 3, cost: 60.861, ... run_time: 2.532 ... solved: True, timeout: False}
[demo] planning: python -m examples.pybullet.tamp.run -problem blocked -n 1 -a sesame -t 300 -seed 0
[demo]   Summary: {complexity: inf, cost: 56.394, ... run_time: 1.549 ... solved: True, timeout: False}
[demo] planning: python -m examples.pybullet.turtlebot_rovers.run -n 2 -a adaptive -t 300 -seed 0
[demo]   Summary: {complexity: 2, cost: 0.000, ... run_time: 7.822 ... solved: True, timeout: False}
[demo] planning: python -m examples.pybullet.turtlebot_rovers.run -n 4 -a adaptive -t 300 -seed 0
[demo]   Summary: {complexity: 5, cost: 0.000, ... run_time: 17.010 ... solved: True, timeout: False}

[analysis] shipped runs with store.pkl: 4872; seeds used: 50
[analysis] success rate per planner configuration (rows) and problem (columns):
                                  Blocked  Packed k=3  Packed k=4  Packed k=5  Rovers k=2  Rovers k=3  Rovers k=4
Adaptive / Direct / Integrated       0.26        0.24        0.20        0.00        0.00        0.00        0.00
Adaptive / Direct / PDDL             0.62        1.00        1.00        1.00        0.06        0.06        0.00
Adaptive / Direct / PDDL+Poses       0.50        1.00        0.96        0.78        0.00        0.00        0.00
Adaptive / Direct / Poses            1.00        1.00        0.92        0.68        0.12        0.04        0.02
Adaptive / No LLM                    1.00        1.00        1.00        1.00        1.00        1.00        1.00
Adaptive / Thinking / Integrated     0.06        0.70        0.68        0.28        0.00        0.00        0.00
Adaptive / Thinking / PDDL           0.40        0.96        1.00        0.98        0.08        0.00        0.00
Adaptive / Thinking / PDDL+Poses     0.54        0.30        0.00        0.00        0.00        0.00        0.00
Adaptive / Thinking / Poses          1.00        0.96        0.44        0.04        0.06        0.00        0.00
Bilevel / Direct / Integrated        0.94        0.46        0.46        0.42        0.00        0.00        0.00
Bilevel / Direct / PDDL              0.90        1.00        0.94        0.96        0.00        0.00        0.00
Bilevel / Direct / PDDL+Poses        0.84        1.00        0.82        0.56        0.00        0.00        0.00
Bilevel / Direct / Poses             0.86        1.00        0.78        0.52        0.00        0.00        0.00
Bilevel / No LLM                     0.90        1.00        1.00        1.00        0.00        0.00        0.00
Bilevel / Thinking / Integrated      0.56        0.72        0.76        0.40        0.00        0.00        0.00
Bilevel / Thinking / PDDL            0.54        0.98        0.98        0.82        0.00        0.00        0.00
Bilevel / Thinking / PDDL+Poses      0.54        0.40        0.00        0.00        0.00        0.00        0.00
Bilevel / Thinking / Poses           0.92        0.90        0.34        0.04        0.00        0.00        0.00
[compare] adaptiveexamples.pybullet.tamp.run -problem packed -n 5_0
    ours   : solved=True run_time=27.66549253463745 cost=57.90965361009946 plan_len=20
    shipped: solved=True run_time=75.916757106781 cost=69.18504753352939
[compare] sesameexamples.pybullet.tamp.run -problem blocked -n 1_0
    ours   : solved=True run_time=1.560908555984497 cost=56.39354536853287 plan_len=4
    shipped: solved=True run_time=2.241621971130371 cost=72.23023439303726
[demo] RESULT: PASS
```

This table is the data behind the paper's success-rate figures, recomputed by the authors' own analyzer (I did not check it against the paper PDF). Two of the 4,874 shipped run directories have no `store.pkl` and count as failures. Non-LLM Adaptive solves every problem, and
LLM variants degrade as problem size grows; the thinking PDDL+Poses and Integrated variants are worst. All rovers
variants are near 0 except the non-LLM Adaptive planner. The "Bilevel" rows on Rovers are 0 only because the sweep
skips sesame on rovers (filled with 0 by `success_df_from_dir`); the authors' plotting code drops them.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/jorge-a-mendez__llm-pddlstream.git
cd jorge-a-mendez__llm-pddlstream
docker build --progress=plain -t osrr/jorge-a-mendez__llm-pddlstream:demo .
mkdir -p out
docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -v $PWD/out:/out osrr/jorge-a-mendez__llm-pddlstream:demo
# out/success_rate_*.pdf, out/success_rates_shipped.csv, out/runs/<run>/store.pkl and logs
# only the analysis of the shipped results:
docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -e DEMO_SKIP_PLAN=1 -v $PWD/out:/out osrr/jorge-a-mendez__llm-pddlstream:demo
# an LLM variant (needs your own Gemini key; not tested here):
docker run --rm -e GEMINI_API_KEY=<key> osrr/jorge-a-mendez__llm-pddlstream:demo \
  python3 -m examples.pybullet.tamp.run -problem packed -n 3 -t 300 -a adaptive -pddl_llm -thinking_llm -seed 0 -r /tmp/r
```

## Limitations / notes

- The LLM components (the paper's contribution) were not executed: they need a Gemini 2.5 Flash API key. Only the
  shipped LLM results were re-analysed. The shipped `chats/` dialogs are not copied into the image.
- Runs are not bit-reproducible with a fixed `-seed`: two seed-0 runs of Adaptive packed k=3 gave costs 42.2 and 56.1,
  versus 34.3 shipped. Solve status and runtime order of magnitude match the shipped runs.
- Only one seed per baseline problem was run (7 of 350 baseline runs), so success rates over 50 seeds were not
  recomputed from new runs.
- Figure titles show the raw LaTeX `\makecell{...}` because the analyzer expects LaTeX post-processing; this is cosmetic.
- The image includes the 0.9 GB `results/` directory (3.2 GB total). CPU only; there is no GPU path.
