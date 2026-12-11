# LLM-PDDLStream (IROS 2026, "A Systematic Study of Large Language Models for Task and
# Motion Planning With PDDLStream") -- headless replication image.
#
# Build (from the repository root):
#   docker build --progress=plain -t osrr/jorge-a-mendez__llm-pddlstream:demo .
# Run the default demo (CPU only, no API key needed):
#   docker run --rm --name osrr_llmpddl -e NVIDIA_VISIBLE_DEVICES=void \
#       osrr/jorge-a-mendez__llm-pddlstream:demo
#   -> runs 7 non-LLM baseline planning problems with the paper's settings (Adaptive and
#      Bilevel/SESAME on PR2 packed k=3 and blocked; Adaptive on packed k=5 and Turtlebot
#      rovers k=2, k=4; ~1-3 min), then re-analyses
#      the shipped results/ (success rates per problem/planner, Fig. success-rate PDFs).
#      Prints "[demo] RESULT: PASS|FAIL".
#   Env vars: DEMO_SEED [0]  DEMO_MAX_TIME [300]  DEMO_SKIP_PLAN [0] (1 = only analyse shipped results)
#   Copy figures out: -v $PWD/out:/out  (PDFs + CSV are written to /out)
# Single run, e.g.:
#   docker run --rm -e NVIDIA_VISIBLE_DEVICES=void osrr/jorge-a-mendez__llm-pddlstream:demo \
#       python -m examples.pybullet.tamp.run -problem packed -n 3 -t 300 -a adaptive -seed 0 -r /tmp/r
# LLM variants (-pddl_llm, -pose_sampler_llm, -integrated_llm, -thinking_llm) call
# Gemini 2.5 Flash and need -e GEMINI_API_KEY=<key>; they are not run by the demo.
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 MPLBACKEND=Agg
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake git ca-certificates python3 python3-pip python3-dev \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir \
        numpy==1.26.4 scipy==1.11.4 pybullet==3.2.6 dill==0.3.8 google-genai==1.20.0 \
        pandas==2.2.2 matplotlib==3.8.4 seaborn==0.13.2 statsmodels==0.14.2 \
        compactletterdisplay==0.11

WORKDIR /llm-pddlstream
# PR2 IKFast: ikfast.h includes "python2.7/Python.h"; a shim header redirects it to python3.10.
# Submodules are declared with git@ (SSH) URLs; fetch the pinned commits over HTTPS.
RUN git clone https://github.com/jorge-a-mendez/downward.git downward \
    && git -C downward checkout 16dd918eda3d80e223fd1bc08861c8ff9fc1b508 \
    && git clone https://github.com/jorge-a-mendez/pybullet-planning.git examples/pybullet/utils \
    && git -C examples/pybullet/utils checkout 9dede65a325d4f097a13342eb38189a5fa121c5f \
    && git -C examples/pybullet/utils submodule update --init --recursive \
    && mkdir -p /opt/pyshim/python2.7 && echo '#include <Python.h>' > /opt/pyshim/python2.7/Python.h \
    && (cd examples/pybullet/utils/pybullet_tools/ikfast/pr2 && CFLAGS="-I/opt/pyshim" python3 setup.py) \
    && cd downward && python3 build.py release -j8 \
    && rm -rf .git ../examples/pybullet/utils/.git ../examples/pybullet/utils/motion/.git

COPY . /llm-pddlstream
RUN chmod +x docker/*.sh
CMD ["/llm-pddlstream/docker/run_demo.sh"]
