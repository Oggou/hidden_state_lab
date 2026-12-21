# Hidden State Lab

Two simulated chambers can produce the same observations up to the moment a delayed collision returns. What could an observer have inferred before the trajectories diverged? What additional measurement would resolve the ambiguity?

The simulator keeps the physical parameters on the examiner side. Predictors receive observation sequences. Some experiments give an agent a limited number of contacts it can spend to distinguish competing explanations.

## Build the simulator on Linux

Use CMake 3.22 or newer, a C++17 compiler, a local Box2D 3.2 source tree, and Python with NumPy and PyTorch. Set `BOX2D_SOURCE_DIR` to the directory containing Box2D's top-level `CMakeLists.txt`.

```sh
python -m pip install -r requirements.txt
cmake -S . -B build -DBOX2D_SOURCE_DIR="$BOX2D_SOURCE_DIR"
cmake --build build -j 2
python verify.py
```

[worlds.py](worlds.py) loads `build/libchambers.so`. Run the checks from the repository root. A successful run verifies deterministic replay, equal observation prefixes, rank-based forecasts, abstention and recurrence.

## Three ways into the experiment

**Start with a matched pair.** [chambers.cpp](chambers.cpp) implements the physics. [verify.py](verify.py) checks that both members agree before the distinguishing event. A predictor that separates them earlier would warrant a leakage check.

**Choose a measurement.** [active.py](active.py) maintains candidate explanations and selects contacts under a budget. [rail_analysis.py](rail_analysis.py) includes a useful negative control. When pre-contact information is removed, the reference check expects 64 abstentions.

**Separate training from examination.** [blind_exam.py](blind_exam.py) runs a predictor through a restricted observation protocol. [blind_score.py](blind_score.py) scores its forecasts. These experiments produce additional run files. The default verification command needs no saved checkpoints.
