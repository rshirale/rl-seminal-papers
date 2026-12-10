[![Reinforcement Learning, The Foundational Ideas — Manning MEAP](docs/assets/meap-cover-16x9.jpg)](https://hubs.la/Q04Hq23m0)

> Official companion code for [*Reinforcement Learning, The Foundational Ideas* (Manning Publications)](https://hubs.la/Q04Hq23m0) — Chapters 1–5 live on MEAP now (**50% off sitewide Dec 9–23**).

# Reinforcement Learning: The Foundational Ideas
**Author: Rahul Vasant Shirale**

This is the official companion repository for the book **Reinforcement Learning: The Foundational Ideas** (Manning Publications). Chapters 1–9 are currently implemented, providing a functional bridge between academic research and production-ready Python code. Additional algorithms and applications are planned as the book progresses.

## 🌐 Companion Website

Explore the interactive companion site, browser-based Q-Learning playground,
paper-to-code examples, roadmap, theme controls, and available Colab notebooks:

https://rshirale.github.io/rl-seminal-papers/

The site’s privacy notice is available at [docs/privacy.html](docs/privacy.html).

## 🚀 The Mission: "Papers-to-Code"
Academic papers are the blueprints of the AI revolution, but they are often written in a dialect of "Greek-symbol math" that can feel inaccessible to practitioners. This repository treats each implemented paper as a **technical specification**, translating its mathematics into modular Python so you don't just use these algorithms—you know them.

## ⚡ Quick Start
This repository includes a **Makefile** to simplify environment setup and running experiments.

### Prerequisites

- Python **3.10–3.13** is recommended.
- A virtual environment is strongly recommended.
- Chapters 3–9 require PyTorch. PyTorch availability depends on your operating system, CPU architecture, and Python version.
- Chapter 7 additionally needs `transformers` and `peft`, plus about a gigabyte of model weights on first run. Two of its three targets need neither.
- Chapter 8 needs nothing beyond PyTorch: no dataset, no downloaded weights. Three of its five targets finish in under a minute.
- Chapter 9 also needs Minari and Gymnasium Robotics (`make install-offline`), plus a one-time dataset download of about 530 MB.

Create and activate a virtual environment before installing dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate          # macOS/Linux
# .venv\Scripts\activate            # Windows PowerShell
python -m pip install --upgrade pip
```

### 1. Setup
Choose your installation depth based on which part of the book you are reading:

**Option A: Foundations (Chapters 1 & 2)**
Lightweight setup. Installs NumPy, Matplotlib, Pandas, Gymnasium, and Jupyter.
```bash
make install
```

**Option B: Deep RL (Chapters 3–6 and 8)**
Installs PyTorch, classic-control environments, OpenCV, and the foundation dependencies.
```bash
make install-full
```

**Option C: Reasoning models (Chapter 7)**
Installs the language-model stack — PyTorch, `transformers` and `peft`.
```bash
make install-llm
```

Chapter 7's reward function and its group-size analysis run without any of this,
on a bare interpreter. Only the trainer and the notebook need it.

Option B already installs the Atari packages (`gymnasium[atari]`, `ale-py` and
OpenCV), so the Chapter 3 Atari run needs nothing more. `make install-atari`
installs just those packages, for a setup that gets PyTorch some other way:

```bash
make install-atari
```

Atari installation may require platform-specific tools such as SDL2 and a C++
toolchain. The CartPole and Pendulum chapters do not use Atari.

If anything fails to install or a chapter script will not start, run:

```bash
make doctor
```

It reports which interpreter is actually active, your platform and CPU
architecture, the status of every dependency, and any known-bad combination
(for example: Intel macOS has no PyTorch wheels past 2.2.x, so it is capped at
Python 3.12). Most "it doesn't run for me" reports come down to the wrong
virtual environment being active, which the first two lines of output make
obvious.

Every target takes a `PYTHON` override, so you can install into or run from a
specific interpreter without activating it first:

```bash
make install-full PYTHON=/path/to/.venv/bin/python
```

If PyTorch still reports `No matching distribution found`, the active Python
version or platform has no compatible wheel, or pip is using a mirror that does
not provide PyTorch. Use the
[official PyTorch installation selector](https://pytorch.org/get-started/locally/)
for a platform-specific install command, then run `make install-full` again.

**Option D: Offline RL (Chapter 9)**
Adds Minari, which hosts the offline datasets, and Gymnasium Robotics, which
provides the PointMaze environment, on top of Option B (it runs
`make install-full` first). The PointMaze dataset downloads on first use and is
cached under `~/.minari/datasets`.
```bash
make install-offline
```
`requirements-offline.txt` caps MuJoCo at 3.10.0 on Intel macOS, the last
release with wheels for that platform.

**Option E: Tests**
Install pytest and run the automated checks:
```bash
make install-test
make test        # fast suite
make test-all    # also executes the chapter notebooks top to bottom
```

### 2. Run Experiments
You can run specific chapter experiments directly from the root:
```bash
# Chapter 1: Agent-Environment Loop
make run-ch1

# Chapter 2: Grid World TD(0) value estimation
make run-ch2-gridworld

# Chapter 2: Cliff Walking Benchmark (Q-Learning vs SARSA)
make run-ch2-cliff

# Chapter 3: DQN on CartPole-v1 (~3 min on CPU)
make run-ch3-cartpole

# Chapter 3: DQN on Atari Pong (hours on CPU)
make run-ch3-atari

# Chapter 3: the paper's replay / target-network ablation, on CartPole
#   Four variants across several seeds -- about 20 min on a CPU.
make run-ch3-ablation

# Chapter 4: DDPG on Pendulum-v1 (~3 min on CPU)
make run-ch4-pendulum

# Chapter 4: DDPG component ablation (target networks; chapter figure 4.10)
#   Nine 200-episode runs -- about 92 min on an 8-core CPU.
make run-ch4-ablation

# Chapter 5: PPO on Pendulum-v1 (~4 min on CPU)
make run-ch5-pendulum

# Chapter 5: the clipped objective ablation (chapter figure 5.9)
make run-ch5-ablation

# Chapter 5: what the seed alone is worth, before trusting any comparison
make run-ch5-seeding

# Chapter 6: SAC on Pendulum-v1 (~10 min on CPU)
make run-ch6-pendulum

# Chapter 6: what the entropy bonus is worth (the chapter's exercise 1)
make run-ch6-ablation

# Chapter 6: SAC's seed-to-seed spread, the threshold its tables are read against
make run-ch6-seeding

# Chapter 7: what the rule-based reward pays for (instant, no install needed)
make run-ch7-reward

# Chapter 7: how often a group carries no gradient (the chapter's exercise 3)
make run-ch7-group-size

# Chapter 7: GRPO on strict JSON schema adherence, no critic and no
#   demonstrations. Needs `make install-llm`; about 36 min on a CPU.
make run-ch7-train

# Chapter 8: what the published networks cost, measured (instant)
make run-ch8-sizes

# Chapter 8: reprove the small Connect Four boards exactly (~30 s)
make run-ch8-solve

# Chapter 8: the policy network vs the rollout policy, the gap that
#   forced AlphaGo to keep rollouts at all (~15 s, no dataset)
make run-ch8-benchmark

# Chapter 8: train AlphaZero from random weights on 6x6 Connect Four,
#   a board with a proven answer. One-hour budget by default.
make run-ch8-train

# Chapter 8: the same agent, unchanged, on 6x6 Othello -- a proven
#   second-player win, so the root value should go negative. Same budget.
make run-ch8-othello

# Chapter 9: CQL trained offline on PointMaze, with no environment
#   interaction (~40 min on a CPU; needs `make install-offline`)
make run-ch9-cql

# Chapter 9: plain SAC on the same logs, the baseline (~40 min)
make run-ch9-sac

# Chapter 9: FQE from the logs alone, checked against the true returns
make run-ch9-fqe
```

`make help` lists every target, including the longer hyperparameter sweeps.
Any target that draws a figure takes `FIGURE_DIR=dir` to write PNG + SVG.

### 3. Cleanup
```bash
# Remove temporary files and generated plots
make clean
```

## 🗺️ The Roadmap
The repository follows the book’s three parts, from mathematical foundations to recent work on LLMs and robotics.

### Part I: Foundations
| Chapter | Topic | Focus | Interactive |
| :--- | :--- | :--- | :--- |
| **Ch 1** | **Introduction** | Why reinforcement learning, why now: the RL loop and the "code-first" mental model | [🔗 Script](src/part_1_foundations/ch01_intro/agent_loop_test.py) |
| **Ch 2** | **RL Fundamentals** | MDPs, Bellman Equations, and Tabular Methods | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rshirale/rl-seminal-papers/blob/main/src/part_1_foundations/ch02_fundamentals/Chapter2_Fundamentals.ipynb) |

### Part II: Deep Reinforcement Learning (Methods)
| Chapter | Algorithm | Seminal Paper Reference | Interactive |
| :--- | :--- | :--- | :--- |
| **Ch 3** | **DQN** | *Playing Atari with Deep Reinforcement Learning* (2013) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rshirale/rl-seminal-papers/blob/main/src/part_2_methods/ch03_dqn/Chapter3_DQN.ipynb) |
| **Ch 4** | **DDPG** | *Continuous control with deep reinforcement learning* (2015) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rshirale/rl-seminal-papers/blob/main/src/part_2_methods/ch04_ddpg/Chapter4_DDPG.ipynb) |
| **Ch 5** | **PPO** | *Proximal Policy Optimization Algorithms* (2017) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rshirale/rl-seminal-papers/blob/main/src/part_2_methods/ch05_ppo/Chapter5_PPO.ipynb) |
| **Ch 6** | **SAC** | *Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL with a Stochastic Actor* (2018) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rshirale/rl-seminal-papers/blob/main/src/part_2_methods/ch06_sac/Chapter6_SAC.ipynb) |
| **Ch 7** | **GRPO** | *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (2024) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rshirale/rl-seminal-papers/blob/main/src/part_2_methods/ch07_grpo/Chapter7_GRPO.ipynb) |
| **Ch 8** | **AlphaGo / AlphaZero** | *Mastering the game of Go with deep neural networks and tree search* (2016) and *A general reinforcement learning algorithm that masters chess, shogi and Go through self-play* (2018) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rshirale/rl-seminal-papers/blob/main/src/part_2_methods/ch08_alphazero/Chapter8_AlphaZero.ipynb) |

### Part III: Real-World Applications & Modern Paradigms
| Chapter | Application | Key Implementation | Interactive |
| :--- | :--- | :--- | :--- |
| **Ch 9** | **Offline RL** | Training entirely on a static dataset with Conservative Q-Learning (Kumar et al., 2020) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rshirale/rl-seminal-papers/blob/main/src/part_3_applications/ch09_cql/Chapter9_CQL.ipynb) |
| **Ch 10** | **RL in Production** | Contextual bandits and recommenders: LinUCB with offline replay evaluation (Li et al., 2010) | 🚧 Coming Soon |
| **Ch 11** | **Sim-to-Real** | Dynamics randomization for robust transfer to hardware (Peng et al., 2018) | 🚧 Coming Soon |
| **Ch 12** | **Decision Transformers** | RL as sequence modeling: actions predicted from returns-to-go (Chen et al., 2021) | 🚧 Coming Soon |
| **Ch 13** | **RLHF** | A reward model from pairwise human comparisons, optimized with PPO (Christiano et al., 2017; InstructGPT) | 🚧 Coming Soon |
| **Ch 14** | **Agentic RL** | Multi-turn tool use: credit assignment across turns and reward hacking | 🚧 Coming Soon |
| **Ch 15** | **Conclusion** | Building Your Own Seminal Experiments | 🚧 Coming Soon |

## 🌟 The Mathematical North Star: From Paper to Code
What makes this repository unique is the direct, line-by-line mapping from academic math to Python. We don't just implement the "vibe" of a paper—we implement the **math**.

### **Example: The TD(0) Value Update**
📄 **Seminal Paper**: *Sutton (1988)*
> $$V(S_t) \leftarrow V(S_t) + \alpha [R_{t+1} + \gamma V(S_{t+1}) - V(S_t)]$$

💻 **The Implementation** (`ch02_fundamentals/algorithms.py`):
```python
# Bellman expectation update
td_target = reward + gamma * V[next_state]
V[state] += alpha * (td_target - V[state])
```

---

## 🛠️ Practitioner's Stack
To run these experiments, you should be comfortable with:
* **Python**: Intermediate level (Object-oriented programming and modular code).
* **PyTorch**: Basic/Intermediate experience defining neural networks and training loops.
* **Gymnasium**: Standard interface for RL environments.
* **NumPy**: Array-based manipulation for data processing.

## 🎯 Key Takeaways
Upon finishing this book and exploring this code, you will be equipped to:
* **Translate Research to Code**: Convert mathematical objectives from papers into functional Python.
* **Master Core Engines**: Write foundational Deep RL algorithms (DQN, DDPG, PPO, SAC, and GRPO) from scratch.
* **Search with a Network**: Build AlphaZero end to end — PUCT search evaluated by a residual tower, trained from random weights by self-play — and check it against a game whose value is a matter of published record.
* **Build Reasoning Pipelines**: Train a base language model with GRPO against a rule-based reward — the algorithm behind DeepSeek-R1, with no critic and no demonstrations.
* **Navigate Sim-to-Real**: Train policies under dynamics randomization so they survive transfer from simulator to hardware.

## 🧪 Verification

The automated tests cover the Chapter 2 environments, algorithms and notebook,
the Chapter 3 DQN modules and notebook, the Chapter 4 DDPG modules and
notebook, the Chapter 5 PPO modules and notebook, the Chapter 6 SAC modules
and notebook, the Chapter 7 GRPO modules and notebook, the Chapter 8
AlphaGo/AlphaZero modules and notebook, and the Chapter 9 CQL modules and
notebook. A separate suite
checks the chapter READMEs themselves — every
module listed, every `make` target documented, every class attributed to the
file that defines it. The PyTorch chapters' tests are skipped when PyTorch is
not installed, allowing the foundation tests to run with the lightweight
setup:

```bash
make test        # fast suite
make test-all    # also executes the chapter notebooks top to bottom
```

Both commands also run on GitHub for every push and pull request
(`.github/workflows/tests.yml`), across Python 3.10, 3.12 and 3.13 — the whole
range advertised above. The workflow runs
the full suite, notebooks included, because the notebook-execution tests are
marked slow and are exactly the ones a reader hits first.

Chapter 7's suite is split by dependency rather than skipped wholesale: its
reward function and dataset import nothing outside the standard library and are
tested on the lightweight setup, its objective is skipped without PyTorch, and
its notebook-execution test skips itself unless the model weights are already
cached — so `make test-all` never triggers a gigabyte of downloads.

Every notebook suite executes its chapter's notebook cell by cell, which is
how a broken paste in a notebook gets caught before a reader hits it. Chapter 2
had no such suite until one was added, and shipped a `KeyError` in its first
experiment for exactly as long.

Chapter 8 takes that a step further and removes the duplication instead of
testing around it: its notebook's code cells *are* its modules, with only their
relative imports and `__main__` guards stripped, and the parity test is a character-for-character
comparison rather than a numerical one.

Chapter 9's notebook is built the same way: its code cells are chapter 6's actor
and critic, the four printed listings, and the two experiment scripts, with one
fixed transformation for the scripts (package imports, `CODE_DIR` and the
`__main__` guard removed) that the test defines and checks. Its
notebook-execution test runs the cells the way a Jupyter kernel does, as
`__main__` with the kernel's own command line, and skips itself unless Minari,
Gymnasium Robotics and the PointMaze dataset are already installed. The GitHub
workflow installs none of them, so there the parity checks run and the
execution test skips.
