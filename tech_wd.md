# Technical Deep Dive (Working Draft)

This document is a very detailed explanation of what is implemented in this repository, how the pieces fit together, and the math behind the main algorithms (AlphaZero-style policy iteration with neural networks + MCTS).

It is written to be read alongside the code, primarily `fullpipe.py`, plus the experiment tooling (`generate_scenarios.py`, `run_scenarios.py`, `tournament.py`).

---

## Rendering notes (so math/diagrams are not "broken")

- Math uses GitHub-style delimiters: `$...$` (inline) and `$$...$$` (display).
- Diagrams use Mermaid fenced blocks: <code>```mermaid</code>.
- If your Markdown viewer does not support one of these, the raw LaTeX/diagrams will still show as text, but for best results use a GitHub-compatible renderer or enable a KaTeX/MathJax + Mermaid plugin in your editor.

---

## Table of contents

- 0) Big-picture: what this repo does
- 1) Repository layout (conceptual)
- 2) The AlphaZero objective: what the network learns
- 3) Policy iteration view: why MCTS is policy improvement
- 4) Othello (Reversi) modeling notes
- 5) Neural networks: what the policy/value heads output
- 6) MCTS in this repo: what it really does
- 7) Worked example: one small MCTS root with numbers
- 8) Dirichlet noise: exploration at the root
- 9) Temperature: turning visits into an action sample
- 10) Self-play memory: what exactly is stored
- 11) Training pipeline: from replay buffer to gradient steps
- 12) Why there are multiple MCTS implementations
- 13) Putting it all together: end-to-end iteration pseudocode
- 14) Scenario system: sweeping architectures and search budgets
- 15) Tournament evaluation: measuring strength
- 16) Common confusions (answered precisely)
- 17) Practical knobs and what they do (intuition)
- 18) Suggested extensions (if you want to push further)
- 19) Quick mapping: where to look in code
- 20) Closing note
- Appendix A: worked Othello flip example (fully explicit)
- Appendix B: one full policy iteration step in equations
- Appendix C: one MCTS simulation (selection -> expand -> backup)
- Appendix D: how the Numba MCTS backend represents a tree (conceptual + arrays)
- Appendix E: arena evaluation + early stopping (what it means)
- Appendix F: tournament Elo math (worked)
- Appendix G: training backends ("dataloader" vs "tensor") and why they exist
- Appendix H: what exactly `F.cross_entropy` is doing with soft targets
- Appendix I: interpreting the self-play statistics that get logged

---

## 0) Big-picture: what this repo does

At a high level, the repo implements an AlphaZero-like loop:

1. **Self-play**: generate games using **MCTS guided by a neural network**.
2. **Training**: train the neural network on the self-play data (policy targets from MCTS visit counts, value targets from game outcomes).
3. **(Optional) Arena**: periodically compare the current network to a stored "best" network.
4. Repeat for many iterations.

This is a form of **approximate policy iteration**:

- MCTS provides a *policy improvement operator* that turns a "raw" policy/value function into a stronger policy.
- Supervised learning distills that stronger policy back into a network.

```mermaid
flowchart TD
  subgraph Iteration["One training iteration"]
    SP["Self-play games\n(MCTS-guided)"] --> RB["Replay buffer\n(state, pi, z)"]
    RB --> TR["Train NN\n(policy + value)"]
    TR --> CK["Save checkpoints/logs"]
    TR --> SP
    TR --> AR["Arena evaluation\n(optional)"]
  end
```

---

## 1) Repository layout (conceptual)

You can treat the repository as three layers:

### A) Core algorithm + game logic (in `fullpipe.py`)

- Game implementation (notably Othello) including:
  - state representation
  - move generation
  - terminal detection and outcome/value
  - encoding states for the neural network
- Neural networks:
  - a ResNet-like model
  - a Transformer-like model
- MCTS:
  - single-game Python-node MCTS (`class MCTS`)
  - parallel MCTS variants
  - an Othello-specific Numba accelerated parallel MCTS backend
- Training:
  - replay buffer
  - training epochs / batches
  - checkpointing and logging

### B) Experiment automation

- `generate_scenarios.py`: generates `scenarios.csv` (grid sweep of architectures and search budgets).
- `run_scenarios.py`: runs each scenario in its own `outputs/<scenario_id>/` folder.

### C) Analysis / evaluation tooling

- `tournament.py`: evaluates trained models against each other using a tournament and Elo-style rating.
- `analyze_scenarios.py`: summarizes scenario outputs (varies by repo version).

```mermaid
flowchart LR
  GS["generate_scenarios.py"] --> CSV["scenarios.csv"]
  CSV --> RS["run_scenarios.py"]
  RS --> FP["fullpipe.py\n(training)"]
  FP --> OUT["outputs/<scenario_id>/\n(checkpoints, logs)"]
  OUT --> T["tournament.py\n(Elo evaluation)"]
  OUT --> A["analyze_scenarios.py\n(summaries/plots)"]
```

---

## 2) The AlphaZero objective: what the network learns

The network is trained to approximate two functions:

1. **Policy**: a distribution over actions

   $$
   p_\theta(a \mid s) \in \Delta^{|\mathcal{A}|}
   $$

2. **Value**: expected outcome from a state

   $$
   v_\theta(s) \approx \mathbb{E}[z \mid s]
   $$

   where $z \in [-1, 1]$ is the final game result from the current player's perspective (e.g., win $+1$, loss $-1$, draw $0$).

But in AlphaZero, we do not train the policy head to copy its *own* policy. Instead we train it to match an **improved policy** computed by MCTS:

- MCTS produces $\pi(\cdot \mid s)$, typically derived from visit counts at the root:

  $$
  \pi(a \mid s) = \frac{N(s,a)}{\sum_b N(s,b)}
  $$

### Loss used here (as implemented)

In `fullpipe.py`, training uses:

- policy loss: cross-entropy between network logits and **soft** targets $\pi$
- value loss: mean squared error between predicted value and target outcome $z$

Conceptually:

$$
\mathcal{L}(\theta)
= -\sum_a \pi(a\mid s)\,\log p_\theta(a\mid s)
  + \left(z - v_\theta(s)\right)^2
$$

There may also be implicit regularization from optimizer weight decay (depending on optimizer settings).

---

## 3) Policy iteration view: why MCTS is policy improvement

Classical policy iteration alternates:

- **Policy evaluation**: estimate $V^\pi$ or $Q^\pi$
- **Policy improvement**: set $\pi' = \text{Greedy}(Q^\pi)$

In AlphaZero-style RL:

- The network supplies an approximate evaluation:
  - priors $p_\theta(a\mid s)$
  - values $v_\theta(s)$
- MCTS uses those to approximate a better action distribution $\pi(\cdot\mid s)$.

So the loop becomes:

1. **Search**: $\pi(\cdot\mid s) \approx \text{Search}(p_\theta, v_\theta)$
2. **Distill**: train $p_\theta$ to match $\pi$, and $v_\theta$ to match outcomes.

You can interpret this as a learned policy/value being repeatedly improved by a planning operator and distilled back into a compact function approximator.

```mermaid
flowchart TD
  NN["Neural net\n(p_theta, v_theta)"] --> MCTS["MCTS policy improvement\n(pi = visit distribution)"]
  MCTS --> DATA["Dataset\n(x(s), pi, z)"]
  DATA --> TRAIN["Supervised training\nCE(pi, p_theta) + MSE(z, v_theta)"]
  TRAIN --> NN
```

---

## 4) Othello (Reversi) modeling notes

Othello is represented as an $8 \times 8$ board with entries:

- $+1$: current player discs
- $-1$: opponent discs
- $0$: empty

Actions correspond to placing a disc on a square, plus a "pass" action when no legal moves exist.

### Action indexing (including pass)

Most implementations map a board coordinate $(r,c)$ to a single action index:

$$
a = 8r + c,\quad r,c \in \{0,\dots,7\}
$$

and reserve the final index as "pass":

$$
a_{\text{pass}} = 8\cdot 8 = 64
$$

So the action space is size $65$.

That is exactly the structure implied by the fast-path valid-move function in `fullpipe.py`:

- it allocates a vector `valid` of length `pass_action + 1`
- sets `valid[pass_action] = 1` only if no board placements are legal

```mermaid
flowchart LR
  RC["(row, col)"] --> A["action = row*8 + col"]
  A --> V["policy[action]\nvisit count / prob"]
  P["pass action = 64"] --> V
```

### State perspective trick

A common AlphaZero optimization is to always represent the state from the perspective of "the player to move".

If the raw board uses $+1$ for player 1 and $-1$ for player 2, you can convert to a *neutral* representation:

$$
s_{\text{neutral}} = \text{change\_perspective}(s, \text{player})
$$

Then the network and MCTS can assume the current player is always "+1".

The code uses this idea extensively:

- self-play stores `neutral_state`
- child expansion flips perspective (multiplying by -1) after applying a move

### Valid move generation and Numba acceleration

`fullpipe.py` includes Numba-jitted routines for Othello:

- computing valid moves
- applying moves and flipping discs
- terminal detection / outcome
- encoding states into network input tensors

This is used both for faster gameplay and for the **Numba MCTS backend** (array-based tree search).

### (Very) explicit legality rule for one direction

In Othello, a move is legal if placing a disc flips at least one opponent disc. A flip in a direction occurs if:

1. the adjacent cell in that direction contains an opponent disc, and
2. moving further in the same direction eventually hits one of your own discs with only opponent discs in between.

For a direction vector $(\Delta r, \Delta c)$, define the ray:

$$
(r_k, c_k) = (r + k\Delta r, c + k\Delta c),\quad k=1,2,\dots
$$

Let board contents be $B[r,c] \in \{-1,0,1\}$ where $+1$ is current player (in the neutral representation).

Then a direction flip exists if:

- there exists $m\ge 2$ such that:
  - $B[r_1,c_1] = -1$ (first step is opponent),
  - $B[r_k,c_k] = -1$ for $k=1,\dots,m-1$,
  - $B[r_m,c_m] = +1$ (eventually hits your disc),
  - all $(r_k,c_k)$ are on-board.

The Numba code implements this with a while-loop that scans through $-1$ discs until it reaches something else, then checks if it ended on $+1$.

---

## 5) Neural networks: what the policy/value heads output

While architecture details vary (ResNet vs Transformer), the overall interface is:

- input: encoded state tensor (for Othello often `3x8x8` planes)
- output:
  - **policy logits**: vector of length `action_size`
  - **value**: scalar in $[-1,1]$ (often via `tanh`)

### Softmax for policy

The network outputs logits $\ell_a$. The policy distribution is:

$$
p_\theta(a\mid s) = \frac{e^{\ell_a}}{\sum_b e^{\ell_b}}
$$

### Value head

The value head predicts $v_\theta(s)$, a real number intended to approximate expected outcome.

### ResNet path (high-level)

```mermaid
flowchart LR
  X["x: (B,3,H,W)"] --> Conv["Conv/BN/ReLU blocks\n(ResNet)"]
  Conv --> PH["Policy head\n-> logits (B, action_size)"]
  Conv --> VH["Value head\n-> tanh -> (B,1)"]
```

### Transformer path (as implemented)

The transformer network treats each board cell as a token:

- tokens = `row_count * column_count` (64 for Othello)
- each token has 3 input features (from the 3 planes)

```mermaid
flowchart LR
  X["x: (B,3,H,W)"] --> V["view -> (B,3,H*W)"]
  V --> P["permute -> (B, tokens, 3)"]
  P --> E["Linear 3 -> d_model\n(token embed)"]
  E --> Enc["TransformerEncoder\n(num_layers, num_heads)"]
  Enc --> Pol["Flatten tokens\nLinear -> (B, action_size)"]
  Enc --> Pool["mean over tokens\n-> (B, d_model)"]
  Pool --> Val["MLP + tanh\n-> (B,1)"]
```

---

## 6) MCTS in this repo: what it really does

### 6.1 The purpose of MCTS here

MCTS is not "only computing value." It produces:

1. **An improved policy target** at the root: $\pi(a\mid s)$ from visit counts.
2. **A better action selection** for self-play than sampling directly from the network.

During self-play, MCTS is called *at every move* to decide the next action distribution.

```mermaid
sequenceDiagram
  participant SP as Self-play loop
  participant M as MCTS
  participant NN as Neural net
  participant G as Game rules
  SP->>M: search(neutral_state)
  M->>NN: eval(state)\n(policy logits, value)
  NN-->>M: priors P, value v
  M->>G: simulate moves\n(select/expand/backprop)
  M-->>SP: pi = root visit distribution
  SP->>G: sample action from Temperature(pi)\nstep(state, action)
```

### 6.2 The key statistics

For each state node $s$ and action $a$, MCTS maintains (conceptually):

- $N(s,a)$: visit count
- $W(s,a)$: total value accumulated
- $Q(s,a) = \frac{W(s,a)}{N(s,a)}$: mean value
- $P(s,a)$: prior probability from the network (after masking illegal moves)

### 6.3 Selection rule: PUCT / UCB with neural priors

AlphaZero uses a selection rule of the form:

$$
a^* = \arg\max_a \left(Q(s,a) + U(s,a)\right)
$$

with exploration bonus:

$$
U(s,a) = c_{\text{puct}} \, P(s,a)\, \frac{\sqrt{\sum_b N(s,b)}}{1 + N(s,a)}
$$

In the Python-node implementation (`class Node` in `fullpipe.py`), the selection computes something equivalent.

**Important implementation detail:** the code maps the value from $[-1,1]$ into $[0,1]$ and then flips it via:

$$
q = 1 - \frac{\bar{v}+1}{2}
$$

This effectively changes which direction is treated as "better" inside the UCB score. The sign flipping is intertwined with the repo's perspective conventions (the code alternates player perspective and also flips values when backing up).

### 6.4 Expansion rule

When a leaf node is reached:

1. if terminal: compute terminal value $z$
2. else:
   - evaluate the network to get $(P, v)$
   - mask invalid moves and renormalize:

     $$
     P'(a) = \frac{P(a)\cdot \mathbb{1}[a\ \text{valid}]}{\sum_b P(b)\cdot \mathbb{1}[b\ \text{valid}]}
     $$

   - create child nodes for actions with non-zero probability

### 6.5 Backup (backpropagation)

The leaf value is backed up along the path:

- increment visits
- add value to value sums
- flip perspective at each parent (since the player switches at each ply)

If $v$ is the value from the current player's perspective at a node, then the parent's perspective value is often $-v$ in two-player zero-sum games:

$$
v_{\text{parent}} = -v_{\text{child}}
$$

The code uses `game.get_opponent_value(...)` for this.

### 6.6 Root policy target from visits

After `num_searches` simulations from the root:

1. compute visit counts $N(s,a)$ for root edges
2. normalize into a policy target:

   $$
   \pi(a\mid s) = \frac{N(s,a)}{\sum_b N(s,b)}
   $$

This $\pi$ is what is stored in the replay buffer as the policy supervision target.

```mermaid
flowchart TD
  R["Root state s"] --> Sel["Selection\nargmax(Q+U)"]
  Sel -->|terminal leaf| Term["Terminal value z"]
  Sel -->|unexpanded leaf| Eval["NN eval\n(P, v)"]
  Eval --> Exp["Expand children\n(priors P)"]
  Term --> Back["Backpropagate\n(update N,W,Q)"]
  Exp --> Back
  Back --> Sel
  Back --> Out["After many sims:\npi(a|s) = N(s,a)/sum N"]
```

---

## 7) Worked example: one small MCTS root with numbers

This section is intentionally "mathy" and fully worked out to demonstrate what the implementation is doing.

Assume at some root state $s$ there are 3 legal actions: $a_1,a_2,a_3$.

The network predicts priors:

$$
P(s,a_1)=0.70,\quad P(s,a_2)=0.20,\quad P(s,a_3)=0.10
$$

Assume $c_{\text{puct}} = 1.5$.

Suppose after some simulations we have:

- $N(s)=\sum_a N(s,a)=10$
- $N(s,a_1)=6,\ N(s,a_2)=3,\ N(s,a_3)=1$
- mean action values (from the current player's perspective):

  $$
  Q(s,a_1)=0.10,\quad Q(s,a_2)=0.30,\quad Q(s,a_3)=0.00
  $$

Then the PUCT bonuses are:

$$
U(s,a) = 1.5\cdot P(s,a)\cdot \frac{\sqrt{10}}{1+N(s,a)}
$$

Compute $\sqrt{10}\approx 3.1623$.

1) For $a_1$:

$$
U(s,a_1)=1.5\cdot 0.70\cdot \frac{3.1623}{1+6}
= 1.05\cdot \frac{3.1623}{7}
= 1.05\cdot 0.4518
= 0.4744
$$

Score:

$$
Q+U = 0.10 + 0.4744 = 0.5744
$$

2) For $a_2$:

$$
U(s,a_2)=1.5\cdot 0.20\cdot \frac{3.1623}{1+3}
= 0.30\cdot \frac{3.1623}{4}
= 0.30\cdot 0.7906
= 0.2372
$$

Score:

$$
Q+U = 0.30 + 0.2372 = 0.5372
$$

3) For $a_3$:

$$
U(s,a_3)=1.5\cdot 0.10\cdot \frac{3.1623}{1+1}
= 0.15\cdot 1.5812
= 0.2372
$$

Score:

$$
Q+U = 0.00 + 0.2372 = 0.2372
$$

So selection chooses $a_1$ (highest score), even though $a_2$ has higher mean value, because $a_1$ has stronger prior and still enough exploration bonus to dominate.

### Root policy target after MCTS

If after all searches the root visit counts end up (say):

- $N(s,a_1)=80$
- $N(s,a_2)=15$
- $N(s,a_3)=5$

Then the policy target stored for training is:

$$
\pi(a_1)=0.80,\quad \pi(a_2)=0.15,\quad \pi(a_3)=0.05
$$

This $\pi$ is typically *sharper* and stronger than the raw network prior $P$, because it includes value-based lookahead.

### Another worked micro-example: one softmax, one cross-entropy term

Suppose the policy head outputs logits for 3 actions:

$$
\ell = [2.0,\ 1.0,\ 0.0]
$$

Then:

$$
e^\ell = [e^2,\ e^1,\ e^0] \approx [7.389,\ 2.718,\ 1.000]
$$

Sum $Z \approx 11.107$. Softmax probabilities:

$$
p \approx [0.665,\ 0.245,\ 0.090]
$$

Now suppose MCTS produced a target distribution:

$$
\pi = [0.80,\ 0.15,\ 0.05]
$$

Cross-entropy:

$$
\text{CE}(\pi,p) = -\sum_a \pi(a)\log p(a)
$$

Compute logs:

- $\log 0.665 \approx -0.407$
- $\log 0.245 \approx -1.403$
- $\log 0.090 \approx -2.408$

So:

$$
\text{CE}
\approx -(0.80)(-0.407) -(0.15)(-1.403) -(0.05)(-2.408)
$$

$$
\text{CE} \approx 0.3256 + 0.2105 + 0.1204 = 0.6565
$$

Gradient w.r.t logits is $p-\pi$:

$$
\nabla_\ell \text{CE} = [0.665-0.80,\ 0.245-0.15,\ 0.090-0.05] \approx [-0.135,\ 0.095,\ 0.040]
$$

Meaning:

- logit 1 should go **up** (negative gradient) to increase $p_1$
- logits 2 and 3 should go **down** to reduce $p_2,p_3$

---

## 8) Dirichlet noise: exploration at the root

AlphaZero injects Dirichlet noise into the root priors during self-play:

$$
P'(s,a) = (1-\varepsilon)P(s,a) + \varepsilon \eta_a,\quad \eta \sim \text{Dirichlet}(\alpha)
$$

- $\varepsilon$ controls how much noise to add
- $\alpha$ controls the "spikiness" of the noise distribution

This repo implements the same idea (noise applied at the root before simulations).

Why this matters: without noise, self-play can collapse into repeating a narrow line of play, limiting data diversity.

---

## 9) Temperature: turning visits into an action sample

During self-play, after MCTS produces $\pi(a\mid s)$ (visit-normalized), the code applies a temperature transform:

$$
\tilde{\pi}(a\mid s) \propto \pi(a\mid s)^{1/\tau}
$$

- $\tau>1$: flatter distribution (more exploration)
- $\tau<1$: sharper distribution (more exploitation)
- $\tau \to 0$: approaches argmax selection

Then an action is sampled from $\tilde{\pi}$ (masked again to legal moves and renormalized).

This is how the same MCTS output can yield either exploratory play (early training) or near-deterministic play (evaluation/arena).

---

## 10) Self-play memory: what exactly is stored

Each self-play step records something like:

- encoded state $x(s)$
- improved policy target $\pi(\cdot\mid s)$
- final outcome $z$ (filled in when the game ends)

Conceptually the dataset is:

$$
\mathcal{D} = \{(x(s_t), \pi_t, z_t)\}_{t}
$$

### Value targets are game outcomes, not MCTS values

Even though MCTS uses network values internally during search, the training value target used in AlphaZero is typically the final game outcome:

- if the game ends with result $z$ from the perspective of the player who just moved, then earlier states get $+z$ or $-z$ depending on perspective.

The implementation follows that common pattern: it records history and then assigns outcomes at terminal time.

### 10.1 Dataset + tensor plumbing (rows/columns meaning)

This section explains how the replay buffer becomes tensors, and what "rows" and "columns" mean in different places.

#### 10.1.1 Board rows/columns (game geometry)

For Othello:

- `row_count = 8`
- `column_count = 8`

The raw board state is a 2D array:

- shape: `(row_count, column_count)` = `(8, 8)`
- indexing: `state[row, col]`
- meaning:
  - `row` tells you which board row (0 at the top, increasing downward)
  - `col` tells you which board column (0 at the left, increasing rightward)

If you see code talking about "rows" and "columns" in game logic, it is almost always referring to these spatial dimensions.

#### 10.1.2 Action "columns": policy vectors and row-major flattening

The policy target (and policy logits) are vectors of length `action_size`.

For Othello:

$$
\text{action\_size} = 8\cdot 8 + 1 = 65
$$

The mapping between board coordinates and action index is **row-major**:

$$
a = \text{row} \cdot \text{column\_count} + \text{col}
$$

Example:

- `row = 2`, `col = 3` -> `a = 2*8 + 3 = 19`
- pass is always `a_pass = 64`

So when you look at a policy tensor `pi` of shape `(action_size,)`:

- `pi[19]` is the probability/visit share for move `(2,3)`
- `pi[64]` is the probability/visit share for pass

In matrix terms (batching), `policy_targets` has shape `(B, action_size)`:

- each **row** corresponds to one training sample (one position)
- each **column** corresponds to one action index

#### 10.1.3 Encoded state tensor: channels, rows, columns

The Othello encoder in `fullpipe.py` builds 3 input planes:

- plane 0: `(state == -1)` (opponent discs)
- plane 1: `(state == 0)` (empty squares)
- plane 2: `(state == 1)` (current player discs)

For a single position:

- `encoded_state` shape is `(C, H, W)` = `(3, 8, 8)`

For a batch of positions:

- `states` tensor shape is `(B, C, H, W)` = `(B, 3, 8, 8)`

Here, "rows" and "columns" refer to `H` and `W` (the 8x8 spatial grid), not the batch dimension.

#### 10.1.4 How the replay buffer becomes tensors (step-by-step)

The data structures are:

- replay buffer (in memory): a `deque` (or list) of tuples
  - each tuple is `(encoded_state, action_probs, outcome)`

In the DataLoader path:

1. `ReplayDataset.__getitem__` returns one tuple.
2. `replay_collate` stacks a batch into tensors.

Shapes (Othello):

- `state`: `(B, 3, 8, 8)` float32
- `policy_targets`: `(B, 65)` float32 (each row sums to 1)
- `value_targets`: `(B, 1)` float32

```mermaid
flowchart LR
  M["Replay buffer\nlist/deque of (x, pi, z)"] --> DS["ReplayDataset"]
  DS --> C["replay_collate\nnp.stack -> torch tensors"]
  C --> S["states: (B,3,8,8)"]
  C --> P["policy_targets: (B,65)"]
  C --> V["value_targets: (B,1)"]
```

#### 10.1.5 What "rows" and "columns" mean inside training tensors

You will see "rows" and "columns" in three different senses:

1. **Board rows/columns (spatial)**: `state[row, col]` on the 8x8 grid.
2. **Batch rows**: in `(B, ...)`, the first dimension is batch size; you can think of it as "rows of samples".
3. **Matrix columns**: in `(B, action_size)`, the second dimension is "columns = action indices".

So when someone says "a row in the dataset", they usually mean one sample in the batch (one position), not a board row.

---

## 11) Training pipeline: from replay buffer to gradient steps

Once self-play has generated enough samples for an iteration, training runs epochs over the replay data.

### 11.1 Policy loss (soft-target cross entropy)

Let logits be $\ell \in \mathbb{R}^{|\mathcal{A}|}$ and $p = \text{softmax}(\ell)$.
Given a *soft* target distribution $\pi$, cross-entropy is:

$$
\text{CE}(\pi, p) = -\sum_a \pi(a)\log p(a)
$$

#### Worked derivative (useful intuition)

Using $p(a) = \frac{e^{\ell_a}}{\sum_b e^{\ell_b}}$, the gradient of CE w.r.t. logits is:

$$
\frac{\partial}{\partial \ell_a}\text{CE}(\pi,p) = p(a)-\pi(a)
$$

This is one of the reasons soft targets are convenient: training pushes the network probabilities toward the search-improved distribution.

### 11.1.1 Why "soft" targets matter (vs argmax labels)

If you trained only on the single best action (argmax of visits), you would discard information MCTS discovered, e.g. that two moves are close in strength.

With visit distributions, if MCTS splits visits between $a$ and $b$, the gradient pushes the network to keep both plausible. This tends to stabilize learning and improves exploration.

### 11.2 Value loss (MSE)

For scalar value prediction $v_\theta(s)$ and target $z$:

$$
\text{MSE}(z, v) = (z-v)^2
$$

Gradient:

$$
\frac{\partial}{\partial v}(z-v)^2 = 2(v-z)
$$

### 11.3 Total loss

Per sample:

$$
\mathcal{L} = \text{CE}(\pi,p_\theta) + (z - v_\theta)^2
$$

In many AlphaZero implementations, there is also an explicit L2 term $\lambda\|\theta\|^2$; here the equivalent effect usually comes from optimizer weight decay.

```mermaid
flowchart LR
  Batch["(states, policy_targets, value_targets)"] --> Fwd["Model forward\n(logits, value)"]
  Fwd --> PL["Policy loss\nCE(pi, softmax(logits))"]
  Fwd --> VL["Value loss\nMSE(z, value)"]
  PL --> Sum["Total loss = PL + VL"]
  VL --> Sum
  Sum --> Opt["Backprop + optimizer step"]
```

### 11.4 AMP (mixed precision)

The training code can enable automatic mixed precision (AMP) when running on CUDA/MPS (where supported), using:

- autocast for fp16/bf16 computations
- GradScaler (on CUDA) to avoid underflow

This can speed up training and reduce memory usage.

---

## 12) Why there are multiple MCTS implementations

This repo includes several MCTS variants because performance matters enormously:

- Self-play is often the dominant cost.
- MCTS is run at *every move* for *every self-play game*.

### 12.1 Single-state MCTS (`class MCTS`)

This is the classic implementation:

- explicit `Node` objects
- selection/expansion/backprop in Python
- network inference called as needed

It is easier to read but can be slower when running many games.

### 12.2 Parallel MCTS (`class MCTSParallel`)

The parallel version searches many root states in a batch:

- run batched network inference for root priors
- in each simulation, select leaves across games
- evaluate leaf nodes in batches

This leverages GPU throughput and reduces Python overhead per simulation.

### 12.3 Numba parallel MCTS (`class MCTSNumbaParallel`)

For Othello specifically, the repo has a high-performance backend:

- tree stored in arrays (node index, parent pointers, edge stats)
- selection and expansion/backprop implemented in Numba kernels
- state transitions + legality checks in Numba

This reduces overhead dramatically and improves throughput on CPU-heavy portions.

---

## 13) Putting it all together: end-to-end iteration pseudocode

Below is a conceptual pseudocode of one training iteration as implemented:

```text
for iteration in 1..num_iterations:
  # 1) Self-play
  for each self-play game (many in parallel):
    while not terminal:
      neutral_state = change_perspective(state, player)
      pi = MCTS(neutral_state, model)           # visit-count policy
      action ~ Temperature(pi, tau)
      state = step(state, action, player)
      player = -player
    assign terminal outcome z to all stored steps
    add (encoded_state, pi, z) to replay buffer

  # 2) Train model on replay buffer
  for epoch in 1..num_epochs:
    for minibatch in replay buffer:
      (logits, value) = model(states)
      loss = CE(pi, softmax(logits)) + MSE(z, value)
      optimizer.step(grad(loss))

  # 3) Optionally: arena evaluation / early stopping
  compare current vs best and keep best if win_rate high enough
  save checkpoints
```

```mermaid
flowchart TD
  A["Start iteration k"] --> SP["Self-play\n(num_selfplay_iterations games)"]
  SP --> RB["Replay buffer append"]
  RB --> TR["Train\n(num_epochs)"]
  TR --> AR{"Arena?\n(arena_games>0)"}
  AR -->|yes| Eval["Play arena games\n(no Dirichlet noise)"]
  AR -->|no| CK["Checkpoint/logging"]
  Eval --> CK
  CK --> A
```

---

## 14) Scenario system: sweeping architectures and search budgets

`generate_scenarios.py` generates a CSV where each row corresponds to a run with:

- architecture choice (ResNet vs Transformer)
- model size parameters
- MCTS search budget (`num_searches`)
- self-play amount per iteration
- training batch size, learning rate, etc.

`run_scenarios.py` then executes each row as a separate run under:

```
outputs/<scenario_id>/
```

This structure makes it easy to compare runs and keep logs/checkpoints isolated.

```mermaid
flowchart LR
  CSV["scenarios.csv\n(rows = scenarios)"] --> Runner["run_scenarios.py"]
  Runner -->|scenario_id| Dir["outputs/<scenario_id>/"]
  Dir --> Logs["logs/ ..."]
  Dir --> CK["model_k_<game>.pt\noptimizer_k_<game>.pt"]
```

---

## 15) Tournament evaluation: measuring strength

The tournament script (conceptually) does:

- load multiple trained models
- have them play games against each other
- compute win/loss/draw stats
- fit an Elo-like rating

This is useful because:

- training loss is not always well-correlated with playing strength
- different search budgets can change strength even with the same network weights

```mermaid
flowchart TD
  Models["Trained checkpoints\n(outputs/*/model_*.pt)"] --> Load["Load agents"]
  Load --> Play["Play games\n(pairwise matches)"]
  Play --> Stats["Win/Loss/Draw stats"]
  Stats --> Elo["Elo updates\n(update_elo)"]
  Elo --> Files["analysis/tournament/\nelo_leaderboard.csv etc"]
```

---

## 16) Common confusions (answered precisely)

### "Is MCTS used during training epochs?"

No. MCTS is used during **self-play** (and optionally arena games). Training epochs are pure supervised learning on the replay buffer.

### "Is MCTS just computing the value?"

No. Its main output for learning is the **policy target** $\pi$ (visit distribution). The value head is trained primarily on game outcomes $z$, not on MCTS-internal values.

### "So what is the network's value used for?"

Inside MCTS:

- leaf evaluation uses $v_\theta(s)$ as a bootstrap estimate to back up values
- this guides search without requiring random rollouts

---

## 17) Practical knobs and what they do (intuition)

- `num_searches`: more simulations per move -> stronger policy improvement but slower self-play.
- `C` / `c_puct`: more exploration weight -> spreads visits more; too high can waste simulations.
- `dirichlet_epsilon`, `dirichlet_alpha`: root exploration; higher epsilon increases variety.
- `temperature`: controls randomness in action selection from MCTS output.
- `memory_size`: how much replay buffer you keep; larger adds stability but can slow training and "stale" data.
- `batch_size`, `learning_rate`, `weight_decay`: standard training knobs.
- `mcts_backend`: `python` vs `numba` (Othello fast path).

---

## 18) Suggested extensions (if you want to push further)

These are common follow-ups in AlphaZero systems:

1. **Value target bootstrapping** (TD-style) instead of pure game outcome (careful with bias).
2. **Explicit entropy regularization** to avoid premature policy collapse.
3. **Adaptive temperature schedule** (high early moves, low later).
4. **Prioritized replay** (more frequently train on informative positions).
5. **Better arena gating** (statistical tests instead of a single win-rate threshold).

---

## 19) Quick mapping: where to look in code

- Core algorithm + training loop: `fullpipe.py`
  - `class MCTS`, `class Node` (single-state search)
  - parallel/numba MCTS classes for throughput
  - `AlphaZero` / `AlphaZeroParallel` training and self-play
  - loss definitions (policy CE + value MSE)
- Scenario generation: `generate_scenarios.py`
- Scenario runner: `run_scenarios.py`
- Evaluation: `tournament.py`

---

## 20) Closing note

This repo's implementation is a real, working AlphaZero-like pipeline: it is not just a toy MCTS or a supervised trainer. The key technical identity is the tight coupling of:

- neural priors + neural value,
- MCTS policy improvement,
- distillation of improved policies back into the network,
- repeated in a loop with large-scale self-play.

If you want, tell me which of these you want expanded even further (e.g., a deeper dive into the Numba tree layout, or a full worked Othello move-flip example), and I can extend this draft with more diagrams and math.

---

## Appendix A: worked Othello flip example (fully explicit)

This is a concrete demonstration of how "place + flip" works.

Assume we're in neutral perspective: current player is $+1$, opponent is $-1$.

Consider a 1D slice of a row (for illustration):

```text
index:  0  1  2  3  4  5  6  7
cells:  .  .  .  -  -  -  +  .
```

- `.` means empty (0)
- `-` means opponent (-1)
- `+` means current (+1)

If you place a `+` at index 2, the ray to the right is:

```text
2 -> 3 -> 4 -> 5 -> 6
```

We see:

- at 3: `-` (opponent)
- at 4: `-`
- at 5: `-`
- at 6: `+` (current player)

So indices 3,4,5 are bracketed by the new `+` at 2 and an existing `+` at 6, hence they all flip:

```text
before: . . + - - - + .
after:  . . + + + + + .
```

Mathematically, for this direction:

- the set of flipped discs is:

  $$
  \{(r,c): c=3,4,5\}
  $$

- because it satisfies "contiguous opponent run followed by own disc".

In the full 2D board, the same check is done for all 8 directions.

---

## Appendix B: one full policy iteration step in equations

To connect to classical RL notation, define:

- current network policy: $p_\theta(a\mid s)$
- search-improved policy (approx): $\pi_\theta(a\mid s)$ produced by MCTS using $p_\theta$ and $v_\theta$

Then one AlphaZero iteration approximates:

1. **Policy improvement** (via search):

   $$
   \pi_\theta(\cdot\mid s) \approx \text{MCTS}\left(p_\theta(\cdot\mid s), v_\theta(s)\right)
   $$

2. **Policy evaluation / distillation** (via supervised learning):

   $$
   \theta \leftarrow \arg\min_\theta \mathbb{E}_{s\sim \text{self-play}} \left[-\sum_a \pi_{\text{old}}(a\mid s)\log p_\theta(a\mid s) + (z - v_\theta(s))^2\right]
   $$

This is why MCTS is "doing policy iteration": it's acting as a non-parametric improvement step.

---

## Appendix C: one MCTS simulation (selection -> expand -> backup)

For one simulation from root $s_0$:

1. **Selection**
   - starting at root, repeatedly choose:

     $$
     a_t = \arg\max_a\left(Q(s_t,a) + cP(s_t,a)\frac{\sqrt{N(s_t)}}{1+N(s_t,a)}\right)
     $$

   - move to $s_{t+1} = f(s_t, a_t)$
   - stop when you reach a leaf (unexpanded or terminal)

2. **Expansion & evaluation**
   - if terminal: set $v = z$
   - else evaluate the network:

     $$
     (P(\cdot\mid s_L), v_\theta(s_L)) = \text{NN}(s_L)
     $$

   - add children edges with priors $P$

3. **Backup**
   - for each edge on the path, update:

     $$
     N \leftarrow N+1,\quad W \leftarrow W+v,\quad Q \leftarrow \frac{W}{N}
     $$

   - flip value sign each ply in a two-player zero-sum game:

     $$
     v \leftarrow -v
     $$

Repeat this simulation `num_searches` times, then compute root visit distribution.

---

## Appendix D: how the Numba MCTS backend represents a tree (conceptual + arrays)

The Numba backend is "vectorized MCTS": instead of a Python `Node` object per node, it stores the tree for each parallel game $g$ in preallocated arrays.

### D.1 Indices: game, node, action

Think of a 3D tensor index $(g, n, a)$ meaning:

- $g$: which parallel self-play game (or which root state) we're searching
- $n$: node index within that game's tree
- $a$: action index at that node

The arrays implement the canonical MCTS statistics:

- `node_visits[g, n]` stores $N(s)$
- `edge_N[g, n, a]` stores $N(s,a)$
- `edge_W[g, n, a]` stores $W(s,a)$
- `edge_P[g, n, a]` stores $P(s,a)$
- `child[g, n, a]` stores the child-node index reached by action $a$, or -1 if not expanded

```mermaid
flowchart TB
  subgraph Arrays["Numba tree arrays (per game g)"]
    NV["node_visits[g,n]\nN(s)"]
    EN["edge_N[g,n,a]\nN(s,a)"]
    EW["edge_W[g,n,a]\nW(s,a)"]
    EP["edge_P[g,n,a]\nP(s,a)"]
    CH["child[g,n,a]\nchild index or -1"]
  end
  NV --> EN
  EP --> EN
  EN --> CH
  EN --> EW
```

### D.2 Example: a tiny tree in array form

Suppose we have 1 game $g=0$, a root node $n=0$, and only 2 actions $a\in\{0,1\}$ for simplicity.

Initial:

- `node_count[0] = 1` (only the root exists)
- `node_visits[0,0] = 1`
- `child[0,0,0] = child[0,0,1] = -1`
- `edge_N` and `edge_W` are all zeros

After evaluating the root with the network, we fill priors:

- `edge_P[0,0,0] = 0.60`
- `edge_P[0,0,1] = 0.40`

Now imagine one simulation selects action 0 from the root and expands a new child node $n=1$:

- `child[0,0,0] = 1`
- `parent_node[0,1] = 0`
- `parent_action[0,1] = 0`
- `node_count[0] = 2`

If the leaf evaluation returns value $v=+0.30$ (from the leaf player's perspective) and the backup rule flips signs as it climbs, then at the root edge we might update:

- `edge_N[0,0,0] += 1`
- `edge_W[0,0,0] += (+0.30)` (or `-0.30` depending on sign convention; the important part is consistency)
- `node_visits[0,0] += 1`

After many simulations, root visits `edge_N[0,0,:]` are normalized to form $\pi$.

### D.3 Why this is much faster

This array layout:

- avoids Python object allocation and pointer chasing
- keeps data contiguous in memory (cache-friendly)
- lets Numba compile tight loops for selection and backprop
- allows batching network inference for many leaf states at once

In practice, this is the difference between "MCTS is the bottleneck" and "GPU inference is the bottleneck," which is exactly where you want to be for throughput.

---

## Appendix E: arena evaluation + early stopping (what it means)

AlphaZero systems often include an "arena" step:

- periodically test the current network against a reference/best network
- accept the new network only if it wins often enough

This repo supports that style of evaluation in the training loop (and optionally uses it for early stopping).

### E.1 Arena win-rate decision rule (typical)

If `arena_games = G`, and the current model wins $W$ of them (draws count as 0.5), then the measured win rate is:

$$
\hat{p} = \frac{W + 0.5D}{G}
$$

Then accept the new model if:

$$
\hat{p} \ge p_{\min}
$$

where $p_{\min}$ is a threshold like 0.55.

### E.2 Why you might early-stop on training loss (and why it's tricky)

The repo also supports early stopping on metrics like:

- training loss
- policy loss
- value loss
- arena win rate
- consecutive arena rejections

In pure self-play RL, training loss can keep improving even when playing strength stagnates (or vice versa). Arena-based criteria tend to correlate better with real strength.

---

## Appendix F: tournament Elo math (worked)

The evaluation script computes Elo updates using the standard logistic expected score model.

### F.1 Expected score

Given ratings $R_A, R_B$, the expected score for A is:

$$
E_A = \frac{1}{1 + 10^{(R_B - R_A)/400}}
$$

and $E_B = 1 - E_A$.

### F.2 Rating update

Given game result $S_A \in \{1,\ 0.5,\ 0\}$ for A (win/draw/loss) and K-factor $K$:

$$
R'_A = R_A + K(S_A - E_A)
$$

$$
R'_B = R_B + K((1-S_A) - E_B)
$$

### F.3 Numeric example

Let:

- $R_A = 1200$
- $R_B = 1000$
- $K = 32$

Compute $E_A$:

$$
E_A = \frac{1}{1 + 10^{(1000-1200)/400}}
= \frac{1}{1 + 10^{-0.5}}
= \frac{1}{1 + 0.3162}
= 0.7597
$$

If A surprisingly **loses** ($S_A=0$):

$$
R'_A = 1200 + 32(0 - 0.7597) = 1200 - 24.31 = 1175.69
$$

$$
R'_B = 1000 + 32(1 - 0.2403) = 1000 + 24.31 = 1024.31
$$

So one upset shifts ratings by ~24 points when K=32.

---

## Appendix G: training backends ("dataloader" vs "tensor") and why they exist

The training code supports two ways to feed minibatches to the network:

### G.1 DataLoader backend

This is the conventional PyTorch approach:

1. wrap the replay buffer in a `Dataset`
2. iterate using a `DataLoader` with `batch_size`, `shuffle=True`
3. move each batch to the device and do forward/backward

Pros:

- simple and idiomatic
- can use CPU worker processes for collation when `data_loader_workers > 0`

Cons:

- for large replay buffers, Python/DataLoader overhead can matter
- moving many small batches can be less efficient than working with big pinned tensors

### G.2 Tensor backend

When `train_backend='tensor'` and the device is CUDA/MPS, the code optionally:

1. stacks the full epoch's states/policies/values into big CPU tensors
2. (on CUDA) pins memory
3. shuffles via an index permutation
4. slices minibatches using `index_select` and copies them to the GPU

This tends to reduce overhead and maximize throughput because:

- fewer Python objects are created
- tensor operations and copies are more contiguous
- pinned memory improves H2D copy speed on CUDA

This is a performance engineering choice; mathematically it is the same optimization problem.

---

## Appendix H: what exactly `F.cross_entropy` is doing with soft targets

In PyTorch, `torch.nn.functional.cross_entropy(logits, target)` supports two target formats:

1. **Hard labels**: integer class indices of shape `(B,)`
2. **Soft labels**: floating distributions of shape `(B, C)` (must sum to 1 per row)

This repo uses the **soft label** form: `policy_targets` is a float matrix where each row is a normalized visit distribution $\pi$.

Let logits be $\ell\in\mathbb{R}^C$. Then:

- `log_softmax`:

  $$
  \log p(a) = \ell_a - \log\sum_b e^{\ell_b}
  $$

- cross entropy with soft targets:

  $$
  \text{CE}(\pi, p) = -\sum_a \pi(a)\log p(a)
  $$

So using soft targets is not a hack; it is a standard formulation that corresponds exactly to "match the MCTS distribution".

---

## Appendix I: interpreting the self-play statistics that get logged

During self-play the implementation tracks useful diagnostics such as:

- **policy entropy**

  $$
  H(\pi) = -\sum_a \pi(a)\log(\pi(a)+\epsilon)
  $$

  High entropy means MCTS is spreading probability across many actions (more uncertainty/exploration).

- **valid move count**

  $$
  |\{a: a\ \text{legal}\}|
  $$

  In Othello this varies greatly by phase of the game; it also affects branching factor (and thus MCTS difficulty).

- **pass rate**

  $$
  \frac{\#\text{pass moves}}{\#\text{moves}}
  $$

  High pass rates might indicate endgame-heavy rollouts or a bug in move legality (depending on context).

- **disc differential** at terminal:

  $$
  \Delta = \#(\text{player discs}) - \#(\text{opponent discs})
  $$

  This is not the training target directly (the value target is win/draw/loss), but it's a useful "margin" statistic.
