# LeWM-TDMPC2 — End-to-End Mathematical Formulation

A complete mathematical description of the goal-conditioned long-horizon planner over a frozen JEPA
world model: the value, the offline learner, the planner, and the online refinement.

---

## 0. Objects and notation

| symbol | meaning |
|---|---|
| $o\in\mathcal{O}$ | observation (RGB image $3\times224\times224$) |
| $E_\phi:\mathcal{O}\to\mathbb{R}^{d}$ | frozen JEPA encoder, $z=E_\phi(o)$, $d=192$ |
| $u\in\mathbb{R}^{m}$ | env action ($m=2$); $a=(u_1,\dots,u_\kappa)\in\mathbb{R}^{m\kappa}$ a **frameskip-$\kappa$ chunk** ($\kappa=5$, $m\kappa=10$) |
| $H$ | latent history length ($H=3$, stride $\kappa$) |
| $s_t=(z_{t-H+1:t},\,a_{t-H+1:t-1})$ | **history state** (the planner/dynamics state) |
| $D_\psi$ | frozen latent dynamics: $\hat z_{t+1}=D_\psi(s_t,a_t)$ |
| $\mathcal T$ | history-state transition $s_{t+1}=\mathcal T(s_t,a_t)$: append $\hat z_{t+1},a_t$, drop oldest |
| $z_g\in\mathbb{R}^{d}$ | goal latent, $z_g=E_\phi(o_g)$ |
| $V_\theta:\mathbb{R}^{d}\times\mathbb{R}^{d}\to\mathbb{R}_{\ge0}$ | **the only trained module** — goal-conditioned cost-to-go |
| $\gamma\in(0,1)$ | per-chunk discount ($0.98$); $\;C=\tfrac{1}{1-\gamma}$ (value clamp) |

Only $V_\theta$ is trained. $E_\phi,D_\psi$ (and the BC prior $\pi_{\text{BC}}$) are **frozen**.

One macro-step advances time by $\kappa$ env steps. The planner operates entirely in latent space via
$D_\psi$ between re-encodings.

---

## 1. The goal-conditioned MDP and the value

Define a goal-reaching MDP on history states. Goal set $\mathcal B_\varepsilon(z_g)=\{z:\;\|z-z_g\|\le\varepsilon\}$.
Per-step cost $c\equiv 1$ until the goal is hit. The hitting time under policy $\pi$ from $s$ is

$$
\tau_\pi(s,z_g)=\min\{t\ge 0:\; z_t\in\mathcal B_\varepsilon(z_g),\; s_0=s,\;a_k\sim\pi(\cdot\mid s_k,z_g)\}.
$$

The **cost-to-go** (goal-conditioned temporal distance) is the expected discounted hitting time

$$
V^\pi(z,z_g)\;=\;\mathbb E\!\left[\sum_{t=0}^{\tau_\pi-1}\gamma^{t}\right]
\;=\;\mathbb E\!\left[\frac{1-\gamma^{\tau_\pi}}{1-\gamma}\right],
\qquad V^\pi(z_g,z_g)=0 .
\tag{1}
$$

Its Bellman **optimality** equation (the target the learner approximates):

$$
V^\star(z,z_g)=
\begin{cases}
0, & z\in\mathcal B_\varepsilon(z_g),\\[2pt]
\displaystyle \min_{a}\;\Big[\,1+\gamma\,V^\star\!\big(D_\psi(s,a),\,z_g\big)\Big], & \text{otherwise.}
\end{cases}
\tag{2}
$$

$V_\theta$ is trained to approximate $V^\star$ (offline) and $V^\pi$ for the improving planner $\pi$ (online).
Note $V^\star(z,z_g)\in[0,C]$ with $C=1/(1-\gamma)$ the unreachable-goal ceiling.

**Goal relabeling (HER).** For data efficiency, goals are sampled from achieved future states. Given a
trajectory $(z_0,a_0,\dots,z_L)$ and time $i$, the goal distribution is

$$
g\sim \mathcal G(i):\quad
\begin{cases}
\text{future } z_{g}=z_{j},\; j\in(i,L] & \text{prob } p_f,\\
\text{terminal } z_g=z_i & \text{prob } p_s\;\Rightarrow\;\text{target }0,\\
\text{fixed } z_g=z_{\star}\ (\text{parked-T}) & \text{prob } p_\star,\\
\text{cross-traj } z_g\sim\text{other traj} & \text{prob } p_x\ (\to C).
\end{cases}
\tag{3}
$$

---

## 2. Offline value — fitted value iteration  (Algorithm 1)

Encode the frameskip-$\kappa$ frames of $N$ demos into latents $Z[\tau,t]$ and chunk-actions $A[\tau,t]$.
A target network $\bar V=V_{\theta^-}$ is Polyak-tracked, $\theta^-\leftarrow(1-\rho)\theta^-+\rho\,\theta$.

Empirical Bellman target with a **min over candidate actions** $\mathcal A(i)=\{A[\tau,i]\}\cup\{a\sim\pi_{\text{BC}}(\cdot\mid z_i)\}^{K}$
(so $V_\theta\to V^\star$, not the demo-policy value):

$$
\hat y(z_i,z_g)\;=\;\Big[\min_{a\in\mathcal A(i)}\Big(1+\gamma\,\bar V\big(D_\psi(s_i,a),\,z_g\big)\Big)\Big]_{0}^{C},
\qquad \hat y=0 \text{ if } g{=}i .
\tag{4}
$$

Objective (Huber loss $\ell$), trained only over $\theta$:

$$
\mathcal L_{\text{off}}(\theta)=
\underbrace{\mathbb E\big[\ell(V_\theta(z_i,z_g),\,\hat y)\big]}_{\text{fitted VI}}
+\tfrac12\underbrace{\mathbb E\big[\ell(V_\theta(D_\psi(s_i,a^{\text{demo}}_i),z_g),\,\bar V(z_{i+1},z_g))\big]}_{\text{predicted}\leftrightarrow\text{encoder consistency}}
+\underbrace{\lambda_\star\,\mathcal L_{\text{anchor}}}_{\substack{V(z_{\text{last}},z_\star)\to1\\ V(z_\star,z_\star)\to0}} .
\tag{5}
$$

The **consistency** term is essential: the planner queries $V_\theta$ on *predicted* latents $D_\psi(\cdot)$,
not encoder latents — eq. (5) forces $V_\theta(\hat z)\approx \bar V(z_{\text{enc}})$ so the two agree.

> **Algorithm 1 (offline FVI).** for each step: sample $(i,g)$ via (3); form $\hat y$ via (4); take a
> gradient step on (5) over $\theta$; Polyak-update $\theta^-$. Output $V_\theta=$ `value_td_fs5.pt`.

---

## 3. Planning — receding-horizon MPC with summed stage cost  (Algorithm 2)

At history state $s_t$ with goal $z_g$, the planner solves the **finite-horizon trajectory optimization**

$$
a^\star_{t:t+H-1}\;=\;\arg\min_{a_{t:t+H-1}}\;\;
\mathcal J(a_{t:t+H-1})\;=\;\sum_{j=1}^{H}\gamma^{\,j}\;V_\theta\!\big(\hat z_{t+j},\,z_g\big),
\qquad \hat z_{t+j}=\text{(latent after }j\text{ chunks of }D_\psi\text{ from }s_t).
\tag{6}
$$

This is the standard MPC **tracking cost** — the stage cost $V_\theta(\hat z_{t+j},z_g)$ summed over the
horizon (not the terminal-only $V_\theta(\hat z_{t+H},z_g)$). It rewards reaching **and remaining**:
holding on the goal pays $\approx0$ at every $j$; drifting off pays $V_\theta>0$ at every $j$.

**MPPI/CEM solver** of (6). Maintain a Gaussian over action sequences, mean $\mu\in\mathbb R^{H\times m\kappa}$,
std $\sigma$. For $n$ iterations: draw $N_s$ samples (seeded with $N_\pi$ rollouts of $\pi_{\text{BC}}$),
score each by $R^{(i)}=-\mathcal J(a^{(i)})$, take the top-$N_e$ elites $\mathcal E$, and refit

$$
w^{(i)}=\frac{\exp(\beta R^{(i)})}{\sum_{i'\in\mathcal E}\exp(\beta R^{(i')})},\qquad
\mu\leftarrow\sum_{i\in\mathcal E} w^{(i)} a^{(i)},\qquad
\sigma\leftarrow\Big[\sum_{i\in\mathcal E} w^{(i)}(a^{(i)}-\mu)^2\Big]^{1/2}.
\tag{7}
$$

Return $a^\star_t=\mu_1$ (first chunk). **Receding horizon / re-encoding:** execute only $a^\star_t$ (its
$\kappa$ env actions), observe $o_{t+1}$, set $z_{t+1}=E_\phi(o_{t+1})$ (a *real* re-encode), shift the
history, and re-solve (6). Long horizon is thus composed of short ($H$-chunk) plans chained by re-encoding;
$V_\theta$ supplies the cost-to-go beyond the $H$-window.

> **Algorithm 2 (plan + act).** loop over the episode: $a^\star_t\leftarrow$ MPPI(6)-(7) at $s_t$;
> execute the $\kappa$ env actions of $a^\star_t$; re-encode $z_{t+1}$; shift $s_{t+1}$.

*(Reward variant: replace (6) by $\arg\max\sum_j\gamma^j r_{t+j}+\gamma^H Q(\hat z_{t+H},\pi(\hat z_{t+H}))$, vanilla TD-MPC2.)*

---

## 4. Online refinement — HER + on-rollout TD  (Algorithm 3)

The actor runs Algorithm 2 in the env and stores transitions $(s,a,o',\dots)$; the learner refines
$V_\theta$ on the **states the planner actually visits** (where the offline $V$ is wrong and was being
exploited). Everything but $V_\theta$ stays frozen; $\bar V$ Polyak-tracked.

For a sampled visited window, let $z=z_{\text{cur}}$, the **real** next encode $z'=z_{\text{next}}$, the
taken chunk $a$, and an HER goal $z_g\sim\mathcal G$ (in-window future or fixed). The **unbiased on-rollout
(SARSA) target** — bootstrapping from the real next state of the action actually taken:

$$
\boxed{\;y\;=\;\big[\,1+\gamma\,\bar V(z',\,z_g)\,\big]_{0}^{C}\;}
\tag{8}
$$

(replacing the earlier $\min_a[\,1+\gamma\bar V(D_\psi(z,a),z_g)\,]$: the hard $\min$ over imagined actions —
fed by a mode-collapsed $\pi_{\text{BC}}$ — selects the luckiest-low prediction and distorts the value
shape; the on-rollout target is unbiased and $\to V^\star$ as the greedy planner improves).

Loss (Huber $\ell$, MSE for the regularizer):

$$
\mathcal L_{\text{on}}(\theta)=
\underbrace{\ell\big(V_\theta(z,z_g),\,y\big)}_{\text{TD}}
+\tfrac12\underbrace{\ell\big(V_\theta(D_\psi(s,a),z_g),\,\bar V(z',z_g)\big)}_{\text{consistency}}
+\tfrac12\underbrace{\big[\ell(V_\theta(z,z),0)+\ell(V_\theta(z_g,z_g),0)\big]}_{\text{goal anchor }V(g,g)=0}
+\;\lambda\underbrace{\big\|V_\theta(\tilde z,\tilde z_g)-V_{\theta_0}(\tilde z,\tilde z_g)\big\|^2}_{\text{demo-manifold regularizer}} .
\tag{9}
$$

The **demo regularizer** ($\tilde z,\tilde z_g$ drawn from a fixed pool of demo latents, $V_{\theta_0}$ the
frozen offline value, $\lambda=1$) distills $V_\theta\to V_{\theta_0}$ on the demo manifold. Without it,
refining only on visited states makes $V_\theta$ **forget** the good offline value and collapse; with it,
$V_\theta$ stays truthful on demos while still correcting off-manifold.

> **Algorithm 3 (learner update).** sample window + HER goal (3); target (8); gradient step on (9) over
> $\theta$; Polyak-update $\theta^-$.

---

## 5. End-to-end system  (Algorithm 4)

$$
\underbrace{\text{Alg. 1}}_{\text{offline } V_\theta}
\;\longrightarrow\;
\underbrace{\Big[\;\text{Alg. 2 (actor: plan+act $\to$ buffer)}\;\big\|\;\text{Alg. 3 (learner: refine }V_\theta)\;\Big]}_{\text{online, weights synced actor}\leftarrow\text{learner}}
$$

> **Algorithm 4 (actor–learner loop).**
> initialize $V_\theta\leftarrow$ Alg. 1; $\theta_0\leftarrow\theta$ (regularizer anchor); $\theta^-\leftarrow\theta$.
> **Actor** (continually): roll Algorithm 2 with current $V_\theta$ in the env; push transitions to buffer;
> pull updated $\theta$ from the learner each sync.
> **Learner** (continually): sample horizon windows from the buffer; apply Algorithm 3; push $\theta$ to the actor.

Frozen throughout: $E_\phi$ (latent), $D_\psi$ (dynamics), $\pi_{\text{BC}}$ (planner seed). Trained:
$V_\theta$ only. Generalized policy iteration: the planner is greedy w.r.t. $V_\theta$ (Alg. 2), $V_\theta$
is evaluated on the planner's rollouts (Alg. 3); the pair improves together.

---

## 6. Constants

$$
\begin{array}{llll}
d=192 & H=3\ (\text{stride }\kappa) & \kappa=5,\ m\kappa=10 & \text{horizon }H_{\text{plan}}=5\ (\approx25\text{ env steps})\\
\gamma=0.98 & C=1/(1-\gamma)\approx50 & \rho=0.01\ (\text{Polyak}) & \lambda=1\ (\text{demo reg})\\
N_s=256 & N_e=32 & N_\pi=24 & n=6\ (\text{CEM iters}),\ \beta=\text{temp}\\
p_f=0.6 & p_s=0.15,\ p_\star=0.2,\ p_x=0.1 & \text{utd}=2 & K=4\ (\text{offline cand. actions})
\end{array}
$$

> **Limit (proved empirically).** $V^\star$ over the *frozen* latent is flat **at** the goal —
> $V_\theta(z_g,z_g)\approx V_\theta(z_g+\delta,z_g)$ since $E_\phi$ cannot resolve near-goal states — so
> no choice of stage cost (6) makes the planner hold to within $\varepsilon$. Resolving this needs a new
> $E_\phi$ (metric-inducing pretraining), not a new value or planner.
