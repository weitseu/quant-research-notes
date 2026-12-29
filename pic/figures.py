"""Figures for Sections 1 and 4: Brownian variation, log-normal law, Girsanov,
power of a test, and power functions.

Run from the repository root: python pic/figures.py
"""
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import lognorm, nct, norm, t

from figstyle import CRIMSON, INK, NAVY, TEAL, save


# 1a. Brownian roughness: pathwise quadratic variation vs diverging first variation.
rng = np.random.default_rng(7)
N_fine = 16384
dt = 1.0 / N_fine
t_grid = np.linspace(0.0, 1.0, N_fine + 1)
dW_fine = rng.normal(0.0, np.sqrt(dt), size=N_fine)
W = np.concatenate([[0.0], np.cumsum(dW_fine)])

strides = [1024, 512, 256, 128, 64, 32, 16, 8, 4, 2, 1]
ns = np.array([N_fine // s for s in strides])
qv = np.array([np.sum(np.diff(W[::s]) ** 2) for s in strides])
fv = np.array([np.sum(np.abs(np.diff(W[::s]))) for s in strides])

fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.2), constrained_layout=True,
                        gridspec_kw={"width_ratios": [1.05, 1.15]})
axs[0].plot(t_grid[::16], W[::16], color=NAVY, lw=0.85, label=r"$W(t)$")
axs[0].plot(t_grid[::1024], W[::1024], color=CRIMSON, lw=1.0, ls="--", marker="o",
            ms=2.5, alpha=0.85, label=r"coarse grid ($n=16$)")
axs[0].axhline(0, color="0.75", lw=0.6)
axs[0].set(xlabel=r"time $t$", ylabel=r"$W(t)$", title="Single Brownian path")
axs[0].legend(loc="upper right", fontsize=6.5)

axs[1].loglog(ns, fv, color=CRIMSON, marker="o", ms=3,
              label=r"$F_n=\sum|\Delta W_j|$")
axs[1].loglog(ns, np.sqrt(2 * ns / np.pi), color=CRIMSON, ls=":", lw=0.9, alpha=0.75,
              label=r"$\mathbb{E}[F_n]=\sqrt{2n/\pi}$")
axs[1].loglog(ns, qv, color=NAVY, marker="s", ms=3,
              label=r"$Q_n=\sum(\Delta W_j)^2$")
axs[1].axhline(1.0, color=NAVY, ls=":", lw=0.9, alpha=0.75, label=r"$\mathbb{E}[Q_n]=1$")
axs[1].set(xlabel=r"number of steps $n$ on $[0,1]$", ylabel="variation",
           title="Absolute and squared moves")
axs[1].legend(loc="upper left")
save(fig, "bm-qv")


# 1b. Normal Y = ln X and log-normal X = e^Y, with mode < median < mean of X.
m, w = 2.5, 0.6
fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.2), constrained_layout=True,
                        gridspec_kw={"width_ratios": [1, 1.55]})
y = np.linspace(m - 3.5 * w, m + 3.5 * w, 400)
axs[0].plot(y, norm.pdf(y, m, w), color="k")
axs[0].axvline(m, color=NAVY, ls="--", lw=1.0)
axs[0].annotate(r"mean $=$ median" "\n" r"$=$ mode $=m$",
                xy=(m, 0.56), xytext=(m + 0.85, 0.50),
                color=NAVY, fontsize=6.2,
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.7))
axs[0].set(xlabel=r"$Y=\ln X\sim\mathcal{N}(m,w^2)$", ylabel="density",
           xlim=(m - 3.6 * w, m + 4.2 * w))

x = np.linspace(0.01, 50, 800)
dist = lognorm(w, scale=np.exp(m))
axs[1].plot(x, dist.pdf(x), color="k")
marks = [
    (np.exp(m - w**2), r"mode $e^{m-w^2}$", TEAL, ":"),
    (np.exp(m), r"median $e^{m}$", NAVY, "--"),
    (np.exp(m + w**2 / 2), r"mean $e^{m+w^2/2}$", CRIMSON, "-."),
]
for xv, lab, c, ls in marks:
    axs[1].axvline(xv, color=c, ls=ls, lw=1.1, label=lab)
axs[1].set(xlabel=r"$X=e^{Y}$", ylabel="density")
axs[1].legend(loc="upper right")
save(fig, "lognormal")


# 1c. Girsanov's theorem: reweighting drifted Brownian paths without altering paths.
rng_g = np.random.default_rng(42)
n_paths, n_steps = 45, 250
T_g = 1.0
theta = 1.4  # Match the sign convention of the exponential in Girsanov's theorem.
t_g = np.linspace(0.0, T_g, n_steps + 1)
dW_g = rng_g.normal(0.0, np.sqrt(T_g / n_steps), size=(n_paths, n_steps))
W_g = np.hstack([np.zeros((n_paths, 1)), np.cumsum(dW_g, axis=1)])
X_g = W_g + theta * t_g[None, :]
Z_T = np.exp(-theta * W_g[:, -1] - 0.5 * theta**2 * T_g)
# Compress the range of likelihood ratios for legibility.
w_vis = np.clip(Z_T / np.percentile(Z_T, 95), 0.0, 1.0)
alphas = 0.06 + 0.85 * (w_vis ** 0.7)
lws = 0.45 + 1.05 * (w_vis ** 0.7)

fig, axs = plt.subplots(1, 3, figsize=(5.6, 2.25), constrained_layout=True,
                        gridspec_kw={"width_ratios": [1.3, 1.3, 0.7]})
y_lim = (min(-3.2, X_g.min() - 0.1), max(4.4, X_g.max() + 0.1))
for i in range(n_paths):
    axs[0].plot(t_g, X_g[i], color=CRIMSON, alpha=0.32, lw=0.75)
axs[0].plot(t_g, theta * t_g, color="k", ls="--", lw=1.0, label=r"$\mathbb{E}[X(t)]=\theta t$")
axs[0].set(xlabel=r"time $t$", ylabel=r"$X(t)$", ylim=y_lim,
           title=r"Under $\mathbb{P}$ (equal weight)")
axs[0].legend(loc="lower left", fontsize=6.2)

order = np.argsort(Z_T)
for i in order:
    axs[1].plot(t_g, X_g[i], color=NAVY, alpha=float(alphas[i]), lw=float(lws[i]))
axs[1].axhline(0.0, color="k", ls="--", lw=1.0, label=r"$\tilde{\mathbb{E}}[X(t)]=0$")
axs[1].set(xlabel=r"time $t$", ylim=y_lim, yticklabels=[],
           title=r"Under $\tilde{\mathbb{P}}$ (weighted by $Z(T)$)")
axs[1].legend(loc="lower left", fontsize=6.2)

y_pdf = np.linspace(y_lim[0], y_lim[1], 300)
axs[2].plot(norm.pdf(y_pdf, theta, 1.0), y_pdf, color=CRIMSON, lw=1.2, label=r"$\mathbb{P}$")
axs[2].fill_betweenx(y_pdf, 0, norm.pdf(y_pdf, theta, 1.0), color=CRIMSON, alpha=0.14)
axs[2].plot(norm.pdf(y_pdf, 0.0, 1.0), y_pdf, color=NAVY, lw=1.2, label=r"$\tilde{\mathbb{P}}$")
axs[2].fill_betweenx(y_pdf, 0, norm.pdf(y_pdf, 0.0, 1.0), color=NAVY, alpha=0.14)
axs[2].axhline(0.0, color="0.75", lw=0.6, ls="--")
axs[2].set(xlabel="density", ylim=y_lim, yticklabels=[], title=r"Law of $X(T)$")
axs[2].legend(loc="lower right", fontsize=6.5)
save(fig, "girsanov")


# 2. Type I error, type II error and power for a test rejecting left of a threshold.
c = norm.ppf(0.05)          # one-sided 5% test on a standard normal statistic
alt = -2.5                  # mean of the statistic under the alternative
z = np.linspace(-6, 4, 600)
f0, f1 = norm.pdf(z), norm.pdf(z, alt)
fig, ax = plt.subplots(figsize=(5.3, 2.2), constrained_layout=True)
ax.plot(z, f0, color=NAVY, label=r"under $H_0$")
ax.plot(z, f1, color=CRIMSON, label=r"under $H_1$")
ax.fill_between(z, f1, where=z <= c, color=CRIMSON, alpha=0.22, hatch="///", lw=0,
                label=f"power $={norm.cdf(c, alt):.2f}$")
ax.fill_between(z, f1, where=z >= c, color=CRIMSON, alpha=0.50, lw=0,
                label=f"type II error $={1 - norm.cdf(c, alt):.2f}$")
ax.fill_between(z, f0, where=z <= c, color=NAVY, alpha=0.55, lw=0, label=r"type I error $=\alpha=0.05$")
ax.axvline(c, color="k", ls="--", lw=1)
ax.text(c - 0.12, 0.43, f"threshold $c={c:.3f}$", fontsize=6.5, ha="right")
ax.set(xlabel="test statistic", ylabel="density", ylim=(0, 0.46))
fig.legend(*ax.get_legend_handles_labels(), loc="outside right center", fontsize=6.5)
save(fig, "power")


# 3. Power functions of 5% tests of a mean against the standardized shift delta.
a, df = 0.05, 9            # the t-test uses n = 10 observations
d = np.linspace(-4, 4, 400)
curves = [
    (norm.cdf(d - norm.isf(a)), r"one-sided $z$ ($H_1:\mu>\mu_0$)", NAVY, "-"),
    (norm.cdf(d - norm.isf(a / 2)) + norm.cdf(-d - norm.isf(a / 2)), r"two-sided $z$", CRIMSON, "-"),
    (nct.sf(t.isf(a, df), df, d), r"one-sided $t$, $n=10$", NAVY, "--"),
    (nct.sf(t.isf(a / 2, df), df, d) + nct.cdf(-t.isf(a / 2, df), df, d), r"two-sided $t$, $n=10$", CRIMSON, "--"),
]
fig, ax = plt.subplots(figsize=(5.3, 2.2), constrained_layout=True)
ax.plot(d, (d > 0).astype(float), color="0.6", lw=0.8, ls=":", label=r"ideal ($H_1:\mu>\mu_0$)")
for y_val, lab, col, ls in curves:
    ax.plot(d, y_val, color=col, ls=ls, label=lab)
ax.axhline(a, color="k", lw=0.6)
ax.text(-4, a + 0.025, r"$\alpha=0.05$", fontsize=6.5)
ax.set(xlabel=r"$\delta=\sqrt{n}(\mu-\mu_0)/\sigma$", ylabel=r"power $\beta(\mu)$", ylim=(0, 1.02))
fig.legend(*ax.get_legend_handles_labels(), loc="outside right center", fontsize=6.5)
save(fig, "power-curves")

print("written: bm-qv.pdf, lognormal.pdf, girsanov.pdf, power.pdf, power-curves.pdf")
