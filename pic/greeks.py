"""Figures for the Greeks section, computed from the Black--Scholes formulas.

All plots use r = 0, so every price and Greek depends on (sigma, tau) only
through the total volatility sigma*sqrt(tau), up to the explicit factors in
the formulas. The last figure is a Monte Carlo simulation of a discrete delta
hedge. Run from the repository root: python pic/greeks.py
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.stats import gaussian_kde, norm

from figstyle import CRIMSON, INK, NAVY, OUT, SLATE, TEAL, save

S0 = 100.0
STYLES = [dict(color=NAVY, ls="--"), dict(color=INK, ls="-"), dict(color=CRIMSON, ls=":")]


def greeks(S, K, sig, tau):
    """Call price and Greeks at r = 0; tau-derivatives are w.r.t. time to expiry."""
    d1 = (np.log(S / K) + 0.5 * sig**2 * tau) / (sig * np.sqrt(tau))
    d2 = d1 - sig * np.sqrt(tau)
    n1 = norm.pdf(d1)
    g = dict(
        call=S * norm.cdf(d1) - K * norm.cdf(d2),
        put=K * norm.cdf(-d2) - S * norm.cdf(-d1),
        delta=norm.cdf(d1),
        gamma=n1 / (S * sig * np.sqrt(tau)),
        vega=S * n1 * np.sqrt(tau),
        theta=-S * n1 * sig / (2 * np.sqrt(tau)),  # dV/dt per year, same for put
    )
    g["vanna"] = -n1 * d2 / sig
    g["charm"] = -n1 * d2 / (2 * tau)                       # dDelta/dtau
    g["speed"] = -g["gamma"] / S * (1 + d1 / (sig * np.sqrt(tau)))
    g["zomma"] = g["gamma"] * (d1 * d2 - 1) / sig
    g["color"] = g["gamma"] * (d1 * d2 - 1) / (2 * tau)     # dGamma/dtau
    g["volga"] = g["vega"] * d1 * d2 / sig
    g["vegadecay"] = g["vega"] * (1 + d1 * d2) / (2 * tau)  # dvega/dtau
    return g


def strikes_for_delta(sig, tau, n=600):
    """Strikes spanning call deltas in (0, 100), so Greeks can be plotted against delta."""
    d1 = np.linspace(-3.2, 3.2, n)
    return S0 * np.exp(-d1 * sig * np.sqrt(tau) + 0.5 * sig**2 * tau)


S = np.linspace(60, 140, 400)
SIG, TAU = 0.25, 0.25
TAUS = [1 / 52, 0.25, 1.0]
TAU_LAB = [r"$\tau=1$ week", r"$\tau=3$ months", r"$\tau=1$ year"]
SIGS = [0.15, 0.25, 0.40]
SIG_LAB = [r"$\sigma=15\%$", r"$\sigma=25\%$", r"$\sigma=40\%$"]
STRIKES = [90.0, 100.0, 110.0]
STRIKE_LAB = [r"$K=90$", r"$K=100$", r"$K=110$"]
# Greeks against delta scale like powers of 1/tau, so one week would dwarf the other curves.
TAUS_D = [1 / 12, 0.25, 1.0]
TAUD_LAB = [r"$\tau=1$ month", r"$\tau=3$ months", r"$\tau=1$ year"]

# 1. Value against spot as expiry approaches.
fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.15), constrained_layout=True)
for ax, kind, intr in zip(axs, ["call", "put"], [np.maximum(S - 100, 0), np.maximum(100 - S, 0)]):
    for tau, lab, st in zip(TAUS, TAU_LAB, STYLES):
        ax.plot(S, greeks(S, 100.0, SIG, tau)[kind], label=lab, **st)
    ax.plot(S, intr, color="0.5", lw=0.8, label="intrinsic")
    ax.set(xlabel="underlying price $S$", ylabel=f"{kind} value", yticks=[0, 10, 20, 30, 40])
    ax.legend(loc="upper center" if kind == "call" else "upper right")
save(fig, "greeks-value")

# 2. Delta against spot, volatility and time.
fig, axs = plt.subplots(1, 3, figsize=(5.6, 2.35), constrained_layout=True)
for tau, lab, st in zip(TAUS, TAU_LAB, STYLES):
    d = 100 * greeks(S, 100.0, SIG, tau)["delta"]
    axs[0].plot(S, d, label=lab, **st)
    axs[0].plot(S, d - 100, **st)
axs[0].axhline(0, color="0.6", lw=0.6)
axs[0].set(xlabel="$S$ ($K=100$)", ylabel="call and put delta")
axs[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=6.5)
sig = np.linspace(0.02, 0.8, 300)
tau = np.linspace(0.002, 2, 300)
for K, lab, st in zip(STRIKES, STRIKE_LAB, STYLES):
    axs[1].plot(100 * sig, 100 * greeks(S0, K, sig, TAU)["delta"], label=lab, **st)
    axs[2].plot(tau, 100 * greeks(S0, K, SIG, tau)["delta"], label=lab, **st)
axs[1].set(xlabel=r"volatility $\sigma$ (\%)", ylabel="call delta", ylim=(0, 100))
axs[2].set(xlabel=r"time to expiry $\tau$ (years)", ylabel="call delta", ylim=(0, 100))
for ax in axs[1:]:
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), fontsize=6.5)
save(fig, "greeks-delta")

# 3. Gamma against spot: strike and time to expiry.
fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.15), constrained_layout=True)
S2 = np.linspace(50, 160, 500)
for K, st in zip([80.0, 100.0, 120.0], STYLES):
    axs[0].plot(S2, greeks(S2, K, SIG, TAU)["gamma"], label=f"$K={K:.0f}$", **st)
    axs[0].axvline(K, color="0.85", lw=0.6)
axs[0].set(xlabel="$S$", ylabel=r"gamma $\Gamma$")
axs[0].legend()
for t, lab, st in zip(TAUS, TAU_LAB, STYLES):
    axs[1].plot(S, greeks(S, 100.0, SIG, t)["gamma"], label=lab, **st)
axs[1].set(xlabel="$S$ ($K=100$)", ylabel=r"gamma $\Gamma$")
axs[1].legend()
save(fig, "greeks-gamma")

# 4. Theta: value and decay against time, decay against volatility.
fig, axs = plt.subplots(1, 3, figsize=(5.6, 2.1), constrained_layout=True)
tau = np.linspace(0.001, 1, 400)
sig = np.linspace(0.01, 0.6, 300)
for K, lab, st in zip(STRIKES, STRIKE_LAB, STYLES):
    g = greeks(S0, K, SIG, tau)
    axs[0].plot(tau, g["call"], label=lab, **st)
    axs[1].plot(tau, -g["theta"] / 365, label=lab, **st)
    axs[2].plot(100 * sig, -greeks(S0, K, sig, TAU)["theta"] / 365, label=lab, **st)
axs[0].set(xlabel=r"$\tau$ (years)", ylabel="call value", ylim=(0, 24))
axs[1].set(xlabel=r"$\tau$ (years)", ylabel=r"$|\Theta|$ per day", ylim=(0, 0.12))
axs[2].set(xlabel=r"$\sigma$ (\%)", ylabel=r"$|\Theta|$ per day", ylim=(0, 0.075))
axs[0].legend(loc="upper left", fontsize=6.5)
save(fig, "greeks-theta")

# 5. Vega: value and vega against volatility, vega against time.
fig, axs = plt.subplots(1, 3, figsize=(5.6, 2.1), constrained_layout=True)
sig = np.linspace(0.01, 0.8, 300)
for K, lab, st in zip(STRIKES, STRIKE_LAB, STYLES):
    g = greeks(S0, K, sig, TAU)
    axs[0].plot(100 * sig, g["call"], label=lab, **st)
    axs[1].plot(100 * sig, g["vega"] / 100, label=lab, **st)
    axs[2].plot(tau, greeks(S0, K, SIG, tau)["vega"] / 100, label=lab, **st)
axs[0].set(xlabel=r"$\sigma$ (\%)", ylabel="call value", ylim=(0, 23))
axs[1].set(xlabel=r"$\sigma$ (\%)", ylabel=r"$\nu$ per vol point", ylim=(0, 0.23))
axs[2].set(xlabel=r"$\tau$ (years)", ylabel=r"$\nu$ per vol point", ylim=(0, 0.42))
axs[0].legend(loc="upper left", fontsize=6.5)
save(fig, "greeks-vega")

# 6. Mixed and higher derivatives against call delta, grouped by leading shape.
PANELS = [
    ("vanna", r"vanna $\partial_\sigma\Delta$", 1.0, "sig"),
    ("charm", r"charm $\partial_\tau\Delta$", 1.0, "tau"),
    ("speed", r"speed $\partial_S\Gamma$ ($\times10^{3}$)", 1e3, "tau"),
    ("volga", r"volga $\partial_\sigma\nu$", 1.0, "tau"),
    ("color", r"color $\partial_\tau\Gamma$", 1.0, "tau"),
    ("zomma", r"zomma $\partial_\sigma\Gamma$", 1.0, "sig"),
    ("vegadecay", r"vega decay $\partial_\tau\nu$", 1.0, "tau"),
]
fig, axs = plt.subplots(2, 4, figsize=(5.6, 2.9), constrained_layout=True)
for ax, (key, title, scale, kind) in zip(axs.flat, PANELS):
    params = [(s, TAU) for s in SIGS] if kind == "sig" else [(SIG, t) for t in TAUS_D]
    for (sg, ta), st in zip(params, STYLES):
        g = greeks(S0, strikes_for_delta(sg, ta), sg, ta)
        ax.plot(100 * g["delta"], scale * g[key], **{**st, "lw": 1.1})
    ax.axhline(0, color="0.6", lw=0.6)
    ax.axvline(50, color="0.85", lw=0.6, zorder=0)
    ax.set_title(title, fontsize=7.5)
    ax.set(xlim=(0, 100), xticks=[16, 50, 84])
    ax.tick_params(labelsize=6)
for ax in axs[1, :3]:
    ax.set_xlabel("call delta", fontsize=7)
axs[0, 3].set_xlabel("call delta", fontsize=7)
axs[1, 3].axis("off")
handles = [Line2D([], [], **{**st, "lw": 1.1}) for st in STYLES]
first = axs[1, 3].legend(handles, SIG_LAB, title="vanna, zomma", loc="upper center",
                         fontsize=6.3, title_fontsize=6.5, bbox_to_anchor=(0.5, 1.2))
axs[1, 3].add_artist(first)
axs[1, 3].legend(handles, TAUD_LAB, title="other panels", loc="lower center",
                 fontsize=6.3, title_fontsize=6.5, bbox_to_anchor=(0.5, -0.32))
save(fig, "greeks-second")


# 7. Error of a discrete delta hedge and the cost of reducing it.
def hedge_error(n_steps, n_paths=40000, sig=0.20, T=0.25, K=100.0, cost=5e-4, seed=3):
    """Terminal P&L of a short call hedged n_steps times, and the rebalancing cost."""
    rng = np.random.default_rng(seed)
    h = T / n_steps
    price = np.full(n_paths, S0)
    shares = greeks(S0, K, sig, T)["delta"] * np.ones(n_paths)
    cash = greeks(S0, K, sig, T)["call"] - shares * price
    paid = np.zeros(n_paths)
    for j in range(1, n_steps + 1):
        price = price * np.exp(-0.5 * sig**2 * h + sig * np.sqrt(h) * rng.standard_normal(n_paths))
        if j < n_steps:
            new = greeks(price, K, sig, T - j * h)["delta"]
            cash -= (new - shares) * price
            paid += cost * np.abs(new - shares) * price
            shares = new
    return cash + shares * price - np.maximum(price - K, 0.0), paid


prem = greeks(S0, 100.0, 0.20, 0.25)["call"]
vega = greeks(S0, 100.0, 0.20, 0.25)["vega"]
fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.15), constrained_layout=True)
x = np.linspace(-65, 55, 400)
sims = {n: hedge_error(n) for n in (13, 63, 252)}
for (n, lab), st in zip([(13, "weekly"), (63, "daily"), (252, "four times a day")], STYLES):
    axs[0].plot(x, gaussian_kde(100 * sims[n][0] / prem)(x), label=lab, **st)
axs[0].axvline(0, color="0.8", lw=0.6, zorder=0)
axs[0].set(xlabel=r"seller's hedging error (\% of premium)", ylabel="density", xlim=(-65, 55), ylim=(0, 0.099))
axs[0].legend(loc="upper left", bbox_to_anchor=(-0.02, 1.02))
n_grid = np.geomspace(5, 600, 200)
c = 5e-4
axs[1].plot(n_grid, np.sqrt(np.pi / 4) * vega * 0.20 / np.sqrt(n_grid), color=NAVY, label="SD of the error")
axs[1].plot(n_grid, vega * c * np.sqrt(2 * n_grid / (np.pi * 0.25)), color=CRIMSON, ls="--",
            label="expected trading cost")
for n in (13, 63, 252):
    axs[1].plot([n], [sims[n][0].std()], "o", color=NAVY, ms=3.5)
    axs[1].plot([n], [sims[n][1].mean()], "s", color=CRIMSON, ms=3.5)
axs[1].set(xscale="log", xlabel="number of hedges $N$ over three months", ylabel="dollars per share",
           ylim=(0, 1.6), xticks=[5, 13, 63, 252, 600], xticklabels=["5", "13", "63", "252", "600"])
axs[1].minorticks_off()
axs[1].legend(loc="upper right")
save(fig, "greeks-hedging")
for n in sims:
    print(f"N={n}: SD {sims[n][0].std():.3f}, theory {np.sqrt(np.pi/4)*vega*0.2/np.sqrt(n):.3f}, "
          f"cost {sims[n][1].mean():.3f}, theory {vega*c*np.sqrt(2*n/(np.pi*0.25)):.3f}")

print("written:", sorted(p.name for p in OUT.glob("greeks-*.pdf")))
