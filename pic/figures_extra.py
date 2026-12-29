"""Additional vector figures for Section 2 and Sections 4 to 8.

Run from the repository root: python pic/figures_extra.py
"""
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy.linalg import expm
from scipy.stats import norm

from figstyle import AMBER, CRIMSON, INK, NAVY, SLATE, TEAL, save


# ------------------------------------------------------------------------------
# Section 2: American vs European put and early-exercise boundary S*(t)
# ------------------------------------------------------------------------------
def bsm_put(S, K, r, sig, T):
    d1 = (np.log(S / K) + (r + 0.5 * sig**2) * T) / (sig * np.sqrt(T))
    d2 = d1 - sig * np.sqrt(T)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def american_put_crr(K, r, sig, T, N=4800):
    """Put values and exercise boundary on a common CRR log-price grid (r > 0)."""
    dt = T / N
    dx = sig * np.sqrt(dt)
    u, d = np.exp(dx), np.exp(-dx)
    disc = np.exp(-r * dt)
    p = (np.exp(r * dt) - d) / (u - d)

    # Roll back both lattice parities at every date so that the time-zero
    # slice has the full spot range. Impose intrinsic values at the far ends.
    m = int(np.ceil(7 * np.sqrt(N)))
    spot = K * np.exp(dx * np.arange(-m, m + 1))
    exercise = np.maximum(K - spot, 0.0)
    value = exercise.copy()
    boundary = np.full(N + 1, K, dtype=float)
    for step in range(N - 1, -1, -1):
        cont = disc * (p * value[2:] + (1 - p) * value[:-2])
        gap = exercise[1:-1] - cont
        # Interpolate where exercising and continuing have the same value.
        j = np.flatnonzero(gap > 0)[-1]
        weight = gap[j] / (gap[j] - gap[j + 1])
        boundary[step] = spot[j + 1] + weight * (spot[j + 2] - spot[j + 1])
        value[1:-1] = np.maximum(exercise[1:-1], cont)
    return spot, value, np.linspace(0, T, N + 1), boundary


def make_american_put_fig():
    K, r, sig, T = 100.0, 0.06, 0.25, 1.0
    S_grid, am_vals, time, low_vol = american_put_crr(K, r, sig, T)
    _, _, _, high_vol = american_put_crr(K, r, 0.40, T)
    eu_vals = bsm_put(S_grid, K, r, sig, T)
    intr = np.maximum(K - S_grid, 0.0)
    s_star_0 = low_vol[0]

    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.3), constrained_layout=True)

    # Panel 1: Value vs spot
    axs[0].plot(S_grid, am_vals, color=NAVY, lw=1.4, label="American put")
    axs[0].plot(S_grid, eu_vals, color=CRIMSON, ls="--", lw=1.2, label="European put")
    axs[0].plot(S_grid, intr, color="0.5", ls=":", lw=1.0, label="intrinsic $(K-S)^+$")
    axs[0].axvline(s_star_0, color=TEAL, ls="-.", lw=0.9)
    axs[0].plot([s_star_0], [K - s_star_0], "o", color=TEAL, ms=3.5, zorder=5)
    axs[0].annotate(rf"$S^*(0)\approx {s_star_0:.0f}$",
                    xy=(s_star_0, K - s_star_0), xytext=(s_star_0 + 7, K - s_star_0 + 7),
                    color=TEAL, fontsize=6.5,
                    arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.7))
    axs[0].set(xlabel="underlying price $S$", ylabel="put value",
               xlim=(55, 130), ylim=(-1, 47), title="Smooth pasting and exercise premium")
    axs[0].legend(loc="upper right", fontsize=6.5)

    # Panel 2: each volatility has its own continuation and exercise regions.
    axs[1].plot(time, low_vol, color=NAVY, lw=1.4, label=r"$\sigma=25\%$")
    axs[1].plot(time, high_vol, color=CRIMSON, ls="--", lw=1.2, label=r"$\sigma=40\%$")
    axs[1].fill_between(time, 50.0, high_vol, color=NAVY, alpha=0.08)
    axs[1].text(0.55, 93, "Hold at both volatilities", color=SLATE, fontsize=6.5, ha="center")
    axs[1].text(0.46, 55, "Exercise at both volatilities", color=NAVY, fontsize=6.5, ha="center")
    axs[1].plot([0], [70], "o", ms=3.5, color=TEAL)
    axs[1].annotate(r"$S=70$", xy=(0, 70), xytext=(0.10, 70),
                    color=TEAL, fontsize=6.5, va="center")
    axs[1].set(xlabel=r"time $t$ (years)", ylabel=r"stock price $S$",
               xlim=(-0.02, 1.02), ylim=(51, 105), title=r"Exercise boundary $S^*(t)$")
    axs[1].legend(loc="upper left", fontsize=6.5)
    save(fig, "american-put")


# ------------------------------------------------------------------------------
# Section 4: Sharpe ratio backtest length and multiple-testing inflation
# ------------------------------------------------------------------------------
def make_sharpe_selection_fig():
    z05 = norm.isf(0.05)
    z025 = norm.isf(0.025)
    z20 = norm.isf(0.20)
    sr = np.linspace(0.45, 2.2, 300)

    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.3), constrained_layout=True)

    # Panel 1: Years required vs annualized Sharpe ratio
    axs[0].plot(sr, (z05 / sr) ** 2, color=TEAL, ls=":", lw=1.3, label=r"$50\%$ power (one-sided)")
    axs[0].plot(sr, ((z05 + z20) / sr) ** 2, color=NAVY, lw=1.4, label=r"$80\%$ power (one-sided)")
    axs[0].plot(sr, ((z025 + z20) / sr) ** 2, color=CRIMSON, ls="--", lw=1.25, label=r"$80\%$ power (two-sided)")
    axs[0].set(xlabel=r"true annualized Sharpe ratio $\mathrm{SR}_{\mathrm{ann}}$",
               ylabel="years of data $Y$", xlim=(0.45, 2.2), ylim=(0, 26),
               title="Track record length required")
    axs[0].legend(loc="upper right", fontsize=6.3)

    # Panel 2: Multiple testing over N pure-noise strategies (Y = 5 years)
    Y = 5.0
    N_grid = np.unique(np.round(np.logspace(0, 3, 60)).astype(int))
    # Integrate the density of the maximum on the z scale. A uniform
    # quantile grid poorly resolves the right tail for large N.
    z = np.linspace(-10, 10, 4001)
    cdf, pdf = norm.cdf(z), norm.pdf(z)
    exp_max = np.array([np.trapezoid(z * N * pdf * cdf ** (N - 1), z) for N in N_grid])
    bonf_thr = norm.isf(0.05 / N_grid) / np.sqrt(Y)

    axs[1].semilogx(N_grid, exp_max / np.sqrt(Y), color=CRIMSON, lw=1.4,
                    label=r"$\mathbb{E}[\max_i \widehat{\mathrm{SR}}_i]$ (all $\mathrm{SR}=0$)")
    axs[1].semilogx(N_grid, bonf_thr, color=NAVY, ls="--", lw=1.3,
                    label=r"Bonferroni $5\%$ threshold")
    axs[1].axhline(z05 / np.sqrt(Y), color="0.55", ls=":", lw=1.0,
                   label=r"naive $5\%$ threshold ($N=1$)")
    axs[1].set(xlabel=r"number of independent trials $N$",
               ylabel=r"annualized $\widehat{\mathrm{SR}}_{\mathrm{ann}}$ ($Y=5$ yr)",
               xlim=(1, 1000), ylim=(0, 2.0), title="Selection bias under multiple testing")
    axs[1].legend(loc="lower right", fontsize=6.2)
    save(fig, "sharpe-selection")


# ------------------------------------------------------------------------------
# Section 4: OLS vs PCA geometry and Marchenko-Pastur spectrum
# ------------------------------------------------------------------------------
def make_ols_pca_rmt_fig():
    rng = np.random.default_rng(11)
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.3), constrained_layout=True)

    # Panel 1: OLS (vertical) vs PCA / TLS (orthogonal)
    n_pts = 45
    x = rng.normal(0, 1.0, n_pts)
    y = 0.75 * x + rng.normal(0, 0.58, n_pts)
    x -= x.mean()
    y -= y.mean()
    beta_ols = np.dot(x, y) / np.dot(x, x)
    # First PC direction
    cov = np.cov(np.vstack([x, y]))
    evals, evecs = np.linalg.eigh(cov)
    v1 = evecs[:, -1]
    if v1[0] < 0:
        v1 = -v1
    slope_pca = v1[1] / v1[0]

    xx = np.linspace(-2.5, 2.5, 100)
    axs[0].scatter(x, y, s=11, color=SLATE, alpha=0.55, edgecolors="none")
    axs[0].plot(xx, beta_ols * xx, color=CRIMSON, ls="--", lw=1.3, label="OLS ($y$ on $x$)")
    axs[0].plot(xx, slope_pca * xx, color=NAVY, lw=1.4, label="First PC")
    # Highlight one point's vertical vs orthogonal residual
    idx = np.argmax(np.abs(y - beta_ols * x))
    px, py = x[idx], y[idx]
    axs[0].scatter([px], [py], s=24, color="k", zorder=5)
    axs[0].plot([px, px], [py, beta_ols * px], color=CRIMSON, lw=1.0, ls=":")
    proj = (px * v1[0] + py * v1[1]) * v1
    axs[0].plot([px, proj[0]], [py, proj[1]], color=NAVY, lw=1.0, ls=":")
    axs[0].set(xlabel="$x$", ylabel="$y$", xlim=(-2.4, 2.4), ylim=(-2.4, 2.4),
               aspect="equal", title="OLS (vertical) vs. PCA (orthogonal)")
    axs[0].legend(loc="upper left", fontsize=6.3)

    # Panel 2: Marchenko-Pastur spectrum for a 2-factor correlation matrix
    k, T = 100, 400
    q = k / T
    lam_minus, lam_plus = (1 - np.sqrt(q)) ** 2, (1 + np.sqrt(q)) ** 2
    # Two factors + idiosyncratic noise
    f1 = rng.normal(0, 1, (T, 1))
    f2 = rng.normal(0, 1, (T, 1))
    b1 = rng.uniform(0.35, 0.55, (1, k))
    b2 = np.concatenate([np.full(k // 2, 0.30), np.full(k - k // 2, -0.30)])[None, :]
    R = f1 @ b1 + f2 @ b2 + rng.normal(0, 1.0, (T, k))
    corr = np.corrcoef(R, rowvar=False)
    eigs = np.linalg.eigvalsh(corr)
    bulk = eigs[:-2]
    sig_eigs = eigs[-2:]

    lam_grid = np.linspace(lam_minus + 1e-4, lam_plus - 1e-4, 300)
    mp_pdf = np.sqrt((lam_plus - lam_grid) * (lam_grid - lam_minus)) / (2 * np.pi * q * lam_grid)
    scale_bulk = np.mean(bulk)
    lam_scaled = lam_grid * scale_bulk
    # The density=True histogram of the bulk alone has unit mass.
    mp_scaled = mp_pdf / scale_bulk

    axs[1].hist(bulk, bins=22, density=True, color=NAVY, alpha=0.25, edgecolor=NAVY, lw=0.4,
                label="bulk eigenvalues")
    axs[1].plot(lam_scaled, mp_scaled, color=NAVY, lw=1.3, label="Marchenko--Pastur")
    axs[1].axvline(lam_plus * scale_bulk, color=CRIMSON, ls="--", lw=1.1, label=r"noise edge $\lambda_+$")
    axs[1].stem([sig_eigs[0]], [0.16], linefmt=CRIMSON, markerfmt="o", basefmt=" ")
    axs[1].annotate(rf"factor 2 ($\lambda_2={sig_eigs[0]:.1f}$)",
                    xy=(sig_eigs[0], 0.18), xytext=(sig_eigs[0] - 1.2, 0.44),
                    color=CRIMSON, fontsize=6.2,
                    arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.7))
    axs[1].annotate(rf"market $\lambda_1={sig_eigs[1]:.1f}$ (off scale)",
                    xy=(9.6, 0.64), xytext=(3.8, 0.64), color=CRIMSON, fontsize=6.2,
                    arrowprops=dict(arrowstyle="->", color=CRIMSON, lw=0.7))
    axs[1].set(xlabel=r"eigenvalue $\lambda$", ylabel="density",
               xlim=(0, 9.8), ylim=(0, 1.12),
               title=rf"Sample correlation spectrum ($q=k/T={q:.2f}$)")
    axs[1].legend(loc="upper right", fontsize=6.0)
    save(fig, "ols-pca-rmt")


# ------------------------------------------------------------------------------
# Section 5: Theoretical ACF and PACF signatures
# ------------------------------------------------------------------------------
def pacf_from_acf(rho):
    """Exact theoretical PACF via Levinson-Durbin recursion."""
    m = len(rho) - 1
    pacf = np.zeros(m + 1)
    pacf[0] = 1.0
    phi = np.zeros((m + 1, m + 1))
    phi[1, 1] = rho[1]
    pacf[1] = rho[1]
    for k in range(2, m + 1):
        num = rho[k] - sum(phi[k - 1, j] * rho[k - j] for j in range(1, k))
        den = 1.0 - sum(phi[k - 1, j] * rho[j] for j in range(1, k))
        phi[k, k] = num / den
        for j in range(1, k):
            phi[k, j] = phi[k - 1, j] - phi[k, k] * phi[k - 1, k - j]
        pacf[k] = phi[k, k]
    return pacf


def make_ts_acf_pacf_fig():
    lags = np.arange(1, 11)
    # 1) AR(1): phi = 0.75
    rho_ar = np.array([0.75 ** k for k in range(11)])
    pacf_ar = pacf_from_acf(rho_ar)

    # 2) MA(1): r_t = a_t - theta a_{t-1}, theta = -0.75 => rho_1 = +0.48
    th = -0.75
    rho_ma = np.zeros(11)
    rho_ma[0] = 1.0
    rho_ma[1] = -th / (1.0 + th ** 2)
    pacf_ma = pacf_from_acf(rho_ma)

    # 3) ARMA(1,1): phi = 0.75, theta = -0.35 (both tail off)
    phi_m, th_m = 0.75, -0.35
    rho_arma = np.zeros(11)
    rho_arma[0] = 1.0
    rho_arma[1] = (phi_m - th_m) * (1.0 - phi_m * th_m) / (1.0 + th_m ** 2 - 2 * phi_m * th_m)
    for k in range(2, 11):
        rho_arma[k] = phi_m * rho_arma[k - 1]
    pacf_arma = pacf_from_acf(rho_arma)

    specs = [
        (r"AR(1) ($\phi=0.75$)", rho_ar[1:], pacf_ar[1:]),
        (r"MA(1) ($\theta=-0.75$)", rho_ma[1:], pacf_ma[1:]),
        (r"ARMA(1,1) ($\phi=0.75, \theta=-0.35$)", rho_arma[1:], pacf_arma[1:]),
    ]

    fig, axs = plt.subplots(2, 3, figsize=(5.6, 2.85), constrained_layout=True, sharex=True, sharey=True)
    for col, (title, acf_v, pacf_v) in enumerate(specs):
        for row, (vals, col_c, ylab) in enumerate([(acf_v, NAVY, "ACF"), (pacf_v, CRIMSON, "PACF")]):
            ax = axs[row, col]
            markerline, stemlines, _ = ax.stem(lags, vals, basefmt=" ")
            plt.setp(markerline, color=col_c, markersize=3.2)
            plt.setp(stemlines, color=col_c, linewidth=1.1)
            ax.axhline(0, color="0.45", lw=0.6)
            ax.set_ylim(-0.45, 0.98)
            ax.set_xticks([2, 4, 6, 8, 10])
            if row == 0:
                ax.set_title(title, fontsize=7.6)
            if row == 1:
                ax.set_xlabel(r"lag $\ell$")
            if col == 0:
                ax.set_ylabel(ylab)
    save(fig, "ts-acf-pacf")


# ------------------------------------------------------------------------------
# Section 5: GARCH(1,1) volatility clustering and News Impact Curves
# ------------------------------------------------------------------------------
def make_garch_nic_fig():
    rng = np.random.default_rng(17)
    T = 500
    # Daily return parameters (in percent): long-run vol = 1% daily (~15.9% ann)
    a1, b1 = 0.08, 0.89
    v_bar = 1.0
    a0 = v_bar * (1.0 - a1 - b1)
    z = rng.normal(0, 1, T)
    sig2 = np.empty(T)
    r = np.empty(T)
    sig2[0] = v_bar
    r[0] = np.sqrt(sig2[0]) * z[0]
    for t_i in range(1, T):
        sig2[t_i] = a0 + a1 * r[t_i - 1] ** 2 + b1 * sig2[t_i - 1]
        r[t_i] = np.sqrt(sig2[t_i]) * z[t_i]
    sig = np.sqrt(sig2)

    # News impact curves at sigma_{t-1}^2 = v_bar = 1.0
    a_grid = np.linspace(-3.5, 3.5, 400)
    nic_garch = a0 + a1 * a_grid ** 2 + b1 * v_bar
    # GJR(1,1) with the same persistence, alpha1 + gamma1/2 + beta1 = 0.97
    a1_g, gam_g, b1_g = 0.03, 0.12, 0.88
    a0_g = v_bar * (1.0 - a1_g - 0.5 * gam_g - b1_g)
    nic_gjr = a0_g + (a1_g + gam_g * (a_grid < 0)) * a_grid ** 2 + b1_g * v_bar
    # EGARCH(1,1) at log(v_bar) = 0 with alpha1 = 0.14 (size) and gamma1 = -0.10 (sign)
    a1_e, gam_e = 0.14, -0.10
    z_grid = a_grid / np.sqrt(v_bar)
    g_z = gam_e * z_grid + a1_e * (np.abs(z_grid) - np.sqrt(2.0 / np.pi))
    nic_egarch = v_bar * np.exp(g_z)

    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.3), constrained_layout=True)
    t_idx = np.arange(T)
    axs[0].plot(t_idx, r, color=SLATE, lw=0.65, alpha=0.85, label="return $r_t$")
    axs[0].plot(t_idx, 2 * sig, color=CRIMSON, lw=1.0, label=r"$\pm 2\sigma_t$")
    axs[0].plot(t_idx, -2 * sig, color=CRIMSON, lw=1.0)
    axs[0].fill_between(t_idx, -2 * sig, 2 * sig, color=CRIMSON, alpha=0.08)
    axs[0].set(xlabel="trading day $t$", ylabel=r"return (\%)", xlim=(0, T), ylim=(-4.4, 4.9),
               title="GARCH(1,1) volatility clustering")
    axs[0].legend(loc="upper right", ncol=2, fontsize=6.4)

    axs[1].plot(a_grid, nic_garch, color=NAVY, lw=1.35, label="GARCH(1,1)")
    axs[1].plot(a_grid, nic_gjr, color=CRIMSON, ls="--", lw=1.35, label="GJR-GARCH(1,1)")
    axs[1].plot(a_grid, nic_egarch, color=TEAL, ls="-.", lw=1.35, label="EGARCH(1,1)")
    axs[1].axvline(0, color="0.7", lw=0.6)
    axs[1].set(xlabel=r"lagged shock $a_{t-1}$ (\%)", ylabel=r"conditional variance $\sigma_t^2$",
               xlim=(-3.5, 3.5), ylim=(0.5, 3.2), title="News impact curves (leverage effect)")
    axs[1].legend(loc="upper right", fontsize=6.3)
    save(fig, "garch-nic")


# ------------------------------------------------------------------------------
# Section 5: Cointegrated pair vs. spurious regression of random walks
# ------------------------------------------------------------------------------
def make_cointegration_fig():
    rng = np.random.default_rng(25)
    T = 250
    t_idx = np.arange(T)

    # Panel 1: Cointegrated pair + stationary spread
    trend = np.cumsum(rng.normal(0.0, 0.015, T))
    w = np.zeros(T)
    phi_w = 0.88
    for i in range(1, T):
        w[i] = phi_w * w[i - 1] + rng.normal(0.0, 0.012)
    p2 = 4.6 + trend
    p1 = 4.6 + 1.0 * trend + w

    # Panel 2: Two independent random walks (spurious regression)
    rw1 = 4.6 + np.cumsum(rng.normal(0.0, 0.015, T))
    rw2 = 4.6 + np.cumsum(rng.normal(0.0, 0.015, T))
    slope, intercept = np.polyfit(rw2, rw1, 1)
    resid_sp = rw1 - (intercept + slope * rw2)
    r2_sp = 1.0 - np.var(resid_sp) / np.var(rw1)

    fig, axs = plt.subplots(2, 2, figsize=(5.6, 3.0), constrained_layout=True,
                            gridspec_kw={"height_ratios": [1.25, 0.9]}, sharex=True)
    # Left column: Cointegrated
    axs[0, 0].plot(t_idx, p1, color=NAVY, lw=1.1, label="$p_{1t}$")
    axs[0, 0].plot(t_idx, p2, color=CRIMSON, lw=1.1, ls="--", label="$p_{2t}$")
    p_lo, p_hi = min(p1.min(), p2.min()), max(p1.max(), p2.max())
    axs[0, 0].set(ylabel="log price", title="Cointegrated pair (shared trend)",
                  ylim=(p_lo - 0.04, p_hi + 0.14 * (p_hi - p_lo)))
    axs[0, 0].legend(loc="upper left", fontsize=6.4)

    sd_w = np.std(w)
    axs[1, 0].plot(t_idx, w, color=TEAL, lw=1.0)
    axs[1, 0].axhline(0, color="0.5", lw=0.6)
    axs[1, 0].axhline(2 * sd_w, color=CRIMSON, ls=":", lw=0.8)
    axs[1, 0].axhline(-2 * sd_w, color=CRIMSON, ls=":", lw=0.8)
    axs[1, 0].set(xlabel="day $t$", ylabel=r"spread $w_t$", ylim=(-3.1 * sd_w, 3.3 * sd_w))
    axs[1, 0].text(5, 2.25 * sd_w, r"$+2\sigma_w$", color=CRIMSON, fontsize=6.0)

    # Right column: Independent random walks
    axs[0, 1].plot(t_idx, rw1, color=NAVY, lw=1.1, label="RW 1")
    axs[0, 1].plot(t_idx, rw2, color=CRIMSON, lw=1.1, ls="--", label="RW 2")
    r_lo, r_hi = min(rw1.min(), rw2.min()), max(rw1.max(), rw2.max())
    axs[0, 1].set(title=rf"Independent random walks ($R^2={r2_sp:.2f}$)",
                  ylim=(r_lo - 0.04, r_hi + 0.18 * (r_hi - r_lo)))
    axs[0, 1].legend(loc="upper left", fontsize=6.4)

    axs[1, 1].plot(t_idx, resid_sp, color=AMBER, lw=1.0)
    axs[1, 1].axhline(0, color="0.5", lw=0.6)
    axs[1, 1].set(xlabel="day $t$", ylabel="OLS residual")
    save(fig, "cointegration")


# ------------------------------------------------------------------------------
# Section 6: Limit Order Book depth and post-trade markout curves
# ------------------------------------------------------------------------------
def make_lob_markout_fig():
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.35), constrained_layout=True)

    # Panel 1: Stylized LOB depth profile, mid and size-weighted mid
    bid_p = np.array([99.96, 99.97, 99.98, 99.99])
    bid_q = np.array([340, 280, 210, 420])
    ask_p = np.array([100.01, 100.02, 100.03, 100.04])
    ask_q = np.array([120, 230, 300, 370])
    mid = 100.00
    imb = bid_q[-1] / (bid_q[-1] + ask_q[0])
    weighted = imb * ask_p[0] + (1.0 - imb) * bid_p[-1]

    axs[0].bar(bid_p, bid_q, width=0.0072, color=NAVY, alpha=0.80, label="bid depth")
    axs[0].bar(ask_p, ask_q, width=0.0072, color=CRIMSON, alpha=0.80, label="ask depth")
    axs[0].axvline(mid, ymin=0.0, ymax=0.66, color=SLATE, ls="--", lw=1.0, label="mid $m$")
    axs[0].axvline(weighted, ymin=0.0, ymax=0.66, color=TEAL, ls="-", lw=1.25,
                   label="size-weighted $m^w$")
    axs[0].annotate("", xy=(99.99, 465), xytext=(100.01, 465),
                    arrowprops=dict(arrowstyle="<->", color="0.3", lw=0.8))
    axs[0].text(100.00, 480, r"spread $s$", ha="center", va="bottom", fontsize=6.2, color="0.25")
    axs[0].set(xlabel=r"price (\$)", ylabel="resting size (shares)",
               xlim=(99.952, 100.048), ylim=(0, 680),
               xticks=[99.96, 99.98, 100.00, 100.02, 100.04],
               title="Limit order book")
    axs[0].xaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))
    axs[0].legend(loc="upper right", fontsize=5.8, ncol=1)

    # Panel 2: Post-trade markout curves (uninformed vs toxic flow)
    h = np.linspace(0.0, 30.0, 300)
    half_s = 1.0
    # Signed mid move d_t (m_{t+h} - m_t) in ticks
    imp_uninf = 0.25 * (1.0 - np.exp(-h / 3.0)) + 0.55 * (1.0 - np.exp(-h / 1.2)) * np.exp(-h / 6.5)
    imp_toxic = 1.70 * (1.0 - np.exp(-h / 4.5))

    axs[1].axhline(half_s, color=SLATE, ls=":", lw=1.1, label=r"half-spread $s/2$")
    axs[1].plot(h, imp_uninf, color=NAVY, lw=1.4, label="partly reversing move")
    axs[1].plot(h, imp_toxic, color=CRIMSON, ls="--", lw=1.4, label="persistent move")
    axs[1].fill_between(h, imp_uninf, half_s, where=(imp_uninf < half_s),
                        color=TEAL, alpha=0.10)
    axs[1].fill_between(h, half_s, imp_toxic, where=(imp_toxic > half_s),
                        color=CRIMSON, alpha=0.10)
    axs[1].text(20.5, 0.57, "positive markout", color=TEAL, fontsize=6.4, ha="center")
    axs[1].text(21.5, 1.28, "negative markout", color=CRIMSON, fontsize=6.4, ha="center")
    axs[1].set(xlabel="horizon $h$ (seconds)", ylabel=r"signed mid move $d_t(m_{t+h}-m_t)$ (ticks)",
               xlim=(0, 30), ylim=(0, 2.40), title="Markouts and spread decomposition")
    axs[1].legend(loc="upper left", fontsize=6.0)
    save(fig, "lob-markout")


# ------------------------------------------------------------------------------
# Section 7: Almgren-Chriss liquidation schedules and efficient trading frontier
# ------------------------------------------------------------------------------
def make_almgren_chriss_fig():
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.3), constrained_layout=True)

    # Panel 1: Optimal inventory trajectories Q*(t)/N
    tau = np.linspace(0.0, 1.0, 300)
    specs = [
        (0.0, SLATE, ":", r"$\gamma T=0$ (TWAP)"),
        (1.5, TEAL, "-.", r"$\gamma T = 1.5$"),
        (3.0, NAVY, "-", r"$\gamma T = 3.0$"),
        (6.0, CRIMSON, "--", r"$\gamma T = 6.0$"),
    ]
    for g, col, ls, lab in specs:
        q_rel = 1.0 - tau if g == 0 else np.sinh(g * (1.0 - tau)) / np.sinh(g)
        axs[0].plot(tau, q_rel, color=col, ls=ls, lw=1.35, label=lab)
    axs[0].set(xlabel=r"normalized time $t/T$", ylabel=r"inventory $Q^*(t)/\mathfrak{N}$",
               xlim=(0, 1), ylim=(0, 1.04), title="Almgren--Chriss liquidation paths")
    axs[0].legend(loc="upper right", fontsize=6.1)

    # Panel 2: Efficient trading frontier (normalized E[cost] vs SD[cost])
    g_grid = np.linspace(0.02, 7.0, 400)
    e_cost = 0.5 * g_grid * (1.0 / np.tanh(g_grid) + g_grid / (np.sinh(g_grid) ** 2))
    sd_cost = np.sqrt((np.sinh(2.0 * g_grid) / (2.0 * g_grid) - 1.0) / (2.0 * np.sinh(g_grid) ** 2))

    axs[1].plot(sd_cost, e_cost, color=NAVY, lw=1.45, label="efficient frontier")
    pts = [(0.0, "TWAP", (0.55, 1.42), SLATE),
           (1.5, r"$\gamma T=1.5$", (0.46, 1.76), TEAL),
           (3.0, r"$\gamma T=3.0$", (0.42, 2.15), NAVY),
           (6.0, r"$\gamma T=6.0$", (0.35, 3.05), CRIMSON)]
    for g_val, txt, xy_txt, col in pts:
        if g_val == 0:
            ec, sc = 1.0, 1.0 / np.sqrt(3.0)
        else:
            ec = 0.5 * g_val * (1.0 / np.tanh(g_val) + g_val / (np.sinh(g_val) ** 2))
            sc = np.sqrt((np.sinh(2.0 * g_val) / (2.0 * g_val) - 1.0) / (2.0 * np.sinh(g_val) ** 2))
        axs[1].plot([sc], [ec], "o", color=col, ms=3.8, zorder=5)
        axs[1].annotate(txt, xy=(sc, ec), xytext=xy_txt, color=col, fontsize=6.0,
                        arrowprops=dict(arrowstyle="->", color=col, lw=0.65))
    axs[1].set(xlabel=r"$\mathrm{SD}[\mathrm{cost}] / (\sigma\mathfrak{N}\sqrt{T})$",
               ylabel=r"$\mathbb{E}[\mathrm{temp.\ cost}] / (k\mathfrak{N}^2/T)$",
               xlim=(0.22, 0.63), ylim=(0.8, 3.55), title="Efficient trading frontier")
    save(fig, "almgren-chriss")


# ------------------------------------------------------------------------------
# Section 7: Optimal market-making quotes (CJP exact vs Avellaneda-Stoikov)
# ------------------------------------------------------------------------------
def make_avellaneda_stoikov_fig():
    qmax = 5
    qs = np.arange(qmax, -qmax - 1, -1)  # descending: +5, ..., -5
    lam_p = lam_m = 5.0
    kap = 1.5
    alpha = 0.02
    tau = 1.0

    def solve_cjp(phi_val, eps=0.0):
        n = len(qs)
        A = np.zeros((n, n))
        for i, q in enumerate(qs):
            A[i, i] = -phi_val * kap * q**2
            if i + 1 < n:
                A[i, i + 1] = lam_p * np.exp(-1.0 - kap * eps)
            if i - 1 >= 0:
                A[i, i - 1] = lam_m * np.exp(-1.0 - kap * eps)
        z = np.exp(-alpha * kap * qs**2)
        h = np.log(expm(A * tau) @ z) / kap
        dp = np.full(n, np.nan)
        dm = np.full(n, np.nan)
        for i in range(n):
            if i < n - 1:
                dp[i] = 1.0 / kap + eps - h[i + 1] + h[i]
            if i > 0:
                dm[i] = 1.0 / kap + eps - h[i - 1] + h[i]
        return dp, dm

    phi0 = 0.05
    dp0, dm0 = solve_cjp(phi0, 0.0)
    dp_adv, _ = solve_cjp(phi0, 0.15)
    dp_hi, _ = solve_cjp(0.10, 0.0)

    # Sort by ascending q for plotting
    order = np.argsort(qs)
    q_asc = qs[order]
    ask0 = dp0[order]
    bid0 = -dm0[order]
    mid_q = 0.5 * (ask0 + bid0)
    as_r = -2.0 * phi0 * tau * q_asc

    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.35), constrained_layout=True)

    # Panel 1: Exact bid/ask quotes and reservation price vs inventory
    axs[0].plot(q_asc, ask0, "o-", color=CRIMSON, ms=3.0, lw=1.3, label=r"ask $\delta^{+,*}$")
    axs[0].plot(q_asc, bid0, "s-", color=NAVY, ms=3.0, lw=1.3, label=r"bid $-\delta^{-,*}$")
    axs[0].plot(q_asc, mid_q, color=TEAL, lw=1.15, label="center relative to $S$")
    axs[0].plot(q_asc, as_r, color=SLATE, ls=":", lw=1.15, label="AS estimate $r-S$")
    axs[0].axhline(0, color="0.75", lw=0.6)
    axs[0].axvline(0, color="0.75", lw=0.6)
    axs[0].set(xlabel="inventory $q$", ylabel="quote offset from mid $S$",
               xlim=(-5.4, 5.4), ylim=(-1.60, 2.08),
               xticks=[-5, -3, -1, 0, 1, 3, 5], title="Optimal quotes and inventory skew")
    axs[0].legend(loc="upper right", fontsize=5.8)

    # Panel 2: Ask depth sensitivity to adverse selection and urgency
    axs[1].plot(q_asc, dp0[order], "o-", color=NAVY, ms=2.8, lw=1.3, label=r"baseline ($\phi=0.05, \varepsilon=0$)")
    axs[1].plot(q_asc, dp_adv[order], "s--", color=CRIMSON, ms=2.8, lw=1.3, label=r"adverse sel. ($\varepsilon=0.15$)")
    axs[1].plot(q_asc, dp_hi[order], "^-.", color=TEAL, ms=2.8, lw=1.25, label=r"higher urgency ($\phi=0.10$)")
    axs[1].axhline(1.0 / kap, color="0.55", ls=":", lw=0.9, label=r"static markup $1/\kappa$")
    axs[1].axhline(0, color="0.65", lw=0.7)
    axs[1].set(xlabel="inventory $q$", ylabel=r"optimal ask offset $\delta^{+,*}$",
               xlim=(-4.4, 5.4), ylim=(-0.24, 1.96),
               xticks=[-4, -2, 0, 2, 4, 5], title="Adverse selection and urgency")
    axs[1].legend(loc="upper right", fontsize=5.7)
    save(fig, "avellaneda-stoikov")


# ------------------------------------------------------------------------------
# Section 8: Pool curves and impermanent loss (v2 against concentrated v3)
# ------------------------------------------------------------------------------
def make_amm_curves_fig():
    fig, axs = plt.subplots(1, 2, figsize=(5.6, 2.35), constrained_layout=True)

    # Panel 1: Level curves through (x, y) = (1, 1) with P0 = 1
    x_cp = np.linspace(0.32, 3.0, 400)
    y_cp = 1.0 / x_cp

    x_cs = np.linspace(0.0, 2.0, 200)
    y_cs = 2.0 - x_cs

    # Curve StableSwap (n=2, D=2, A=5): 4 A x y^2 + (4 A x^2 - (4 A - 1) D x) y - D^3 / 4 = 0
    A, D = 5.0, 2.0
    x_ss = np.linspace(0.08, 3.0, 400)
    a_c = 4.0 * A * x_ss
    b_c = 4.0 * A * x_ss**2 - (4.0 * A - 1.0) * D * x_ss
    c_c = -(D**3) / 4.0
    y_ss = (-b_c + np.sqrt(b_c**2 - 4.0 * a_c * c_c)) / (2.0 * a_c)

    # Uniswap v3 concentrated range [1/c, c], c = 1.5, matching initial reserves (1, 1)
    c_rng = 1.5
    L_v3 = 1.0 / (1.0 - c_rng ** (-0.5))
    P_grid = np.linspace(1.0 / c_rng, c_rng, 250)
    x_v3 = L_v3 * (1.0 / np.sqrt(P_grid) - 1.0 / np.sqrt(c_rng))
    y_v3 = L_v3 * (np.sqrt(P_grid) - 1.0 / np.sqrt(c_rng))

    axs[0].plot(x_cp, y_cp, color=NAVY, lw=1.4, label="Uniswap v2 ($xy=k$)")
    axs[0].plot(x_ss, y_ss, color=TEAL, ls="-.", lw=1.35, label="StableSwap ($A=5$)")
    axs[0].plot(x_v3, y_v3, color=CRIMSON, ls="--", lw=1.4, label=r"Uniswap v3 ($c=1.5$)")
    axs[0].plot(x_cs, y_cs, color=SLATE, ls=":", lw=1.15, label="constant sum ($x+y=2$)")
    axs[0].plot([1.0], [1.0], "o", color="k", ms=3.5, zorder=6)
    axs[0].annotate("$(1,1),\\ P_0=1$", xy=(1.0, 1.0), xytext=(1.32, 1.25),
                    fontsize=6.1, color="0.2",
                    arrowprops=dict(arrowstyle="->", color="0.3", lw=0.65))
    axs[0].set(xlabel="reserve $x$", ylabel="reserve $y$",
               xlim=(0, 2.75), ylim=(0, 2.75), aspect="equal",
               title="Level curves of four pools")
    axs[0].legend(loc="upper right", fontsize=5.8)

    # Panel 2: Impermanent loss vs price ratio r = P / P0
    r = np.linspace(0.25, 4.0, 500)
    il_v2 = (2.0 * np.sqrt(r) / (1.0 + r) - 1.0) * 100.0

    def il_v3_pct(r_arr, c):
        lev = 1.0 / (1.0 - c ** (-0.5))
        cap = (np.sqrt(c) - 1.0 / np.sqrt(c)) / (1.0 - c ** (-0.5))
        out = np.empty_like(r_arr)
        lo = r_arr < 1.0 / c
        hi = r_arr > c
        mid_m = ~(lo | hi)
        out[mid_m] = lev * (2.0 * np.sqrt(r_arr[mid_m]) / (1.0 + r_arr[mid_m]) - 1.0)
        out[lo] = cap * r_arr[lo] / (1.0 + r_arr[lo]) - 1.0
        out[hi] = cap / (1.0 + r_arr[hi]) - 1.0
        return out * 100.0

    axs[1].plot(r, il_v2, color=NAVY, lw=1.4, label="Uniswap v2 (full range)")
    axs[1].plot(r, il_v3_pct(r, 2.0), color=TEAL, ls="-.", lw=1.35, label=r"v3 $[0.5, 2]$ ($3.4\times$)")
    axs[1].plot(r, il_v3_pct(r, 1.5), color=CRIMSON, ls="--", lw=1.35, label=r"v3 $[0.67, 1.5]$ ($5.4\times$)")
    axs[1].axhline(0, color="0.65", lw=0.6)
    axs[1].axvline(1.0, color="0.75", ls=":", lw=0.7)
    axs[1].set(xlabel=r"price ratio $r = P/P_0$", ylabel=r"impermanent loss (\%)",
               xlim=(0.25, 4.0), ylim=(-58, 21), title="Impermanent loss and concentration")
    axs[1].legend(loc="upper right", fontsize=5.8)
    save(fig, "amm-curves")


if __name__ == "__main__":
    make_american_put_fig()
    make_sharpe_selection_fig()
    make_ols_pca_rmt_fig()
    make_ts_acf_pacf_fig()
    make_garch_nic_fig()
    make_cointegration_fig()
    make_lob_markout_fig()
    make_almgren_chriss_fig()
    make_avellaneda_stoikov_fig()
    make_amm_curves_fig()
    print("written: american-put.pdf, sharpe-selection.pdf, ols-pca-rmt.pdf, "
          "ts-acf-pacf.pdf, garch-nic.pdf, cointegration.pdf, "
          "lob-markout.pdf, almgren-chriss.pdf, avellaneda-stoikov.pdf, amm-curves.pdf")
