"""Generate the 4 publication-quality figures from outputs/...npz"""

from __future__ import annotations

import argparse
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon
import numpy as np

# Okabe-Ito colorblind-safe palette
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
VERMILION = "#D55E00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
GRAY = "#555555"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 8.0,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.0,
        "legend.fontsize": 6.8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "lines.linewidth": 1.4,
        "axes.linewidth": 0.7,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def make_fig1(figdir: Path) -> None:
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(7.0, 2.85), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # (a) Schematic of inactive edge types outside a matching M
    ax0.set_xlim(-0.2, 4.6)
    ax0.set_ylim(-0.3, 3.0)
    ax0.axis("off")
    ax0.set_title("(a) Edge classes outside matching $\\mathcal{M}$", loc="left", pad=4)

    def draw_edge(x1, y1, x2, y2, label="", color=BLUE, ls="-", lw=2.6):
        ax0.plot([x1, x2], [y1, y2], color=color, lw=lw, ls=ls, zorder=1)
        if label:
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            ax0.text(mx, my + 0.16, label, ha="center", va="bottom", fontsize=7.0, color=color)

    def draw_node(x, y, matched=True):
        fc = BLUE if matched else "white"
        ax0.add_patch(Circle((x, y), 0.14, facecolor=fc, edgecolor="black", lw=0.9, zorder=3))

    # Row 1: Type 0 (free-free)
    draw_edge(0.6, 2.35, 1.8, 2.35, label="Type 0: $\\lambda^{(0)}=\\mu$", color=GRAY, ls="--", lw=1.3)
    draw_node(0.6, 2.35, False)
    draw_node(1.8, 2.35, False)
    ax0.text(2.35, 2.35, "free–free\n(absent if $\\mathcal{M}$ maximal)", va="center", fontsize=6.5, color=GRAY)

    # Row 2: Type II (matched-free)
    draw_edge(0.3, 1.40, 1.0, 1.40, label="$y^*$", color=BLUE, lw=2.8)
    draw_edge(1.0, 1.40, 1.9, 1.40, label="Type II", color=ORANGE, ls="--", lw=1.4)
    draw_node(0.3, 1.40, True)
    draw_node(1.0, 1.40, True)
    draw_node(1.9, 1.40, False)
    ax0.text(2.35, 1.40, "$\\lambda^{(\\mathrm{II})}=\\mu-\\frac{\\gamma}{2}(y^*)^2$", va="center", fontsize=6.9)

    # Row 3: Type I (dimer-dimer)
    draw_edge(0.15, 0.45, 0.75, 0.45, label="$y^*$", color=BLUE, lw=2.8)
    draw_edge(0.75, 0.45, 1.45, 0.45, label="Type I", color=VERMILION, ls="--", lw=1.4)
    draw_edge(1.45, 0.45, 2.05, 0.45, label="$y^*$", color=BLUE, lw=2.8)
    for xv in (0.15, 0.75, 1.45, 2.05):
        draw_node(xv, 0.45, True)
    ax0.text(2.35, 0.45, "$\\lambda^{(\\mathrm{I})}=\\mu-\\gamma(y^*)^2$", va="center", fontsize=6.9)

    box = FancyBboxPatch(
        (0.05, -0.22),
        4.35,
        0.34,
        boxstyle="round,pad=0.04,rounding_size=0.06",
        facecolor="#F2F2F2",
        edgecolor="#CCCCCC",
        lw=0.7,
    )
    ax0.add_patch(box)
    ax0.text(
        2.22,
        -0.05,
        "$\\dot W_e = W_e\\,[C_e - \\gamma D_e^{(\\kappa)} - \\alpha_{\\mathrm{self}} W_e^2 + \\mu]$,   $c = \\gamma\\kappa + \\alpha_{\\mathrm{self}}$",
        ha="center",
        va="center",
        fontsize=6.2,
    )

    # (b) Phase diagram in (kappa, alpha_self / gamma)
    kap = np.linspace(0.0, 1.0, 200)
    y_mm = np.maximum(0.0, 0.5 - kap)
    y_br = 1.0 - kap
    y_top = 1.6

    ax1.fill_between(kap, 0.0, y_mm, color="#DCE9F5", alpha=0.9)
    ax1.fill_between(kap, y_mm, y_br, color="#FDEBD0", alpha=0.9)
    ax1.fill_between(kap, y_br, y_top, color="#D5F5E3", alpha=0.85)
    kap_mm = np.linspace(0.0, 0.5, 100)
    ax1.plot(kap_mm, 0.5 - kap_mm, color=BLUE, lw=1.6, label="$A_{\\mathrm{mm}}=0$")
    ax1.plot(kap, y_br, color=VERMILION, lw=1.6, label="$A_{\\mathrm{br}}=0$")
    ax1.plot([0.0], [0.0], "ko", ms=4.5, zorder=7, clip_on=False)
    ax1.annotate(
        "$c=0$",
        xy=(0.0, 0.0),
        xytext=(0.022, 0.085),
        ha="left",
        va="bottom",
        arrowprops=dict(arrowstyle="->", lw=0.5, color="black"),
        fontsize=5.8,
    )

    # Dimer-triangle stability wedge W_tri [Theorem 3, Eq. (eq:Wtri)]
    wedge_pts = [(0.0, 0.5), (0.25, 0.25), (1.0 / 3.0, 0.0)]
    ax1.add_patch(
        Polygon(
            wedge_pts,
            closed=True,
            facecolor=PURPLE,
            edgecolor="none",
            alpha=0.28,
            zorder=2,
            label="$\\mathcal{W}_{\\mathrm{tri}}$ (Thm. 3)",
        )
    )
    # Included upper edges (solid) and excluded lower edge (dashed)
    ax1.plot([0.0, 0.25], [0.5, 0.25], color=PURPLE, lw=1.1, ls="-", zorder=3)
    ax1.plot([0.25, 1.0 / 3.0], [0.25, 0.0], color=PURPLE, lw=1.1, ls="-", zorder=3)
    ax1.plot([0.0, 1.0 / 3.0], [0.5, 0.0], color=PURPLE, lw=0.95, ls="--", zorder=3)

    # Canonical simulation markers
    ax1.plot([0.20], [0.0], "s", color=BLUE, mec="black", ms=5.5, zorder=6)
    ax1.annotate(
        "trap\n(0.20, 0)",
        xy=(0.20, 0.0),
        xytext=(0.145, 0.055),
        ha="center",
        va="bottom",
        arrowprops=dict(arrowstyle="->", lw=0.5, color="black"),
        fontsize=5.2,
    )
    ax1.plot([0.20], [0.25], "D", color=PURPLE, mec="black", ms=4.5, zorder=6)
    ax1.annotate(
        "$\\mathcal{W}_{\\mathrm{tri}}$\n(0.20, 0.25)",
        xy=(0.20, 0.25),
        xytext=(0.35, 0.44),
        ha="center",
        va="bottom",
        arrowprops=dict(arrowstyle="->", lw=0.5, color="black"),
        fontsize=5.3,
    )
    ax1.plot([0.80], [1.2], "^", color=GREEN, mec="black", ms=6.0, zorder=6)
    ax1.text(0.80, 1.28, "self-saturated\n(0.80, 1.2)", ha="center", va="bottom", fontsize=5.9, color="black")

    ax1.text(
        0.070,
        0.225,
        "Eternal trap\n$\\mu_{\\mathrm{mm}}=\\infty$",
        fontsize=4.9,
        color="#1B4F72",
        ha="center",
        va="center",
    )
    ax1.text(
        0.56,
        0.27,
        "Partial unfreezing\n$\\mu_{\\mathrm{mm}}<\\infty$\n$\\mu_{\\mathrm{bridge}}=\\infty$",
        fontsize=5.3,
        color="#7E5109",
        ha="center",
        va="center",
    )
    ax1.text(
        0.28,
        1.07,
        "Bistable regime ($A_{\\mathrm{br}}>0$)\n$\\mu_{\\mathrm{mm}}<\\mu_{\\mathrm{bridge}}<\\infty$\n$\\mu_{\\mathrm{P}}<\\mu_{\\mathrm{bridge}}$ (Thm. 5)",
        fontsize=6.4,
        color="#145A32",
        ha="center",
        va="center",
    )

    ax1.set_xlim(0.0, 1.0)
    ax1.set_ylim(-0.04, y_top)
    ax1.set_xlabel("Self-field internalization $\\kappa$")
    ax1.set_ylabel("Self-saturation ratio $\\alpha_{\\mathrm{self}}/\\gamma$")
    ax1.set_title("(b) Exact regime map", loc="left", pad=4)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, fontsize=6.2)

    fig.tight_layout(w_pad=1.8)
    fig.savefig(figdir / "fig1_phase_diagram.pdf", bbox_inches="tight", dpi=600)
    plt.close(fig)


def make_fig2(outdir: Path, figdir: Path) -> None:
    d = np.load(outdir / "data_exp02.npz")
    mu_mm = float(d["mu_mm"])
    mu_br = float(d["mu_bridge"])
    mu_p = float(d["mu_peierls"])
    kap_x = float(d["kappa_cross"])

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55))

    # (a) Inactive-edge growth rates on C_6 and C_4 + K_1
    ax = axes[0]
    ms = d["mu_sweep"]
    ax.plot(ms, d["c6_nonmax_g"], color=GRAY, ls=":", label="$C_6$ nonmax")
    ax.plot(ms, d["c6_nonpm_g"], color=BLUE, ls="-", label="$C_6$ non-PM MM")
    ax.plot(ms, d["c6_pm_g"], color=VERMILION, ls="--", label="$C_6$ PM")
    ax.plot(ms, d["c4k1_mm_g"], color=GREEN, ls="-.", label="$C_4+K_1$ MM")
    ax.axhline(0.0, color="black", lw=0.6)
    ax.axvline(mu_mm, color=BLUE, lw=0.7, ls="--", alpha=0.55)
    ax.axvline(mu_br, color=VERMILION, lw=0.7, ls="--", alpha=0.55)
    ax.set_xlim(0.0, 0.90)
    ax.set_ylim(-0.6, 0.92)
    ax.set_xlabel("Baseline bias $\\mu$")
    ax.set_ylabel("$\\max_{f\\notin\\mathcal{M}} g_f(W^{(\\mathcal{M})})$")
    ax.set_title("(a) Two-stage thresholds", loc="left", pad=4)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=5.9)

    # (b) Period-2 separatrix and det J_2(0)
    ax = axes[1]
    w2 = d["p2_w2"]
    l1 = ax.plot(w2, d["p2_mu2"], color=BLUE, lw=1.6, label="$\\mu_2(w_2)$ (left)")
    ax.axhline(mu_p, color=GREEN, lw=0.8, ls=":")
    ax.axhline(mu_br, color=VERMILION, lw=0.8, ls=":")
    ax.text(0.015, mu_p + 0.015, "$\\mu_{\\mathrm{P}}$", fontsize=6.4, color=GREEN, ha="left", va="bottom")
    ax.text(0.025, mu_br + 0.016, "$\\mu_{\\mathrm{bridge}}$", fontsize=6.4, color=VERMILION, ha="left", va="bottom")
    ax.set_xlabel("Weak-bond weight $w_2$")
    ax.set_ylabel("Bias $\\mu_2(w_2)$", color=BLUE)
    ax.tick_params(axis="y", labelcolor=BLUE)
    ax.set_ylim(0.10, 0.77)

    axr = ax.twinx()
    p2_det = d["p2_det"]
    l2 = axr.plot(w2, p2_det, color=VERMILION, ls="--", lw=1.3, label="$\\det J_2(0)$ (right)")
    axr.axhline(0.0, color="black", lw=0.5, alpha=0.5)
    det_min = float(np.min(p2_det))
    axr.set_ylim(1.25 * det_min, 0.72 * abs(det_min))
    axr.set_ylabel("$\\det J_2(0)$", color=VERMILION)
    axr.tick_params(axis="y", labelcolor=VERMILION)
    ax.set_title("(b) Period-2 branch", loc="left", pad=4)
    lines = l1 + l2
    ax.legend(
        lines,
        [ln.get_label() for ln in lines],
        loc="upper right",
        bbox_to_anchor=(0.99, 0.85),
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
        fontsize=6.0,
    )

    # (c) Thresholds vs kappa at fixed c = 2, gamma = 1
    ax = axes[2]
    kg = d["kap_grid"]
    ax.fill_between(kg, d["mu_p_kap"], d["mu_br_const"], color="#D5F5E3", alpha=0.65, label="PM + unif. bistable")
    ax.plot(kg, d["mu_mm_const"], color=BLUE, ls="-", label="$\\mu_{\\mathrm{mm}}$")
    ax.plot(kg, d["mu_br_const"], color=VERMILION, ls="-", label="$\\mu_{\\mathrm{bridge}}$")
    ax.plot(kg, d["mu_p_kap"], color=GREEN, ls="--", lw=1.6, label="$\\mu_{\\mathrm{P}}(\\kappa)$")
    ax.plot([kap_x], [mu_mm], "ko", ms=4.0, zorder=5)
    ax.annotate(
        f"$\\kappa_\\times={kap_x:.3f}$",
        xy=(kap_x, mu_mm),
        xytext=(0.45, 0.27),
        ha="left",
        va="center",
        arrowprops=dict(arrowstyle="->", lw=0.6, color="black"),
        fontsize=6.1,
    )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.08, 0.74)
    ax.set_xlabel("$\\kappa$ (fixed $c=2,\\ \\gamma=1$)")
    ax.set_ylabel("Threshold bias $\\mu$")
    ax.set_title("(c) Crossing at $c=2$", loc="left", pad=4)
    ax.legend(
        loc="center left",
        bbox_to_anchor=(0.01, 0.64),
        frameon=True,
        framealpha=0.9,
        fontsize=5.9,
    )

    fig.tight_layout(w_pad=1.4)
    fig.savefig(figdir / "fig2_thresholds_bistability.pdf", bbox_inches="tight", dpi=600)
    plt.close(fig)


def make_fig3(outdir: Path, figdir: Path) -> None:
    d = np.load(outdir / "data_exp03.npz", allow_pickle=True)
    mu_p = float(d["mu_peierls"])
    mu_br = float(d["mu_bridge"])
    mu_vals = d["mu_vals"]
    sizes = d["fss_sizes"]
    ens_names = [str(x) for x in d["ensemble_names"]]
    by_pcut = d["by_ens_pcut"]
    by_smax = d["by_ens_smax_f"]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55))

    # (a) C_500 quasi-static hysteresis
    ax = axes[0]
    ax.plot(d["mu_up"], d["up_dimer_amp"], color=BLUE, lw=1.6, label="Up (from PM)")
    ax.plot(d["mu_down"], d["dn_alt_dimer_amp"], color=VERMILION, ls="--", lw=1.4, label="Down (alt kick)")
    ax.plot(d["mu_down"], d["dn_rnd_dimer_amp"], color=GREEN, ls=":", lw=1.4, label="Down (rnd kick)")
    ax.axvline(mu_p, color=GREEN, lw=0.8, ls="--", alpha=0.6)
    ax.axvline(mu_br, color=VERMILION, lw=0.8, ls="--", alpha=0.6)
    ax.text(mu_p + 0.012, 0.72, "$\\mu_{\\mathrm{P}}$", fontsize=6.5, color=GREEN)
    ax.text(mu_br - 0.012, 0.69, "$\\mu_{\\mathrm{bridge}}$", fontsize=6.5, color=VERMILION, ha="right")
    ax.set_xlim(0.05, 0.80)
    ax.set_ylim(-0.04, 0.90)
    ax.set_xlabel("Baseline bias $\\mu$")
    ax.set_ylabel("$\\overline{|W_i - W_{i+1}|}$")
    ax.set_title("(a) $C_{500}$ hysteresis", loc="left", pad=4)
    ax.legend(loc="center", frameon=True, framealpha=0.85, fontsize=6.1)

    # (b) Ensemble-resolved cut density p_cut vs mu across P_500, P_2000, P_8000
    ax = axes[1]
    ens_colors = {"Uniform": BLUE, "Log-unif": ORANGE, "Near-homog": GREEN}
    size_markers = {500: "o", 2000: "s", 8000: "^"}
    for k_e, ename in enumerate(ens_names):
        col = ens_colors[ename]
        for i_n, n_v in enumerate(sizes):
            mk = size_markers.get(int(n_v), "o")
            y = by_pcut[i_n, :, k_e]
            ok = np.isfinite(y)
            if ename == "Near-homog" and i_n == 0:
                ax.plot(mu_vals[ok], y[ok], color=col, marker=mk, ms=3.8, lw=0.0, alpha=0.9, zorder=4)
                ge25 = ok & (mu_vals >= 0.24)
                ax.plot(mu_vals[ge25], y[ge25], color=col, lw=0.9, alpha=0.9, zorder=3)
            else:
                ax.plot(mu_vals[ok], y[ok], color=col, marker=mk, ms=3.8, lw=0.9 if i_n == 0 else 0.0, alpha=0.9)
    ax.annotate(
        "$P_{500}$ only",
        xy=(0.20, 0.499),
        xytext=(0.214, 0.499),
        fontsize=5.2,
        color=GREEN,
        ha="left",
        va="center",
    )
    ax.axvline(mu_p, color=GRAY, lw=0.7, ls="--", alpha=0.6)
    ax.set_xlabel("Baseline bias $\\mu$")
    ax.set_ylabel("Cut density $p_{\\mathrm{cut}}$")
    ax.set_ylim(-0.03, 0.55)
    ax.set_xticks(mu_vals)
    ax.set_title("(b) Ensemble-resolved $p_{\\mathrm{cut}}$", loc="left", pad=4)
    size_handles = [
        plt.Line2D([0], [0], color="black", marker=size_markers[int(n_v)], ls="none", ms=3.6, label=f"$P_{{{int(n_v)}}}$")
        for n_v in sizes
    ]
    ens_handles = [plt.Line2D([0], [0], color=ens_colors[e], lw=1.3, label=e) for e in ens_names]
    leg1 = ax.legend(handles=ens_handles, loc="upper right", frameon=True, framealpha=0.85, fontsize=5.9)
    ax.add_artist(leg1)
    ax.legend(handles=size_handles, loc="lower left", frameon=True, framealpha=0.85, fontsize=5.8)

    # (c) S_max / N vs N showing decay to 0 on fragmented ensembles vs 1 on unbroken chain
    ax = axes[2]
    curves = [
        ("Near-homog", 0.25, GREEN, "-", "o", "Near-homog $\\geq 0.25$,\nUnif. $0.45$"),
        ("Uniform", 0.35, BLUE, "--", "s", "Uniform $\\mu=0.35$"),
        ("Uniform", 0.25, SKY, "-.", "s", "Uniform $\\mu=0.25$"),
        ("Log-unif", 0.45, VERMILION, "-", "^", "Log-unif $\\mu=0.45$"),
        ("Log-unif", 0.35, ORANGE, "--", "^", "Log-unif $\\mu=0.35$"),
        ("Log-unif", 0.25, PURPLE, ":", "^", "Log-unif $\\mu=0.25$"),
    ]
    for ename, mu_t, col, ls, mk, lab in curves:
        k_e = ens_names.index(ename)
        j_m = int(np.argmin(np.abs(mu_vals - mu_t)))
        if abs(float(mu_vals[j_m]) - mu_t) > 1e-6:
            continue
        y = by_smax[:, j_m, k_e]
        ax.plot(sizes, y, color=col, ls=ls, marker=mk, ms=3.8, lw=1.25, label=lab)
    ax.set_xscale("log")
    ax.set_xticks(sizes)
    ax.set_xticklabels([str(int(s)) for s in sizes])
    ax.minorticks_off()
    ax.set_ylim(-0.04, 1.11)
    ax.set_xlabel("Chain length $N$")
    ax.set_ylabel("$S_{\\max}/N$")
    ax.set_title("(c) Finite-size diagnostics", loc="left", pad=4)
    ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.99, 0.91),
        frameon=True,
        framealpha=0.92,
        fontsize=5.0,
        borderpad=0.3,
        labelspacing=0.28,
        handlelength=1.45,
    )

    fig.tight_layout(w_pad=1.35)
    fig.savefig(figdir / "fig3_hysteresis_and_fss.pdf", bbox_inches="tight", dpi=600)
    plt.close(fig)


def make_fig4(outdir: Path, figdir: Path) -> None:
    d = np.load(outdir / "data_exp04.npz")
    u_flory = float(d["u_flory"])
    u_pad = float(d["u_padovan"])

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.55))

    # (a) Theorem 6 exact greedy matching agreement vs sigma
    ax = axes[0]
    ax.plot(d["p30_trap_sigmas"], d["p30_trap_greedy"], color=BLUE, marker="o", ms=3.8, label="$P_{30}$ trap")
    ax.plot(d["p30_resc_sigmas"], d["p30_resc_greedy"], color=VERMILION, marker="s", ms=3.8, ls="--", label="$P_{30}$ self-sat.")
    ax.plot(d["k4_trap_sigmas"], d["k4_trap_greedy"], color=GREEN, marker="^", ms=3.8, ls="-.", label="$K_4$ trap")
    ax.plot(d["c6_resc_sigmas"], d["c6_resc_greedy"], color=ORANGE, marker="D", ms=3.3, ls=":", label="$C_6$ self-sat.")
    ax.set_xscale("log")
    ax.set_ylim(-0.04, 1.28)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Separation exponent $\\sigma$")
    ax.set_ylabel("Exact greedy fraction")
    ax.set_title("(a) Greedy selection (Thm. 8)", loc="left", pad=4)
    ax.legend(
        loc="upper center",
        ncol=2,
        frameon=True,
        framealpha=0.92,
        fontsize=5.6,
        columnspacing=0.9,
        labelspacing=0.35,
        borderaxespad=0.3,
        handlelength=1.8,
    )

    # (b) Flory RSA defect crossover u_N(sigma)
    ax = axes[1]
    sizes = d["rsa_sizes"]
    sigs = d["rsa_sigmas"]
    cols = [SKY, BLUE, VERMILION]
    mks = ["o", "s", "^"]
    for i_n, n_v in enumerate(sizes):
        ax.errorbar(
            sigs,
            d["rsa_u"][i_n],
            yerr=d["rsa_u_sem"][i_n],
            color=cols[i_n % len(cols)],
            marker=mks[i_n % len(mks)],
            ms=3.6,
            capsize=1.8,
            lw=1.2,
            label=f"$P_{{{int(n_v)}}}$",
        )
    ax.axhline(u_flory, color="black", ls="--", lw=1.1)
    ax.axhline(u_pad, color=GRAY, ls=":", lw=1.2)
    ax.text(0.011, u_flory + 0.004, f"Flory $e^{{-2}}={u_flory:.4f}$", fontsize=5.6, color="black", ha="left", va="bottom")
    ax.text(0.011, u_pad + 0.004, f"Parry / flat ${u_pad:.4f}$", fontsize=5.6, color=GRAY, ha="left", va="bottom")
    ax.set_xscale("log")
    ax.set_ylim(0.052, 0.198)
    ax.set_xlabel("Separation exponent $\\sigma$")
    ax.set_ylabel("Unmatched fraction $u_N$")
    ax.set_title("(b) Crossover to Flory RSA", loc="left", pad=4)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.0)

    # (c) Fixed-sigma length scaling: global exact greedy vs local edgewise overlap
    ax = axes[2]
    dc = np.load(outdir / "data_exp05_fig4c.npz")
    sc_n = dc["sizes"]
    ax.plot(sc_n, dc["trap_sig5_ov"], color=GREEN, marker="^", ms=3.8, ls="-", label="Trap $\\sigma=5$: edgewise")
    ax.plot(sc_n, dc["trap_sig1_ov"], color=SKY, marker="o", ms=3.6, ls="-", label="Trap $\\sigma=1$: edgewise")
    ax.plot(sc_n, dc["trap_sig5_exact"], color=VERMILION, marker="D", ms=3.2, ls="--", label="Trap $\\sigma=5$: exact")
    ax.plot(sc_n, dc["trap_sig1_exact"], color=BLUE, marker="s", ms=3.5, ls="--", label="Trap $\\sigma=1$: exact")
    ax.plot(sc_n, dc["selfsat_sig1_mm"], color=GRAY, marker="x", ms=3.8, ls=":", lw=1.2, label="Self-sat. $\\sigma=1$: MM")
    ax.set_xscale("log")
    ax.set_xticks(sc_n)
    ax.set_xticklabels([str(int(s)) for s in sc_n])
    ax.minorticks_off()
    ax.set_ylim(-0.05, 1.40)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Chain length $N$")
    ax.set_ylabel("Agreement / MM fraction")
    ax.set_title("(c) Fixed-$\\sigma$ length scaling", loc="left", pad=4)
    ax.legend(
        loc="upper center",
        ncol=2,
        frameon=True,
        framealpha=0.92,
        fontsize=5.0,
        columnspacing=0.7,
        labelspacing=0.32,
        borderaxespad=0.3,
        handlelength=1.55,
    )

    fig.tight_layout(w_pad=1.35)
    fig.savefig(figdir / "fig4_greedy_and_rsa.pdf", bbox_inches="tight", dpi=600)
    plt.close(fig)


def main(outdir: Path | None = None) -> None:
    if outdir is None:
        parser = argparse.ArgumentParser(description="Generate Figures 1-4 from outputs/*.npz.")
        parser.add_argument("--outdir", type=str, default=str(Path(__file__).resolve().parent / "outputs"))
        args = parser.parse_args()
        outdir = Path(args.outdir)
    outdir = Path(outdir)
    figdir = outdir / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    make_fig1(figdir)
    make_fig2(outdir, figdir)
    make_fig3(outdir, figdir)
    make_fig4(outdir, figdir)
    print(f"Saved 4 figures to {figdir}/", flush=True)


if __name__ == "__main__":
    main()
