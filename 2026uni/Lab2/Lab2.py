"""
Experiment 2: Zeeman effect on the Cd 643.8 nm line (Fabry-Perot, t = 3 mm)

Usage:   python zeeman_analysis.py
Needs:   pip install numpy matplotlib
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ---------------- constants ----------------
H = 6.62607015e-34          # J s
C = 2.99792458e8            # m/s
E = 1.602176634e-19         # C
T_FP = 3.0e-3               # m, Fabry-Perot spacing
MU_B_TH = 9.2740100657e-24  # J/T

# ---------------- measurements (from Lab2.xlsx) ----------------
# 3.1 field calibration
I_CAL = [1.01, 2.04, 3.09, 4.01, 5, 6.02, 7.07, 8.13, 9.12, 10.01]   # A
B_CAL = [-44, -95, -148, -198, -245, -293, -343, -393, -432, -463]   # mT

# ring radii without magnetic field
R0 = [3.4534, 6.268665, 8.19392, 9.75849, 11.187745, 12.48494]

# 3.2 longitudinal effect:  current (A): (r_a list, r_b list), n = 1, 2, 3, ...
RINGS = {
    5.15: ([3.834545, 6.501475, 8.39759],
           [3.112555, 6.052905, 8.066045]),
    6.10: ([3.917315, 6.516975, 8.443315, 9.953325],
           [2.9574, 6.011675, 7.99025, 9.584115]),
    7.02: ([3.95529, 6.55433, 8.441455, 10.058725],
           [2.937715, 5.989045, 8.00792, 9.716175]),
    8.00: ([4.04674, 6.57138, 8.46951],
           [2.8799, 5.94642, 7.94623]),
    9.11: ([3.989545, 6.54131, 8.40317, 10.134365],
           [2.849985, 5.928285, 7.97568, 9.61496]),
    10.02: ([4.05263, 6.70282, 8.439905, 9.977195],
           [2.8396, 5.904415, 7.95026, 9.607055]),
}


def mean_err(x):
    """Mean and standard error of the mean."""
    x = np.asarray(x, float)
    return x.mean(), x.std(ddof=1) / np.sqrt(x.size)


def linfit(x, y):
    """Least-squares line y = m x + q, with standard errors and R^2."""
    (m, q), cov = np.polyfit(x, y, 1, cov=True)
    res = y - (m * x + q)
    r2 = 1 - np.sum(res**2) / np.sum((y - y.mean())**2)
    return m, np.sqrt(cov[0, 0]), q, np.sqrt(cov[1, 1]), r2


def main():
    I_cal = np.array(I_CAL)
    B_cal = np.abs(B_CAL) * 1e-3     # T (sign only reflects probe/field direction)
    r0 = np.array(R0)
    rings = {I: (np.array(ra), np.array(rb)) for I, (ra, rb) in RINGS.items()}

    # ===== 3.1 magnetic field calibration =====
    m, dm, q, dq, r2 = linfit(I_cal, B_cal * 1e3)
    cal = np.poly1d([m * 1e-3, q * 1e-3])        # B(I) in T, from the linear fit
    print("=== 3.1 Field calibration ===")
    print(f"Linear fit: B = ({m:.2f} +/- {dm:.2f}) I + ({q:.1f} +/- {dq:.1f}) mT, R^2 = {r2:.4f}\n")

    # ===== zero-field rings =====
    D0 = np.diff(r0**2)
    D0m, D0e = mean_err(D0)
    print("=== Rings at B = 0 ===")
    for i, d in enumerate(D0, 1):
        print(f"Delta_{i} = r{i+1}^2 - r{i}^2 = {d:.3f}")
    print(f"<Delta> = {D0m:.2f} +/- {D0e:.2f}\n")

    # ===== 3.2 longitudinal Zeeman effect =====
    print("=== 3.2 Longitudinal Zeeman effect ===")
    rows = []
    for current in sorted(rings):
        ra, rb = rings[current]
        delta = ra**2 - rb**2                                      # eq. (9)
        Delta = np.concatenate([np.diff(ra**2), np.diff(rb**2)])   # eq. (8)
        d, de = mean_err(delta)
        D, De = mean_err(Delta)
        dnu = C / (2 * T_FP) * d / D                               # eq. (10)
        dnu_e = dnu * np.hypot(de / d, De / D)
        # nu_a - nu_b separates the two sigma lines: h*dnu = 2 mu_B B,
        # so the shift from the unsplit line (eq. 3) is dE = h*dnu/2
        dE = H * dnu / 2
        dE_e = H * dnu_e / 2
        B = float(cal(current))
        rows.append((current, B, d, de, D, De, dnu, dnu_e, dE, dE_e))

        print(f"\nI = {current:.2f} A")
        print("  n     r_a      r_b    delta_n")
        for n, (a, b, x) in enumerate(zip(ra, rb, delta), 1):
            print(f"  {n}  {a:7.3f}  {b:7.3f}  {x:7.3f}")
        print("  Delta_a:", np.round(np.diff(ra**2), 3))
        print("  Delta_b:", np.round(np.diff(rb**2), 3))

    I, B, d, de, D, De, dnu, dnu_e, dE, dE_e = map(np.array, zip(*rows))

    print("\n=== Summary ===")
    print(" I(A)  B(mT)      delta            Delta          dnu(GHz)       dE(ueV)    mu_B point (1e-24 J/T)")
    for k in range(len(I)):
        print(f"{I[k]:5.2f}  {B[k]*1e3:5.0f}  {d[k]:6.2f} +/- {de[k]:4.2f}  "
              f"{D[k]:6.2f} +/- {De[k]:4.2f}  {dnu[k]/1e9:5.2f} +/- {dnu_e[k]/1e9:4.2f}  "
              f"{dE[k]/E*1e6:5.1f} +/- {dE_e[k]/E*1e6:3.1f}   {dE[k]/B[k]*1e24:6.2f}")

    # ===== Bohr magneton =====
    slope, slope_e, icpt, icpt_e, R2 = linfit(B, dE)

    print("\n=== Bohr magneton ===")
    print(f"Best fit: mu_B = ({slope*1e24:.2f} +/- {slope_e*1e24:.2f}) e-24 J/T "
          f"= ({slope/E*1e5:.2f} +/- {slope_e/E*1e5:.2f}) e-5 eV/T, "
          f"deviation {100*(slope-MU_B_TH)/MU_B_TH:+.1f} % "
          f"({abs(slope-MU_B_TH)/slope_e:.1f} sigma)")
    print(f"Intercept = ({icpt/E*1e6:.1f} +/- {icpt_e/E*1e6:.1f}) ueV, R^2 = {R2:.3f}")
    print(f"Theory: mu_B = {MU_B_TH*1e24:.3f} e-24 J/T = {MU_B_TH/E*1e5:.3f} e-5 eV/T")

    # ===== plots =====
    box = dict(boxstyle="round", facecolor="white", edgecolor="0.7")

    # graph 1: magnetic field calibration
    fig1, ax1 = plt.subplots(figsize=(7, 5))
    x = np.linspace(0, 10.2, 200)
    ax1.plot(I_cal, B_cal * 1e3, "o", label="measurements")
    ax1.plot(x, m * x + q, "-", label="best fit")
    ax1.set(xlabel="I (A)", ylabel="|B| (mT)")
    ax1.text(0.97, 0.05, rf"$B = ({m:.2f} \pm {dm:.2f})\,I + ({q:.1f} \pm {dq:.1f})$",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=12, bbox=box)

    # graph 2: Zeeman energy shift (dE in micro-eV, B in mT)
    fig2, ax2 = plt.subplots(figsize=(7, 5))
    toE = 1e6 / E
    xb = np.linspace(0, B.max() * 1.05, 100)
    k, dk = slope * toE * 1e-3, slope_e * toE * 1e-3     # slope per mT
    c, dc = icpt * toE, icpt_e * toE
    ax2.errorbar(B * 1e3, dE * toE, yerr=dE_e * toE, fmt="o", capsize=4, label="measurements")
    ax2.plot(xb * 1e3, (slope * xb + icpt) * toE, "-", label="best fit")
    ax2.plot(xb * 1e3, MU_B_TH * xb * toE, "--", color="k", label=r"theory $\mu_B B$")
    ax2.set(xlabel="B (mT)", ylabel=r"$\Delta E$ ($\mu$eV)")
    ax2.text(0.97, 0.05, rf"$\Delta E = ({k:.3f} \pm {dk:.3f})\,B + ({c:.1f} \pm {dc:.1f})$",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=12, bbox=box)

    for fig, ax, name in ((fig1, ax1, "calibration.png"), (fig2, ax2, "zeeman.png")):
        ax.grid(True,alpha=0.3)
        ax.legend(loc="upper left")
        fig.tight_layout()
        plt.savefig(Path(__file__).with_name(name), dpi=300)
    plt.show()


if __name__ == "__main__":
    main()