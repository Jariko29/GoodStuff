from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def read_spectrum(file_name):
    mes = []
    with Path(__file__).with_name(file_name).open() as f:
        for line in f:
            mes.append(int(line.strip()))
    return mes

#------------------------------------------------------------------------
#2.1 Μελέτη της απόδοσης του ανιχνευτή G-M
#------------------------------------------------------------------------
sr_count = [439,483,437]
co_count = [1306,1341,1314]
V_sr = [775, 800, 825]
V_co = [1025, 1050, 1075]



plt.figure(figsize=(8,6))
plt.scatter(V_sr, sr_count, color='blue', label='Sr-90')
sr_slope, sr_intercept = np.polyfit(V_sr, sr_count, 1)
plt.plot(V_sr, sr_slope * np.asarray(V_sr) + sr_intercept,
         color='blue', linestyle='--')
plt.text(0.05, 0.95, f'y = {sr_slope:.2f}x + {sr_intercept:.2f}',
         transform=plt.gca().transAxes, va='top')
plt.xlabel('Voltage (V)')
plt.ylabel('Count')
plt.legend()
plt.grid(True,alpha=0.4)
plt.savefig(Path(__file__).with_name("slope of Sr-90.png"))

plt.figure(figsize=(8,6))
plt.scatter(V_co, co_count, color='red', label='Co-60')
co_slope, co_intercept = np.polyfit(V_co, co_count, 1)
plt.plot(V_co, co_slope * np.asarray(V_co) + co_intercept,
         color='red', linestyle='--')
plt.text(0.05, 0.95, f'y = {co_slope:.2f}x + {co_intercept:.2f}',
         transform=plt.gca().transAxes, va='top')
plt.xlabel('Voltage (V)')
plt.ylabel('Count')
plt.legend()
plt.grid(True,alpha=0.4)
plt.savefig(Path(__file__).with_name("slope of Co-60.png"))
#------------------------------------------------------------------------
#2.2 Μελέτη στατιστικής κατανομής Gauss
#------------------------------------------------------------------------
Gauss = read_spectrum("Gauss.txt")
k = 1 + np.log2(len(Gauss))
paxos = max(Gauss) - min(Gauss)
bin_width = paxos / k
print(bin_width)
bin_edges = np.histogram_bin_edges(Gauss, bins=int(k))

mu = np.mean(Gauss)
sigma = np.std(Gauss, ddof=0)

plt.figure(figsize=(10,8))
counts, edges, _ = plt.hist(Gauss, bins=bin_edges, color='lightgreen',
                            edgecolor='black')

x = np.linspace(min(bin_edges), max(bin_edges), 500)
gaussian_counts = len(Gauss) * (edges[1] - edges[0]) / (sigma * np.sqrt(2 * np.pi)) * \
np.exp(-0.5 * ((x - mu) / sigma) ** 2)
plt.plot(x, gaussian_counts, color='darkgreen', linewidth=2,label=f'Gauss: μ={mu:.2f}, σ={sigma:.2f}')

expected_sigma = np.sqrt(mu)
sigma_difference = abs(sigma - expected_sigma)
relative_difference = 100 * sigma_difference / expected_sigma

print(f'Μέση τιμή μ = {mu:.2f}')
print(f'Εύρος σ = {sigma:.2f}')
print(f'Αναμενόμενο σ = √μ = {expected_sigma:.2f}')
print(f'Απόκλιση = {sigma_difference:.2f} ({relative_difference:.2f}%)')
plt.text(0.05, 0.95,
         f'μ = {mu:.2f}\nσ = {sigma:.2f}\n√μ = {expected_sigma:.2f}',
         transform=plt.gca().transAxes, va='top')
plt.xticks(bin_edges, [f'{edge:g}' for edge in bin_edges],
           rotation=45, ha='right')
plt.xlabel('Radiation Count')
plt.ylabel('Frequency')
plt.grid(True,alpha=0.4)
plt.savefig(Path(__file__).with_name("Gauss of Co-60.png"))

#------------------------------------------------------------------------
#2.3 Μελέτη απορρόφησης ακτινοβολίας από την ύλη
#------------------------------------------------------------------------
I0 = 2780 / 400
time = 200
Fe_count = np.asarray([1181,1166,889,752,699,453], dtype=float)
Fe_I = Fe_count / time
Fe_x = [0.80501, 1.60957, 5.62649, 9.51111, 13.40231, 21.1721]
Al_count = np.asarray([1129, 1052, 783, 681, 608], dtype=float)
Al_I = Al_count / time
Al_x = [1.42653, 2.75742, 6.72458, 9.37097, 12.55463]

attenuation_series = [
    ("Fe", Fe_x, Fe_I, "#FB4848"),
    ("Al", Al_x, Al_I, "#532CFF"),
]
attenuation_coefficients = {}
half_value_coefficients = {}
half_intensity = I0 / 2

plt.figure(figsize=(8, 6))
for material, thickness, intensity, color in attenuation_series:
    thickness = np.asarray(thickness)
    point_coefficients = np.log(I0 / intensity) / thickness
    slope, intercept = np.polyfit(
        np.concatenate(([0.0], thickness)),
        np.log(np.concatenate(([I0], intensity))),
        1,
    )
    coefficient = -slope
    attenuation_coefficients[material] = coefficient

    measured_thickness = np.concatenate(([0.0], thickness))
    measured_intensity = np.concatenate(([I0], intensity))
    crossing_indices = np.flatnonzero(measured_intensity <= half_intensity)
    if crossing_indices.size == 0:
        raise ValueError(f"{material} measurements do not reach half the initial intensity")
    upper_index = crossing_indices[0]
    lower_index = upper_index - 1
    log_intensity = np.log(measured_intensity)
    half_thickness = measured_thickness[lower_index] + (
        (np.log(half_intensity) - log_intensity[lower_index])
        * (measured_thickness[upper_index] - measured_thickness[lower_index])
        / (log_intensity[upper_index] - log_intensity[lower_index])
    )
    half_value_coefficient = np.log(2) / half_thickness
    half_value_coefficients[material] = half_value_coefficient

    print(
        f"{material}: average pointwise attenuation coefficient = "
        f"{np.mean(point_coefficients):.6f} cm²/g; "
        f"semilog-fit coefficient = {coefficient:.6f} cm²/g"
    )
    print(
        f"{material}: I₀/2 = {half_intensity:.3f} counts/s at "
        f"x₁/₂ = {half_thickness:.5f} g/cm²; "
        f"μ = ln(2)/x₁/₂ = {half_value_coefficient:.6f} cm²/g"
    )

    fit_thickness = np.linspace(0, max(thickness), 100)
    plt.semilogy(
        measured_thickness,
        measured_intensity,
        "o",
        color=color,
    )
    plt.semilogy(
        fit_thickness,
        np.exp(intercept + slope * fit_thickness),
        color=color,
        label=f"{material} (μ={coefficient:.4f} cm²/g)",
    )
    plt.semilogy(
        half_thickness,
        half_intensity,
        marker="x",
        markersize=8,
        color=color,
        linestyle="none",
        label=f"{material} half value (x={half_thickness:.2f})",
    )

plt.axhline(half_intensity, color="gray", linestyle=":", label="I₀/2")
plt.xlabel("Surface density (g/cm²)")
plt.ylabel("Radiation intensity (counts/s)")
plt.grid(True, which="both", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(Path(__file__).with_name("attenuation_intensity_vs_thickness.png"), dpi=300)

plt.figure(figsize=(8, 6))
materials = list(attenuation_coefficients)
positions = np.arange(len(materials))
bar_width = 0.35
fit_bars = plt.bar(
    positions - bar_width / 2,
    [attenuation_coefficients[material] for material in materials],
    bar_width,
    label="Semilog fit",
    color="#1489a5",
)
half_value_bars = plt.bar(
    positions + bar_width / 2,
    [half_value_coefficients[material] for material in materials],
    bar_width,
    label="Half-value method",
    color="#e09f3e",
)
plt.bar_label(fit_bars, fmt="%.4f")
plt.bar_label(half_value_bars, fmt="%.4f")
plt.xticks(positions, materials)
plt.ylabel("Attenuation coefficient (cm²/g)")
plt.xlabel("Absorber material")
plt.grid(True, axis="y", alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig(Path(__file__).with_name("attenuation_coefficient_by_material.png"), dpi=300)


print('\nfin\n')