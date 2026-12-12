# Draws Figure 1 (rbm.png) or Figure 2 (rnn.png) of the report.
#
# For the dataset and each model size, computes the energy and specific heat per spin at
# every temperature from the sampled configurations, and plots both against T. The
# dataset's values are computed from its configurations the same way, not read from its
# energy and heat columns.
# Reads data/mcmc/ and data/<model>_generated/; writes report/figures/.
# Run from the repository root: python src/plot_models.py

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import glob


# --- Configuration ---

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",  # Computer Modern (TeX) fonts for math
    "axes.labelsize": 12,
    "font.size": 10,
    "legend.fontsize": 10,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10
})

# CHANGE HERE: folders to plot (folder -> legend label) and the output file. This block
# draws the RBM figure; comment it out and uncomment the next one for the RNN figure.
DIRECTORIES = {
    "./data/mcmc": r"$\text{Dataset}$",
    "./data/rbm_model1_generated": r"$\mathrm{n_{hidden}=8}$",
    "./data/rbm_model2_generated": r"$\mathrm{n_{hidden}=16}$",
    "./data/rbm_model3_generated": r"$\mathrm{n_{hidden}=32}$",
}
FIGURE_NAME = "rbm.png"

# DIRECTORIES = {
#     "./data/mcmc": r"$\text{Dataset}$",
#     "./data/rnn_model1_generated": r"$\mathrm{n_{hidden}=8}$",
#     "./data/rnn_model2_generated": r"$\mathrm{n_{hidden}=16}$",
#     "./data/rnn_model3_generated": r"$\mathrm{n_{hidden}=32}$",
# }
# FIGURE_NAME = "rnn.png"

# Reference data, drawn in black
REF_DIR = "./data/mcmc"

OUTPUT_DIR = "./report/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# --- Physics ---

def total_energy(spins_2d, J=1.0):
    """Total energy of one L x L configuration, with periodic boundaries.

    Pairing each site with its right and lower neighbour counts every bond once.
    """
    right_neighbors = np.roll(spins_2d, -1, axis=1)
    down_neighbors = np.roll(spins_2d, -1, axis=0)
    interaction = spins_2d * (right_neighbors + down_neighbors)
    return -J * np.sum(interaction)


def compute_observables(df, J=1.0):
    """Observables for one temperature from its sampled configurations.

    Returns (T, mean energy, energy standard deviation, specific heat, spin count,
    sample count). The specific heat C = Var(E) / T^2 is for the whole lattice; it is
    divided by the spin count when plotted.
    """
    T = df['temp'].iloc[0]

    spin_cols = [c for c in df.columns if c.startswith('spin_')]
    n_spins = len(spin_cols)
    L = int(np.sqrt(n_spins))

    spin_matrix = df[spin_cols].values

    # Energy of each sample
    energies = []
    for i in range(len(spin_matrix)):
        config = spin_matrix[i].reshape(L, L)
        E = total_energy(config, J)
        energies.append(E)

    energies = np.array(energies)
    n_samples = len(energies)

    avg_E = np.mean(energies)
    std_E = np.std(energies)

    specific_heat = (std_E ** 2) / (T**2)

    return T, avg_E, std_E, specific_heat, n_spins, n_samples


# --- Data processing ---

def process_directory(directory):
    """Reads all CSVs in a directory and returns one row of observables per temperature, sorted by T."""
    pattern = os.path.join(directory, "*.csv")
    files = glob.glob(pattern)

    if not files:
        print(f"Warning: No files found in {directory}")
        return None

    print(f"Processing {directory} ({len(files)} files)...")
    results = []

    for filepath in sorted(files):
        try:
            df = pd.read_csv(filepath)
            T, E_mean, E_std, Cv, N, M = compute_observables(df)

            results.append({
                "temp": T,
                "energy_mean": E_mean,
                "energy_std": E_std,
                "heat": Cv,
                "N": N,
                "num_samples": M
            })
        except Exception as e:
            print(f"  Error reading {filepath}: {e}")

    res_df = pd.DataFrame(results)
    if not res_df.empty:
        res_df = res_df.sort_values("temp")
    return res_df


# Results for each folder, keyed by legend label
all_datasets = {}

for folder, legend_name in DIRECTORIES.items():
    df_result = process_directory(folder)

    if df_result is not None:
        all_datasets[legend_name] = df_result

# Legend label of the reference data, used to style it differently
ref_label = DIRECTORIES.get(REF_DIR, None)


# --- Plotting ---

def plot_side_by_side(datasets, filename="observables_comparison.png"):
    """Plots energy (left) and specific heat (right) per spin against T and saves the figure."""
    if not datasets:
        print("No datasets to plot.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    colors = plt.cm.tab10.colors

    # Onsager's critical temperature for the infinite 2D lattice
    Tc = 2.269

    # Left panel: energy per spin
    ax1 = axes[0]

    ax1.axvline(x=Tc, color='grey', linestyle=':', linewidth=2, label=r'$T_c \approx 2.269$')

    for i, (label, df) in enumerate(datasets.items()):
        # Reference data in black with a solid line, drawn on top; models dashed
        if label == ref_label:
            color = "black"
            fmt = "o-"
            zorder = 10
        else:
            color = colors[i % len(colors)]
            fmt = "o--"
            zorder = 5

        temp = df["temp"].values
        N = df["N"].values[0]

        y_energy = df["energy_mean"].values / N
        # Error bar: standard error of the mean, per spin
        y_err = (df["energy_std"].values / np.sqrt(df["num_samples"].values)) / N

        ax1.errorbar(temp, y_energy, yerr=y_err, fmt=fmt, capsize=3,
                     label=label, color=color, alpha=0.8, zorder=zorder)

    ax1.set_title(r"Average Energy vs. Temperature")
    ax1.set_xlabel(r"$T$")
    ax1.set_ylabel(r"$E$")
    ax1.grid(True, linestyle='--', alpha=0.4)
    ax1.legend()

    # Right panel: specific heat per spin
    ax2 = axes[1]

    ax2.axvline(x=Tc, color='grey', linestyle=':', linewidth=2, label=r'$T_c \approx 2.269$')

    for i, (label, df) in enumerate(datasets.items()):
        if label == ref_label:
            color = "black"
            line_style = "-"
            zorder = 10
        else:
            color = colors[i % len(colors)]
            line_style = "--"
            zorder = 5

        temp = df["temp"].values
        N = df["N"].values[0]

        y_heat = df["heat"].values / N

        ax2.plot(temp, y_heat, linestyle=line_style, color=color, alpha=0.6, zorder=zorder)
        ax2.scatter(temp, y_heat, s=30, label=label, color=color, zorder=zorder)

    ax2.set_title(r"Specific Heat vs. Temperature")
    ax2.set_xlabel(r"$T$")
    ax2.set_ylabel(r"$C_V$")
    ax2.grid(True, linestyle='--', alpha=0.4)
    ax2.legend()

    plt.tight_layout()

    save_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved combined plot: {save_path}")
    plt.show()


plot_side_by_side(all_datasets, filename=FIGURE_NAME)
