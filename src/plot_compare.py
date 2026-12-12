# Draws Figure 3 (compare.png) of the report: RBM vs. RNN at each hidden-layer size.
#
# A 2 x 3 grid with energy (top) and specific heat (bottom) per spin against T, one column
# per model size. Each panel shows the dataset, the RBM and the RNN. Observables are
# computed from the sampled configurations as in plot_models.py.
# Reads data/mcmc/ and data/{rbm,rnn}_model{1,2,3}_generated/; writes report/figures/.
# Run from the repository root: python src/plot_compare.py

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
    "legend.fontsize": 8,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10
})

# Reference data, drawn in every panel
REF_DIR = "./data/mcmc"
REF_LABEL = r"$\mathrm{Dataset}$"

# One entry per column: (RBM folder, RNN folder, column title)
COLUMN_CONFIGS = [
    ("./data/rbm_model1_generated", "./data/rnn_model1_generated", r"$\mathrm{n_{hidden}=8}$"),
    ("./data/rbm_model2_generated", "./data/rnn_model2_generated", r"$\mathrm{n_{hidden}=16}$"),
    ("./data/rbm_model3_generated", "./data/rnn_model3_generated", r"$\mathrm{n_{hidden}=32}$"),
]

# Legend label for each folder
LEGEND_MAP = {
    "./data/mcmc": REF_LABEL,
    "./data/rbm_model1_generated": r"$\mathrm{RBM}$",
    "./data/rbm_model2_generated": r"$\mathrm{RBM}$",
    "./data/rbm_model3_generated": r"$\mathrm{RBM}$",
    "./data/rnn_model1_generated": r"$\mathrm{RNN}$",
    "./data/rnn_model2_generated": r"$\mathrm{RNN}$",
    "./data/rnn_model3_generated": r"$\mathrm{RNN}$",
}

OUTPUT_DIR = "./report/figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# --- Physics (same as plot_models.py) ---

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
        # Skip folders with no CSV files
        return None

    print(f"Processing {directory}...")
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
            print(f"Error: {e}")

    res_df = pd.DataFrame(results)
    if not res_df.empty:
        res_df = res_df.sort_values("temp")
    return res_df


# Results already computed, keyed by folder
data_cache = {}


def get_data(path):
    """Observables for one folder, cached because the dataset appears in every column."""
    if path in data_cache:
        return data_cache[path]
    df = process_directory(path)
    if df is not None:
        data_cache[path] = df
    return df


# --- Plotting ---

# CHANGE HERE: output filename (saved in OUTPUT_DIR)
def plot_grid_2x3(filename="compare.png"):
    """Plots energy (top) and specific heat (bottom) per spin for each model size and saves the figure."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharex=True)

    # Onsager's critical temperature for the infinite 2D lattice
    Tc = 2.269

    # One column per model size
    for col_idx, (rbm_path, rnn_path, model_name) in enumerate(COLUMN_CONFIGS):

        # Dataset, RBM and RNN in every panel of this column
        paths_to_plot = [REF_DIR, rbm_path, rnn_path]

        ax_energy = axes[0, col_idx]  # top row
        ax_heat = axes[1, col_idx]  # bottom row

        for ax in [ax_energy, ax_heat]:
            ax.axvline(x=Tc, color='grey', linestyle=':', linewidth=2, label=r'$T_c$')

        for path in paths_to_plot:
            df = get_data(path)
            if df is None:
                continue

            label = LEGEND_MAP.get(path, path)

            # Dataset in black with a solid line, drawn on top. Models are dashed and
            # coloured by type, taken from the folder name.
            if path == REF_DIR:
                color = 'black'
                marker_fmt = 'o-'
                zorder = 10
                alpha = 0.9
            elif "rbm" in path:
                color = 'tab:blue'
                marker_fmt = 'o--'
                zorder = 5
                alpha = 0.7
            elif "rnn" in path:
                color = 'tab:red'
                marker_fmt = 'o--'
                zorder = 5
                alpha = 0.7

            # Per-spin values; the energy error bar is the standard error of the mean
            temp = df["temp"].values
            N = df["N"].values[0]
            y_energy = df["energy_mean"].values / N
            y_err_energy = (df["energy_std"].values / np.sqrt(df["num_samples"].values)) / N
            y_heat = df["heat"].values / N

            ax_energy.errorbar(temp, y_energy, yerr=y_err_energy, fmt=marker_fmt,
                               color=color, label=label, zorder=zorder, capsize=3, markersize=4)

            # marker_fmt[1:] is the line style and marker_fmt[0] the marker
            ax_heat.plot(temp, y_heat, linestyle=marker_fmt[1:], color=color, alpha=alpha, zorder=zorder)
            ax_heat.scatter(temp, y_heat, marker=marker_fmt[0], color=color, label=label, zorder=zorder, s=20)

        ax_energy.set_title(f"Energy for {model_name}")
        ax_heat.set_title(f"Specific Heat for {model_name}")

        ax_energy.set_ylabel(r"$E$")
        ax_heat.set_ylabel(r"$C_V$")

        ax_heat.set_xlabel(r"$T$")

        ax_energy.grid(True, linestyle='--', alpha=0.4)
        ax_heat.grid(True, linestyle='--', alpha=0.4)
        ax_energy.legend(loc='best')
        ax_heat.legend(loc='best')

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Saved grid plot: {save_path}")
    plt.show()


plot_grid_2x3()
