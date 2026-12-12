# Generates the training data: Metropolis Monte Carlo samples of the 2D Ising model.
#
# For each of 48 temperatures in [1.0, 3.5], runs 10,000 independent simulations on a
# 16x16 lattice with periodic boundaries (J = 1). Each simulation starts from a random
# lattice and runs for 10,000 sweeps; its final configuration is one training sample.
#
# Output: data/mcmc/temp_<T>.csv, one row per sample, with columns
#   temp, energy, heat, spin_0 ... spin_255
# Run from the repository root: python src/mcmc.py

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from numba import njit
import pandas as pd
import multiprocessing
import time
import os
from pathlib import Path


# --- Ising model (compiled with Numba) ---

@njit
def init_spins(L):
    """Random L x L lattice of -1/+1 spins."""
    spins = np.random.choice(np.array([-1, 1]), size=(L, L))
    return spins


@njit
def total_energy(spins, L, J):
    """Energy H = -J * sum over nearest-neighbour pairs, with periodic boundaries.

    Pairing each site with its right and lower neighbour counts every bond once.
    """
    E = 0
    for i in range(L):
        for j in range(L):
            E += spins[i, j] * spins[i, (j + 1) % L]
            E += spins[i, j] * spins[(i + 1) % L, j]
    return -J * E


@njit
def energy_difference(spins, L, J, x, y):
    """Energy change from flipping the spin at (x, y)."""
    sigma_old = spins[x, y]
    sum_neighbors = (
        spins[(x + 1) % L, y]  # Bottom
        + spins[(x - 1) % L, y]  # Top
        + spins[x, (y + 1) % L]  # Right
        + spins[x, (y - 1) % L]  # Left
    )
    dE = 2 * J * sigma_old * sum_neighbors
    return dE


@njit
def metropolis_accept(deltaE, T):
    """Metropolis rule: accept with probability min(1, exp(-dE / T))."""
    if deltaE < 0:
        return True
    else:
        acceptance_prob = np.exp(-deltaE / T)
        return acceptance_prob > np.random.rand()


@njit
def run_mcmc(L, n_sweeps, temperature, J=1.0):
    """One simulation from a random lattice.

    A sweep is N single-spin flip attempts at random sites. Returns the energy after
    every sweep and the final lattice.
    """
    spins = init_spins(L)
    N = L * L
    current_energy = total_energy(spins, L, J)
    energies = []

    for sample in range(n_sweeps):
        for flip in range(N):
            x, y = np.random.randint(0, L, size=2)
            dE = energy_difference(spins, L, J, x, y)
            if metropolis_accept(dE, temperature):
                spins[x, y] *= -1
                current_energy += dE
        energies.append(current_energy)
    return energies, spins


# --- One temperature per worker process ---

def generate_dataset_worker(args):
    """Runs all simulations for one temperature and writes data/mcmc/temp_<T>.csv.

    args = (temperature, number of simulations)
    """
    L = 16
    N = L * L  # 16x16 = 256 spins
    J = 1.0
    n_sweeps = 10000

    temp, size = args
    # Reseeds NumPy's generator in this process. The @njit functions above draw from
    # Numba's own generator, which gives each process an independent stream.
    np.random.seed()

    print(f"[Process {os.getpid()}] Starting Temp={temp:.4f}...")

    temp_data = []
    avg_energy_data = []
    specific_heat = []
    lattice_configs = []

    for i in range(size):
        energies, final_spins = run_mcmc(L, n_sweeps, temp, J)
        # Mean energy and specific heat C = (<E^2> - <E>^2) / T^2 over every sweep of this
        # run, including the first sweeps from the random start
        energies = np.array(energies)
        mean_E = np.mean(energies)
        mean_E2 = np.mean(energies**2)
        C = (mean_E2 - mean_E**2) / (temp**2)
        temp_data.append(temp)
        avg_energy_data.append(mean_E)
        specific_heat.append(C)
        lattice_configs.append(final_spins.flatten())  # the training sample, row by row
        if (i + 1) % 1000 == 0:
            print(f"[Process {os.getpid()}] Temp={temp:.4f}: Completed {i + 1}/{size}")

    df_metrics = pd.DataFrame({
        'temp': temp_data,
        'energy': avg_energy_data,
        'heat': specific_heat
    })

    lattice_array = np.stack(lattice_configs)
    lattice_columns = [f'spin_{k}' for k in range(N)]
    df_lattices = pd.DataFrame(lattice_array, columns=lattice_columns)
    df = pd.concat([df_metrics, df_lattices], axis=1)
    os.makedirs('./data/mcmc', exist_ok=True)
    filename = f'./data/mcmc/temp_{temp:.4f}.csv'
    df.to_csv(filename, index=False)
    return filename


if __name__ == "__main__":
    sims_per_temp = 10000
    temperatures = np.linspace(1.0, 3.5, 48)
    tasks = [(t, sims_per_temp) for t in temperatures]

    # One task per temperature, spread over all CPU cores
    print(f"Starting simulation on {multiprocessing.cpu_count()} cores...")

    num_cores = multiprocessing.cpu_count()
    start_time = time.time()
    with multiprocessing.Pool(processes=num_cores) as pool:
        result_files = pool.map(generate_dataset_worker, tasks)

    print(f"Done! Total time: {time.time() - start_time:.2f}s")
