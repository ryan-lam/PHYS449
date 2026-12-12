# Generative modeling of 2D Ising thermodynamics: RBM vs. RNN

Final project for PHYS 449 (University of Waterloo, Fall 2025). Monte Carlo samples of the 16×16 Ising model at 48 temperatures (T = 1.0 to 3.5) are used to train two kinds of generative model, one per temperature: a Restricted Boltzmann Machine and a GRU recurrent network. Each is compared with the data on average energy and specific heat across the phase transition, at 8, 16 and 32 hidden units.

The report is [report/main.pdf](report/main.pdf), built from [report/main.tex](report/main.tex). The assignment is [Final_Instructions.pdf](Final_Instructions.pdf).

## Results

- The RBMs reproduce the ordered phase but generate configurations with too little nearest-neighbour correlation at higher temperatures. At T = 3.5 their energy per spin is 40–74% too high, and their specific-heat peaks are 1.5 to 3.2 times too large and shifted below the critical temperature.
- The RNNs have a five to six times smaller energy error with fewer parameters (273 to 3,393, against 2,312 to 8,480 for the RBMs) and place the specific-heat peak correctly, but overestimate its height by 16–23%.
- The RNNs' largest errors come from the correlation between vertically adjacent spins, which are 16 steps apart in the order the RNN reads the lattice.
- RBMs train about seven times faster, and counting training and generation together they are cheaper at every width.

## Layout

| Path | Contents |
|---|---|
| [src/](src/) | One Python script per pipeline step (see below) |
| [data/](data/) | Training set, trained models and generated samples |
| [report/](report/) | The report: `main.tex`, the compiled `main.pdf`, the style file, and `figures/` |
| [Final_Instructions.pdf](Final_Instructions.pdf) | Assignment handout |

Models 1, 2 and 3 have 8, 16 and 32 hidden units. The folders in `data/` are:

| Folder | Contents |
|---|---|
| `mcmc/` | Training set: `temp_<T>.csv`, 10,000 configurations per temperature |
| `rbm_model{1,2,3}/` | Trained RBM weights: `temp_<T>.npz` |
| `rnn_model{1,2,3}/` | Trained RNN weights: `temp_<T>.pt` |
| `rbm_model{1,2,3}_generated/`, `rnn_model{1,2,3}_generated/` | 10,000 samples per temperature from each model: `generated_temp_<T>.csv` |

The training set (315 MB) and the trained weights of models 1 to 3 are in git. The generated samples (2.4 GB) are not, so they have to be regenerated with step 3 of the pipeline before the plot scripts in step 4 can run.

## Pipeline

Requires Python with `numpy`, `pandas`, `matplotlib`, `numba`, `tqdm` and `torch`.

Run every script from the repository root. All paths in the scripts (`./data/...`, `./report/figures`) are relative to the current directory.

1. **Data:** `python src/mcmc.py`. For each of 48 evenly spaced temperatures in [1.0, 3.5], it runs 10,000 independent simulations on a 16×16 periodic lattice (J = 1). Each starts from a fresh random lattice, runs for 10,000 sweeps, and keeps its final configuration. Output is `data/mcmc/temp_<T>.csv` with columns `temp, energy, heat, spin_0 … spin_255`.
2. **Train:** `python src/rbm.py` and `python src/rnn.py` train one model per temperature and save the weights to `data/rbm_model4/` and `data/rnn_model4/`.
3. **Generate:** `python src/rbm_generate.py` and `python src/rnn_generate.py` load each trained model and write 10,000 samples per temperature to `data/rbm_model4_generated/` and `data/rnn_model4_generated/`. RBM samples come from Gibbs chains started from random noise and run for 10,000 steps, 100 chains at a time. RNN samples are drawn autoregressively, 100 at a time.
4. **Plot:** `python src/plot_models.py` computes the energy and specific heat per spin from each folder of samples and draws `report/figures/rbm.png`. Swap the commented block at the top of the file to draw `rnn.png` instead. `python src/plot_compare.py` draws `report/figures/compare.png`. Both overwrite the figures used in the report.

Steps 1 to 3 run one process per temperature, limited by the number of CPU cores. The original runs used `nohup` on a 48-thread Linux machine.

Lines that set hyperparameters or folder names are marked with a `CHANGE HERE` comment. The training and generation scripts are currently set to model 4 (`n_hidden = 64`). To run another size, change `n_hidden` in `common_params` and the folder in `save()` in the training script, then the input and output folders in the generation script. The plot scripts read models 1 to 3.

## Runs

All runs share 256 visible units, learning rate 0.001, 1000 epochs and batch size 50. RBMs use CD-5, with the gradient summed rather than averaged over each minibatch. RNNs use Adam with binary cross-entropy loss.

Times are wall-clock on a 48-thread AMD EPYC 9254, with the 48 temperatures running in parallel. "Generate" is 10,000 samples per temperature. The report covers models 1 to 3. Model 4 was trained, but its weights and samples are not in `data/`.

| Model | n_hidden | RBM train | RBM generate | RNN train | RNN generate |
|---|---|---|---|---|---|
| 1 | 8 | 25 min | 43 min | 3 h | 1 h 20 min |
| 2 | 16 | 30 min | 47 min | 3 h 20 min | 1 h 20 min |
| 3 | 32 | 30 min | 4 h 20 min | 3 h 45 min | 2 h 45 min |
| 4 | 64 | 3 h 30 min | not recorded | 5 h 30 min | 2 h 45 min |

## Report

Build from inside `report/` by running `pdflatex main.tex` twice, so that citations and cross-references resolve. In VS Code, the "pdflatex x2" recipe in [.vscode/settings.json](.vscode/settings.json) does this through the LaTeX Workshop extension. `neurips_2024.sty` is the NeurIPS 2024 style file, edited so the first-page footer reads "PHYS 449, Fall 2025".

The figures come from the plot scripts in step 4. The other numbers in the results section (Table 2, the energy histograms, and the horizontal and vertical neighbour correlations) were computed from the samples in `data/` by a separate read-only analysis that is not part of this repository.
