# Restricted Boltzmann Machine (NumPy), trained with k-step contrastive divergence (CD-k).
#
# Trains one RBM per temperature on data/mcmc/temp_<T>.csv, one process per file, and
# saves the weights to data/rbm_model<n>/temp_<T>.npz.
# Run from the repository root: python src/rbm.py
#
# The hidden-layer size and output folder were set by hand for each run (see CHANGE HERE).
# Models 1 to 4 used n_hidden = 8, 16, 32 and 64.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import multiprocessing
import os
import glob
import time


# --- Model ---

class RBM:
    """Binary RBM. Spins (-1/+1) are mapped to {0, 1} with (s + 1) / 2 before use."""

    def __init__(self, temp, n_visible=256, n_hidden=4, learning_rate=0.01):
        self.t = temp  # temperature of the training data, used in the save filename
        self.n_visible = n_visible
        self.n_hidden = n_hidden
        self.learning_rate = learning_rate
        self.W = np.random.randn(self.n_visible, self.n_hidden) * 0.01
        self.v_bias = np.zeros(self.n_visible)
        self.h_bias = np.zeros(self.n_hidden)

    @staticmethod
    def _sigmoid(x):
        """Logistic function, written to avoid overflow in exp for large |x|."""
        x_clipped = np.clip(x, -500.0, 500.0)
        return np.where(x_clipped >= 0, 1 / (1 + np.exp(-x_clipped)), np.exp(x_clipped) / (1 + np.exp(x_clipped)))

    def sample_h_from_v(self, v):
        """P(h = 1 | v) and a Bernoulli sample of the hidden layer."""
        h_activations = np.dot(v, self.W) + self.h_bias
        h_probs = self._sigmoid(h_activations)
        h_states = (h_probs > np.random.rand(*h_probs.shape)).astype(int)
        return h_probs, h_states

    def sample_v_from_h(self, h):
        """P(v = 1 | h) and a Bernoulli sample of the visible layer."""
        v_activations = np.dot(h, self.W.T) + self.v_bias
        v_probs = self._sigmoid(v_activations)
        v_states = (v_probs > np.random.rand(*v_probs.shape)).astype(int)
        return v_probs, v_states

    def train_cdk(self, data, k=1):
        """One CD-k update on a minibatch of spins.

        The positive phase uses the data and the negative phase uses the state after k
        Gibbs steps. Gradients are summed over the minibatch, not averaged.
        """
        data_binary = (data + 1) / 2
        h0_probs, h0_states = self.sample_h_from_v(data_binary)
        h_states = h0_states
        v_states = None
        h_probs = None

        # With k = 0 the Gibbs loop below does not run, so use the data itself
        if k == 0:
            v_states = data_binary
            h_probs = h0_probs

        for _ in range(k):
            v_probs, v_states = self.sample_v_from_h(h_states)
            h_probs, h_states = self.sample_h_from_v(v_states)

        self.W += self.learning_rate * (np.dot(data_binary.T, h0_probs) - np.dot(v_states.T, h_probs))
        self.v_bias += self.learning_rate * np.sum(data_binary - v_states, axis=0)
        self.h_bias += self.learning_rate * np.sum(h0_probs - h_probs, axis=0)

    def reconstruct(self, v):
        """One up-down pass using probabilities, without sampling.

        Used only to track the reconstruction error during training.
        """
        v_binary = (v + 1) / 2
        h_activations = np.dot(v_binary, self.W) + self.h_bias
        h_probs = self._sigmoid(h_activations)
        v_activations = np.dot(h_probs, self.W.T) + self.v_bias
        v_reconstruction_probs = self._sigmoid(v_activations)
        return v_reconstruction_probs

    def generate_samples(self, n_samples, n_gibbs_steps=100):
        """Runs n_samples Gibbs chains from random states.

        Not used for the report: rbm_generate.py has its own batched version.
        """
        v = np.random.randint(0, 2, size=(n_samples, self.n_visible))
        for _ in range(n_gibbs_steps):
            _, h_states = self.sample_h_from_v(v)
            _, v = self.sample_v_from_h(h_states)
        generated_spins = (v * 2) - 1
        return generated_spins

    def save(self):
        """Saves the weights and hyperparameters to an .npz file in the model folder."""
        # CHANGE HERE: output folder for this run (rbm_model1 ... rbm_model4)
        os.makedirs("./data/rbm_model4", exist_ok=True)
        filename = f"./data/rbm_model4/temp_{self.t:.4f}"
        np.savez(filename,
                 W=self.W,
                 v_bias=self.v_bias,
                 h_bias=self.h_bias,
                 hyperparams=[self.t, self.n_visible, self.n_hidden, self.learning_rate])
        print(f"Model saved to {filename}.npz")

    @classmethod
    def load(cls, filename):
        """Rebuilds an RBM from a file written by save()."""
        data = np.load(filename)
        temp, n_visible, n_hidden, learning_rate = data['hyperparams']
        rbm = cls(float(temp), int(n_visible), int(n_hidden), float(learning_rate))
        rbm.W = data['W']
        rbm.v_bias = data['v_bias']
        rbm.h_bias = data['h_bias']
        print(f"Model loaded from {filename}")
        return rbm


# --- Training ---

def train_rbm(spin_data, temp, n_visible=256, n_hidden=4, learning_rate=0.01, n_epochs=100, minibatch_size=100, cd_k=10):
    """Trains one RBM on shuffled minibatches.

    Returns the model and the reconstruction error (mean squared error over the whole
    dataset) after each epoch.
    """
    rbm = RBM(temp, n_visible=n_visible, n_hidden=n_hidden, learning_rate=learning_rate)
    reconstruction_errors = []
    print(f"Starting training for T={temp:.2f}...")

    for epoch in range(n_epochs):
        shuffled_indices = np.random.permutation(len(spin_data))
        shuffled_spin_data = spin_data[shuffled_indices]
        for i in range(0, len(shuffled_spin_data), minibatch_size):
            minibatch = shuffled_spin_data[i:i + minibatch_size]
            rbm.train_cdk(minibatch, k=cd_k)

        original_binary_data = (spin_data + 1) / 2
        reconstructed_probs = rbm.reconstruct(spin_data)
        mse = np.mean((original_binary_data - reconstructed_probs)**2)
        reconstruction_errors.append(mse)

        if (epoch + 1) % 50 == 0:
            print(f"T={temp:.2f} | Epoch {epoch + 1}/{n_epochs} | Error: {mse:.4f}")

    return rbm, reconstruction_errors


def run_training_job(args):
    """Worker: loads one temperature's CSV and trains an RBM on it.

    args = (filename, n_visible, n_hidden, learning_rate, n_epochs, minibatch_size, cd_k)
    """
    filename, n_vis, n_hid, lr, epochs, batch_size, k = args
    file_path = os.path.join("./data/mcmc", filename)
    try:
        print(f"Processing file: {filename}")
        print(f"Parameters: n_visible={n_vis}, n_hidden={n_hid}, learning_rate={lr}, epochs={epochs}, batch_size={batch_size}, cd_k={k}")

        df = pd.read_csv(file_path, header=0)
        temp = df["temp"][0]
        print(f"Temperature from data: {temp:.4f}")

        spin_columns = [f'spin_{i}' for i in range(256)]
        spin_data = df[spin_columns].to_numpy()
        print(f"Data shape: {spin_data.shape}")

        # If the data's spin count differs from n_visible, use the data's
        if spin_data.shape[1] != n_vis:
            print(f"WARNING: Data has {spin_data.shape[1]} features but RBM expects {n_vis} visible units")
            n_vis = spin_data.shape[1]
            print(f"Adjusted n_visible to: {n_vis}")

        rbm, errors = train_rbm(spin_data, temp, n_visible=n_vis, n_hidden=n_hid,
                                learning_rate=lr, n_epochs=epochs, minibatch_size=batch_size, cd_k=k)

        print(f"Training completed for {filename}, final error: {errors[-1]:.4f}")
        return rbm, errors

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        import traceback
        traceback.print_exc()
        return None, []


if __name__ == "__main__":

    pattern = os.path.join("./data/mcmc", "*.csv")
    files = sorted([f for f in glob.glob(pattern)])
    print(f"Found {len(files)} files to process")

    if not files:
        print("No files found!")
    else:
        # Print the first file's columns as a sanity check
        if files:
            first_file = files[0]
            print(f"First file: {first_file}")
            try:
                df = pd.read_csv(first_file, header=0)
                print(f"Columns in first file: {df.columns.tolist()[:10]}...")
                print(f"Temperature in first file: {df['temp'][0]:.4f}")
                spin_cols = [f'spin_{i}' for i in range(256)]
                print(f"Number of spin columns available: {len([col for col in df.columns if col.startswith('spin_')])}")
            except Exception as e:
                print(f"Error reading first file: {e}")

        # Each task is (filename, n_visible, n_hidden, learning_rate, n_epochs, minibatch_size, cd_k)
        # CHANGE HERE: n_hidden for this run (8, 16, 32 or 64)
        common_params = (256, 64, 0.001, 1000, 50, 5)
        tasks = [(os.path.basename(f), *common_params) for f in files]

        print(f"\nStarting simulation on {min(multiprocessing.cpu_count(), len(files))} cores...")
        print(f"Total tasks: {len(tasks)}")
        print(f"Task example: {tasks[0]}")

        start_time = time.time()
        # Meant to keep each worker to one BLAS thread. NumPy is already imported by this
        # point, so it may not take effect.
        os.environ["OMP_NUM_THREADS"] = "1"

        # One process per temperature file, at most 48 (the thread count of the machine used)
        num_processes = min(48, multiprocessing.cpu_count(), len(files))
        print(f"Using {num_processes} processes")

        with multiprocessing.Pool(processes=num_processes) as pool:
            results = pool.map(run_training_job, tasks)

        # The workers return trained models; they are saved here in the main process
        for i, (rbm_model, errors) in enumerate(results):
            if rbm_model is not None:
                rbm_model.save()
                print(f"Saved model {i+1}/{len(results)}")

        print(f"Done! Total time: {time.time() - start_time:.2f}s")
