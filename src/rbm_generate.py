# Generates samples from the trained RBMs.
#
# Loads every data/rbm_model<n>/temp_<T>.npz, draws 10,000 configurations from each model
# by Gibbs sampling, and writes them to data/rbm_model<n>_generated/generated_temp_<T>.csv
# (columns temp, spin_0 ... spin_255). One process per model.
# Run from the repository root: python src/rbm_generate.py

import numpy as np
import pandas as pd
import os
import glob
import multiprocessing
import time


# --- Model ---

class RBM:
    """RBM from rbm.py, adapted for sampling.

    Same as in rbm.py, except that generate_samples runs the chains in batches and
    prints progress, and there is no save().
    """

    def __init__(self, temp, n_visible=256, n_hidden=4, learning_rate=0.01):
        self.t = temp  # temperature of the training data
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
        """One CD-k update on a minibatch of spins (as in rbm.py; not used here)."""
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
        """One up-down pass using probabilities, without sampling (not used here)."""
        v_binary = (v + 1) / 2
        h_activations = np.dot(v_binary, self.W) + self.h_bias
        h_probs = self._sigmoid(h_activations)
        v_activations = np.dot(h_probs, self.W.T) + self.v_bias
        v_reconstruction_probs = self._sigmoid(v_activations)
        return v_reconstruction_probs

    def generate_samples(self, n_samples, n_gibbs_steps=100, batch_size=100, print_every=50):
        """Draws n_samples configurations, batch_size chains at a time.

        Each chain starts from a random state and runs for n_gibbs_steps; its last state
        is one sample. Returns -1/+1 spins.
        """
        all_samples = []
        num_generated = 0

        while num_generated < n_samples:
            # The last batch may be smaller
            current_batch_size = min(batch_size, n_samples - num_generated)

            v = np.random.randint(0, 2, size=(current_batch_size, self.n_visible))

            for _ in range(n_gibbs_steps):
                _, h_states = self.sample_h_from_v(v)
                _, v = self.sample_v_from_h(h_states)

            # Back to -1/+1 spins
            generated_spins = (v * 2) - 1
            all_samples.append(generated_spins)

            num_generated += current_batch_size

            if num_generated % print_every == 0:
                print(f"Model T={self.t:.4f} | Generated {num_generated}/{n_samples} samples", flush=True)

        return np.vstack(all_samples)

    @classmethod
    def load(cls, filename):
        """Rebuilds an RBM from a file written by rbm.py's save()."""
        data = np.load(filename)
        temp, n_visible, n_hidden, learning_rate = data['hyperparams']
        rbm = cls(float(temp), int(n_visible), int(n_hidden), float(learning_rate))
        rbm.W = data['W']
        rbm.v_bias = data['v_bias']
        rbm.h_bias = data['h_bias']
        return rbm


# --- Generation ---

def generate_for_model(file_path):
    """Worker: loads one model and writes its samples to CSV."""
    try:
        rbm = RBM.load(file_path)

        # 10,000 samples, each the end of its own chain of 10,000 Gibbs steps
        N_SAMPLES = 10000
        GIBBS_STEPS = 10000

        spins = rbm.generate_samples(
            n_samples=N_SAMPLES,
            n_gibbs_steps=GIBBS_STEPS,
            batch_size=100,  # chains run 100 at a time
            print_every=100
        )

        # One row per sample, with the temperature in the first column
        cols = [f'spin_{i}' for i in range(rbm.n_visible)]
        df = pd.DataFrame(spins, columns=cols)
        df.insert(0, 'temp', rbm.t)

        # CHANGE HERE: output folder (must match output_dir in the main block below)
        output_dir = "./data/rbm_model4_generated"
        base_name = os.path.basename(file_path).replace('.npz', '.csv')
        output_path = os.path.join(output_dir, f"generated_{base_name}")

        df.to_csv(output_path, index=False)
        return f"Success: {base_name} (T={rbm.t:.4f})"

    except Exception as e:
        return f"Error processing {file_path}: {e}"


if __name__ == "__main__":
    # CHANGE HERE: model folder to read and folder to write (rbm_model1 ... rbm_model4)
    input_dir = "./data/rbm_model4"
    output_dir = "./data/rbm_model4_generated"

    os.makedirs(output_dir, exist_ok=True)

    pattern = os.path.join(input_dir, "*.npz")
    files = sorted(glob.glob(pattern))

    print(f"Found {len(files)} models in {input_dir}")
    print(f"Saving generated datasets to {output_dir}")

    if not files:
        print("No models found. Please check the directory path.")
    else:
        start_time = time.time()
        # One process per model file, up to the number of CPU cores
        num_processes = min(multiprocessing.cpu_count(), len(files))

        print(f"Generating data using {num_processes} processes...")
        with multiprocessing.Pool(processes=num_processes) as pool:
            results = pool.map(generate_for_model, files)
        for res in results:
            print(res)
        print(f"Done! Total time: {time.time() - start_time:.2f}s")
