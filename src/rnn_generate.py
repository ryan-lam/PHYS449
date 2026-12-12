# Generates samples from the trained RNNs.
#
# Loads every data/rnn_model<n>/temp_<T>.pt, draws 10,000 configurations from each model
# autoregressively, and writes them to data/rnn_model<n>_generated/generated_temp_<T>.csv
# (columns temp, spin_0 ... spin_255). One process per model.
# Run from the repository root: python src/rnn_generate.py

import numpy as np
import pandas as pd
import multiprocessing
import os
import glob
import time
import torch
import torch.nn as nn


# --- Model ---

class RNNAutoregressive(nn.Module):
    """Model from rnn.py, adapted for sampling.

    Keeps only what generation needs: the architecture, a batched generate_samples that
    prints progress, and load().
    """

    def __init__(self, temp, n_visible=256, hidden_dim=64, learning_rate=0.01):
        super(RNNAutoregressive, self).__init__()
        self.t = temp  # temperature of the training data
        self.n_visible = n_visible
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate

        # GRU that reads one spin (0 or 1) per step
        self.rnn = nn.GRU(input_size=1, hidden_size=hidden_dim, batch_first=True)

        # Maps each hidden state to P(next spin = 1)
        self.fc = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    def forward(self, rnn_input):
        """Returns P(s_i = 1 | s_<i) for every position, shape (batch, n_visible)."""
        out, _ = self.rnn(rnn_input)
        logits = self.fc(out).squeeze(-1)
        probs = self.sigmoid(logits)
        return probs

    def generate_samples(self, n_samples, batch_size=50, print_every=50):
        """Draws n_samples configurations autoregressively, batch_size at a time.

        Returns -1/+1 spins.
        """
        self.eval()
        device = next(self.parameters()).device

        all_samples = []
        num_generated = 0

        while num_generated < n_samples:
            # The last batch may be smaller
            current_batch_size = min(batch_size, n_samples - num_generated)

            # (batch, n_visible)
            batch_samples = torch.zeros(current_batch_size, self.n_visible).to(device)

            # Start token of zeros, shape (batch, 1, 1)
            current_input = torch.zeros(current_batch_size, 1, 1).to(device)

            # Initial hidden state (None means zeros)
            h = None

            with torch.no_grad():
                # Spin i is sampled from P(s_i | s_0 ... s_{i-1})
                for i in range(self.n_visible):
                    out, h = self.rnn(current_input, h)

                    prob = self.sigmoid(self.fc(out)).squeeze(-1)  # (batch, 1)

                    pixel_sample = torch.bernoulli(prob)

                    batch_samples[:, i] = pixel_sample.squeeze(-1)

                    # The sampled spin is the next step's input
                    current_input = pixel_sample.unsqueeze(-1)

            all_samples.append(batch_samples.cpu().numpy())
            num_generated += current_batch_size

            if num_generated % print_every == 0:
                print(f"Model T={self.t:.4f} | Generated {num_generated}/{n_samples} samples", flush=True)

        # Combine the batches and map {0, 1} back to -1/+1 spins
        full_array = np.vstack(all_samples)
        return (full_array * 2) - 1

    @classmethod
    def load(cls, filename):
        """Rebuilds a model on the CPU from a file written by rnn.py's save()."""
        # weights_only=False because the saved temperature is a NumPy float, which
        # PyTorch 2.6+ refuses to unpickle by default. map_location loads onto the CPU.
        checkpoint = torch.load(filename, map_location=torch.device('cpu'), weights_only=False)

        hp = checkpoint['hyperparams']

        model = cls(hp['temp'], hp['n_visible'], hp['hidden_dim'], hp['learning_rate'])
        model.load_state_dict(checkpoint['state_dict'])

        return model


# --- Generation ---

def generate_data_from_model(file_path):
    """Worker: loads one model and writes its samples to CSV."""
    try:
        model = RNNAutoregressive.load(file_path)

        N_SAMPLES = 10000

        spins = model.generate_samples(
            n_samples=N_SAMPLES,
            batch_size=100,
            print_every=100
        )

        # One row per sample, with the temperature in the first column
        cols = [f'spin_{i}' for i in range(model.n_visible)]
        df = pd.DataFrame(spins, columns=cols)
        df.insert(0, 'temp', model.t)

        # CHANGE HERE: output folder (must match output_dir in the main block below)
        output_dir = "./data/rnn_model4_generated"
        base_name = os.path.basename(file_path).replace('.pt', '.csv')
        output_path = os.path.join(output_dir, f"generated_{base_name}")

        df.to_csv(output_path, index=False)
        return f"Success: {base_name} (T={model.t:.4f})"

    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"Error processing {file_path}: {e}"


if __name__ == "__main__":
    # CHANGE HERE: model folder to read and folder to write (rnn_model1 ... rnn_model4)
    input_dir = "./data/rnn_model4"
    output_dir = "./data/rnn_model4_generated"

    os.makedirs(output_dir, exist_ok=True)

    pattern = os.path.join(input_dir, "*.pt")
    files = sorted(glob.glob(pattern))

    print(f"Found {len(files)} models in {input_dir}")
    print(f"Saving generated datasets to {output_dir}")

    if not files:
        print("No models found.")
    else:
        start_time = time.time()

        # One process per model file, up to the number of CPU cores
        num_processes = min(multiprocessing.cpu_count(), len(files))
        print(f"Generating data using {num_processes} processes...")

        with multiprocessing.Pool(processes=num_processes) as pool:
            results = pool.map(generate_data_from_model, files)

        for res in results:
            print(res)

        print(f"Done! Total time: {time.time() - start_time:.2f}s")
