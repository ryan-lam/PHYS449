# Autoregressive recurrent network (PyTorch GRU) for spin configurations.
#
# The 16x16 lattice is read as a sequence of 256 spins, and the network models
# P(s_i | s_0 ... s_{i-1}) one spin at a time. Trains one model per temperature on
# data/mcmc/temp_<T>.csv, one process per file, and saves the weights to
# data/rnn_model<n>/temp_<T>.pt.
# Run from the repository root: python src/rnn.py
#
# The hidden size and output folder were set by hand for each run (see CHANGE HERE).
# Models 1 to 4 used n_hidden = 8, 16, 32 and 64.

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import multiprocessing
import os
import glob
import time
import torch
import torch.nn as nn
import torch.optim as optim


# --- Model ---

class RNNAutoregressive(nn.Module):
    """GRU that models P(s_i | s_0 ... s_{i-1}) for a sequence of n_visible spins."""

    def __init__(self, temp, n_visible=256, hidden_dim=64, learning_rate=0.01):
        super(RNNAutoregressive, self).__init__()
        self.t = temp  # temperature of the training data, used in the save filename
        self.n_visible = n_visible
        self.hidden_dim = hidden_dim
        self.learning_rate = learning_rate

        # GRU that reads one spin (0 or 1) per step
        self.rnn = nn.GRU(input_size=1, hidden_size=hidden_dim, batch_first=True)

        # Maps each hidden state to P(next spin = 1)
        self.fc = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()

        self.optimizer = optim.Adam(self.parameters(), lr=learning_rate)

    def forward(self, rnn_input):
        """Returns P(s_i = 1 | s_<i) for every position, shape (batch, n_visible).

        rnn_input: shifted spin sequences, shape (batch, n_visible, 1)
        """
        # out: (batch, n_visible, hidden_dim)
        out, _ = self.rnn(rnn_input)

        logits = self.fc(out).squeeze(-1)  # (batch, n_visible)

        probs = self.sigmoid(logits)

        return probs

    def train_step(self, input_tensor, target_tensor):
        """One Adam step on a minibatch, with binary cross-entropy loss.

        input_tensor: (batch, seq, 1), the shifted inputs [0, x0, x1, ...]
        target_tensor: (batch, seq), the targets [x0, x1, x2, ...]
        """
        self.train()

        self.optimizer.zero_grad(set_to_none=True)

        probs = self.forward(input_tensor)

        loss = nn.functional.binary_cross_entropy(probs, target_tensor)

        loss.backward()
        self.optimizer.step()

        return loss.item()

    def generate_samples(self, n_samples):
        """Draws n_samples configurations autoregressively, spin 0 to spin n_visible - 1.

        Not used for the report: rnn_generate.py has its own batched version.
        """
        self.eval()
        device = next(self.parameters()).device

        samples = torch.zeros(n_samples, self.n_visible).to(device)

        # Initial hidden state (None means zeros)
        h = None

        # Start token, shape (batch, 1, 1)
        current_input = torch.zeros(n_samples, 1, 1).to(device)

        with torch.no_grad():
            for i in range(self.n_visible):
                # One GRU step. out: (batch, 1, hidden), h: (num_layers, batch, hidden)
                out, h = self.rnn(current_input, h)

                # P(spin i = 1 | spins before it), then a Bernoulli sample
                prob = self.sigmoid(self.fc(out)).squeeze(-1)  # (batch, 1)
                pixel_sample = torch.bernoulli(prob)  # (batch, 1)

                samples[:, i] = pixel_sample.squeeze(-1)

                # The sampled spin is the next step's input
                current_input = pixel_sample.unsqueeze(-1)

        # Back to -1/+1 spins
        return (samples.cpu().numpy() * 2) - 1

    def save(self):
        """Saves the weights and hyperparameters to a .pt file in the model folder."""
        # CHANGE HERE: output folder for this run (rnn_model1 ... rnn_model4)
        os.makedirs("./data/rnn_model4", exist_ok=True)
        filename = f"./data/rnn_model4/temp_{self.t:.4f}.pt"

        # Weights and the hyperparameters needed to rebuild the model
        save_dict = {
            'state_dict': self.state_dict(),
            'hyperparams': {
                'temp': self.t,
                'n_visible': self.n_visible,
                'hidden_dim': self.hidden_dim,
                'learning_rate': self.learning_rate
            }
        }
        torch.save(save_dict, filename)
        print(f"Model saved to {filename}")

    @classmethod
    def load(cls, filename):
        """Rebuilds a model from a file written by save().

        Not used for the report: rnn_generate.py has its own load().
        """
        checkpoint = torch.load(filename)
        hp = checkpoint['hyperparams']

        model = cls(hp['temp'], hp['n_visible'], hp['hidden_dim'], hp['learning_rate'])
        model.load_state_dict(checkpoint['state_dict'])

        print(f"Model loaded from {filename}")
        return model


# --- Training ---

def train_autoregressive(spin_data, temp, n_visible=256, n_hidden=64, learning_rate=0.01, n_epochs=100, minibatch_size=100):
    """Trains one model on shuffled minibatches.

    Returns the model and the mean training loss of each epoch.
    """
    # One thread per process, so the parallel workers don't compete for cores
    torch.set_num_threads(1)

    model = RNNAutoregressive(temp, n_visible=n_visible, hidden_dim=n_hidden, learning_rate=learning_rate)
    training_errors = []
    print(f"Starting RNN training for T={temp:.2f}...")

    # Map spins to {0, 1} and build the tensors once, before the epoch loop
    spin_data_binary = (spin_data + 1) / 2
    full_targets = torch.tensor(spin_data_binary, dtype=torch.float32)

    # The network predicts x_i from x_0 ... x_{i-1}, so the input is the target sequence
    # shifted right by one, with 0 as a start token:
    #   input:  [0,   x_0, x_1, ..., x_{N-2}]
    #   target: [x_0, x_1, x_2, ..., x_{N-1}]
    batch_size_N = full_targets.size(0)
    start_token = torch.zeros(batch_size_N, 1)

    full_inputs = torch.cat([start_token, full_targets[:, :-1]], dim=1)
    full_inputs = full_inputs.unsqueeze(-1)  # (samples, 256, 1)

    dataset_size = full_targets.size(0)

    for epoch in range(n_epochs):
        # Shuffle inputs and targets with the same permutation
        indices = torch.randperm(dataset_size)
        shuffled_inputs = full_inputs[indices]
        shuffled_targets = full_targets[indices]

        epoch_losses = []

        for i in range(0, dataset_size, minibatch_size):
            batch_in = shuffled_inputs[i:i + minibatch_size]
            batch_tgt = shuffled_targets[i:i + minibatch_size]

            loss = model.train_step(batch_in, batch_tgt)
            epoch_losses.append(loss)

        avg_loss = np.mean(epoch_losses)
        training_errors.append(avg_loss)

        if (epoch + 1) % 50 == 0:
            print(f"T={temp:.2f} | Epoch {epoch + 1}/{n_epochs} | Loss: {avg_loss:.4f}")

    return model, training_errors


def run_training_job(args):
    """Worker: loads one temperature's CSV and trains a model on it.

    args = (filename, n_visible, n_hidden, learning_rate, n_epochs, minibatch_size)
    """
    filename, n_vis, n_hid, lr, epochs, batch_size = args
    file_path = os.path.join("./data/mcmc", filename)
    try:
        print(f"Processing file: {filename}")

        df = pd.read_csv(file_path, header=0)
        temp = df["temp"][0]

        spin_columns = [f'spin_{i}' for i in range(256)]
        spin_data = df[spin_columns].to_numpy()

        # If the data's spin count differs from n_visible, use the data's
        if spin_data.shape[1] != n_vis:
            n_vis = spin_data.shape[1]

        model, errors = train_autoregressive(spin_data, temp, n_visible=n_vis, n_hidden=n_hid,
                                             learning_rate=lr, n_epochs=epochs, minibatch_size=batch_size)

        print(f"Training completed for {filename}, final loss: {errors[-1]:.4f}")
        return model, errors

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
        # Each task is (filename, n_visible, n_hidden, learning_rate, n_epochs, minibatch_size)
        # CHANGE HERE: n_hidden for this run (8, 16, 32 or 64)
        common_params = (256, 64, 0.001, 1000, 50)
        tasks = [(os.path.basename(f), *common_params) for f in files]

        start_time = time.time()
        # One process per temperature file, at most 48 (the thread count of the machine used)
        num_processes = min(48, multiprocessing.cpu_count(), len(files))
        print(f"Using {num_processes} processes")

        with multiprocessing.Pool(processes=num_processes) as pool:
            results = pool.map(run_training_job, tasks)

        # The workers return trained models; they are saved here in the main process
        for i, (model, errors) in enumerate(results):
            if model is not None:
                model.save()
        print(f"Done! Total time: {time.time() - start_time:.2f}s")
