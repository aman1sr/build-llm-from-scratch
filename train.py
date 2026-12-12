"""A two-parameter experiment: learn a number from another number."""

import argparse
import csv
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


# Edit these defaults, or override them with command-line arguments.
EPOCHS = 100
BATCH_SIZE = 2
LEARNING_RATE = 0.1
DATASET_TYPE = "linear"  # "linear" or "arbitrary"
DEVICE = "cpu"  # Optional: "mps" on a supported Mac.
SHUFFLE = False
DROP_LAST = False
WEIGHT_DECAY = 0.0

# Keep the same vocabulary for both datasets. Experiment D changes this mapping.
word_to_id = {
    "he": 0,
    "she": 1,
    "they": 2,
    "who": 3,
    "what": 4,
    "why": 5,
    "wow": 6,
    "boy": 7,
    "girl": 8,
    "family": 9,
    "uncle": 10,
    "aunty": 11,
    "tau": 12,
    "dog": 13,
}
PROJECT_DIR = Path(__file__).resolve().parent


def text_to_token_ids(text, vocabulary):
    words = text.lower().split()
    if not words:
        raise ValueError("Text must contain at least one word.")
    unknown = [word for word in words if word not in vocabulary]
    if unknown:
        raise ValueError(f"Unknown words: {unknown}")
    return [vocabulary[word] for word in words]


def token_ids_to_text(token_ids, reverse_vocabulary):
    words = []
    for token_id in token_ids:
        if token_id not in reverse_vocabulary:
            raise ValueError(f"Token ID {token_id} is outside the vocabulary.")
        words.append(reverse_vocabulary[token_id])
    return " ".join(words)


class WordPairDataset(Dataset):
    def __init__(self, path, vocabulary):
        self.pairs = []
        for line_number, line in enumerate(path.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            tokens = text_to_token_ids(line, vocabulary)
            if len(tokens) != 2:
                raise ValueError(f"{path.name}:{line_number}: expected two words.")
            self.pairs.append(tokens)
        if not self.pairs:
            raise ValueError(f"Dataset {path} has no word pairs.")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        input_id, target_id = self.pairs[index]
        # Each sample contains two scalars; a batch has shape [batch_size].
        return (
            torch.tensor(input_id, dtype=torch.float32),
            torch.tensor(target_id, dtype=torch.float32),
        )


class LinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(0.0))
        self.b = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        return x * self.w + self.b


def train(dataloader, model, loss_fn, optimizer, device):
    """Train for one epoch, returning sample-weighted loss and update count."""
    model.train()
    total_squared_error = 0.0
    samples_seen = 0
    updates = 0
    for X, y in dataloader:
        X, y = X.to(device), y.to(device)

        predicted = model(X)                       # Forward pass
        loss = loss_fn(predicted, y)                # Loss calculation
        loss.backward()                            # Backpropagation
        optimizer.step()                           # Update w and b
        optimizer.zero_grad(set_to_none=True)      # Ready for next backward

        # The last batch can be smaller: count samples, not just batches.
        total_squared_error += loss.item() * X.numel()
        samples_seen += X.numel()
        updates += 1
    return total_squared_error / samples_seen, updates


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(epochs, batch_size, learning_rate, dataset_type, device):
    if epochs < 1 or batch_size < 1:
        raise ValueError("Epochs and batch size must be positive integers.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be positive and finite.")
    if dataset_type not in ("linear", "arbitrary"):
        raise ValueError("Dataset must be 'linear' or 'arbitrary'.")
    if device not in ("cpu", "mps"):
        raise ValueError("Device must be 'cpu' or 'mps'.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable. Use DEVICE = 'cpu' or --device cpu.")
    if len(word_to_id) != 14 or set(word_to_id.values()) != set(range(14)):
        raise ValueError("Vocabulary must have 14 unique IDs covering 0 through 13.")
    if any(word != word.lower() for word in word_to_id):
        raise ValueError("Vocabulary words must be lowercase.")

    id_to_word = {token_id: word for word, token_id in word_to_id.items()}
    dataset = WordPairDataset(PROJECT_DIR / "data" / f"{dataset_type}.txt", word_to_id)
    dataloader = DataLoader(
        dataset, batch_size=batch_size, shuffle=SHUFFLE, drop_last=DROP_LAST
    )
    if len(dataloader) == 0:
        raise ValueError("No batches: reduce batch size or set DROP_LAST = False.")
    iterations_per_epoch = (
        len(dataset) // batch_size if DROP_LAST else math.ceil(len(dataset) / batch_size)
    )
    total_optimizer_updates = epochs * iterations_per_epoch

    torch.manual_seed(123)
    model = LinearModel().to(device)
    assert sum(parameter.numel() for parameter in model.parameters()) == 2
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY
    )
    optimizer.zero_grad(set_to_none=True)

    print(f"Dataset: {dataset_type} | samples: {len(dataset)} | vocabulary: {len(word_to_id)}")
    print(f"Device: {device} | parameters: 2 | initial w=0, b=0 | lr: {learning_rate}")
    print(f"Epochs: {epochs} | batch size: {batch_size} | shuffle: {SHUFFLE} | drop last: {DROP_LAST}")
    print(f"Iterations/epoch: {iterations_per_epoch} | planned optimizer updates: {total_optimizer_updates}")
    print("\n epoch   average training loss          w          b   updates")
    history = []
    for epoch in range(1, epochs + 1):
        average_loss, updates = train(dataloader, model, loss_fn, optimizer, device)
        history.append({
            "epoch": epoch,
            "average_training_loss": average_loss,
            "weight": model.w.item(),
            "bias": model.b.item(),
            "optimizer_updates": updates,
        })
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"{epoch:6d} {average_loss:23.6f} {model.w.item():10.6f} {model.b.item():10.6f} {updates:9d}")

    # Evaluate all pairs together with the final, fixed parameters.
    model.eval()
    X = torch.tensor([pair[0] for pair in dataset.pairs], dtype=torch.float32, device=device)
    y = torch.tensor([pair[1] for pair in dataset.pairs], dtype=torch.float32, device=device)
    with torch.no_grad():
        predictions = model(X)
        final_mse = loss_fn(predictions, y).item()

    rows = []
    print("\n input   expected   continuous prediction   rounded token ID   predicted word")
    for (input_id, target_id), prediction in zip(dataset.pairs, predictions.cpu().tolist()):
        predicted_id = round(prediction)
        # Do not clamp: an invalid prediction should stay visible for learning.
        predicted_word = (
            token_ids_to_text([predicted_id], id_to_word)
            if predicted_id in id_to_word else "<out of vocabulary>"
        )
        rows.append({
            "input_word": id_to_word[input_id],
            "expected_word": id_to_word[target_id],
            "expected_token_id": target_id,
            "continuous_prediction": prediction,
            "rounded_token_id": predicted_id,
            "predicted_word": predicted_word,
        })
        print(f"{id_to_word[input_id]:>6} {id_to_word[target_id]:>10} {prediction:23.6f} {predicted_id:18d}   {predicted_word}")

    actual_updates = sum(row["optimizer_updates"] for row in history)
    correct = sum(row["rounded_token_id"] == row["expected_token_id"] for row in rows)
    summary = {
        "dataset": dataset_type, "dataset_size": len(dataset),
        "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
        "weight_decay": WEIGHT_DECAY, "shuffle": SHUFFLE, "drop_last": DROP_LAST,
        "device": device, "torch_version": torch.__version__, "vocabulary": word_to_id,
        "iterations_per_epoch": iterations_per_epoch,
        "planned_optimizer_updates": total_optimizer_updates,
        "actual_optimizer_updates": actual_updates,
        "weight": model.w.item(), "bias": model.b.item(),
        "last_epoch_average_training_loss": history[-1]["average_training_loss"],
        "final_mse": final_mse, "correct_rounded_predictions": correct,
    }
    output_dir = PROJECT_DIR / "results" / f"{dataset_type}_batch{batch_size}_epochs{epochs}_lr{learning_rate}_{device}"
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "history.csv", history)
    write_csv(output_dir / "predictions.csv", rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nFinal model: y = {model.w.item():.6f} * x + {model.b.item():.6f}")
    print(f"Final dataset MSE: {final_mse:.6f} | correct rounded predictions: {correct}/{len(dataset)}")
    print(f"Actual optimizer updates: {actual_updates} | saved records: {output_dir}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=LEARNING_RATE)
    parser.add_argument("--dataset", choices=("linear", "arbitrary"), default=DATASET_TYPE)
    parser.add_argument("--device", choices=("cpu", "mps"), default=DEVICE)
    args = parser.parse_args()
    try:
        run(args.epochs, args.batch_size, args.learning_rate, args.dataset, args.device)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
