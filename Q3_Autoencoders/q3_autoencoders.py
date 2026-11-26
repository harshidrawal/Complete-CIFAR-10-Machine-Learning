
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset

# Reproducibility
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")
EPOCHS = 5
BATCH_SIZE = 128
RESULTS_DIR = "Q3_Autoencoders/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

# Load CIFAR-10
transform = transforms.ToTensor()

train_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=False,
    transform=transform
)

# Balanced subset: 1000 images per class
targets = np.array(train_dataset.targets)
selected = []

for class_id in range(10):
    indices = np.where(targets == class_id)[0][:1000]
    selected.extend(indices)

train_subset = Subset(train_dataset, selected)

# Validation set
validation_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=False,
    transform=transform
)
val_indices = list(range(45000, 50000))
val_subset = Subset(validation_dataset, val_indices)

train_loader = DataLoader(
    train_subset, batch_size=BATCH_SIZE, shuffle=True
)
val_loader = DataLoader(
    val_subset, batch_size=BATCH_SIZE, shuffle=False
)


# Convolutional Autoencoder
class ConvAutoencoder(nn.Module):
    def __init__(self, bottleneck_size):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, bottleneck_size)
        )

        self.decoder_input = nn.Linear(
            bottleneck_size, 64 * 8 * 8
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                64, 32, kernel_size=4, stride=2, padding=1
            ),
            nn.ReLU(),
            nn.ConvTranspose2d(
                32, 3, kernel_size=4, stride=2, padding=1
            ),
            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder_input(encoded)
        decoded = decoded.view(-1, 64, 8, 8)
        reconstructed = self.decoder(decoded)
        return reconstructed


def train_model(model, bottleneck):
    model.to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    history = []

    print(f"\nTraining bottleneck size: {bottleneck}")

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0

        for images, _ in train_loader:
            images = images.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, images)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        # Validation
        model.eval()
        val_loss = 0

        with torch.no_grad():
            for images, _ in val_loader:
                images = images.to(DEVICE)
                outputs = model(images)
                loss = criterion(outputs, images)
                val_loss += loss.item()

        avg_train = train_loss / len(train_loader)
        avg_val = val_loss / len(val_loader)

        history.append({
            "Bottleneck": bottleneck,
            "Epoch": epoch + 1,
            "Train_MSE": avg_train,
            "Validation_MSE": avg_val
        })

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train MSE: {avg_train:.6f} | "
            f"Validation MSE: {avg_val:.6f}"
        )

    return model, history


# Train all three autoencoders
bottleneck_sizes = [64, 128, 256]
all_histories = []
final_results = []

for size in bottleneck_sizes:
    model = ConvAutoencoder(size)

    parameter_count = sum(
        p.numel() for p in model.parameters()
    )

    model, history = train_model(model, size)
    all_histories.extend(history)

    final_val_mse = history[-1]["Validation_MSE"]

    final_results.append({
        "Bottleneck_Size": size,
        "Parameter_Count": parameter_count,
        "Validation_Reconstruction_MSE": final_val_mse
    })

    # Save trained model
    torch.save(
        model.state_dict(),
        f"{RESULTS_DIR}/autoencoder_{size}.pth"
    )

# Save CSV files
history_df = pd.DataFrame(all_histories)
results_df = pd.DataFrame(final_results)

history_df.to_csv(
    f"{RESULTS_DIR}/q3a_training_history.csv",
    index=False
)

results_df.to_csv(
    f"{RESULTS_DIR}/q3a_reconstruction_results.csv",
    index=False
)

# Plot validation reconstruction error
plt.figure(figsize=(8, 5))

for size in bottleneck_sizes:
    subset = history_df[
        history_df["Bottleneck"] == size
    ]
    plt.plot(
        subset["Epoch"],
        subset["Validation_MSE"],
        marker="o",
        label=f"Bottleneck {size}"
    )

plt.xlabel("Epoch")
plt.ylabel("Validation Reconstruction MSE")
plt.title("Q3(a): Autoencoder Reconstruction Error")
plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    f"{RESULTS_DIR}/q3a_reconstruction_curves.png",
    dpi=300
)
plt.close()

print("\nQ3(a) COMPLETED!")
print(results_df)
print("\nAll results saved in:", RESULTS_DIR)
