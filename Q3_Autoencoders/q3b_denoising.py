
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

# -------------------------------
# 1. Setup
# -------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")
EPOCHS = 5
BATCH_SIZE = 128
NOISE_STD = 0.2

RESULTS_DIR = "Q3_Autoencoders/results"
os.makedirs(RESULTS_DIR, exist_ok=True)

transform = transforms.ToTensor()

train_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=False,
    transform=transform
)

test_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=False, download=False,
    transform=transform
)

# Balanced training subset: 1000 images per class
targets = np.array(train_dataset.targets)
selected = []

for class_id in range(10):
    indices = np.where(targets == class_id)[0][:1000]
    selected.extend(indices)

train_subset = Subset(train_dataset, selected)

train_loader = DataLoader(
    train_subset, batch_size=BATCH_SIZE, shuffle=True
)

test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False
)


# -------------------------------
# 2. Autoencoder architecture
# Same architecture as Q3(a)
# -------------------------------
class ConvAutoencoder(nn.Module):
    def __init__(self, bottleneck_size=256):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, bottleneck_size)
        )

        self.decoder_input = nn.Linear(
            bottleneck_size, 64 * 8 * 8
        )

        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(
                64, 32, 4, stride=2, padding=1
            ),
            nn.ReLU(),
            nn.ConvTranspose2d(
                32, 3, 4, stride=2, padding=1
            ),
            nn.Sigmoid()
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder_input(encoded)
        decoded = decoded.view(-1, 64, 8, 8)
        return self.decoder(decoded)


# -------------------------------
# 3. Add Gaussian noise
# -------------------------------
def add_noise(images):
    noisy = images + NOISE_STD * torch.randn_like(images)
    return torch.clamp(noisy, 0, 1)


# -------------------------------
# 4. Load clean autoencoder
# from Q3(a), bottleneck 256
# -------------------------------
clean_ae = ConvAutoencoder(256).to(DEVICE)

clean_path = (
    f"{RESULTS_DIR}/autoencoder_256.pth"
)

clean_ae.load_state_dict(
    torch.load(clean_path, map_location=DEVICE)
)

clean_ae.eval()

print("Clean autoencoder loaded successfully.")


# -------------------------------
# 5. Train denoising autoencoder
# Noisy input -> clean target
# -------------------------------
denoising_ae = ConvAutoencoder(256).to(DEVICE)

criterion = nn.MSELoss()
optimizer = optim.Adam(
    denoising_ae.parameters(), lr=0.001
)

print("\nTraining denoising autoencoder...")

denoising_history = []

for epoch in range(EPOCHS):
    denoising_ae.train()
    running_loss = 0

    for clean_images, _ in train_loader:
        clean_images = clean_images.to(DEVICE)
        noisy_images = add_noise(clean_images)

        optimizer.zero_grad()

        reconstructed = denoising_ae(noisy_images)
        loss = criterion(reconstructed, clean_images)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    average_loss = running_loss / len(train_loader)
    denoising_history.append({
        "Epoch": epoch + 1,
        "Training_MSE": average_loss
    })

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Denoising Training MSE: {average_loss:.6f}"
    )

torch.save(
    denoising_ae.state_dict(),
    f"{RESULTS_DIR}/denoising_autoencoder_256.pth"
)

pd.DataFrame(denoising_history).to_csv(
    f"{RESULTS_DIR}/q3b_denoising_training.csv",
    index=False
)


# -------------------------------
# 6. Fixed CNN classifier
# -------------------------------
class CNNClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 256),
            nn.ReLU(),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.network(x)


classifier = CNNClassifier().to(DEVICE)
classifier_optimizer = optim.Adam(
    classifier.parameters(), lr=0.001
)
classification_loss = nn.CrossEntropyLoss()

print("\nTraining fixed CNN classifier on clean images...")

for epoch in range(EPOCHS):
    classifier.train()
    running_loss = 0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        classifier_optimizer.zero_grad()

        outputs = classifier(images)
        loss = classification_loss(outputs, labels)

        loss.backward()
        classifier_optimizer.step()

        running_loss += loss.item()

    print(
        f"Classifier Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {running_loss / len(train_loader):.4f}"
    )

classifier.eval()

# Keep classifier fixed for all evaluations
for parameter in classifier.parameters():
    parameter.requires_grad = False


# -------------------------------
# 7. Evaluate all conditions
# -------------------------------
conditions = {
    "Clean": [],
    "Noisy": [],
    "Clean_AE_Reconstruction": [],
    "Denoising_AE_Reconstruction": []
}

correct = {name: 0 for name in conditions}
total = 0

mse_sums = {name: 0.0 for name in conditions}
first_batch_images = None

clean_ae.eval()
denoising_ae.eval()

with torch.no_grad():
    for clean_images, labels in test_loader:
        clean_images = clean_images.to(DEVICE)
        labels = labels.to(DEVICE)

        noisy_images = add_noise(clean_images)

        clean_ae_reconstruction = clean_ae(noisy_images)
        denoising_reconstruction = denoising_ae(
            noisy_images
        )

        batch_images = {
            "Clean": clean_images,
            "Noisy": noisy_images,
            "Clean_AE_Reconstruction":
                clean_ae_reconstruction,
            "Denoising_AE_Reconstruction":
                denoising_reconstruction
        }

        if first_batch_images is None:
            first_batch_images = {
                name: images[:8].cpu()
                for name, images in batch_images.items()
            }

        for name, images in batch_images.items():
            outputs = classifier(images)
            predictions = outputs.argmax(dim=1)

            correct[name] += (
                predictions == labels
            ).sum().item()

            mse_sums[name] += (
                criterion(images, clean_images).item()
                * labels.size(0)
            )

        total += labels.size(0)


# -------------------------------
# 8. Save comparison results
# -------------------------------
results = []

for name in conditions:
    accuracy = 100 * correct[name] / total
    reconstruction_mse = mse_sums[name] / total

    results.append({
        "Condition": name,
        "Classification_Accuracy": accuracy,
        "Reconstruction_MSE": reconstruction_mse
    })

results_df = pd.DataFrame(results)

results_df.to_csv(
    f"{RESULTS_DIR}/q3b_denoising_comparison.csv",
    index=False
)

print("\nQ3(b) CLASSIFICATION COMPARISON")
print(results_df.to_string(index=False))


# -------------------------------
# 9. Plot classification accuracy
# -------------------------------
plt.figure(figsize=(10, 5))

plt.bar(
    results_df["Condition"],
    results_df["Classification_Accuracy"]
)

plt.ylabel("Classification Accuracy (%)")
plt.xlabel("Test Image Condition")
plt.title("Q3(b): Fixed CNN Classification Comparison")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig(
    f"{RESULTS_DIR}/q3b_classification_comparison.png",
    dpi=300
)
plt.close()


# -------------------------------
# 10. Plot reconstruction MSE
# -------------------------------
plt.figure(figsize=(10, 5))

plt.bar(
    results_df["Condition"],
    results_df["Reconstruction_MSE"]
)

plt.ylabel("MSE")
plt.xlabel("Test Image Condition")
plt.title("Q3(b): Reconstruction Quality Comparison")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig(
    f"{RESULTS_DIR}/q3b_reconstruction_comparison.png",
    dpi=300
)
plt.close()


# -------------------------------
# 11. Save example images
# -------------------------------
fig, axes = plt.subplots(4, 8, figsize=(16, 8))

row_names = [
    "Clean",
    "Noisy",
    "Clean AE",
    "Denoising AE"
]

for row, name in enumerate(conditions):
    for col in range(8):
        image = first_batch_images[name][col]
        image = image.permute(1, 2, 0).numpy()

        axes[row, col].imshow(image)
        axes[row, col].axis("off")

    axes[row, 0].set_ylabel(row_names[row])

plt.suptitle("Q3(b): Denoising Autoencoder Examples")
plt.tight_layout()

plt.savefig(
    f"{RESULTS_DIR}/q3b_reconstruction_examples.png",
    dpi=300
)
plt.close()

print("\nQ3(b) COMPLETED!")
print("All results saved in:", RESULTS_DIR)
