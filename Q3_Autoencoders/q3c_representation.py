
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

from torch.utils.data import DataLoader, Subset, TensorDataset

# ---------------------------------
# 1. Setup
# ---------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")
BATCH_SIZE = 128
PROBE_EPOCHS = 10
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

# Same balanced 10,000-image training subset
targets = np.array(train_dataset.targets)
selected = []

for class_id in range(10):
    indices = np.where(targets == class_id)[0][:1000]
    selected.extend(indices)

train_subset = Subset(train_dataset, selected)

train_loader = DataLoader(
    train_subset, batch_size=BATCH_SIZE, shuffle=False
)

test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False
)


# ---------------------------------
# 2. Autoencoder architecture
# Must match Q3(a) and Q3(b)
# ---------------------------------
class ConvAutoencoder(nn.Module):
    def __init__(self, bottleneck_size):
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


# ---------------------------------
# 3. Load frozen encoders
# ---------------------------------
bottleneck_sizes = [64, 128, 256]

models = {}

for size in bottleneck_sizes:
    model = ConvAutoencoder(size).to(DEVICE)

    path = f"{RESULTS_DIR}/autoencoder_{size}.pth"

    model.load_state_dict(
        torch.load(path, map_location=DEVICE)
    )

    model.eval()

    for parameter in model.encoder.parameters():
        parameter.requires_grad = False

    models[f"Clean_AE_{size}"] = model

# Load denoising autoencoder
denoising_model = ConvAutoencoder(256).to(DEVICE)

denoising_model.load_state_dict(
    torch.load(
        f"{RESULTS_DIR}/denoising_autoencoder_256.pth",
        map_location=DEVICE
    )
)

denoising_model.eval()

for parameter in denoising_model.encoder.parameters():
    parameter.requires_grad = False

models["Denoising_AE_256"] = denoising_model

print("All pretrained encoders loaded and frozen.")


# ---------------------------------
# 4. Extract frozen representations
# ---------------------------------
def extract_features(model, loader):
    features = []
    labels_list = []

    model.eval()

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)

            encoded = model.encoder(images)

            features.append(encoded.cpu())
            labels_list.append(labels)

    return (
        torch.cat(features),
        torch.cat(labels_list)
    )


# ---------------------------------
# 5. Train linear probe only
# Encoder weights remain frozen
# ---------------------------------
def evaluate_linear_probe(train_features,
                          train_labels,
                          test_features,
                          test_labels,
                          feature_size):

    probe = nn.Linear(feature_size, 10).to(DEVICE)

    optimizer = optim.Adam(
        probe.parameters(), lr=0.001
    )

    criterion = nn.CrossEntropyLoss()

    probe_train_loader = DataLoader(
        TensorDataset(train_features, train_labels),
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    for epoch in range(PROBE_EPOCHS):
        probe.train()

        for features, labels in probe_train_loader:
            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            outputs = probe(features)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

    probe.eval()
    correct = 0
    total = 0

    test_feature_loader = DataLoader(
        TensorDataset(test_features, test_labels),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    with torch.no_grad():
        for features, labels in test_feature_loader:
            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = probe(features)
            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    return 100 * correct / total


# ---------------------------------
# 6. Compare representations
# ---------------------------------
results = []

for name, model in models.items():

    print(f"\nEvaluating representation: {name}")

    train_features, train_labels = extract_features(
        model, train_loader
    )

    test_features, test_labels = extract_features(
        model, test_loader
    )

    feature_size = train_features.shape[1]

    accuracy = evaluate_linear_probe(
        train_features,
        train_labels,
        test_features,
        test_labels,
        feature_size
    )

    results.append({
        "Encoder": name,
        "Representation_Size": feature_size,
        "Linear_Probe_Test_Accuracy": accuracy
    })

    print(
        f"Representation size: {feature_size} | "
        f"Test accuracy: {accuracy:.2f}%"
    )


# ---------------------------------
# 7. Add reconstruction results
# from Q3(a) and Q3(b)
# ---------------------------------
results_df = pd.DataFrame(results)

reconstruction_df = pd.read_csv(
    f"{RESULTS_DIR}/q3a_reconstruction_results.csv"
)

reconstruction_map = {
    f"Clean_AE_{row['Bottleneck_Size']}":
        row["Validation_Reconstruction_MSE"]
    for _, row in reconstruction_df.iterrows()
}

# Denoising AE test reconstruction MSE
# is reported in the Q3(b) comparison
q3b_df = pd.read_csv(
    f"{RESULTS_DIR}/q3b_denoising_comparison.csv"
)

denoising_mse = q3b_df.loc[
    q3b_df["Condition"] == "Denoising_AE_Reconstruction",
    "Reconstruction_MSE"
].iloc[0]

results_df["Reconstruction_MSE"] = results_df[
    "Encoder"
].map(reconstruction_map)

results_df.loc[
    results_df["Encoder"] == "Denoising_AE_256",
    "Reconstruction_MSE"
] = denoising_mse

results_df.to_csv(
    f"{RESULTS_DIR}/q3c_representation_results.csv",
    index=False
)

print("\nQ3(c) REPRESENTATION RESULTS")
print(results_df.to_string(index=False))


# ---------------------------------
# 8. Plot linear probe accuracy
# ---------------------------------
plt.figure(figsize=(9, 5))

plt.bar(
    results_df["Encoder"],
    results_df["Linear_Probe_Test_Accuracy"]
)

plt.ylabel("Linear Probe Test Accuracy (%)")
plt.xlabel("Frozen Encoder")
plt.title("Q3(c): Class Information in Learned Representations")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig(
    f"{RESULTS_DIR}/q3c_representation_accuracy.png",
    dpi=300
)

plt.close()


# ---------------------------------
# 9. Compare reconstruction and
# classification performance
# ---------------------------------
plt.figure(figsize=(8, 5))

plt.scatter(
    results_df["Reconstruction_MSE"],
    results_df["Linear_Probe_Test_Accuracy"],
    s=100
)

for _, row in results_df.iterrows():
    plt.annotate(
        row["Encoder"],
        (
            row["Reconstruction_MSE"],
            row["Linear_Probe_Test_Accuracy"]
        )
    )

plt.xlabel("Reconstruction MSE")
plt.ylabel("Linear Probe Test Accuracy (%)")
plt.title("Q3(c): Reconstruction Quality vs Class Information")
plt.tight_layout()

plt.savefig(
    f"{RESULTS_DIR}/q3c_reconstruction_vs_classification.png",
    dpi=300
)

plt.close()

print("\nQ3(c) COMPLETED!")
print("Results saved in:", RESULTS_DIR)
