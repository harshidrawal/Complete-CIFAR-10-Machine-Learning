
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torchvision.datasets import CIFAR10
from torchvision import transforms
from torch.utils.data import DataLoader, Subset

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score
)

# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

RESULTS = "Q4_SVM_Clustering/results"
MODEL_PATH = "Q3_Autoencoders/results/autoencoder_256.pth"

os.makedirs(RESULTS, exist_ok=True)

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cpu")
BATCH_SIZE = 128

class_names = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# --------------------------------------------------
# 2. LOAD CIFAR-10 DATASET
# --------------------------------------------------

print("Loading CIFAR-10 dataset...")

transform = transforms.ToTensor()

train_data = CIFAR10(
    root="data",
    train=True,
    download=False,
    transform=transform
)

# Select 500 images per class = 5000 images
targets = np.array(train_data.targets)
rng = np.random.default_rng(42)

selected_indices = []

for class_id in range(10):
    class_indices = np.where(targets == class_id)[0]

    selected = rng.choice(
        class_indices,
        500,
        replace=False
    )

    selected_indices.extend(selected)

subset = Subset(train_data, selected_indices)

loader = DataLoader(
    subset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("Selected images:", len(subset))

# --------------------------------------------------
# 3. ORIGINAL Q3 AUTOENCODER ENCODER
# --------------------------------------------------

class Encoder(nn.Module):

    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(

            nn.Conv2d(
                3, 32,
                kernel_size=3,
                stride=2,
                padding=1
            ),

            nn.ReLU(),

            nn.Conv2d(
                32, 64,
                kernel_size=3,
                stride=2,
                padding=1
            ),

            nn.ReLU(),

            nn.Flatten(),

            nn.Linear(
                64 * 8 * 8,
                256
            )
        )

    def forward(self, x):
        return self.encoder(x)


# --------------------------------------------------
# 4. LOAD TRAINED Q3 CHECKPOINT
# --------------------------------------------------

print("\nLoading trained 256-dimensional autoencoder...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=device
)

encoder_model = Encoder().to(device)

encoder_model.load_state_dict(checkpoint, strict=False)

encoder_model.eval()

print("Autoencoder encoder loaded successfully!")

# --------------------------------------------------
# 5. EXTRACT FEATURES
# --------------------------------------------------

print("\nExtracting 256-dimensional features...")

features = []
labels = []

with torch.no_grad():

    for images, batch_labels in loader:

        images = images.to(device)

        batch_features = encoder_model(images)

        features.append(batch_features.cpu().numpy())

        labels.extend(batch_labels.numpy())

X = np.vstack(features)
y = np.array(labels)

print("Feature matrix shape:", X.shape)
print("Label array shape:", y.shape)

# --------------------------------------------------
# 6. STANDARDIZE FEATURES
# --------------------------------------------------

print("\nStandardizing features...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# --------------------------------------------------
# 7. K-MEANS CLUSTERING
# --------------------------------------------------

print("\nPerforming K-Means clustering...")

# Ground-truth labels are NOT used during fitting
kmeans = KMeans(
    n_clusters=10,
    random_state=42,
    n_init=10
)

clusters = kmeans.fit_predict(X_scaled)

print("K-Means clustering completed!")

# --------------------------------------------------
# 8. EVALUATION METRICS
# --------------------------------------------------

print("\nCalculating evaluation metrics...")

# Labels are used only after clustering
ari = adjusted_rand_score(y, clusters)

nmi = normalized_mutual_info_score(
    y,
    clusters
)

# Purity calculation
contingency = np.zeros(
    (10, 10),
    dtype=int
)

for true_label, cluster_id in zip(y, clusters):

    contingency[cluster_id, true_label] += 1

purity = (
    np.sum(np.max(contingency, axis=1))
    / len(y)
)

print("\n========== Q4(c) CLUSTERING RESULTS ==========")

print(f"Adjusted Rand Index (ARI): {ari:.4f}")
print(f"Normalized Mutual Information (NMI): {nmi:.4f}")
print(f"Purity: {purity:.4f}")

# --------------------------------------------------
# 9. SAVE METRICS
# --------------------------------------------------

metrics = pd.DataFrame({

    "Metric": [
        "Adjusted Rand Index (ARI)",
        "Normalized Mutual Information (NMI)",
        "Purity"
    ],

    "Score": [
        ari,
        nmi,
        purity
    ]

})

metrics.to_csv(
    f"{RESULTS}/q4c_clustering_metrics.csv",
    index=False
)

# --------------------------------------------------
# 10. SAVE CLUSTER-CLASS DISTRIBUTION
# --------------------------------------------------

distribution = pd.DataFrame(
    contingency,
    index=[f"Cluster_{i}" for i in range(10)],
    columns=class_names
)

distribution.to_csv(
    f"{RESULTS}/q4c_cluster_class_distribution.csv"
)

# --------------------------------------------------
# 11. PCA VISUALIZATION
# --------------------------------------------------

print("\nCreating PCA visualization...")

pca = PCA(
    n_components=2,
    random_state=42
)

X_2d = pca.fit_transform(X_scaled)

plt.figure(figsize=(9, 7))

scatter = plt.scatter(
    X_2d[:, 0],
    X_2d[:, 1],
    c=clusters,
    cmap="tab10",
    s=8,
    alpha=0.65
)

plt.colorbar(
    scatter,
    label="Cluster"
)

plt.title(
    "K-Means Clustering of CIFAR-10 Autoencoder Features"
)

plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")

plt.tight_layout()

plt.savefig(
    f"{RESULTS}/q4c_kmeans_pca.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 12. CLUSTER-CLASS HEATMAP
# --------------------------------------------------

print("Creating cluster-class heatmap...")

plt.figure(figsize=(10, 7))

plt.imshow(
    contingency,
    aspect="auto",
    cmap="Blues"
)

plt.colorbar(
    label="Number of images"
)

plt.xticks(
    range(10),
    class_names,
    rotation=45
)

plt.yticks(
    range(10),
    [f"Cluster_{i}" for i in range(10)]
)

plt.xlabel("True CIFAR-10 Class")
plt.ylabel("K-Means Cluster")

plt.title(
    "Cluster-Class Distribution"
)

plt.tight_layout()

plt.savefig(
    f"{RESULTS}/q4c_cluster_class_heatmap.png",
    dpi=300
)

plt.close()

# --------------------------------------------------
# 13. FINAL OUTPUT
# --------------------------------------------------

print("\n========== Q4(c) COMPLETED ==========")

print("\nSaved files:")

print("1. q4c_clustering_metrics.csv")
print("2. q4c_cluster_class_distribution.csv")
print("3. q4c_kmeans_pca.png")
print("4. q4c_cluster_class_heatmap.png")

print("\nResults saved in:", RESULTS)
