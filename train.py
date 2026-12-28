import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

data_dir = "/content/dataset/dataset"
if not os.path.isdir(data_dir):
    data_dir = "/content/dataset"

classes = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
print("Found words:", classes)

X, y = [], []
label_map = {name: idx for idx, name in enumerate(classes)}

for word in classes:
    word_path = os.path.join(data_dir, word)
    for clip in sorted(os.listdir(word_path)):
        clip_path = os.path.join(word_path, clip)
        if not os.path.isdir(clip_path):
            continue
        frames = sorted([f for f in os.listdir(clip_path) if f.endswith(".png")])
        if len(frames) != 30:
            continue
        imgs = [cv2.imread(os.path.join(clip_path, f), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0 for f in frames]
        X.append(np.array(imgs))
        y.append(label_map[word])

X = np.array(X)
y = np.array(y)
print(f"Loaded {len(X)} clips with shape {X.shape}")

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

class LipDataset(Dataset):
    def __init__(self, X, y, augment=False):
        self.X = X
        self.y = y
        self.augment = augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        clip = self.X[idx].copy()
        if self.augment:
            # Random horizontal flip
            if np.random.rand() < 0.5:
                clip = np.flip(clip, axis=2).copy()
            # Random brightness & contrast jitter (robustness to different lighting)
            if np.random.rand() < 0.7:
                alpha = np.random.uniform(0.75, 1.25)  # contrast
                beta = np.random.uniform(-0.15, 0.15)  # brightness
                clip = np.clip(clip * alpha + beta, 0.0, 1.0)
        return torch.tensor(clip).unsqueeze(0), torch.tensor(self.y[idx], dtype=torch.long)

train_loader = DataLoader(LipDataset(X_train, y_train, augment=True), batch_size=8, shuffle=True)
val_loader = DataLoader(LipDataset(X_val, y_val, augment=False), batch_size=8, shuffle=False)

class LipReaderNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv3d(1, 32, kernel_size=(3, 5, 5), padding=(1, 2, 2)),
            nn.BatchNorm3d(32),
            nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(32, 64, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(64),
            nn.ReLU(),
            nn.MaxPool3d((1, 2, 2)),
            nn.Conv3d(64, 128, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool3d((30, 1, 1))
        )
        self.gru = nn.GRU(128, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.cnn(x)
        x = x.squeeze(-1).squeeze(-1)
        x = x.permute(0, 2, 1)
        out, _ = self.gru(x)
        out = out.mean(dim=1)
        return self.fc(out)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training on:", device)

model = LipReaderNet(len(classes)).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

best_acc = 0.0
for epoch in range(1, 61):
    model.train()
    train_loss = 0
    for clips, labels in train_loader:
        clips, labels = clips.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(clips)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for clips, labels in val_loader:
            clips, labels = clips.to(device), labels.to(device)
            preds = model(clips).argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    val_acc = correct / total

    if val_acc >= best_acc:
        best_acc = val_acc
        torch.save({"model_state": model.state_dict(), "classes": classes}, "lip_model.pth")

    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch {epoch:02d}/60 | Loss: {train_loss/len(train_loader):.3f} | Val Acc: {val_acc*100:.1f}% (Best: {best_acc*100:.1f}%)")