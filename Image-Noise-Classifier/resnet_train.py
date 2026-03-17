import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
import numpy as np
import pandas as pd
from resnet_dataset import NoisePair
from resnet_model import SiameseResNet
import winsound

# CONFIG
TRAIN_CSV = "train.csv"
VAL_CSV = "validation.csv"
TEST_CSV = "test.csv"
NPY_FOLDER = "samples"
BATCH_SIZE = 32 #64 crashes
EPOCHS = 30
LR = 1e-4 #tried 1e-3,5e-4, 1e-5 5e-5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_FOLDS = 5

print(torch.cuda.is_available())

def compute_metrics(model, loader):
    model.eval()
    labels_all = []
    probs_all = []

    with torch.no_grad():
        for img1, img2, label in loader:
            img1, img2 = img1.to(DEVICE), img2.to(DEVICE)
            logits = model(img1, img2).squeeze()
            probs = torch.sigmoid(logits)

            labels_all.extend(label.cpu().numpy())
            probs_all.extend(probs.cpu().numpy())

    labels_all = np.array(labels_all)
    probs_all = np.array(probs_all)
    preds = (probs_all > 0.5).astype(int)

    acc = accuracy_score(labels_all, preds)
    return acc


def train_fold(fold_idx, train_df, val_df):
    print("FOLD" + str(fold_idx+1))
    train_ds = NoisePair(train_df, NPY_FOLDER, mode="tr")
    val_ds = NoisePair(val_df, NPY_FOLDER, mode="v")
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)

    model = SiameseResNet().to(DEVICE) #new model for new fold
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    best_fold_acc = 0
    fold_model_path = f"resnet_fold{fold_idx}.pth"

    for epoch in range(EPOCHS):
        model.train()
        epoch_loss = 0
        for img1, img2, label in train_loader:
            img1, img2, label = img1.to(DEVICE), img2.to(DEVICE), label.to(DEVICE)
            optimizer.zero_grad()
            logits = model(img1, img2).squeeze()
            loss = criterion(logits, label)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        scheduler.step()
        val_acc = compute_metrics(model, val_loader)
        print("Fold" + str(fold_idx+1)+" E "+str(epoch+1)+ " L "+ str(epoch_loss / len(train_loader))+ " ACC "+ str(val_acc))
        if val_acc > best_fold_acc:
            best_fold_acc = val_acc
            torch.save(model.state_dict(), fold_model_path)

    print("F "+str(fold_idx+1)+" best acc "+ str(best_fold_acc))
    return best_fold_acc


def main():
    #tried something before and now i gotta do this
    df_train_orig = pd.read_csv(TRAIN_CSV)
    df_val_orig = pd.read_csv(VAL_CSV)
    full_df = pd.concat([df_train_orig, df_val_orig], ignore_index=True)

    #stratisfied to have a balanced number of 0s and 1s
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=337)

    labels = full_df["label"].values
    fold_accuracies = []

    #training loop
    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(full_df, labels)):
        train_sub = full_df.iloc[train_idx]
        val_sub = full_df.iloc[val_idx]

        acc = train_fold(fold_idx, train_sub, val_sub)
        fold_accuracies.append(acc)

    print("Final average acc" + str(np.mean(fold_accuracies)))

    winsound.Beep(2000, 5000)  # wake me up when september ends
    # TODO make this sound less annoying


if __name__ == "__main__":
    main()