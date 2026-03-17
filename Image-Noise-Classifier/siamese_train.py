import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from siamese_dataset import NoisePair
from siamese_model import SiameseNet


TRAIN_CSV = "train.csv"
VAL_CSV = "validation.csv"
IMG_FOLDER = "samples"
BATCH_SIZE = 16
EPOCHS = 40
LR = 3e-4
EMBED_DIM = 128
ARCFACE_SCALE = 30.0 #scaling factor for logits
ARCFACE_MARGIN = 0.30 #angular margin

BEST_MODEL_PATH = "best_model_arcface.pth"
BEST_INFO_PATH = "best_model_arcface_meta.npz"  # for threshold



DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(torch.cuda.is_available())




def cosine_similarity(z1, z2):
    return F.cosine_similarity(z1, z2)
def cosine_distance(z1, z2):
    return 1.0 - cosine_similarity(z1, z2)


#ArcFace-style pairwise loss
#we compute cosine similarity,
#then apply an additive margin m only to the positive pairs
#then pass s*(cos-m*y) into bcewlogits
def arcface_pairwise_loss(z1, z2, labels, s=ARCFACE_SCALE, m=ARCFACE_MARGIN):
    #normalize the embeddings first
    z1 = F.normalize(z1, p=2, dim=1)
    z2 = F.normalize(z2, p=2, dim=1)
    cos_sim = cosine_similarity(z1, z2)  # [-1,1]
    y = labels.float()
    cos_margin = cos_sim - m * y
    logits = s * cos_margin
    loss = F.binary_cross_entropy_with_logits(logits, y)
    return loss


#helper func for validation
def collect_val_distances(model, loader):
    model.eval()
    all_dists = []
    all_labels = []

    with torch.no_grad():
        for img1, img2, labels in loader:
            img1 = img1.to(DEVICE)
            img2 = img2.to(DEVICE)

            z1, z2 = model(img1, img2)
            z1 = F.normalize(z1, p=2, dim=1)
            z2 = F.normalize(z2, p=2, dim=1)

            dists = cosine_distance(z1, z2).cpu().numpy()
            all_dists.extend(dists.tolist())
            all_labels.extend(labels.numpy().tolist())

    return np.array(all_dists), np.array(all_labels)


def eval_at_threshold(dists, labels, thr):
    preds=(dists < thr).astype(int)
    acc=accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    return acc, precision, recall, f1


def tune_threshold(dists, labels):
    best_thr = 0.5
    best_f1 = 0.0
    best_acc = 0.0
    best_p = 0.0
    best_r = 0.0
    for t in np.linspace(0.05, 1.5, 60): #loop through thresholds to find the best one
        acc, p, r, f1 = eval_at_threshold(dists, labels, t)
        if acc > best_acc:
            best_acc = acc
            best_f1 = f1
            best_thr = t
            best_p = p
            best_r = r

    return best_thr, best_acc, best_p, best_r, best_f1


#training loop
def main():
    #initializations
    train_ds = NoisePair(TRAIN_CSV, IMG_FOLDER)
    val_ds = NoisePair(VAL_CSV, IMG_FOLDER)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE)
    model = SiameseNet(embedding_dim=EMBED_DIM).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    best_val_acc = 0.0
    best_val_thr = 0.5
    patience = 6
    patience_counter = 0

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for img1, img2, labels in train_loader:
            img1 = img1.to(DEVICE)
            img2 = img2.to(DEVICE)
            labels = labels.to(DEVICE)
            optimizer.zero_grad()
            z1, z2 = model(img1, img2)
            loss = arcface_pairwise_loss(z1, z2, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        scheduler.step()
        avg_loss = running_loss / len(train_loader)

        #validation
        val_dists, val_labels = collect_val_distances(model, val_loader)

        thr, acc, p, r, f1 = tune_threshold(val_dists, val_labels)
        print("E" + str(epoch+1)+ "L "+str(avg_loss)+" Acc " + str(acc)+ " Thr "+ str(thr))
        #print(f1)
        #print(r)


        if acc > best_val_acc:
            best_val_acc = acc
            best_val_thr = thr
            patience_counter = 0


            torch.save(model.state_dict(), BEST_MODEL_PATH)
            np.savez(
                BEST_INFO_PATH,
                best_threshold=best_val_thr,
                best_val_f1=f1,
                best_val_acc=best_val_acc,
                best_val_precision=p,
                best_val_recall=r
            )
        else: #early stopping
            patience_counter += 1

        if patience_counter >= patience:
            print("stopped early")
            break
    print("Best acc" +str(best_val_acc)+" Best thr " + str(best_val_thr))



if __name__ == "__main__":
    main()