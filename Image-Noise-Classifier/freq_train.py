import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import winsound

from freq_dataset import NoisePair
from freq_model import FreqAwareSiamese, SiameseCfg

#calculate the contrastive loss on embeddings

def c_loss(e1:torch.Tensor, e2:torch.Tensor, y:torch.Tensor, margin:float=1.0)-> torch.Tensor:
    #1=same distribtuion
    d=torch.norm(e1 - e2, dim=1)
    pos=y
    neg=1.0-y
    loss=pos*(d**2)+neg*(torch.clamp(margin - d, min=0.0) ** 2)
    return loss.mean()


def accuracy_from_logits(logits:torch.Tensor, y:torch.Tensor) -> float:
    probs=torch.sigmoid(logits)
    preds=(probs > 0.5).float()
    return (preds == y).float().mean().item()


def main():
    torch.backends.cudnn.benchmark = True
    TRAIN_CSV = "train.csv"
    VAL_CSV = "validation.csv"
    IMG_FOLDER = "samples"

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(torch.cuda.is_available())

    BATCH_SIZE = 16
    EPOCHS = 35
    LR = 2e-4
    WD = 1e-3
    LAMBDA_CONTRAST = 0.25
    CONTRAST_MARGIN = 1.0

    
    #saving every epoch
    CKPT_DIR = "checkpoints"
    os.makedirs(CKPT_DIR, exist_ok=True)
    BEST_PATH = "best_freq_siamese.pth"


    torch.backends.cudnn.benchmark = True
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass
    
    #initializations
    train_ds = NoisePair(TRAIN_CSV, IMG_FOLDER, mode="tr")
    val_ds = NoisePair(VAL_CSV, IMG_FOLDER, mode="v")
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    cfg = SiameseCfg(
        h=256,
        w=256,
        n_freq_bins=64,
        use_moments=True,
        freq_mlp_dim=128,
        emb_dim=512,
        head_hidden=512,
        dropout=0.5,
    )
    model = FreqAwareSiamese(cfg).to(DEVICE)
    bce = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    scaler = torch.cuda.amp.GradScaler(enabled=(DEVICE == "cuda"))
    best_val = 0.0

    #training loop

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total_acc = 0.0
        n_batches = 0

        for img1, img2, y in train_loader:
            img1 = img1.to(DEVICE, non_blocking=True)
            img2 = img2.to(DEVICE, non_blocking=True)
            y = y.to(DEVICE, non_blocking=True)
            if torch.rand(1).item() < 0.5:
                img1, img2 = img2, img1

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(enabled=(DEVICE == "cuda")):
                logits, e1, e2 = model(img1, img2, return_embeddings=True)
                bce_loss = bce(logits, y)
                ctr_loss = c_loss(e1, e2, y, margin=CONTRAST_MARGIN)
                loss = bce_loss + LAMBDA_CONTRAST * ctr_loss

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item()
            total_acc += accuracy_from_logits(logits.detach(), y)
            n_batches += 1

        scheduler.step()

        tr_loss = total_loss / max(n_batches, 1)
        tr_acc = total_acc / max(n_batches, 1)

        #validation
        model.eval()
        val_acc_sum = 0.0
        val_batches = 0

        with torch.no_grad():
            for img1, img2, y in val_loader:
                img1 = img1.to(DEVICE, non_blocking=True)
                img2 = img2.to(DEVICE, non_blocking=True)
                y = y.to(DEVICE, non_blocking=True)


                logits1= model(img1, img2)
                logits2= model(img2, img1)
                logits= 0.5 * (logits1 + logits2)
                val_acc_sum+=accuracy_from_logits(logits, y)
                val_batches+=1



        val_acc=val_acc_sum/max(val_batches,1)
        print("E "+str(epoch)+" L " + str(tr_loss)+" Train acc " + str(tr_acc) + " Val acc "+ str(val_acc))

        ckpt_path = os.path.join(CKPT_DIR, f"freq_siamese_e{epoch}.pth") #saving every epoch cause this will never finish training
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "val_acc": val_acc,
                "best_val": best_val,
                "config": cfg.__dict__,
            },
            ckpt_path,
        )

        # also saving best model separately
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), BEST_PATH)
            print("NEW BEST:"+ str(best_val))

    winsound.Beep(2000,5000) #Wake me up when september ends
    #TODO make this sound less annoying


if __name__ == "__main__":
    main()
