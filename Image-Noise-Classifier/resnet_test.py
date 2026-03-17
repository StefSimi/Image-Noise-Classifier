import torch
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader
from resnet_dataset import NoisePair
from resnet_model import SiameseResNet

#CONFIG
TEST_CSV = "test.csv"
IMG_FOLDER = "samples"
BATCH_SIZE = 32
N_FOLDS = 5
OUTPUT_FILE = "submissionFinalLetMeSleep.csv"
THRESHOLD = 0.64

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(torch.cuda.is_available())

def main():
    test_ds = NoisePair(TEST_CSV, IMG_FOLDER, mode="te")
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    models = []
    for i in range(N_FOLDS):
        model_path = f"resnet_fold{i}.pth"
        try:
            model = SiameseResNet().to(DEVICE)
            model.load_state_dict(torch.load(model_path, map_location=DEVICE))
            model.eval()
            models.append(model)
        except FileNotFoundError:
            print(f"{model_path} doesn't exist")

    if not models:
        raise RuntimeError("no models exist")

    all_probs = []
    with torch.no_grad():
        for img1, img2, _ in test_loader:
            img1 = img1.to(DEVICE)
            img2 = img2.to(DEVICE)
            batch_probs_sum = torch.zeros(img1.size(0), device=DEVICE)

            for model in models:
                logits = model(img1, img2).squeeze()
                probs = torch.sigmoid(logits)
                batch_probs_sum += probs
            avg_probs = batch_probs_sum / len(models)
            all_probs.extend(avg_probs.cpu().numpy())
    predictions = (np.array(all_probs) > THRESHOLD).astype(int)
    df_ids = test_ds.df
    formatted_ids = [
        f"({row['id_noise_1']},{row['id_noise_2']})"
        for _, row in df_ids.iterrows()
    ]
    submission = pd.DataFrame({
        "id_pair": formatted_ids,
        "label": predictions
    })
    submission.to_csv(OUTPUT_FILE, index=False)
    print(submission.head(3))

if __name__ == "__main__":
    main()