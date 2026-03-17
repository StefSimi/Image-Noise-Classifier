# Image Noise Classifier Project Report

**Author**: Simion Ștefan
**Date**: December 2025 

---

## Introduction
In this project, we aim to train a classification model on a dataset containing pairs of noise images, where an image pair can belong to the same distribution or not, leading to a binary classification task. 

## Preprocessing
To first understand the kind of task we are dealing with, we need to first visually analyze the given dataset. 
* As a "human" test, I tried loading up random pairs from the training dataset and trying to manually guess their label. Out of 100 tested pairs, I managed to correctly guess 55. 
* We start off by standardizing our dataset using Z-Score Normalization.
* We calculate the mean and standard deviation of the training set, save it to a file, then load it whenever we want to train a model.
* The image is type casted and dimensionally adjusted, in order to comply with PyTorch's Conv2d's expected inputs. 
* In order to not overfit our model when training, we apply a series of transformations to the data, while keeping in mind that we are working with noise, as to not alter it. Such safe transformations are horizontal and vertical flipping or rotating the image.
* Extracting small patches instead of using the full image was also experimented with, but did not yield positive results. 

---

## Models Evaluated

I initially treated the task as an image classification task. Later, when the resulting accuracy wasn't up to par, I started treating it as a statistical similarity detection task. Still, my best accuracy came from a ResNet-like model.

### 1. Siamese ResNet-like Embedding Network
The first model I implemented was a Siamese ResNet-like embedding network trained with an ArcFace-style pairwise loss. 
* It's built from a small CNN with residual blocks, downsampling stages, and global average pooling, producing a 128-dim L2-normalized embedding vector.
* The encoder follows a ResNet-style layout with four stages, each containing two residual blocks, each residual block using a skip connection.
* Training uses an ArcFace style pairwise objective: cosine similarity is computed between normalized embeddings, an additive margin m is applied only to positive pairs, and the result is scaled by s and optimized with BCEWithLogits. 
* The training loop uses Adam, a StepLR scheduler, early stopping on validation accuracy, and threshold tuning on cosine distance.
* Running the model on the test data produces an accuracy of about 65% and 69%, despite a 75% accuracy on the validation set.

### 2. Frequency-Aware Siamese Verification Network
For the second model, I tried using a statistical similarity approach. I implemented a frequency-aware Siamese verification network that combines special CNN features with FFT-based frequency statistics. 
* In order to not lose important features, each input image is treated as a $1\times256\times256$ tensor, which unfortunately leads to extremely long training times. 
* For frequency information, the model computes a 2D real FFT of the input, takes the magnitude to power spectrum, applies log1p, then performs a radial average into n_bins frequency bins.
* Training uses a hybrid objective: a main BCEWithLogitsLoss on the pair logit, plus a weighted contrastive loss on the embeddings.
* The loop uses AdamW with weight decay and a Cosine AnnealingLR scheduler.
* Due to the long training (around 2.5 hours per Epoch), only one instance of this model was trained, without any hyperparameter tuning. Still, an accuracy of 75% was obtained on the Validation set.

### 3. ResNet18 Pair Classifier (Best Model)
The third model is a more standard ResNet18 pair classifier. 
* Each input is a 1-channel image, normalized and augmented with flips as usual. 
* The backbone is a ResNet18 architecture initialized from scratch with its first convolution modified to accept 1-channel inputs.
* The original ResNet fully-connected classifier is removed, so the network outputs a feature vector per image. 
* In the Siamese forward pass, the encoder extracts two feature vectors f1 and f2, which are combined using a "smart comparator" representation: concatenation of fl and fl, and fl-f2. This combined vector is fed into a small MLP head that outputs a single logit. 
* Training uses BCEWithLogitsLoss, optimized with AdamW and a CosineAnnealingLR scheduler. 
* Even without hyperparameter tuning, this model managed to output an accuracy of 77% on the validation dataset, and a 74% accuracy on the test set.
* To further increase accuracy, we train an ensemble via 5-fold stratified cross-validation, then the test inference is being ran using the best epoch of every fold, and the final prediction averages their predicted probabilities.  Threshold tuning is then applied on the validation set.

---

## Hyperparameter Tuning
* Different learning rates and schedulers were experimented with, and the best ones were chosen. 
* Optimizing the number of epochs a model needs to fully train can be done in multiple ways.  For the first model, I used early stopping, and for the rest I just saved the best epoch. 
* Batch size tuning was also implemented. Here, bigger usually means better. However, we can very quickly run out of memory. 

---

## Unsuccessful Approaches
A number of ways to improve overall accuracy were tested, some of which have shown potential, while others produced far worse results.
* **"Graphing" the data**: This idea occurred very early into the project, before any actual models were developed. The basic principle was to attribute each matching training pair to a class, and if at least one of the 2 images already belonged to a class, the classes would be merged, creating a sort of graph, with the property that each image in a graph would belong to the same distribution as all other images in the same graph. While this idea was promising in theory, the number of training sets was too small compared to the total number of images to actually produce large graphs. 
* **Confidence-Based Pseudo-Labeling**: Continuing the idea of expanding the training dataset, we could run our best model on the testing dataset, extract the pairs with a high confidence, and add them to the training dataset. The results were highly disappointing: the new model had a 51% accuracy, basically randomly guessing every single time. This could have happened due to several reasons, from faulty implementation, to not having strict enough confidence levels on the chosen pairs (in my implementation, pairs were considered "high confidence" if they had either >90% or <10% confidence).
## Conclusions
Although the ResNet18 model produces acceptable results, this model comes nowhere near close to the accuracies of the first-place contestants, even with hyperparameter tuning. This leads me to believe that my approach is fundamentally incorrect. 
