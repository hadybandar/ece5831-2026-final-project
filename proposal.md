# ECE 5831 Final Project Proposal

**Title:** Traffic Sign Recognition with Convolutional Neural Networks: Accuracy, Interpretability, and Robustness on GTSRB
**Student(s):** _Your name(s)_  **Date:** October 2026

## Motivation

Traffic sign recognition is a core perception task for advanced driver-assistance systems and automated driving. It is a well-posed multi-class pattern recognition problem (43 classes) with real-world difficulties: large class imbalance, low resolution, motion blur, poor lighting, occlusion, and visually similar classes (e.g., speed limits 30/50/80). Beyond raw accuracy, a safety-relevant classifier must be explainable and robust to image corruptions and adversarial perturbations, which makes this a worthwhile study of how CNNs succeed and fail.

## Prior Work

- **Stallkamp et al. (2011, 2012)** introduced the German Traffic Sign Recognition Benchmark (GTSRB) with 39,209 training and 12,630 test images; human accuracy is 98.84%.
- **Sermanet & LeCun (2011)** used a multi-scale CNN that feeds early-layer features directly to the classifier.
- **Cireşan et al. (2012)** reached 99.46% with a committee of CNNs (multi-column DNN), exceeding human performance.
- **He et al. (2016, ResNet)** and **Sandler et al. (2018, MobileNetV2)** provide modern architectures usable via transfer learning.
- **Selvaraju et al. (2017, Grad-CAM)** visualizes the image regions that drive a CNN's decision.
- **Goodfellow et al. (2015, FGSM)**, **Madry et al. (2018, PGD)**, and **Eykholt et al. (2018)** showed that small or physical perturbations (e.g., stickers on stop signs) can fool sign classifiers. **Hendrycks & Dietterich (2019)** benchmarked robustness to common corruptions.

## Approach

1. **Data pipeline:** crop each image to its annotated region of interest, resize to 32×32, and split validation data *by physical sign track* to avoid leakage between near-identical frames.
2. **Baselines:** an MLP and a CNN trained from scratch, followed by a reimplementation of the Sermanet & LeCun multi-scale CNN.
3. **Training study:** effect of data augmentation, batch normalization, dropout, learning-rate schedules, and class-weighting on accuracy.
4. **Transfer learning:** fine-tune MobileNetV2/ResNet50 pretrained on ImageNet and compare accuracy, model size, and inference time.
5. **Interpretability:** Grad-CAM heatmaps and confusion-matrix analysis of the most confused classes.
6. **Robustness:** accuracy under synthetic noise, blur, brightness, and occlusion; FGSM/PGD adversarial attacks; and adversarial training as a defense.

## Goals and Timeline

| Milestone | Goals |
|---|---|
| Progress update (Nov 13) | Data pipeline complete; MLP and CNN baselines trained; multi-scale CNN reimplemented; first accuracy and confusion-matrix results. |
| Final (Dec 14) | Training ablations, transfer-learning comparison, Grad-CAM analysis, corruption and adversarial robustness experiments, adversarial-training defense, report and video. |

**Success criteria:** ≥98% test accuracy for the best model, a quantified robustness drop under each corruption/attack, and a measurable robustness gain from adversarial training.

## Deliverables

- Public GitHub repository `ece5831-2026-final-project` with `final-project.ipynb` (executed), training code, and trained models.
- IEEE-format report (abstract, introduction, literature review, results, discussion).
- 15-minute recorded presentation and a YouTube demo classifying signs from images/webcam with Grad-CAM overlays.
- Processed dataset shared via Google Drive.
