# Traffic Sign Recognition on GTSRB

ECE 5831 (Pattern Recognition and Neural Networks), Fall 2026 final project. Hady Bandar.

This project studies the accuracy, interpretability, and robustness of CNN-based traffic sign recognition on the 43-class German Traffic Sign Recognition Benchmark (GTSRB). It compares an MLP, a batch-normalized CNN, a reimplementation of the Sermanet & LeCun multi-scale CNN, data augmentation, class weighting, and a frozen ImageNet MobileNetV2. It then explains the CNN's decisions with Grad-CAM and tests the models under image corruptions (noise, blur, darkness, occlusion) and adversarial attacks (FGSM, PGD), with adversarial training as a defense.

## Links

- Final report: [report/ece5831-2026-final-project-report.pdf](report/ece5831-2026-final-project-report.pdf) ([Word version](report/ece5831-2026-final-project-report.docx), [Google Drive](DRIVE_REPORT_LINK))
- Presentation slides: [presentation/ece5831-final-project-slides.pptx](presentation/ece5831-final-project-slides.pptx) ([Google Drive, with narration](DRIVE_PRESENTATION_LINK))
- Presentation video: [Google Drive](DRIVE_PRESENTATION_LINK)
- Dataset: [Google Drive](DRIVE_DATASET_LINK)
- Google Drive project folder: [ece5831-2026-final-project](DRIVE_FOLDER_LINK)
- Demo video: none

## Results

| Model | Test accuracy |
|---|---|
| MLP | 91.77% |
| CNN | 99.17% |
| Multi-scale CNN (Sermanet & LeCun) | 95.83% |
| **CNN + data augmentation** | **99.32%** |
| CNN + class weights | 98.99% |
| MobileNetV2 (frozen, ImageNet) | 80.16% |
| CNN + adversarial training | 97.67% |
| Human (Stallkamp et al., 2012) | 98.84% |

- Augmentation helps against blur and darkness but makes the model more sensitive to Gaussian noise. Occluding 25% of the image drops every model below 47%.
- PGD with a perturbation of at most 4/255 per pixel lowers the CNN from 99.2% to 53.9%. Adversarial training raises this to 75.1% at a cost of 1.5 points of clean accuracy.

## How to run

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python prepare_data.py        # downloads GTSRB (~365 MB) and writes data/gtsrb_32.npz
jupyter notebook final-project.ipynb
```

Instead of running `prepare_data.py`, you can download `gtsrb_32_processed.zip` from the dataset folder on Google Drive and extract `gtsrb_32.npz` into `data/`. Running the whole notebook takes about an hour on a laptop CPU. Set the environment variable `QUICK=1` to run every cell on a small subset for one epoch as a quick check.

## Repository layout

| Path | Contents |
|---|---|
| `final-project.ipynb` | Main notebook with all experiments and executed results |
| `prepare_data.py` | Downloads GTSRB, crops each image to its ROI, resizes to 32x32, and saves NumPy arrays |
| `adversarial_example.py` | Standalone script that finds a stop sign PGD fools and draws the adversarial example figure |
| `models/` | Trained Keras models (baseline CNN, CNN with augmentation, adversarially trained CNN) |
| `figures/` | Figures produced by the notebook |
| `report/` | Final report (IEEE conference format), PDF and Word |
| `presentation/` | Presentation slides |
| `proposal.md` | Project proposal |

## Dataset

J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel, "Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition," *Neural Networks*, vol. 32, pp. 323–332, 2012. Downloaded from the official [GTSRB archive](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html). The Google Drive dataset folder contains the three original archives and the processed 32x32 arrays used by the notebook.
