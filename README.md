# Traffic Sign Recognition on GTSRB

ECE 5831 (Pattern Recognition and Neural Networks), Fall 2026 final project.

CNN-based classification of the 43-class German Traffic Sign Recognition Benchmark (GTSRB), with a study of training choices, transfer learning, Grad-CAM interpretability, and robustness to image corruptions and adversarial attacks.

## Links

- Presentation video: _TBD_
- Presentation slides: [presentation/ece5831-final-project-slides.pptx](presentation/ece5831-final-project-slides.pptx)
- Report: _TBD_
- Dataset (Google Drive): _TBD_
- Demo video (YouTube): _TBD_

## How to run

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
python prepare_data.py        # downloads GTSRB (~365 MB) and writes data/gtsrb_32.npz
jupyter notebook final-project.ipynb
```

## Repository layout

| Path | Contents |
|---|---|
| `prepare_data.py` | Downloads GTSRB, crops each image to its ROI, resizes to 32x32, saves NumPy arrays |
| `final-project.ipynb` | Main notebook with executed results |
| `adversarial_example.py` | Picks a stop sign that PGD fools and draws the adversarial example figure |
| `models/` | Trained Keras models |
| `figures/` | Figures used in the report and slides |
| `presentation/` | Presentation slides |
| `proposal.md` | Project proposal |

## Dataset

J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel, "Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition," *Neural Networks*, 2012. Downloaded from the official [GTSRB archive](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html).
