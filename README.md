# Traffic Sign Recognition on GTSRB

Final project for ECE 5831 (Pattern Recognition and Neural Networks), Fall 2026, by Hady Bandar.

I trained several models on the German Traffic Sign Recognition Benchmark (43 classes), from a simple MLP up to CNNs with augmentation and a pretrained MobileNetV2. The best one, a CNN trained with data augmentation, gets 99.32% on the test set. I also used Grad-CAM to see what the CNN looks at, and tested how well it holds up against noise, blur, darkness, occlusion and adversarial attacks.

## Links

- Report: [PDF](report/ece5831-2026-final-project-report.pdf) / [Google Drive](https://drive.google.com/drive/folders/1QLuQ1yUmO9ktuXUvVITytLHiDuRwSnw5)
- Slides: [PPTX](presentation/ece5831-final-project-slides.pptx) / [Google Drive](https://drive.google.com/drive/folders/1QLuQ1yUmO9ktuXUvVITytLHiDuRwSnw5)
- Presentation video: [Google Drive](https://drive.google.com/drive/folders/1QLuQ1yUmO9ktuXUvVITytLHiDuRwSnw5)
- Dataset: [Google Drive](https://drive.google.com/drive/folders/1QLuQ1yUmO9ktuXUvVITytLHiDuRwSnw5)
- Full Drive folder: [ece5831-2026-final-project](https://drive.google.com/drive/folders/1QLuQ1yUmO9ktuXUvVITytLHiDuRwSnw5)
- Demo video: none

## Running it

```powershell
pip install -r requirements.txt
python prepare_data.py
jupyter notebook final-project.ipynb
```

`prepare_data.py` downloads GTSRB and builds `data/gtsrb_32.npz`. You can skip that step by grabbing `gtsrb_32_processed.zip` from the Drive dataset folder and unzipping it into `data/`.
