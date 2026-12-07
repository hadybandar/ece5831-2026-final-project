"""Redraw figures/adversarial_example.png with test signs that PGD (eps = 4/255) actually fools."""
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

CLASS_NAMES = {14: "Stop", 13: "Yield", 17: "No entry", 1: "Speed limit (30km/h)"}
data = np.load("data/gtsrb_32.npz")
x_test, y_test = data["x_test"].astype("float32") / 255.0, data["y_test"]
cnn = keras.models.load_model("models/cnn_baseline.keras")
adv_cnn = keras.models.load_model("models/cnn_adv_trained.keras")
loss_fn = keras.losses.SparseCategoricalCrossentropy()


def pgd(model, x, y, eps, steps=10):
    x0 = tf.convert_to_tensor(x)
    x_adv = x0
    for _ in range(steps):
        with tf.GradientTape() as tape:
            tape.watch(x_adv)
            loss = loss_fn(y, model(x_adv, training=False))
        x_adv = tf.clip_by_value(x_adv + eps / 4 * tf.sign(tape.gradient(loss, x_adv)), 0, 1)
        x_adv = tf.clip_by_value(x_adv, x0 - eps, x0 + eps)
    return x_adv.numpy()


def name(c):
    from_notebook = ["Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)", "Speed limit (60km/h)",
                     "Speed limit (70km/h)", "Speed limit (80km/h)", "End of speed limit (80km/h)", "Speed limit (100km/h)",
                     "Speed limit (120km/h)", "No passing", "No passing for vehicles over 3.5t",
                     "Right-of-way at next intersection", "Priority road", "Yield", "Stop", "No vehicles",
                     "Vehicles over 3.5t prohibited", "No entry", "General caution", "Dangerous curve left",
                     "Dangerous curve right", "Double curve", "Bumpy road", "Slippery road", "Road narrows on the right",
                     "Road work", "Traffic signals", "Pedestrians", "Children crossing", "Bicycles crossing",
                     "Beware of ice/snow", "Wild animals crossing", "End of all speed and passing limits",
                     "Turn right ahead", "Turn left ahead", "Ahead only", "Go straight or right", "Go straight or left",
                     "Keep right", "Keep left", "Roundabout mandatory", "End of no passing",
                     "End of no passing by vehicles over 3.5t"]
    return from_notebook[c]


eps = 4 / 255
stops = np.flatnonzero(y_test == 14)
x_adv = pgd(cnn, x_test[stops], y_test[stops], eps)
clean_pred = cnn.predict(x_test[stops], verbose=0).argmax(1)
adv_probs = cnn.predict(x_adv, verbose=0)
fooled = np.flatnonzero((clean_pred == 14) & (adv_probs.argmax(1) != 14))
print(f"PGD eps=4/255 fools the CNN on {len(fooled)} of {len(stops)} correctly classified stop signs")
k = fooled[np.argmax(x_test[stops[fooled]].std(axis=(1, 2, 3)))]  # highest-contrast one, so it reads well on a slide
i = stops[k]
p_clean = cnn.predict(x_test[i:i + 1], verbose=0)[0]
p_adv = adv_probs[k]
x_adv2 = pgd(adv_cnn, x_test[i:i + 1], y_test[i:i + 1], eps)
p_def = adv_cnn.predict(x_adv2, verbose=0)[0]

fig, axes = plt.subplots(1, 4, figsize=(11, 3.2))
axes[0].imshow(x_test[i]); axes[0].set_title(f"clean image\nCNN: {name(p_clean.argmax())} ({p_clean.max():.0%})", fontsize=10)
axes[1].imshow(np.clip((x_adv[k] - x_test[i]) * 30 + 0.5, 0, 1)); axes[1].set_title("PGD perturbation\n(amplified x30)", fontsize=10)
axes[2].imshow(x_adv[k]); axes[2].set_title(f"attacked, eps = 4/255\nCNN: {name(p_adv.argmax())} ({p_adv.max():.0%})",
                                           fontsize=10, color="red")
axes[3].imshow(x_adv2[0]); axes[3].set_title(f"same attack vs adv.-trained CNN\n{name(p_def.argmax())} ({p_def.max():.0%})",
                                            fontsize=10, color="green" if p_def.argmax() == 14 else "red")
for ax in axes:
    ax.axis("off")
fig.tight_layout()
fig.savefig("figures/adversarial_example.png", dpi=150)
print("clean:", name(p_clean.argmax()), "| attacked:", name(p_adv.argmax()), f"{p_adv.max():.2f}",
      "| adv-trained under attack:", name(p_def.argmax()), f"{p_def.max():.2f}")
