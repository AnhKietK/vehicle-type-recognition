"""Thí nghiệm TN02-TN05. Chọn biến thể theo VALIDATION."""
import argparse, csv
import numpy as np
import tensorflow as tf
from tensorflow import keras
from .preprocessing import PROJECT_ROOT, preprocess_for_split, load_rgb
from .tv3_common import CLASSES, prep, samples

# tn02 = mốc so sánh; tn03 = augmentation + fine-tune; tn04 = tn03 + blur; tn05 = tn03 + CLAHE
NAMES = ["tn02_base", "tn03_aug", "tn04_blur", "tn05_clahe"]

class Data(keras.utils.Sequence):
    def __init__(self, items, name, train):
        super().__init__()
        self.items, self.name, self.train = list(items), name, train
        self.rng = np.random.default_rng(42)
        self.images = [load_rgb(PROJECT_ROOT / p) for p, _ in self.items]
        self.order = np.arange(len(items))
        self.on_epoch_end()
    def __len__(self):
        return int(np.ceil(len(self.items) / 32))
    def __getitem__(self, i):
        xs, ys = [], []
        for j in self.order[i * 32:(i + 1) * 32]:
            image = self.images[j]
            if self.train and self.name != "tn02_base":
                image = preprocess_for_split(image, split="train", rng=self.rng)
            xs.append(prep(image, self.name))
            ys.append(self.items[j][1])
        return np.array(xs, dtype="float32"), np.array(ys)
    def on_epoch_end(self):
        if self.train:
            self.rng.shuffle(self.order)

def train(name, epochs, fine_epochs, weights):
    keras.utils.set_random_seed(42)
    base = keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights=weights)
    base.trainable = False
    inputs = keras.Input((224, 224, 3))
    x = keras.layers.Rescaling(1 / 127.5, offset=-1)(inputs)
    x = base(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.2)(x)
    model = keras.Model(inputs, keras.layers.Dense(len(CLASSES), activation="softmax")(x))
    tr, va = Data(samples("train"), name, True), Data(samples("val"), name, False)
    history, best = [], None

    def fit(lr, n):
        nonlocal best
        model.compile(keras.optimizers.Adam(lr), "sparse_categorical_crossentropy", metrics=["accuracy"])
        stop = keras.callbacks.EarlyStopping("val_loss", patience=4, restore_best_weights=True)
        h = model.fit(tr, validation_data=va, epochs=n, callbacks=[
            stop, keras.callbacks.ReduceLROnPlateau("val_loss", patience=2, factor=0.5)])
        history.extend(zip(*[h.history[k] for k in ("loss", "accuracy", "val_loss", "val_accuracy")]))

    fit(1e-3, epochs)
    if name != "tn02_base" and fine_epochs:
        base.trainable = True
        for layer in base.layers[:-30]:
            layer.trainable = False
        fit(1e-4, fine_epochs)
    model.save(PROJECT_ROOT / f"models/{name}.keras")
    out = PROJECT_ROOT / f"results/training/{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "loss", "accuracy", "val_loss", "val_accuracy"])
        w.writerows([i + 1, *row] for i, row in enumerate(history))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", choices=NAMES)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--fine-epochs", type=int, default=10)
    p.add_argument("--weights", default="imagenet")
    a = p.parse_args()
    for name in [a.only] if a.only else NAMES:
        train(name, a.epochs, a.fine_epochs, None if a.weights == "none" else a.weights)
