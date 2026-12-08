"""Shared helpers for the Fashion-MNIST project (Team 7).

Everything that more than one notebook needs lives here, so every notebook uses
exactly the same data split, preprocessing and evaluation.
"""
import gzip
import os
import time

import numpy as np

RANDOM_STATE = 42
VAL_SIZE = 10_000

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

# How an online shop would group the 10 categories into departments.
# A mistake inside the same department (e.g. Shirt -> T-shirt) still puts the
# product in roughly the right part of the shop; a mistake across departments
# (e.g. Sandal -> Bag) puts it somewhere a customer will never look.
DEPARTMENT = {0: "Tops", 1: "Bottoms", 2: "Tops", 3: "Dresses", 4: "Tops",
              5: "Footwear", 6: "Tops", 7: "Footwear", 8: "Bags", 9: "Footwear"}

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(_ROOT, "data", "raw")
FIG_DIR = os.path.join(_ROOT, "results", "figures")
TAB_DIR = os.path.join(_ROOT, "results", "tables")
MODEL_DIR = os.path.join(_ROOT, "results", "models")


def _read_idx(path, offset):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), dtype=np.uint8, offset=offset)


def load_fashion_mnist():
    """Return (X_train, y_train), (X_test, y_test) as uint8 arrays.

    Uses the official files in data/raw (copied from the Zalando GitHub repo).
    If they are missing, falls back to the Keras download, which gives the same data.
    Images have shape (n, 28, 28).
    """
    files = {k: os.path.join(RAW_DIR, f"{k}-idx{3 if 'images' in k else 1}-ubyte.gz")
             for k in ["train-images", "train-labels", "t10k-images", "t10k-labels"]}
    if all(os.path.exists(p) for p in files.values()):
        X_train = _read_idx(files["train-images"], 16).reshape(-1, 28, 28)
        y_train = _read_idx(files["train-labels"], 8)
        X_test = _read_idx(files["t10k-images"], 16).reshape(-1, 28, 28)
        y_test = _read_idx(files["t10k-labels"], 8)
        return (X_train, y_train), (X_test, y_test)
    from tensorflow import keras
    return keras.datasets.fashion_mnist.load_data()


def preprocess(images):
    """Flatten 28x28 images to 784 values and scale pixels from 0-255 to 0-1.

    Dividing by the fixed constant 255 learns nothing from the data, so it cannot
    leak information from validation or test images into training.
    """
    return images.reshape(len(images), -1).astype("float32") / 255.0


def get_splits():
    """Fixed, stratified split used by every notebook.

    train: 50,000 images (model fitting)
    val:   10,000 images taken from the official training set (model development)
    test:  the official 10,000 test images (only used once, for the final evaluation)
    """
    from sklearn.model_selection import train_test_split
    (X_full, y_full), (X_test, y_test) = load_fashion_mnist()
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_full, y_full, test_size=VAL_SIZE, stratify=y_full, random_state=RANDOM_STATE)
    return {"train": (preprocess(X_tr), y_tr), "val": (preprocess(X_val), y_val),
            "test": (preprocess(X_test), y_test),
            "images": {"train": X_tr, "val": X_val, "test": X_test}}


def set_seed(seed=RANDOM_STATE):
    """Make TensorFlow, NumPy and Python random numbers repeatable."""
    import tensorflow as tf
    tf.keras.utils.set_random_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except Exception:
        pass


def build_mlp(hidden=(256, 128), activation="relu", dropout=0.0, l2=0.0,
              batch_norm=False, learning_rate=1e-3, optimizer="adam", name="mlp"):
    """Dense network: 784 inputs -> hidden layers -> 10 softmax outputs."""
    from tensorflow import keras
    reg = keras.regularizers.l2(l2) if l2 else None
    layers = [keras.Input(shape=(784,))]
    for i, units in enumerate(hidden):
        layers.append(keras.layers.Dense(units, kernel_regularizer=reg, name=f"dense_{i + 1}"))
        if batch_norm:
            layers.append(keras.layers.BatchNormalization())
        layers.append(keras.layers.Activation(activation))
        if dropout:
            layers.append(keras.layers.Dropout(dropout))
    layers.append(keras.layers.Dense(10, activation="softmax", name="output"))
    model = keras.Sequential(layers, name=name)
    opt = (keras.optimizers.Adam(learning_rate) if optimizer == "adam"
           else keras.optimizers.SGD(learning_rate))
    model.compile(optimizer=opt, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def timed(fn, *args, **kwargs):
    """Run fn and return (result, seconds)."""
    start = time.perf_counter()
    out = fn(*args, **kwargs)
    return out, time.perf_counter() - start


def department_errors(y_true, y_pred):
    """Split mistakes into 'minor' (same shop department) and 'major' (wrong department)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    wrong = y_true != y_pred
    same_dept = np.array([DEPARTMENT[t] == DEPARTMENT[p] for t, p in zip(y_true, y_pred)])
    return {"errors": int(wrong.sum()),
            "minor (same department)": int((wrong & same_dept).sum()),
            "major (wrong department)": int((wrong & ~same_dept).sum())}


def savefig(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, name), dpi=130, bbox_inches="tight")


def savetable(df, name, index=False):
    os.makedirs(TAB_DIR, exist_ok=True)
    df.to_csv(os.path.join(TAB_DIR, name), index=index)
