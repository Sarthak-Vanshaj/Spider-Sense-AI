"""Reproducible baseline and adversarial training script for Spider-Sense AI."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

# Ensure Keras has a writable home even inside restricted sandboxes
_default_keras_dir = Path.home() / ".keras"
if not os.environ.get("KERAS_HOME"):
    try:
        _default_keras_dir.mkdir(parents=True, exist_ok=True)
        _probe = _default_keras_dir / ".write_probe"
        _probe.touch()
        _probe.unlink()
    except OSError:
        _fallback = Path(tempfile.gettempdir()) / "spider_sense_keras"
        _fallback.mkdir(parents=True, exist_ok=True)
        os.environ["KERAS_HOME"] = str(_fallback)

import numpy as np
from PIL import Image, ImageDraw
from rich.console import Console
from rich.table import Table
import tensorflow as tf

console = Console()


def build_spider_sense_cnn() -> tf.keras.Model:
    """Build the 28x28x1 CNN matching spider_sense_model.keras architecture."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(28, 28, 1)),
            tf.keras.layers.Conv2D(32, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Conv2D(64, (3, 3), activation="relu"),
            tf.keras.layers.MaxPooling2D((2, 2)),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dense(10, activation="softmax"),
        ]
    )
    return model


def _draw_synthetic_digit(digit: int, rng: np.random.Generator) -> np.ndarray:
    """Render a synthetic 28x28 white-on-black digit with subtle jitter for offline tests."""
    img = Image.new("L", (56, 56), color=0)
    draw = ImageDraw.Draw(img)
    dx = int(rng.integers(-4, 5))
    dy = int(rng.integers(-4, 5))
    w = int(rng.integers(4, 7))

    def pt(x: int, y: int) -> tuple[int, int]:
        return (x + dx, y + dy)

    if digit == 0:
        draw.ellipse([pt(14, 10), pt(42, 46)], outline=255, width=w)
    elif digit == 1:
        draw.line([pt(28, 10), pt(28, 46)], fill=255, width=w)
        draw.line([pt(20, 16), pt(28, 10)], fill=255, width=w)
    elif digit == 2:
        draw.arc([pt(14, 10), pt(42, 30)], 190, 20, fill=255, width=w)
        draw.line([pt(40, 22), pt(14, 46)], fill=255, width=w)
        draw.line([pt(14, 46), pt(42, 46)], fill=255, width=w)
    elif digit == 3:
        draw.arc([pt(14, 10), pt(40, 29)], 220, 100, fill=255, width=w)
        draw.arc([pt(14, 27), pt(40, 46)], 260, 140, fill=255, width=w)
    elif digit == 4:
        draw.line([pt(36, 10), pt(14, 34)], fill=255, width=w)
        draw.line([pt(14, 34), pt(44, 34)], fill=255, width=w)
        draw.line([pt(36, 10), pt(36, 46)], fill=255, width=w)
    elif digit == 5:
        draw.line([pt(40, 10), pt(16, 10)], fill=255, width=w)
        draw.line([pt(16, 10), pt(16, 26)], fill=255, width=w)
        draw.arc([pt(14, 23), pt(42, 46)], 260, 130, fill=255, width=w)
    elif digit == 6:
        draw.arc([pt(14, 10), pt(42, 46)], 100, 290, fill=255, width=w)
        draw.ellipse([pt(14, 26), pt(40, 46)], outline=255, width=w)
    elif digit == 7:
        draw.line([pt(14, 10), pt(42, 10)], fill=255, width=w)
        draw.line([pt(42, 10), pt(22, 46)], fill=255, width=w)
    elif digit == 8:
        draw.ellipse([pt(16, 10), pt(40, 28)], outline=255, width=w)
        draw.ellipse([pt(14, 26), pt(42, 46)], outline=255, width=w)
    else:
        draw.ellipse([pt(16, 10), pt(42, 30)], outline=255, width=w)
        draw.line([pt(42, 18), pt(34, 46)], fill=255, width=w)

    resized = img.resize((28, 28), Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.float32) / 255.0


def generate_synthetic_dataset(
    n_train: int = 400, n_test: int = 100, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate a deterministic synthetic 28x28x1 digit dataset for offline tests."""
    rng = np.random.default_rng(seed)
    x_train = np.zeros((n_train, 28, 28, 1), dtype=np.float32)
    y_train = np.zeros((n_train,), dtype=np.int32)
    for i in range(n_train):
        d = i % 10
        x_train[i, :, :, 0] = _draw_synthetic_digit(d, rng)
        y_train[i] = d

    x_test = np.zeros((n_test, 28, 28, 1), dtype=np.float32)
    y_test = np.zeros((n_test,), dtype=np.int32)
    for i in range(n_test):
        d = i % 10
        x_test[i, :, :, 0] = _draw_synthetic_digit(d, rng)
        y_test[i] = d

    perm_tr = rng.permutation(n_train)
    perm_te = rng.permutation(n_test)
    return x_train[perm_tr], y_train[perm_tr], x_test[perm_te], y_test[perm_te]


def load_dataset(
    offline_demo: bool = False,
    max_train: int | None = None,
    max_test: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """Load normalized MNIST data, or synthetic fallback when `offline_demo` is enabled."""
    if offline_demo:
        n_tr = max_train or 300
        n_te = max_test or 80
        x_tr, y_tr, x_te, y_te = generate_synthetic_dataset(n_tr, n_te)
        return x_tr, y_tr, x_te, y_te, "synthetic"

    (x_tr, y_tr), (x_te, y_te) = tf.keras.datasets.mnist.load_data()
    x_tr = (x_tr.astype("float32") / 255.0).reshape(-1, 28, 28, 1)
    x_te = (x_te.astype("float32") / 255.0).reshape(-1, 28, 28, 1)
    y_tr = y_tr.astype("int32")
    y_te = y_te.astype("int32")

    if max_train is not None:
        x_tr, y_tr = x_tr[:max_train], y_tr[:max_train]
    if max_test is not None:
        x_te, y_te = x_te[:max_test], y_te[:max_test]
    return x_tr, y_tr, x_te, y_te, "mnist"


def make_pgd_generator(
    model: tf.keras.Model,
    loss_fn: tf.keras.losses.Loss,
    steps: int,
):
    """Build a compiled tf.function generating mixed-epsilon PGD adversarial batches."""

    @tf.function
    def generate(x: tf.Tensor, y: tf.Tensor, eps_max: tf.Tensor) -> tf.Tensor:
        batch_size = tf.shape(x)[0]
        eps_per_sample = tf.random.uniform([batch_size, 1, 1, 1], minval=0.05, maxval=eps_max)
        alpha = tf.maximum(0.01, (eps_per_sample / tf.cast(tf.maximum(steps, 1), tf.float32)) * 1.8)
        jitter = tf.random.uniform(tf.shape(x), minval=-0.05, maxval=0.05)
        adv = tf.clip_by_value(x + jitter, 0.0, 1.0)

        for _ in tf.range(steps):
            with tf.GradientTape() as tape:
                tape.watch(adv)
                preds = model(adv, training=False)
                loss = loss_fn(y, preds)
            grad = tape.gradient(loss, adv)
            adv = adv + alpha * tf.sign(grad)
            delta = tf.clip_by_value(adv - x, -eps_per_sample, eps_per_sample)
            adv = tf.clip_by_value(x + delta, 0.0, 1.0)

        return tf.stop_gradient(adv)

    return generate


def train_model(
    mode: str = "shielded",
    epochs: int = 5,
    batch_size: int = 128,
    pgd_steps: int = 3,
    eps_max: float = 0.35,
    adv_weight: float = 0.5,
    output_path: str | None = None,
    offline_demo: bool = False,
    max_train: int | None = None,
    max_test: int | None = None,
) -> dict:
    """Train either a baseline CNN or an adversarially hardened Web Shield CNN."""
    if mode not in ("baseline", "shielded"):
        raise ValueError("mode must be 'baseline' or 'shielded'")

    target_file = output_path or (
        "spider_sense_shielded.keras" if mode == "shielded" else "spider_sense_model.keras"
    )

    x_train, y_train, x_test, y_test, dataset_name = load_dataset(
        offline_demo=offline_demo,
        max_train=max_train,
        max_test=max_test,
    )

    tf.keras.utils.set_random_seed(42)
    model = build_spider_sense_cnn()
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()

    pgd_gen = make_pgd_generator(model, loss_fn, steps=pgd_steps) if mode == "shielded" else None

    @tf.function
    def train_step_clean(xb: tf.Tensor, yb: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        with tf.GradientTape() as tape:
            preds = model(xb, training=True)
            loss = loss_fn(yb, preds)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        acc = tf.reduce_mean(
            tf.cast(tf.equal(tf.argmax(preds, axis=-1, output_type=tf.int32), yb), tf.float32)
        )
        return loss, acc

    @tf.function
    def train_step_adv(
        xb: tf.Tensor, x_adv: tf.Tensor, yb: tf.Tensor
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        with tf.GradientTape() as tape:
            preds_clean = model(xb, training=True)
            preds_adv = model(x_adv, training=True)
            loss = (1.0 - adv_weight) * loss_fn(yb, preds_clean) + adv_weight * loss_fn(
                yb, preds_adv
            )
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        clean_acc = tf.reduce_mean(
            tf.cast(
                tf.equal(tf.argmax(preds_clean, axis=-1, output_type=tf.int32), yb), tf.float32
            )
        )
        adv_acc = tf.reduce_mean(
            tf.cast(tf.equal(tf.argmax(preds_adv, axis=-1, output_type=tf.int32), yb), tf.float32)
        )
        return loss, clean_acc, adv_acc

    train_ds = (
        tf.data.Dataset.from_tensor_slices((x_train, y_train))
        .shuffle(min(len(x_train), 10_000), seed=42)
        .batch(batch_size)
    )

    history = []
    start_time = time.monotonic()
    eps_tensor = tf.constant(eps_max, dtype=tf.float32)

    console.print(
        f"[bold cyan]Spider-Sense Training[/] | mode=[bold]{mode}[/] | "
        f"dataset=[bold]{dataset_name}[/] ({len(x_train)} train / {len(x_test)} test)"
    )

    for epoch in range(1, epochs + 1):
        losses, clean_accs, adv_accs = [], [], []
        for xb, yb in train_ds:
            if mode == "shielded":
                x_adv = pgd_gen(xb, yb, eps_tensor)
                loss, c_acc, a_acc = train_step_adv(xb, x_adv, yb)
                adv_accs.append(float(a_acc))
            else:
                loss, c_acc = train_step_clean(xb, yb)
            losses.append(float(loss))
            clean_accs.append(float(c_acc))

        mean_loss = float(np.mean(losses))
        mean_clean = float(np.mean(clean_accs)) * 100.0
        mean_adv = float(np.mean(adv_accs)) * 100.0 if adv_accs else None
        history.append(
            {
                "epoch": epoch,
                "loss": round(mean_loss, 4),
                "clean_acc": round(mean_clean, 2),
                "adv_acc": round(mean_adv, 2) if mean_adv is not None else None,
            }
        )
        adv_msg = f" | adv_acc={mean_adv:.2f}%" if mean_adv is not None else ""
        console.print(
            f"  Epoch {epoch}/{epochs} -> loss={mean_loss:.4f} | clean_acc={mean_clean:.2f}%{adv_msg}"
        )

    # Evaluate on held-out test set (clean + FGSM eps=0.25)
    test_preds = model.predict(x_test, verbose=0)
    test_clean_acc = float(np.mean(np.argmax(test_preds, axis=1) == y_test)) * 100.0

    x_test_tensor = tf.convert_to_tensor(x_test, dtype=tf.float32)
    y_test_tensor = tf.convert_to_tensor(y_test, dtype=tf.int32)
    with tf.GradientTape() as tape:
        tape.watch(x_test_tensor)
        preds_t = model(x_test_tensor, training=False)
        loss_t = loss_fn(y_test_tensor, preds_t)
    grad_t = tape.gradient(loss_t, x_test_tensor)
    x_test_fgsm = tf.clip_by_value(x_test_tensor + 0.25 * tf.sign(grad_t), 0.0, 1.0).numpy()
    fgsm_preds = model.predict(x_test_fgsm, verbose=0)
    test_fgsm_acc = float(np.mean(np.argmax(fgsm_preds, axis=1) == y_test)) * 100.0

    model.save(target_file)
    elapsed = round(time.monotonic() - start_time, 2)

    summary = {
        "mode": mode,
        "dataset": dataset_name,
        "epochs": epochs,
        "pgd_steps": pgd_steps if mode == "shielded" else 0,
        "eps_max": eps_max if mode == "shielded" else 0.0,
        "output_path": target_file,
        "test_clean_acc": round(test_clean_acc, 2),
        "test_fgsm_025_acc": round(test_fgsm_acc, 2),
        "elapsed_seconds": elapsed,
        "history": history,
    }

    table = Table(title="Training Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Model File", target_file)
    table.add_row("Test Clean Accuracy", f"{test_clean_acc:.2f}%")
    table.add_row("Test FGSM (ε=0.25) Accuracy", f"{test_fgsm_acc:.2f}%")
    table.add_row("Elapsed", f"{elapsed:.2f}s")
    console.print(table)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train baseline or hardened Spider-Sense CNN.")
    parser.add_argument(
        "--mode",
        choices=["baseline", "shielded"],
        default="shielded",
        help="Training mode: 'baseline' (clean only) or 'shielded' (adversarial training).",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--pgd-steps", type=int, default=3)
    parser.add_argument("--eps-max", type=float, default=0.35)
    parser.add_argument("--adv-weight", type=float, default=0.5)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--offline-demo", action="store_true")
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    parser.add_argument("--metrics-out", type=str, default=None)
    args = parser.parse_args()

    summary = train_model(
        mode=args.mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        pgd_steps=args.pgd_steps,
        eps_max=args.eps_max,
        adv_weight=args.adv_weight,
        output_path=args.output,
        offline_demo=args.offline_demo,
        max_train=args.max_train,
        max_test=args.max_test,
    )

    if args.metrics_out:
        Path(args.metrics_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
