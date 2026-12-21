"""Terminal robustness and API health evaluation scorecard for Spider-Sense AI."""

from __future__ import annotations

import argparse
import base64
import io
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
from rich.panel import Panel
from rich.table import Table
import tensorflow as tf

import app as spider_app
from train import generate_synthetic_dataset

console = Console()


def load_eval_samples(dataset_mode: str, samples: int) -> tuple[np.ndarray, np.ndarray, str]:
    """Load test images/labels from cached MNIST or synthetic generator."""
    mnist_cache = Path.home() / ".keras" / "datasets" / "mnist.npz"

    if dataset_mode == "mnist" or (dataset_mode == "auto" and mnist_cache.exists()):
        try:
            (_, _), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
            x_test = (x_test.astype("float32") / 255.0).reshape(-1, 28, 28, 1)
            y_test = y_test.astype("int32")
            return x_test[:samples], y_test[:samples], "mnist"
        except Exception:
            if dataset_mode == "mnist":
                raise

    _, _, x_syn, y_syn = generate_synthetic_dataset(n_train=40, n_test=samples, seed=99)
    return x_syn, y_syn, "synthetic"


def batch_fgsm(
    model: tf.keras.Model,
    loss_fn: tf.keras.losses.Loss,
    x: np.ndarray,
    y: np.ndarray,
    epsilon: float,
) -> np.ndarray:
    x_t = tf.convert_to_tensor(x, dtype=tf.float32)
    y_t = tf.convert_to_tensor(y, dtype=tf.int32)
    with tf.GradientTape() as tape:
        tape.watch(x_t)
        preds = model(x_t, training=False)
        loss = loss_fn(y_t, preds)
    grad = tape.gradient(loss, x_t)
    return tf.clip_by_value(x_t + epsilon * tf.sign(grad), 0.0, 1.0).numpy()


def batch_pgd(
    model: tf.keras.Model,
    loss_fn: tf.keras.losses.Loss,
    x: np.ndarray,
    y: np.ndarray,
    epsilon: float,
    steps: int = 8,
) -> np.ndarray:
    rng = np.random.default_rng(7)
    adv = np.clip(
        x + rng.uniform(-epsilon * 0.25, epsilon * 0.25, size=x.shape).astype(np.float32),
        0.0,
        1.0,
    ).astype(np.float32)
    alpha = max(0.01, (epsilon / max(steps, 1)) * 1.8)
    y_t = tf.convert_to_tensor(y, dtype=tf.int32)

    for _ in range(steps):
        adv_t = tf.convert_to_tensor(adv, dtype=tf.float32)
        with tf.GradientTape() as tape:
            tape.watch(adv_t)
            preds = model(adv_t, training=False)
            loss = loss_fn(y_t, preds)
        grad_sign = tf.sign(tape.gradient(loss, adv_t)).numpy()
        adv = adv + alpha * grad_sign
        adv = np.clip(x + np.clip(adv - x, -epsilon, epsilon), 0.0, 1.0).astype(np.float32)

    return adv


def batch_noise(x: np.ndarray, epsilon: float) -> np.ndarray:
    rng = np.random.default_rng(13)
    gauss = rng.normal(0.0, epsilon * 0.65, size=x.shape).astype(np.float32)
    mask = rng.random(size=x.shape) < min(0.16, epsilon * 0.32)
    imp = rng.choice([-epsilon, epsilon], size=x.shape).astype(np.float32)
    return np.clip(x + gauss + np.where(mask, imp, 0.0), 0.0, 1.0).astype(np.float32)


def sanitize_batch(x_batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply `app.sanitize_input_for_shield` across a batch and collect haze flags."""
    sanitized = np.zeros_like(x_batch, dtype=np.float32)
    haze_flags = np.zeros((len(x_batch),), dtype=bool)
    for idx in range(len(x_batch)):
        s_img, haze = spider_app.sanitize_input_for_shield(x_batch[idx : idx + 1])
        sanitized[idx] = s_img[0]
        haze_flags[idx] = haze >= spider_app.SHIELD_HAZE_THRESHOLD
    return sanitized, haze_flags


def evaluate_models(
    x: np.ndarray,
    y: np.ndarray,
    epsilons: list[float],
    pgd_steps: int = 8,
) -> tuple[list[dict], bool]:
    """Compare baseline, feature squeezing, and hardened Web Shield model across attacks."""
    baseline = spider_app.model
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy()

    shielded_path = Path("spider_sense_shielded.keras")
    hardened_model = (
        tf.keras.models.load_model(shielded_path) if shielded_path.exists() else None
    )

    def score_batch(x_in: np.ndarray) -> dict:
        raw_probs = baseline.predict(x_in, verbose=0)
        base_acc = float(np.mean(np.argmax(raw_probs, axis=1) == y)) * 100.0

        s_batch, haze_flags = sanitize_batch(x_in)
        sq_probs = baseline.predict(s_batch, verbose=0)
        sq_acc = float(np.mean(np.argmax(sq_probs, axis=1) == y)) * 100.0

        l1_div = np.sum(np.abs(raw_probs - sq_probs), axis=1)
        label_mismatch = np.argmax(raw_probs, axis=1) != np.argmax(sq_probs, axis=1)
        caught = (
            (l1_div >= spider_app.SHIELD_L1_THRESHOLD) | haze_flags | label_mismatch
        )
        catch_rate = float(np.mean(caught)) * 100.0

        hardened_acc = None
        full_shield_acc = None
        if hardened_model is not None:
            h_raw = hardened_model.predict(x_in, verbose=0)
            hardened_acc = float(np.mean(np.argmax(h_raw, axis=1) == y)) * 100.0
            h_sq = hardened_model.predict(s_batch, verbose=0)
            full_shield_acc = float(np.mean(np.argmax(h_sq, axis=1) == y)) * 100.0

        return {
            "baseline_acc": round(base_acc, 2),
            "squeeze_acc": round(sq_acc, 2),
            "catch_rate": round(catch_rate, 2),
            "hardened_acc": round(hardened_acc, 2) if hardened_acc is not None else None,
            "full_shield_acc": round(full_shield_acc, 2) if full_shield_acc is not None else None,
        }

    rows = []
    clean_scores = score_batch(x)
    rows.append({"attack": "Clean (No Attack)", "epsilon": 0.0, **clean_scores})

    for eps in epsilons:
        x_fgsm = batch_fgsm(baseline, loss_fn, x, y, eps)
        rows.append({"attack": "Green Goblin (FGSM)", "epsilon": eps, **score_batch(x_fgsm)})

        x_pgd = batch_pgd(baseline, loss_fn, x, y, eps, steps=pgd_steps)
        rows.append({"attack": f"Doc Ock (PGD-{pgd_steps})", "epsilon": eps, **score_batch(x_pgd)})

        x_noise = batch_noise(x, eps)
        rows.append({"attack": "Electro (Noise)", "epsilon": eps, **score_batch(x_noise)})

    return rows, hardened_model is not None


def _synthetic_canvas_data_url() -> str:
    img = Image.new("RGB", (280, 280), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.ellipse([(80, 60), (200, 220)], outline=(0, 0, 0), width=18)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def benchmark_api_health() -> list[dict]:
    """Measure Flask endpoint latency, security headers, and invalid-input rejection."""
    spider_app.app.config["TESTING"] = True
    client = spider_app.app.test_client()
    img_url = _synthetic_canvas_data_url()

    metrics = []

    home_res = client.get("/")
    headers_ok = (
        home_res.headers.get("X-Content-Type-Options") == "nosniff"
        and home_res.headers.get("X-Frame-Options") == "DENY"
        and home_res.headers.get("Cache-Control") == "no-store"
    )
    metrics.append({"check": "GET / + Security Headers", "status": f"{home_res.status_code} ({'OK' if headers_ok else 'FAIL'})", "latency_ms": "--"})

    # Measure /predict (shielded)
    t0 = time.perf_counter()
    pred_res = client.post("/predict", json={"image": img_url, "shield": True})
    pred_ms = (time.perf_counter() - t0) * 1000.0
    metrics.append({"check": "POST /predict (shield=True)", "status": str(pred_res.status_code), "latency_ms": f"{pred_ms:.1f}"})

    # Measure /attack across villains
    for atk in ("fgsm", "pgd", "targeted", "noise"):
        t0 = time.perf_counter()
        res = client.post(
            "/attack",
            json={
                "image": img_url,
                "attack_type": atk,
                "epsilon": 0.25,
                "steps": 8,
                "target_digit": 3,
                "shield": True,
            },
        )
        ms = (time.perf_counter() - t0) * 1000.0
        metrics.append({"check": f"POST /attack ({atk}, shield=True)", "status": str(res.status_code), "latency_ms": f"{ms:.1f}"})

    # Security validation check
    bad_cases = [
        ("/predict", {"image": "bad"}),
        ("/attack", {"image": img_url, "epsilon": 2.0}),
        ("/attack", {"image": img_url, "attack_type": "pgd", "steps": 99}),
    ]
    rejected = sum(1 for ep, body in bad_cases if client.post(ep, json=body).status_code == 400)
    metrics.append({"check": "Input Validation Rejection", "status": f"{rejected}/{len(bad_cases)} -> 400", "latency_ms": "--"})

    return metrics


def render_scorecard(
    dataset_name: str,
    sample_count: int,
    has_hardened: bool,
    eval_rows: list[dict],
    api_rows: list[dict],
) -> None:
    console.print(
        Panel.fit(
            f"[bold white]SPIDER-SENSE AI — ROBUSTNESS & API SCORECARD[/]\n"
            f"Dataset: [cyan]{dataset_name}[/] ({sample_count} samples) | "
            f"Hardened CNN: [{'green' if has_hardened else 'yellow'}]"
            f"{'ACTIVE (spider_sense_shielded.keras)' if has_hardened else 'NOT FOUND (Baseline + Feature Squeezing only)'}[/]",
            border_style="magenta",
        )
    )

    rob_table = Table(title="Model Robustness Matrix (Accuracy % / Anomaly Catch Rate %)")
    rob_table.add_column("Scenario", style="bold")
    rob_table.add_column("ε", justify="right")
    rob_table.add_column("Baseline", justify="right")
    rob_table.add_column("Feat. Squeeze", justify="right")
    rob_table.add_column("Shield Catch", justify="right")
    if has_hardened:
        rob_table.add_column("Hardened CNN", justify="right", style="cyan")
        rob_table.add_column("Full Web Shield", justify="right", style="green")

    for r in eval_rows:
        cells = [
            r["attack"],
            f"{r['epsilon']:.2f}" if r["epsilon"] > 0 else "-",
            f"{r['baseline_acc']:.1f}%",
            f"{r['squeeze_acc']:.1f}%",
            f"{r['catch_rate']:.1f}%",
        ]
        if has_hardened:
            cells.append(f"{r['hardened_acc']:.1f}%")
            cells.append(f"{r['full_shield_acc']:.1f}%")
        rob_table.add_row(*cells)

    console.print(rob_table)

    api_table = Table(title="Flask API Health & Latency")
    api_table.add_column("Endpoint / Check", style="cyan")
    api_table.add_column("Status", style="green")
    api_table.add_column("Latency (ms)", justify="right")
    for a in api_rows:
        api_table.add_row(a["check"], a["status"], a["latency_ms"])
    console.print(api_table)


def run_evaluation(
    dataset: str = "auto",
    samples: int = 200,
    epsilons: list[float] | None = None,
    pgd_steps: int = 8,
    json_out: str | None = None,
) -> dict:
    eps_list = epsilons or [0.15, 0.25, 0.35]
    x, y, used_dataset = load_eval_samples(dataset, samples)
    eval_rows, has_hardened = evaluate_models(x, y, eps_list, pgd_steps=pgd_steps)
    api_rows = benchmark_api_health()

    render_scorecard(used_dataset, len(x), has_hardened, eval_rows, api_rows)

    report = {
        "dataset": used_dataset,
        "samples": len(x),
        "has_hardened_model": has_hardened,
        "robustness": eval_rows,
        "api_health": api_rows,
    }
    if json_out:
        Path(json_out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Spider-Sense AI terminal evaluation scorecard.")
    parser.add_argument("--dataset", choices=["auto", "mnist", "synthetic"], default="auto")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.15, 0.25, 0.35])
    parser.add_argument("--pgd-steps", type=int, default=8)
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args()

    run_evaluation(
        dataset=args.dataset,
        samples=args.samples,
        epsilons=args.epsilons,
        pgd_steps=args.pgd_steps,
        json_out=args.json_out,
    )


if __name__ == "__main__":
    main()
