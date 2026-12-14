"""Export the selected visual checkpoint and check ONNX logits against PyTorch CPU."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

if __name__ == "__main__":
    print("Cargando PyTorch y ONNX Runtime...", flush=True)

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "train"))
from pipeline.models import build_model
from pipeline.transforms import build_transforms

ASSETS = ROOT / "android-poc" / "app" / "src" / "main" / "assets"
MODEL_NAME = "virtus_classifier.onnx"
METADATA_NAME = "model_metadata.json"
OPSET = 17
ABS_TOLERANCE = 1e-4


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def synthetic_image(width: int, height: int) -> Image.Image:
    y, x = np.mgrid[:height, :width]
    rgb = np.stack((3 * x + 5 * y + 13, 7 * x + 2 * y + 29, x + 11 * y + 41), axis=-1)
    return Image.fromarray((rgb % 256).astype(np.uint8))


def validation_images(run: Path, config: dict, limit: int):
    """Use local val files listed in the selected run, with hashes from v002."""
    if not limit:
        return
    version = config["data"]["version"]
    with (ROOT / "data" / "versions" / version / "image_integrity.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        hashes = {row["image_uid"]: row["sha256"] for row in csv.DictReader(file)}
    with (ROOT / config["data"]["download_manifest"]).open(newline="", encoding="utf-8") as file:
        files = {
            row["image_uid"]: row["filename"]
            for row in csv.DictReader(file)
            if row["split"] == "val" and row["status"] == "ok"
        }
    image_root = (ROOT / config["data"]["image_root"] / "300p").resolve()
    checked_classes = set()
    with (run / "predictions_val.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            uid, label = row["image_uid"], row["label_id"]
            if label in checked_classes or uid not in files:
                continue
            path = (image_root / files[uid]).resolve()
            if path.parent != image_root or not path.is_file():
                continue
            if sha256(path) != hashes.get(uid):
                raise ValueError(f"La imagen de validación no coincide con la huella de v002: {uid}")
            with Image.open(path) as image:
                yield uid, image.convert("RGB")
            checked_classes.add(label)
            if len(checked_classes) == limit:
                return
    raise ValueError(f"Solo se encontraron {len(checked_classes)} imágenes locales de val para {limit} clases")


def check_parity(model, session, preprocess, image, case: str) -> dict:
    tensor = preprocess(image).unsqueeze(0).contiguous()
    with torch.inference_mode():
        expected = model(tensor).numpy()
    actual, = session.run(["logits"], {"image": tensor.numpy()})
    if not np.isfinite(expected).all() or not np.isfinite(actual).all():
        raise ValueError(f"Logits no finitos en {case}")
    np.testing.assert_allclose(actual, expected, rtol=0, atol=ABS_TOLERANCE)
    top_expected = np.argsort(-expected[0], kind="stable")[:3]
    top_actual = np.argsort(-actual[0], kind="stable")[:3]
    np.testing.assert_array_equal(top_actual, top_expected)
    max_difference = float(np.abs(actual - expected).max())
    print(f"  {case}: diferencia máxima {max_difference:.3g}, top-3 coincide", flush=True)
    return {
        "case": case,
        "max_abs_difference": max_difference,
        "top3": top_actual.tolist(),
        "reference_logits": expected[0].tolist(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ASSETS)
    parser.add_argument("--local-val-samples", type=int, choices=range(11), default=0, metavar="0..10",
                        help="Check up to ten local val photos in addition to generated images")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    print("[1/4] Cargando el checkpoint visual seleccionado en S5", flush=True)
    selection = json.loads((ROOT / "reports/s5/selected_model.json").read_text(encoding="utf-8"))
    selected = selection["selected"]
    run = ROOT.joinpath(*selected["run"].replace("\\", "/").split("/"))
    checkpoint = run / "best.pt"
    if sha256(checkpoint) != selected["checkpoint_sha256"]:
        raise SystemExit(f"Checkpoint no coincide con S5. Si es un puntero LFS, ejecuta git lfs pull: {checkpoint}")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    classes = saved["classes"]
    image = config["input"]
    if (
        saved["dataset_fingerprint"] != selected["dataset_fingerprint"]
        or config["model"]["architecture"] != "mobilenet_v3_large"
        or config["model"]["num_classes"] != len(classes)
        or image.get("extra_crop")
    ):
        raise ValueError("El checkpoint no cumple el contrato visual de esta PoC")
    version = config["data"]["version"]
    with (ROOT / "data" / "versions" / version / "classes.csv").open(
        newline="", encoding="utf-8"
    ) as file:
        declared = sorted(csv.DictReader(file), key=lambda row: int(row["label_id"]))
    if classes != [row["genus"] for row in declared]:
        raise ValueError("Las clases ordenadas del checkpoint no coinciden con el dataset")

    torch.set_num_threads(2)
    model = build_model(config, pretrained=False).eval()
    model.load_state_dict(saved["model"], strict=True)
    _, preprocess = build_transforms(config)
    crop_size, resize_shorter = int(image["size"]), int(image["eval_resize"])
    example_input = torch.zeros((1, 3, crop_size, crop_size), dtype=torch.float32)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as directory:
        working = Path(directory)
        model_path = working / MODEL_NAME
        print(f"[2/4] Exportando ONNX FP32, opset {OPSET}", flush=True)
        torch.onnx.export(
            model, (example_input,), model_path, input_names=["image"], output_names=["logits"],
            opset_version=OPSET, dynamo=False,
        )
        onnx.checker.check_model(str(model_path), full_check=True)

        print("[3/4] Comparando PyTorch y ONNX Runtime en CPU", flush=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        session = ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
        expected_input = ("image", [1, 3, crop_size, crop_size], "tensor(float)")
        expected_output = ("logits", [1, len(classes)], "tensor(float)")
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if (
            [(x.name, x.shape, x.type) for x in inputs] != [expected_input]
            or [(x.name, x.shape, x.type) for x in outputs] != [expected_output]
        ):
            raise ValueError("El grafo exportado no coincide con las entradas/salidas acordadas")
        parity = [
            check_parity(model, session, preprocess, synthetic_image(crop_size, crop_size), "synthetic_square"),
            check_parity(model, session, preprocess, synthetic_image(480, 320), "synthetic_landscape"),
            check_parity(model, session, preprocess, synthetic_image(240, 423), "synthetic_portrait"),
        ]
        for uid, example in validation_images(run, config, args.local_val_samples):
            parity.append(check_parity(model, session, preprocess, example, uid))
        del session

        print("[4/4] Guardando modelo, metadatos y referencia de paridad", flush=True)
        metadata = {
            "schema_version": 1,
            "architecture": "mobilenet_v3_large",
            "file": MODEL_NAME,
            "sha256": sha256(model_path),
            "model_bytes": model_path.stat().st_size,
            "opset": OPSET,
            "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
            "checkpoint_sha256": selected["checkpoint_sha256"],
            "dataset": version,
            "dataset_fingerprint": saved["dataset_fingerprint"],
            "classes": classes,
            "input_name": "image",
            "output_name": "logits",
            "input_shape": list(example_input.shape),
            "output_shape": [1, len(classes)],
            "dtype": "float32",
            "color_order": "RGB",
            "layout": "NCHW",
            "resize_shorter": resize_shorter,
            "crop_size": crop_size,
            "resize_interpolation": "bilinear",
            "pixel_divisor": 255.0,
            "mean": image["mean"],
            "std": image["std"],
            "reference_val": {
                "macro_f1_image": selected["macro_f1_image"],
                "macro_f1_observation": selected["macro_f1_observation"],
            },
            "desktop_parity": {
                "onnxruntime": ort.__version__,
                "torch": torch.__version__,
                "abs_tolerance": ABS_TOLERANCE,
                "cases": parity,
            },
        }
        metadata_path = working / METADATA_NAME
        metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        # Save only after parity checks. Metadata contains the hash of the resulting graph.
        model_path.replace(output / MODEL_NAME)
        metadata_path.replace(output / METADATA_NAME)
    print(f"Modelo y metadatos: {output}", flush=True)


if __name__ == "__main__":
    main()
