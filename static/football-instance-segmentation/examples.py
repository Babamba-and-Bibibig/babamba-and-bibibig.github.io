#!/usr/bin/env python3
"""Small, synthetic checks for the football instance-segmentation article.

These are NOT results from a trained football model. No data, pretrained
weights, or network downloads are used. Checkpoint files are temporary.

    python examples.py --core             # NumPy only
    python examples.py --torch            # NumPy + PyTorch, CPU only
    python examples.py --map              # NumPy + pycocotools
    python examples.py --core --torch --map

With no flags, --core runs. If TorchMetrics and PyTorch can also be imported,
--map cross-checks its COCO results through TorchMetrics. A missing requested
dependency is reported explicitly and gives a nonzero exit status.

Requires Python 3.10+. Install dependencies in your existing project environment;
this script neither installs packages nor changes your environment.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import io
from pathlib import Path
import sys
import tempfile


class MissingDependency(RuntimeError):
    """The requested verification mode cannot import a dependency."""


def require_module(name):
    try:
        return importlib.import_module(name)
    except (ImportError, OSError) as exc:
        raise MissingDependency(f"cannot import {name}: {exc}") from exc


def check(condition, message):
    # Unlike a plain assert, this still runs with python -O.
    if not condition:
        raise AssertionError(message)


def mask_to_box(mask):
    """2-D NumPy mask -> [x1, y1, x2, y2], or None for an empty mask.

    Nonzero pixels belong to the object. x2/y2 are EXCLUSIVE outer edges.
    This convention applies to this conversion, not to every box API.
    """
    np = require_module("numpy")
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("mask_to_box expects a 2-D mask")
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def binary_masks(probabilities, threshold=0.5):
    """Torch float (N, 1, H, W) -> Torch bool (N, H, W).

    The object axis remains present when N is zero or one.
    """
    if probabilities.ndim != 4 or probabilities.shape[1] != 1:
        raise ValueError("expected masks with shape (N, 1, H, W)")
    if not probabilities.is_floating_point():
        raise TypeError("expected floating-point mask probabilities")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("mask threshold must be between zero and one")
    return probabilities.squeeze(1) >= threshold


def select_predictions(prediction, score_threshold=0.5, mask_threshold=0.5):
    """Select complete objects using one shared boolean index.

    Input: the four standard Torchvision prediction fields.
    Output: a new dictionary; masks are binary and have shape (N_kept, H, W).
    This is for display/inspection. Do not apply its score cutoff before AP.
    """
    keys = ("boxes", "labels", "scores", "masks")
    if prediction["scores"].ndim != 1:
        raise ValueError("scores must have shape (N,)")
    n_objects = len(prediction["scores"])
    if any(prediction[key].shape[0] != n_objects for key in keys):
        raise ValueError("prediction fields must describe the same objects")
    keep = prediction["scores"] >= score_threshold
    selected = {key: prediction[key][keep] for key in keys}
    selected["masks"] = binary_masks(selected["masks"], mask_threshold)
    return selected


def metric_inputs(predictions, targets, mask_threshold=0.5, label_offset=1):
    """Convert a batch to TorchMetrics segmentation inputs on CPU.

    predictions/targets: lists of per-image Torch tensor dictionaries.
    label_offset=1 maps this article's model labels 1..6 to metric labels 0..5.
    Use zero if your input already has the desired metric numbering.
    There is no display-score filtering here. Object counts may differ
    between prediction and truth, but the image counts must agree.
    """
    if len(predictions) != len(targets):
        raise ValueError("prediction and target image counts differ")
    preds, truths = [], []
    for prediction, target in zip(predictions, targets):
        preds.append({
            "masks": binary_masks(
                prediction["masks"].detach().cpu(), mask_threshold
            ),
            "scores": prediction["scores"].detach().cpu(),
            "labels": prediction["labels"].detach().cpu() - label_offset,
        })
        truth = {
            "masks": target["masks"].detach().cpu().bool(),
            "labels": target["labels"].detach().cpu() - label_offset,
        }
        for key in ("iscrowd", "area"):
            if key in target:
                truth[key] = target[key].detach().cpu()
        truths.append(truth)
    return preds, truths


def check_core():
    np = require_module("numpy")
    empty = np.zeros((8, 10), dtype=np.uint8)
    check(mask_to_box(empty) is None, "empty mask should have no box")

    one_pixel = empty.copy()
    one_pixel[2, 3] = 1
    check(mask_to_box(one_pixel) == [3, 2, 4, 3], "one-pixel outer edges")

    rectangle = empty.copy()
    rectangle[1:4, 2:6] = 1
    box = mask_to_box(rectangle)
    check(box == [2, 1, 6, 4], "rectangle outer edges")
    check((box[2] - box[0], box[3] - box[1]) == (4, 3), "box width/height")
    check(int(rectangle.sum()) == 12, "rectangle covers twelve pixels")
    print("[PASS] core: empty, one-pixel, and rectangular masks; exclusive edges")


def check_torch():
    torch = require_module("torch")
    height, width = 8, 10

    for n_objects in (0, 1, 3):
        probabilities = torch.zeros((n_objects, 1, height, width))
        masks = binary_masks(probabilities)
        check(tuple(masks.shape) == (n_objects, height, width), "object axis")
        check(masks.dtype == torch.bool, "binary mask dtype")
        prediction = {
            "boxes": torch.zeros((n_objects, 4)),
            "labels": torch.ones(n_objects, dtype=torch.int64),
            "scores": torch.ones(n_objects),
            "masks": probabilities,
        }
        selected = select_predictions(prediction)
        check(tuple(selected["boxes"].shape) == (n_objects, 4), "box shape")
        check(tuple(selected["masks"].shape) == (n_objects, height, width), "mask shape")

    probabilities = torch.zeros((3, 1, height, width))
    for index in range(3):
        probabilities[index, 0, index + 1:index + 3, 1:4] = 0.8
    prediction = {
        "boxes": torch.tensor([[1, 1, 4, 3], [1, 2, 4, 4], [1, 3, 4, 5]], dtype=torch.float32),
        "labels": torch.tensor([1, 2, 3], dtype=torch.int64),
        "scores": torch.tensor([0.2, 0.9, 0.6], requires_grad=True),
        "masks": probabilities,
    }
    selected = select_predictions(prediction, score_threshold=0.5)
    expected_indices = torch.tensor([1, 2])
    for key in ("boxes", "labels", "scores"):
        check(torch.equal(selected[key], prediction[key][expected_indices]), f"aligned {key}")
    check(
        torch.equal(selected["masks"], binary_masks(probabilities[expected_indices])),
        "selected masks must belong to the same selected objects",
    )
    none_selected = select_predictions(prediction, score_threshold=0.99)
    check(tuple(none_selected["masks"].shape) == (0, height, width), "all-filtered shape")
    check(prediction["masks"].ndim == 4, "selection must not mutate its input")

    target = {
        "masks": binary_masks(probabilities[:1]).to(torch.uint8),
        "labels": torch.tensor([1], dtype=torch.int64),
        "iscrowd": torch.tensor([0], dtype=torch.int64),
        "area": torch.tensor([6.0]),
    }
    preds, truths = metric_inputs([prediction], [target])
    check(len(preds[0]["scores"]) == 3, "evaluation must retain low-score objects")
    check(preds[0]["labels"].tolist() == [0, 1, 2], "prediction label mapping")
    check(truths[0]["labels"].tolist() == [0], "truth label mapping")
    check(preds[0]["masks"].dtype == truths[0]["masks"].dtype == torch.bool, "metric dtype")
    check(not preds[0]["scores"].requires_grad, "detach evaluation scores")
    check(all(t.device.type == "cpu" for item in preds + truths for t in item.values()), "CPU metrics")
    print("[PASS] torch: N=0/1/3 shapes, aligned filtering, metric inputs, label mapping")

    # A tiny deterministic model checks storage mechanics, not football accuracy.
    model = torch.nn.Linear(3, 2)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]]))
        model.bias.copy_(torch.tensor([0.25, -0.75]))
    inputs = torch.tensor([[1.0, 2.0, 3.0], [-2.0, 0.0, 1.0]])
    with torch.inference_mode():
        expected_output = model(inputs).clone()
    live_state = model.state_dict()
    snapshot = {name: value.detach().cpu().clone() for name, value in live_state.items()}
    with torch.no_grad():
        model.weight.add_(10)
    check(torch.equal(live_state["weight"], model.weight), "state_dict shares underlying storage")
    check(not torch.equal(snapshot["weight"], model.weight), "clone is an independent snapshot")

    checkpoint = {
        "model_state": snapshot,
        "model_config": {"in_features": 3, "out_features": 2, "bias": True},
        "epoch": 0,
        "history": [],
    }
    with tempfile.TemporaryDirectory(prefix="segmentation-check-") as directory:
        checkpoint_path = Path(directory) / "checkpoint.pt"
        state_path = Path(directory) / "state-only.pt"
        torch.save(checkpoint, checkpoint_path)
        torch.save(snapshot, state_path)
        loaded = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        check(set(loaded) == set(checkpoint), "weights_only still loads supported metadata")
        restored = torch.nn.Linear(**loaded["model_config"])
        try:
            restored.load_state_dict(loaded)
        except RuntimeError:
            pass  # Expected: outer checkpoint keys are not parameter names.
        else:
            raise AssertionError("the whole checkpoint should fail strict state loading")
        result = restored.load_state_dict(loaded["model_state"])
        check(not result.missing_keys and not result.unexpected_keys, "matching state keys")
        check(not isinstance(result, torch.nn.Module), "load_state_dict returns a key report")
        restored.eval()
        with torch.inference_mode():
            check(torch.equal(restored(inputs), expected_output), "restored output")
        for name, value in restored.state_dict().items():
            check(torch.equal(value, snapshot[name]), f"restored parameter: {name}")
        direct_state = torch.load(state_path, map_location="cpu", weights_only=True)
        second_model = torch.nn.Linear(3, 2)
        second_model.load_state_dict(direct_state)
        with torch.inference_mode():
            check(torch.equal(second_model(inputs), expected_output), "state-only restore")
    print("[PASS] torch: snapshot, checkpoint hierarchy, strict restore, identical outputs")


def coco_ap50(predictions, targets):
    """Evaluate synthetic NumPy masks with the official COCO evaluator.

    Each list entry is one image. labels use category ID 1 in these examples.
    This helper deliberately handles only the nonempty cases used below.
    It is not a replacement for the article's full dataset evaluation code.
    """
    np = require_module("numpy")
    mask_utils = require_module("pycocotools.mask")
    COCO = require_module("pycocotools.coco").COCO
    COCOeval = require_module("pycocotools.cocoeval").COCOeval
    images, annotations, detections = [], [], []
    category_ids = set()
    for image_id, (prediction, target) in enumerate(zip(predictions, targets), start=1):
        height, width = target["masks"].shape[-2:]
        images.append({"id": image_id, "height": height, "width": width})
        for mask, label in zip(target["masks"], target["labels"]):
            rle = mask_utils.encode(np.asfortranarray(mask, dtype=np.uint8))
            category_ids.add(int(label))
            annotations.append({
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": int(label),
                "segmentation": rle,
                "bbox": mask_utils.toBbox(rle).tolist(),
                "area": float(mask_utils.area(rle)),
                "iscrowd": 0,
            })
        for mask, label, score in zip(prediction["masks"], prediction["labels"], prediction["scores"]):
            category_ids.add(int(label))
            detections.append({
                "image_id": image_id,
                "category_id": int(label),
                "segmentation": mask_utils.encode(np.asfortranarray(mask, dtype=np.uint8)),
                "score": float(score),
            })
    check(len(predictions) == len(targets), "COCO image alignment")
    check(bool(detections) and bool(annotations), "these COCO examples require nonempty data")
    # Suppress library progress text, but keep exceptions visible to main().
    with contextlib.redirect_stdout(io.StringIO()):
        truth_coco = COCO()
        truth_coco.dataset = {
            "info": {}, "images": images, "annotations": annotations,
            "categories": [{"id": label, "name": f"class-{label}"} for label in sorted(category_ids)],
        }
        truth_coco.createIndex()
        prediction_coco = truth_coco.loadRes(detections)
        evaluator = COCOeval(truth_coco, prediction_coco, "segm")
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    return float(evaluator.stats[1])  # AP at IoU 0.50, not score >= 0.50.


def check_map():
    np = require_module("numpy")
    require_module("pycocotools.mask")
    object_a = np.zeros((8, 10), dtype=bool)
    object_b = np.zeros_like(object_a)
    object_a[1:3, 1:4] = True
    object_b[4:7, 6:9] = True

    def prediction(masks, scores):
        return {"masks": np.stack(masks), "scores": np.asarray(scores), "labels": np.ones(len(masks), dtype=np.int64)}

    def truth(masks):
        return {"masks": np.stack(masks), "labels": np.ones(len(masks), dtype=np.int64)}

    two_objects = [truth([object_a, object_b])]
    late_duplicate = [prediction([object_a, object_a, object_b], [0.9, 0.7, 0.8])]
    early_duplicate = [prediction([object_a, object_a, object_b], [0.9, 0.8, 0.7])]
    late_ap = coco_ap50(late_duplicate, two_objects)
    early_ap = coco_ap50(early_duplicate, two_objects)
    # COCO uses 101 recall points: 51 at <=0.5, 50 at >0.5 in this case.
    expected_early = (51 * 1.0 + 50 * (2.0 / 3.0)) / 101
    check(np.isclose(late_ap, 1.0), "TP, TP, FP can still yield AP=1")
    check(np.isclose(early_ap, expected_early), "TP, FP, TP AP")
    print(f"[PASS] map: duplicate late={late_ap:.6f}; duplicate before second TP={early_ap:.6f}")

    # Article example: A has TP(.4), FP(.3); B has FP(.9), TP(.8).
    # Global order is FP, TP, TP, FP, despite the per-batch scores 1 and .5.
    batch_predictions = [
        prediction([object_a, object_b], [0.4, 0.3]),
        prediction([object_b, object_a], [0.9, 0.8]),
    ]
    batch_targets = [truth([object_a]), truth([object_a])]
    batch_scores = [coco_ap50([pred], [target]) for pred, target in zip(batch_predictions, batch_targets)]
    mean_batch_ap = float(np.mean(batch_scores))
    global_ap = coco_ap50(batch_predictions, batch_targets)
    check(np.allclose(batch_scores, [1.0, 0.5]), "individual batch AP values")
    check(np.isclose(mean_batch_ap, 0.75), "batch mean")
    check(np.isclose(global_ap, 2.0 / 3.0), "global score ranking")
    check(not np.isclose(mean_batch_ap, global_ap), "batch AP mean differs from global AP")
    print(f"[PASS] map: batch mean={mean_batch_ap:.6f}; whole dataset={global_ap:.6f}")

    try:
        torch = require_module("torch")
        MeanAveragePrecision = require_module("torchmetrics.detection.mean_ap").MeanAveragePrecision
    except MissingDependency as exc:
        print(f"[NOT CHECKED] optional TorchMetrics cross-check: {exc}")
        return

    def torchmetrics_ap(predictions, targets):
        metric = MeanAveragePrecision(iou_type="segm")
        for pred, target in zip(predictions, targets):
            pred_tensors = {
                "masks": torch.from_numpy(pred["masks"]),
                "labels": torch.from_numpy(pred["labels"]) - 1,
                "scores": torch.tensor(pred["scores"], dtype=torch.float32),
            }
            truth_tensors = {
                "masks": torch.from_numpy(target["masks"]),
                "labels": torch.from_numpy(target["labels"]) - 1,
            }
            metric.update([pred_tensors], [truth_tensors])
        return float(metric.compute()["map_50"])

    for preds, targets, expected in (
        (late_duplicate, two_objects, late_ap),
        (early_duplicate, two_objects, early_ap),
        (batch_predictions, batch_targets, global_ap),
    ):
        check(np.isclose(torchmetrics_ap(preds, targets), expected), "TorchMetrics agrees with COCO")
    print("[PASS] map: TorchMetrics update/compute agrees with direct COCO evaluation")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--core", action="store_true", help="NumPy mask-to-box checks (default)")
    parser.add_argument("--torch", action="store_true", help="CPU tensor and checkpoint checks")
    parser.add_argument("--map", action="store_true", help="actual COCO AP checks; requires pycocotools")
    args = parser.parse_args()
    if not (args.core or args.torch or args.map):
        args.core = True
    print("Synthetic checks only; these are not football-model performance results.")
    failed, unavailable = False, False
    for name, enabled, run in (("core", args.core, check_core), ("torch", args.torch, check_torch), ("map", args.map, check_map)):
        if not enabled:
            continue
        try:
            run()
        except MissingDependency as exc:
            unavailable = True
            print(f"[UNAVAILABLE] --{name}: {exc}", file=sys.stderr)
        except Exception as exc:
            failed = True
            print(f"[FAIL] --{name}: {type(exc).__name__}: {exc}", file=sys.stderr)
    return 1 if failed else (2 if unavailable else 0)


if __name__ == "__main__":
    raise SystemExit(main())
