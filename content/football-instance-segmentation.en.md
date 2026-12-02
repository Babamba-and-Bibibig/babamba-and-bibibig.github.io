+++
title = "Football Instance Segmentation: From Data Structures to mAP Evaluation and Model Restoration"
description = "Treat football players and the ball as individual objects with Mask R-CNN. Connect COCO annotations, variable-length batches, duplicate detections and mAP, checkpoint restoration, and inference on a new photograph."
date = 2026-12-02
slug = "football-instance-segmentation"

[extra]
toc = true
styles = ["football-instance-segmentation/article.css"]
+++

Coloring the player regions in a football photograph and distinguishing individual players are different tasks. Three players on the same team share a class, but they are still three objects. If a model detects one player twice or misses another player, plausible-looking masks alone do not make the overall result correct.

This article follows a football instance segmentation workflow using Mask R-CNN: connecting photographs to annotations, forming batches, training, evaluating predictions, and using a saved model again. The central task is not memorizing function names. It is checking **what the current data represents and which relationships must remain intact as it moves to the next stage**.

If array axes and mask representations are unfamiliar, start with [Image Segmentation Basics](/en/image-segmentation-mask-basics/). The short code blocks here explain the essential work at each stage. The separate [verification script](/football-instance-segmentation/examples.py) uses synthetic data to check array transformations and evaluation principles. It is not a notebook for training the complete football model or a report of that model's measured performance.

## 01. Define the inputs and the outputs

**Semantic segmentation** distinguishes the category of each pixel. **Instance segmentation** also distinguishes individual objects. Three players on the same team may all have label `1`, but three separate masks still represent three objects.

The classes in this exercise are `Team A`, `Team B`, `Goalkeeper A`, `Goalkeeper B`, `Referee`, and `Ball`. Given a photograph, the model returns a class ID, rectangular box, mask, and confidence score for each object. A mask represents whether each image pixel belongs to that object.

Before following the whole workflow, distinguish training, evaluation, and inference.

<div class="football-table">

| Task | Required data | What it does | Result |
| --- | --- | --- | --- |
| Training | Images and ground truth | Calculates errors and updates the model's weights | Updated model and loss records |
| Evaluation | Images and ground truth | Compares predictions with ground truth | Performance measures such as mAP |
| Inference | Images | Makes predictions with the current model | Boxes, labels, masks, and scores for individual objects |

</div>

Evaluation also begins with inference. Inference alone, however, does not measure performance. Without ground-truth masks for a new photograph, we can display predictions but cannot calculate that photograph's mAP.

<figure class="football-figure">
  <img src="/football-instance-segmentation/pipeline-en.svg" alt="The workflow from source data to images and targets, training and validation, model saving, and inference on a new image" loading="lazy" />
  <figcaption>After training, we restore the saved state to use the model. We do not train it again for every new photograph.</figcaption>
</figure>

## 02. Connect source records by ID, not by their stored order

The exercise uses `sadhliroomyprime/football-semantic-segmentation`, with annotations in `COCO_Football Pixel.json`. Inspect the actual fields instead of inferring the data structure from the name. This exercise uses object annotations to construct instance masks.

Suppose the JSON file has been read into a Python dictionary named `raw_data`. A dictionary stores named **keys** and the values associated with them. This complete dataset contains lists with different roles.

<div class="football-table">

| List | Meaning of one entry | Main fields |
| --- | --- | --- |
| `raw_data["images"]` | Information about one photograph | `id`, `file_name`, `width`, `height` |
| `raw_data["annotations"]` | Ground-truth information for one object | `id`, `image_id`, `category_id`, `segmentation`, `bbox` |
| `raw_data["categories"]` | Information about one class | `id`, `name` |

</div>

`images` does not contain the RGB pixel arrays themselves. It contains information such as filenames and dimensions. We read the pixels later by opening the image files. Depending on its encoding, `segmentation` may contain boundary points or a compressed representation. Reading that field and decoding it into a pixel mask are separate operations.

An annotation's `image_id` tells us which photograph it belongs to. Its `category_id` identifies the class. There is no reason to assume that the first annotation corresponds to the first photograph in `images`.

For repeated lookups, build dictionaries indexed by ID. Here, `raw_data` is the complete dictionary already read from the JSON file.

~~~python
from collections import defaultdict

# Look up a photograph's information dictionary by its image ID.
images_by_id = {
    record["id"]: record
    for record in raw_data["images"]
}

# One photograph can have several object annotations.
annotations_by_image = defaultdict(list)
for annotation in raw_data["annotations"]:
    image_id = annotation["image_id"]
    annotations_by_image[image_id].append(annotation)
~~~

`images_by_id[image_id]` is one image-information dictionary. `annotations_by_image[image_id]` is a list of that photograph's object annotations. Image IDs, annotation IDs, class IDs, and Dataset indices may all be integers, but that does not make them interchangeable.

The same question comes first with any new dataset: **Which shared identifier connects these separately stored records?** Decide how to look them up after answering that question.

## 03. Distinguish source category IDs from model class IDs

Source category IDs are identifiers chosen by the dataset's creator. They need not match the numbering required by the model. In Torchvision's Mask R-CNN, `0` represents background, so this exercise assigns `1–6` to the six object classes.[^detection]

`selected_names` defines the order of the classes we will use. `class_names` converts model IDs into names and includes the background name at the beginning.

~~~python
selected_names = [
    "Team A", "Team B", "Goalkeeper A",
    "Goalkeeper B", "Referee", "Ball",
]
class_names = ["background"] + selected_names
num_classes = len(class_names)  # 7 classes, including background.

name_to_category_id = {
    category["name"]: category["id"]
    for category in raw_data["categories"]
}

category_id_to_label = {
    name_to_category_id[name]: label
    for label, name in enumerate(selected_names, start=1)
}
~~~

`enumerate(..., start=1)` starts the numbers returned alongside the names at 1. It does not change the original list's indexing convention. After creating the mapping, use an annotation's source `category_id` to look up its model label.

~~~python
if annotation["category_id"] in category_id_to_label:
    label = category_id_to_label[annotation["category_id"]]
~~~

Assigning `0` to background does not mean adding the entire background as one object in the target list. The list contains the actual objects of interest. This preprocessing excludes `iscrowd` annotations, which represent groups of objects together. If a task retains crowd annotations, check the corresponding training and evaluation rules separately.

Changing IDs is not itself a problem. What matters is **preserving the object's meaning through the conversion and using the same convention for predictions, ground truth, and displayed names**.

## 04. Why images and masks must be transformed together

An image stores colors; a ground-truth mask stores object membership. Even if their dimensions match, flipping only one of them or resizing them by different proportions means the same pixel position no longer refers to the same location.

Let `coco` be a `COCO` object from the `pycocotools` library, and let `annotation` be one object's ground-truth dictionary. `coco.annToMask(annotation)` decodes the stored region into a pixel array with height `H` and width `W`. In the returned `(H, W)` array, `0` marks pixels outside the object and `1` marks pixels belonging to it.[^coco-mask]

When resizing, use the same target dimensions for the image and its masks. The way values are calculated differs, however. RGB images can use **bilinear interpolation**, which blends nearby colors. Ground-truth masks use **nearest-neighbor interpolation** to avoid inventing intermediate membership values.

<div class="football-table">

| Item | Order or shape | Meaning of its values |
| --- | --- | --- |
| Input to Pillow's `resize` | `(width, height)` | Target width and height |
| NumPy RGB image | `(H, W, 3)` | Three RGB values per pixel |
| One object's ground-truth mask | `(H, W)` | Object membership at each pixel |
| Image Tensor supplied to the model | `(3, H, W)` | Floating-point array with RGB channels first |

</div>

A **Tensor** is the multidimensional array used by PyTorch. If `image_array` is an RGB array with dtype `uint8` and shape `(H, W, 3)`, prepare the model input as follows.

~~~python
import torch

image = torch.from_numpy(image_array)
image = image.permute(2, 0, 1).float() / 255.0
~~~

`permute(2, 0, 1)` moves the original RGB axis, axis 2, to the front. `float()` changes the data type to floating point. `/ 255.0` changes the color range from `0–255` to `0–1`. Axis order, data type, and value range are three separate changes.

A small ball's mask can disappear when the image is reduced. Check whether any pixels remain before keeping the object. This exercise excludes objects whose masks become empty. Recording how many small objects this removes also helps interpret the preprocessing results.

## 05. The last pixel index differs from a box's ending boundary

A box is the boundary of a rectangle enclosing an object. Here, we store it as `[x1, y1, x2, y2]`, with the right and bottom coordinates placed at the outer edges of the last included pixels.

First, find the row and column indices of nonzero pixels in `mask`. The returned `ys[i]` and `xs[i]` from `np.nonzero(mask)` identify the same pixel. If the mask is empty, do not create a box.

~~~python
import numpy as np

def mask_to_box(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None

    return [
        int(xs.min()), int(ys.min()),
        int(xs.max()) + 1, int(ys.max()) + 1,
    ]
~~~

The `+1` is not there merely because indexing starts at zero. Treating a pixel as an area of width 1, the last pixel's index marks that area's starting position. The ending boundary of a rectangle that includes the entire pixel is one unit farther out.

For example, if an object occupies columns `2, 3, 4, 5`, its left boundary is `2` and its right boundary is `6`. The width, `6 - 2 = 4`, matches the number of occupied columns. This is **the pixel-boundary convention chosen by this code**. Do not automatically add `+1` to boxes returned by other functions or to the model's predicted coordinates.

Identify what a number represents before calculating with it. Is it a pixel **index**, an area's **boundary coordinate**, or a **length** between boundaries?

## 06. Preserve object order across separately stored fields

An object has a mask, a box, and a label together. Separating these into fields for the model must preserve their relationship to the same object.

~~~python
masks, boxes, labels = [], [], []

for mask, box, label in valid_objects:
    # Append all fields for the same object in the same iteration.
    masks.append(mask)
    boxes.append(box)
    labels.append(label)
~~~

`valid_objects` is a list of `(mask, box, label)` tuples that passed preprocessing. After this loop, `masks[i]`, `boxes[i]`, and `labels[i]` describe the same object. Equal lengths alone do not guarantee this correspondence. Sorting the lists independently can break object order without changing their lengths.

Let `target` be the ground truth for one photograph. `N_truth` is that photograph's number of ground-truth objects. `H` and `W` are the preprocessed image's height and width.

<div class="football-table">

| Field in `target` | Shape | Data type | Meaning |
| --- | --- | --- | --- |
| `boxes` | `(N_truth, 4)` | `float32` | Boundary coordinates for each object |
| `labels` | `(N_truth,)` | `int64` | Model class ID for each object |
| `masks` | `(N_truth, H, W)` | `uint8` | Ground-truth mask for each object |
| `image_id` | Identifier Tensor defined by the implementation | Integer | Source photograph's identifier |
| `area` | `(N_truth,)` | Floating point | Object-mask pixel count in this exercise |
| `iscrowd` | `(N_truth,)` | Integer | Whether the annotation represents a crowd |

</div>

The main fields directly required for training are `boxes`, `labels`, and `masks`. The others provide identification and evaluation information. Ground truth has no `scores` field containing the model's confidence.[^detection]

Preserve the structure even when a photograph has no objects. Masks have shape `(0, H, W)`, boxes `(0, 4)`, and labels `(0,)`. Since `np.stack()` cannot stack an empty list, handle that case separately.

~~~python
if masks:
    masks_array = np.stack(masks)  # Add an axis distinguishing objects.
else:
    masks_array = np.zeros((0, H, W), dtype=np.uint8)

boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
labels_tensor = torch.as_tensor(labels, dtype=torch.int64)
masks_tensor = torch.from_numpy(masks_array)
~~~

<figure class="football-figure">
  <img src="/football-instance-segmentation/correspondence-en.svg" alt="Boxes, labels, and masks within one prediction share object indices, but prediction indices do not directly match ground-truth object indices" loading="lazy" />
  <figcaption>Correspondence already guaranteed within one data structure differs from correspondence that must be found between separate structures.</figcaption>
</figure>

## 07. Why the batch is not stacked into one Tensor

A **Dataset** takes an index and returns one sample. Here, that sample is `(image, target)`. The Dataset uses `index` to find an image ID, then uses that ID to retrieve the image file and object annotations. The Dataset's `index` and the source `image_id` are separate identifiers.

A **DataLoader** collects samples from the Dataset into batches. With `batch_size=2`, the `batch` received by the batching function is not the integer `2`; it is the following data.

~~~python
batch = [
    (image0, target0),
    (image1, target1),
]
~~~

Different photographs contain different numbers of objects, making it difficult to stack every target into one fixed-size Tensor. Torchvision detection models accept lists of image Tensors and target dictionaries. The batch-combining function, `collate_fn`, therefore groups images together and targets together.[^detection]

~~~python
def collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)
~~~

`*batch` unpacks the sample tuples into separate arguments to `zip`. `zip` then groups values occupying the same position in each tuple: the images in the first position form one group, and the targets in the second position form another. The image and target values themselves do not change.

The batch has not disappeared. Images are distinguished by list indices rather than by the first axis of one Tensor. `images[i]` and `targets[i]` refer to the same photograph, while `targets[i]["masks"][j]` is that photograph's `j`th object mask. This code is not a universal rule for every model. **It connects a sample structure to the batch structure required by a particular model.**

## 08. Why Mask R-CNN predicts both boxes and masks

Mask R-CNN extracts visual features from an image and finds candidate regions that may contain objects. It uses those candidates to predict classes and box positions, then predicts masks from features of each object's region. Neurons, the computational units within the network, combine input features and weights to produce subsequent values. These calculations pass through multiple layers to produce the final outputs.

The weights are values changed through training. Starting from a **loss**, which measures disagreement between predictions and ground truth, training calculates how to adjust the weights. Box locations and mask regions work toward the same goal, but each is a separate prediction to learn.

In training mode, Torchvision's Mask R-CNN takes images and targets together and returns the following losses in a dictionary. It still computes predictions internally; the dictionary of losses is what the call returns.[^maskrcnn]

<div class="football-table">

| Loss key | Prediction being trained |
| --- | --- |
| `loss_classifier` | Object class |
| `loss_box_reg` | Final box location |
| `loss_mask` | Object's pixel region |
| `loss_objectness` | Whether a candidate region contains an object |
| `loss_rpn_box_reg` | Candidate box location |

</div>

Each value is a scalar Tensor containing one number, with shape `()`. Sum the losses to form one objective for updating the weights.

~~~python
model.train()
loss_dict = model(images_on_device, targets_on_device)
loss = sum(loss_dict.values())
~~~

`images_on_device` and `targets_on_device` are the batches moved to the same computing device as the model. Iterating over a dictionary directly returns its keys, so use `.values()` when only the values are needed. Use `.items()` when both keys and values are needed.

Giving every loss a coefficient of 1 does not make their effects on the weights equal. Their magnitudes and their sensitivity to changes in the weights can differ. Evaluating only mask quality also does not make the model's box calculations unnecessary: those calculations participate in producing the masks.

## 09. Read one training batch as four separate operations

A **gradient** is a value used to determine how each weight should change to reduce the loss. An **optimizer** uses gradients to update the actual parameters. Parameters are trainable values used by the model, such as weights and biases.

Basic batch training clears previous gradients, computes the current loss, calculates gradients, and updates parameters. Only afterward do we convert values needed for logging into Python numbers. In the function below, `device` is the computing device, such as CPU or CUDA, and `model` must already be on that device.

~~~python
def train_one_batch(model, optimizer, images, targets, device):
    model.train()
    images_on_device = [image.to(device) for image in images]
    targets_on_device = [
        {key: value.to(device) for key, value in target.items()}
        for target in targets
    ]

    optimizer.zero_grad()
    loss_dict = model(images_on_device, targets_on_device)
    loss = sum(loss_dict.values())

    if loss.ndim != 0 or not torch.isfinite(loss).item():
        raise RuntimeError("Check that the loss is a finite scalar Tensor.")

    loss.backward()
    optimizer.step()

    return float(loss.detach()), {
        name: float(value.detach())
        for name, value in loss_dict.items()
    }
~~~

This function uses the target structure established earlier, where every value in `target` is a Tensor. If additional metadata such as strings is included, adjust the device-transfer code to that structure.

`model.train()` changes the operating mode. `backward()` computes gradients. `optimizer.step()` updates parameters. Switching to training mode or calculating a loss does not itself execute the optimizer's update. Some layers update internal statistics during training; that is a separate kind of state change.

Returning `loss.item()` immediately after summing the losses would leave a Python number on which `backward()` cannot be called. Keep values used for differentiation as Tensors. For display and logging, detach them from gradient tracking with `detach()` before converting them to numbers. This function returns one tuple containing the total-loss number and a dictionary of individual losses.

## 10. Evaluation mode returns predictions for each photograph

`model.eval()` switches the model to evaluation mode. `torch.inference_mode()` disables gradient tracking. These have different roles, so inference uses both. Calling `eval()` alone does not turn off gradient tracking.[^inference]

~~~python
model.eval()
with torch.inference_mode():
    predictions = model([image.to(device) for image in images])

prediction = predictions[0]  # Prediction dictionary for the first photograph.
~~~

`predictions` is the list for the whole batch; `prediction` is the dictionary for one photograph. `N_pred` is the number of predicted objects returned for that photograph.

<div class="football-table">

| Prediction field | Shape | Stored values |
| --- | --- | --- |
| `boxes` | `(N_pred, 4)` | Floating-point box coordinates for each object |
| `labels` | `(N_pred,)` | Integer class ID for each object |
| `scores` | `(N_pred,)` | Floating-point confidence assigned to each detection |
| `masks` | `(N_pred, 1, H, W)` | Floating-point pixel-membership values for each object |

</div>

Within one prediction dictionary, `boxes[i]`, `labels[i]`, `scores[i]`, and `masks[i]` describe the same object. However, `prediction["masks"][i]` and `target["masks"][i]` need not refer to the same player. The model's output order is independent of the stored ground-truth order. Missed objects and extra detections can also make `N_pred` differ from `N_truth`.

This also explains why the second axis of the predicted masks has size `1`. The model calculates class-specific masks internally, but the final output selects one mask corresponding to the predicted class for each object. The class ID is already stored separately in `labels`.[^roi-heads]

Do not use `argmax()` to choose a class again as you would with per-class semantic segmentation scores. The decision needed here is **whether each pixel belongs to the particular object's region**.

## 11. Three thresholds can all be 0.5 and still mean different things

A **threshold** is a cutoff used to retain or classify values. Object confidence, mask pixel values, and IoU may all lie between `0` and `1`, but they do not mean the same thing.

<div class="football-table">

| Threshold | Applied to | Question being decided |
| --- | --- | --- |
| Object-confidence threshold | One value, `scores[i]` | Should this predicted object be displayed? |
| Mask-pixel threshold | Each pixel in `masks[i]` | Should this pixel be included in the object? |
| IoU threshold | Overlap between predicted and ground-truth regions | Is this overlap sufficient to count as a correct detection? |

</div>

Some mask pixels can have high values even when the object's confidence is low. The single confidence score describes the detection, while the mask contains values for individual pixels in that object's region. A high score does not guarantee a correct prediction either.

<figure class="football-figure">
  <img src="/football-instance-segmentation/thresholds-en.svg" alt="The difference between thresholds for selecting objects, selecting mask pixels, and judging overlap with ground truth" loading="lazy" />
  <figcaption>Before interpreting a number, identify what decision it controls. These thresholds have different roles even when all three are 0.5.</figcaption>
</figure>

First, remove only the size-1 channel axis from the masks and apply the pixel threshold. `probabilities` is a floating-point Tensor of shape `(N_pred, 1, H, W)`. The return value is a Boolean Tensor of shape `(N_pred, H, W)`.

~~~python
def binary_masks(probabilities, threshold=0.5):
    pixels = probabilities.squeeze(1)
    return pixels >= threshold
~~~

`squeeze(1)` removes only axis 1. With one object, the original shape can be `(1, 1, H, W)`. Calling `squeeze()` without an argument could remove the object axis as well, leaving `(H, W)`, whereas `squeeze(1)` preserves `(1, H, W)`. An axis of size 1 can still carry an essential meaning.

To choose objects for display, calculate one selection flag per object and apply the same flags to every related field.

~~~python
def select_predictions(prediction, score_threshold=0.5, mask_threshold=0.5):
    keep = prediction["scores"] >= score_threshold
    selected = {
        key: prediction[key][keep]
        for key in ("boxes", "labels", "scores", "masks")
    }
    selected["masks"] = binary_masks(selected["masks"], mask_threshold)
    return selected
~~~

`keep` is a Boolean Tensor with shape `(N_pred,)`. The comparison creates selection flags; `[keep]` selects the actual data. The fields do not need identical overall shapes. Their first axes must use the same object order.

## 12. Find the corresponding objects before calculating IoU

**IoU (Intersection over Union)** is the fraction of the union of two regions occupied by their intersection. For masks, divide the number of pixels included in both by the number included in at least one. The masks must first refer to the same photograph, coordinate system, height, and width.

Let `actual` and `predicted` be `(H, W)` masks for individual objects on the same device, already binarized to `0/1` or Boolean values. `.bool()` turns every nonzero value into `True`, so apply the previous section's `binary_masks()` first if a predicted mask still contains floating-point values. The conceptual function below chooses to return `0.0` when the union is empty.

~~~python
def mask_iou(actual, predicted):
    actual = actual.bool()
    predicted = predicted.bool()
    intersection = (actual & predicted).sum()
    union = (actual | predicted).sum()
    if union.item() == 0:
        return 0.0
    return float(intersection / union)
~~~

Real evaluation contains several ground-truth objects and several predictions. Comparing the first prediction directly with the first target might compare different players. We first need **matching**: finding which objects correspond to one another.

For ordinary individual objects, COCO evaluation processes predictions in descending confidence order within the same photograph and class. It finds the most suitable ground-truth object that meets the IoU condition and has not already been matched. A successful match is a correct detection; a prediction with no eligible match is an incorrect extra detection.[^coco-eval]

It is also incorrect to stop immediately if the most-overlapping target has already been used. Another unmatched target may satisfy the condition and must be considered. Crowd annotations marked `iscrowd` and ignored evaluation targets have separate rules. The one-to-one correspondence described here applies to ordinary individual objects.

## 13. Why a duplicate detection is wrong even when its mask fits

Suppose the model returns two predictions for one actual player. Even if both masks overlap that player well, the final output contains two independent object predictions.

Instance segmentation evaluates object identity as well as regions. After accepting one prediction for a player, accepting the other for the same player would count one actual player as two detected players. An ordinary ground-truth object therefore matches only one prediction. If the remaining prediction cannot match another target, it is a duplicate detection.

<div class="football-table">

| Term | Meaning | When one player is detected twice |
| --- | --- | --- |
| TP (True Positive) | Correctly detected object | One prediction matched to the target first |
| FP (False Positive) | Incorrect extra detection | One duplicate prediction with no other target to match |
| FN (False Negative) | Missed ground-truth object | Zero in this example |

</div>

<figure class="football-figure">
  <img src="/football-instance-segmentation/duplicates-en.svg" alt="A conceptual example in which only one of two predictions for a player becomes a TP and the remaining duplicate becomes an FP" loading="lazy" />
  <figcaption>This is an explanatory diagram, not an experimental result. The evaluator measures duplicates already present in the model's output; it does not add objects.</figcaption>
</figure>

This relationship also appears outside object detection. Every entry in a file list or search result can be individually valid while the complete result contains duplicates or omissions. **Check the correctness of individual entries and the correctness of the complete result separately.**

An added FP does not necessarily lower AP every time, however. AP also accounts for confidence order, so an FP's position affects its influence on the final score.

## 14. Why predictions are sorted by confidence, and what AP measures

**Precision** is the fraction of accepted predictions that are correct detections. **Recall** is the fraction of ground-truth objects that have been found. They use the same TP count but different denominators.

~~~text
Precision = TP / (TP + FP)
Recall = TP / (TP + FN)
~~~

Accepting both predictions in the previous section gives precision `1/2` and recall `1/1`. The player was found, but an unnecessary extra detection was also returned.

Sorting by descending confidence serves two purposes. During matching, it decides which prediction gets the first opportunity to match a target. For AP, results from multiple images are collected within the same class, and we examine how precision and recall change as more predictions are included in confidence order.

With distinct scores `0.9`, `0.7`, and `0.2`, extending the sorted prefix one prediction at a time corresponds to lowering a confidence threshold and accepting more predictions. When scores are tied, one threshold cannot select only some predictions with that score, so these two procedures are not identical in every case.

As we extend the accepted prefix of the same sorted result, recall rises when a new prediction finds a new target and stays unchanged otherwise. Precision can rise, fall, or stay the same depending on whether the new prediction is correct.

**AP (Average Precision)** summarizes how well precision is maintained while finding more ground-truth objects, for one class and one IoU condition. COCO uses interpolated precision at specified recall points. This is different from averaging confidence scores, averaging IoU values, or taking a simple arithmetic mean of precision at every step.[^coco-eval]

If all targets are found before any incorrect detections, AP can be 1 even with low-scoring FPs left at the end. Therefore, neither `1 - AP` nor `1 - mAP` is the error rate of all predictions. Also inspect duplicates and omissions at the confidence threshold used in the actual application.

Distinguish sorting, filtering, matching, and duplicate suppression. Sorting determines order; filtering retains a subset. Matching determines correspondence between predictions and ground truth. **NMS (Non-Maximum Suppression)** is postprocessing that compares overlap and scores between predictions, without ground truth, to reduce likely duplicates.

Torchvision's returned predictions already reflect an internal confidence filter, NMS, and a maximum-detection limit.[^roi-heads] A notebook function named `predict_raw()` usually means predictions before the notebook's additional display filter. It does not mean every internal model candidate is returned unchanged.

## 15. Convert the data for the evaluator, then accumulate all batches

Model outputs and evaluator inputs can have different formats. This exercise uses TorchMetrics' `MeanAveragePrecision` to evaluate masks. `iou_type="segm"` selects mask evaluation, while `"bbox"` selects box evaluation.[^torchmetrics]

The conversion function, `metric_inputs()`, is a helper we write ourselves. It neither calls the model again nor matches objects. It converts existing predictions and targets to the data types and shapes expected by the evaluator.

<div class="football-table">

| Item | Model or Dataset representation | Representation in this evaluation path |
| --- | --- | --- |
| Predicted masks | Floating point `(N_pred, 1, H, W)` | Boolean `(N_pred, H, W)` |
| Ground-truth masks | `uint8` `(N_truth, H, W)` | Boolean `(N_truth, H, W)` |
| Class IDs | Object classes `1–6` | Object classes `0–5` |
| Prediction confidence | One floating-point value per object | Preserve values and order |
| Computing device | Device used by the model | CPU in this implementation |

</div>

Subtracting `1` from labels is a conversion specific to this numbering scheme. It is not a rule to apply blindly to every evaluator. Apply the same conversion to predictions and targets; in this evaluation path, `0` means the first object class, not background.

~~~python
def metric_inputs(predictions, targets):
    if len(predictions) != len(targets):
        raise ValueError("The numbers of per-image predictions and targets differ.")

    preds, truths = [], []
    for prediction, target in zip(predictions, targets):
        preds.append({
            "masks": binary_masks(prediction["masks"].detach().cpu()),
            "scores": prediction["scores"].detach().cpu(),
            "labels": prediction["labels"].detach().cpu() - 1,
        })
        truths.append({
            "masks": target["masks"].cpu().bool(),
            "labels": target["labels"].cpu() - 1,
            "area": target["area"].cpu(),
            "iscrowd": target["iscrowd"].cpu(),
        })
    return preds, truths
~~~

`preds` and `truths` are lists of per-image dictionaries. Boxes are omitted here because only masks are evaluated. If both box and mask evaluation are enabled, include boxes in the inputs too. This function does not apply the display-confidence threshold.

Now accumulate every batch in the same metric object. Because `metric` holds internal state, we do not need to create a separate list containing every prediction ourselves.

~~~python
from torchmetrics.detection.mean_ap import MeanAveragePrecision

def evaluate_instances(model, loader, device):
    model.eval()
    metric = MeanAveragePrecision(iou_type="segm", class_metrics=True)
    total_images = 0

    with torch.inference_mode():
        for images, targets in loader:
            predictions = model([image.to(device) for image in images])
            preds, truths = metric_inputs(predictions, targets)
            metric.update(preds, truths)
            total_images += len(images)

    if total_images == 0:
        raise ValueError("There are no images to evaluate.")
    result = metric.compute()
    metric.reset()
    return result
~~~

`total_images` counts photographs, while `metric` manages evaluation data. They serve different purposes. `update()` accumulates internal state; do not overwrite the metric object with its return value by writing `metric = metric.update(...)`.

`compute()` calculates results from the data accumulated so far. Do not assume it automatically clears that state. Call `reset()` before starting a separate evaluation with the same object. This code creates a new object for every evaluation, so data from earlier evaluations does not mix in.[^metric-state]

## 16. Averaging batch mAP does not recover whole-dataset mAP

Whole-dataset evaluation considers predictions from different batches together in confidence order within each class. Reducing each batch to one final score discards information about which predictions came first and what scores they had. Weighting those scores by image count cannot restore that ranking information.

The following is a **synthetic-data example**, not the football model's measured performance. Two images each contain one target of the same class. TP masks exactly match their targets; FP masks occupy regions that do not overlap the targets. The table shows COCO AP calculated at IoU `0.50`.

<div class="football-table">

| Evaluation scope | Confidence order | COCO AP |
| --- | --- | --- |
| Image A only | TP `0.4`, FP `0.3` | `1.0000` |
| Image B only | FP `0.9`, TP `0.8` | `0.5000` |
| Simple mean of the two scores | `(1.0 + 0.5) / 2` | `0.7500` |
| Both images together | FP `0.9`, TP `0.8`, TP `0.4`, FP `0.3` | Approximately `0.6667` |

</div>

The results differ even though the two images have equal influence. The issue is not merely a different denominator: combining the data requires recalculating precision and recall in confidence order. Equal influence is a useful clue, but it does not by itself establish that changing the calculation order preserves the result.

IoU requires a similar question. Dividing the total intersection pixel count by the total union pixel count is different from averaging batch IoUs with equal weight per batch. The information that must be preserved depends on the metric.

First decide which overall metric you want, then accumulate the data needed to calculate it. This is why mAP uses `update()` inside the batch loop and the final `compute()` outside it.

**mAP (mean Average Precision)** averages class-level AP and other specified evaluation conditions. The main outputs under TorchMetrics' default COCO settings are as follows.[^torchmetrics]

<div class="football-table">

| Result key | Interpretation |
| --- | --- |
| `map_50` | Mean class AP at IoU `0.50` |
| `map_75` | Mean class AP at IoU `0.75` |
| `map` | Average over IoUs `0.50, 0.55, …, 0.95` and evaluable classes |
| `map_per_class` | Per-class results requested with `class_metrics=True` |

</div>

The `0.50` in `map_50` is an IoU threshold, not a display-confidence threshold. `class_metrics=True` is not required to calculate overall mAP. A returned `-1`, for example when an item has no evaluable ground truth, marks an undefined result rather than negative performance. Comparisons also require recording settings that affect results, such as the model's maximum detections, image dimensions, and mask threshold.

To attach names to per-class results, read the evaluation IDs from the result's `classes` field. This conversion subtracted 1 from model labels, so the name for evaluation ID `label` is `class_names[int(label) + 1]`. Do not treat a result array's position as a source category ID.

## 17. Select the model with validation, then use the test set for final evaluation

Training data updates the weights. Validation data measures progress during training and helps select the saved model. Test data measures the final performance of that selected model. If test scores repeatedly guide model selection, the test data has become part of the selection process too.

The basic condition for saving a model when validation mAP exceeds the previous best is shown below. `validation_map` is a Python number from the current validation result; `best_map` is the best value recorded so far.

~~~python
if validation_map > best_map:
    best_map = validation_map
    # Save this state and its configuration together in best.pt.
~~~

`best.pt` contains the state selected by the chosen validation criterion; `last.pt` contains the most recently saved state. An earlier run's `best.pt` can remain in the directory, so its existence alone does not identify the best model from the current run. The exercise tracked whether the current run had saved a best model separately, using a variable such as `has_best_this_run`.

Apply the same reasoning to data splits. Nonoverlapping training, validation, and test image IDs establish that the same ID was not assigned twice. They do not establish that nearly identical consecutive frames are absent from different splits.

Limiting epochs and the time budget makes a short exercise less demanding to run. It does not guarantee sufficient model quality within that budget. If the code checks elapsed time before starting the next batch, calculations already in progress, validation, and saving can make the total runtime exceed the configured time.

## 18. A model and a checkpoint are different data structures

A model object performs neural-network calculations and holds parameters. It can also manage **buffers**, such as normalization statistics, separately from trainable parameters. `model.state_dict()` returns a mapping from names to Tensors for parameters and persistent buffers. It does not return the code that constructs the model architecture.[^checkpoint]

A **checkpoint** is a collection of information saved so that state can be reused later. It can contain model state along with configuration, class names, training records, and other information. The complete checkpoint structure used in the exercise is shown below. `...` marks omitted values; this is not runnable data.

~~~python
checkpoint = {
    "model_state": {
        "roi_heads.box_predictor.cls_score.weight": ...,
        "roi_heads.box_predictor.cls_score.bias": ...,
        # Other parameters and persistent buffers.
    },
    "model_config": ...,
    "class_names": ...,
    "category_id_to_label": ...,
    "split_manifest": ...,
    "epoch": ...,
    "completed_epoch": ...,
    "validation_metrics": ...,
    "history": ...,
    "versions": ...,
}
~~~

`model_config` holds settings such as the model name, number of classes, input dimensions, detection limit, and normalization configuration. `class_names` and `category_id_to_label` restore the meaning of IDs. `split_manifest` records data splits. `history` contains per-epoch losses and validation results, and `versions` records the library versions used.

Both the complete `checkpoint` and `checkpoint["model_state"]` can be dictionaries, but their keys and values have different meanings. Within the model state, `"roi_heads.box_predictor.cls_score.weight"` is one string key containing periods. The string itself is not a set of nested dictionaries.

<figure class="football-figure">
  <img src="/football-instance-segmentation/checkpoint-en.svg" alt="Checkpoint configuration constructs the architecture, model_state supplies the saved state, and class names provide the meaning of predictions" loading="lazy" />
  <figcaption>Having the same data type does not make two values interchangeable. Their internal structure must also meet the receiving function's requirements.</figcaption>
</figure>

## 19. Saving records a collection of information; restoration applies state to an architecture

To save a model, obtain its state, combine it with configuration and records, and write the collection to a file. The example below includes only the central information from a complete checkpoint. `model_config` and `class_names` are the configuration and name list used during training.

~~~python
payload = {
    "model_state": {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    },
    "model_config": model_config,
    "class_names": list(class_names),
}
torch.save(payload, "model_checkpoint.pt")
~~~

`detach()` separates a Tensor from gradient tracking, `cpu()` moves it to the CPU, and `clone()` creates an independent copy. Calling `state_dict()` alone does not guarantee independent copies of every Tensor. This distinction matters particularly when retaining the best state in memory while continuing to train.

`torch.save()` records the dictionary structure and Tensor data in a file that can be read later. This process is called **serialization**. It does not mean that a text editor will show the original dictionary code. Further training does not automatically update an already saved file.

The original exercise's `atomic_torch_save()` is a helper that writes a temporary file and then replaces the destination file. Its central operation is still `torch.save(object_to_save, path)`, with additional management of the temporary and final files.

Restoration runs in the other direction, but reading the file is only the first step. Read the file, construct an architecture compatible with the one used when saving, and apply the saved state to that model.

The `restore_checkpoint()` function below receives a model-construction function through its `build_model` argument. Supply **the model-construction function used for training**. That function must read the configuration dictionary and reproduce the model type, class count, normalization layers, and size settings. When `pretrained=False`, it must avoid downloading new pretrained weights. In the original exercise, `make_model()` performed this role.

~~~python
def restore_checkpoint(path, build_model, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    restored_model = build_model(
        checkpoint["model_config"],
        pretrained=False,
    )
    restore_result = restored_model.load_state_dict(
        checkpoint["model_state"],
        strict=True,
    )
    restored_model.to(device)
    restored_model.eval()
    return restored_model, checkpoint, restore_result
~~~

Distinguish the three return values. `restored_model` is the model with its saved state applied. `checkpoint` is the complete data read from the file. `restore_result` reports missing and unexpected keys. `load_state_dict()` does not return a new model object.

Passing the entire collection as `load_state_dict(checkpoint)` would supply keys such as `epoch`, `history`, and `model_config`, which do not match model-parameter names. For this file, extract and pass `checkpoint["model_state"]`. Conversely, if a file contains only a state dictionary, the value returned by `torch.load()` is itself the state to apply. Choose the restoration procedure by inspecting what was saved.

`weights_only=True` does not mean reading only the `model_state` key. It selects a restricted loading method that can read the complete supported structure of Tensors, primitive types, dictionaries, and related values.[^torch-load]

The default `strict=True` behavior checks compatibility of keys and Tensor sizes. It does not validate the meaning of class names or every behavioral setting of normalization layers. Changing the class order can make predictions mean the wrong thing even when the numerical shapes match. Architecture-construction code and class mappings matter as much as the saved state.

## 20. Do not infer a file's role from its extension or a variable's name

An exercise directory can contain model state, logs, evaluation results, and figures together. Their contents determine how they are used and what inputs are needed.

<div class="football-table">

| File | Saved contents | Used to restore the model? |
| --- | --- | --- |
| `best.pt` | Model state and related information from the best validation point | Yes, if this is the selected model |
| `last.pt` | Model state and related information from the latest save | Yes, if this is the selected model |
| `history.json` | Per-epoch loss, validation, and timing records | Not required for this exercise's state restoration |
| `test_metrics.json` | Test results and evaluation settings | Report for inspecting performance |
| `test_prediction.png` | Figure displaying predictions | Visual inspection |
| `my_football_prediction.pt` | Predictions for an external photograph | Contains predictions, not model weights |

</div>

`.pt` is a common extension for files written by `torch.save()`. Files with that extension can contain model state or predicted masks. Check which object was passed to `torch.save()`.

Ordinary JSON cannot store Tensors directly, so convert report values into types such as `float`, `int`, or lists. To keep the model and its records together while also making the records easy to read, the `history` stored inside a `.pt` file can additionally be written to `history.json`.

Restoring a model and resuming training exactly are also different tasks. The original checkpoint in this exercise did not include optimizer state. A new optimizer can train the saved model further, but it does not continue values accumulated by the previous optimizer, such as momentum. Exact training resumption requires saving and restoring optimizer state and other necessary progress state too.[^checkpoint]

An optimizer does not track the variable name `model`. It references the actual parameters passed to it during construction. Assigning a newly created model to the variable `model` does not automatically make the existing optimizer update that new model. Inference and evaluation do not require an optimizer.

## 21. When the display says objects=0, locate where the count became zero

Ground-truth and prediction figures overlay different information on the same photograph. The ground-truth figure shows dataset annotations; the prediction figure shows model outputs that passed the display conditions.

`objects=0` means no objects were passed to the visualization. That line alone cannot tell us whether the model returned nothing, the display threshold was too high, or restoration went wrong.

First compare counts before and after filtering. Let `test_prediction` be the model's returned predictions for one photograph, and `test_selected` the result after the display filter.

~~~python
print("Before filtering:", len(test_prediction["labels"]))
print("After filtering:", len(test_selected["labels"]))
print("Confidence:", test_prediction["scores"].detach().cpu())
~~~

If objects exist before filtering but none remain afterward, the returned predictions did not pass the display-confidence threshold. If the count was already zero before filtering, lowering that threshold cannot create new predictions. In that case, inspect the conditions applied before the model returns its output, along with training and restoration state.

With existing predictions, changing the display threshold does not require retraining.

~~~python
test_selected = select_predictions(
    test_prediction,
    score_threshold=0.1,
    mask_threshold=0.5,
)
# Redraw the figure using test_selected.
~~~

This broadens the set of predictions shown; it does not improve the model's weights. The evaluation function defined earlier does not use this display-confidence filter, so changing only the display threshold leaves mAP for the same evaluation inputs unchanged. Other implementations that filter their evaluation inputs can produce different scores.

## 22. Rerun the notebook from the stage that uses the changed value

A Jupyter **kernel** is the execution environment where variables, functions, and models actually exist. Output still visible on the page can belong to an earlier execution. Seeing an old figure does not prove that the variables that produced it remain in the current kernel.

Choose what to rerun from data dependencies rather than cell position. Changing a value in a configuration cell near the top does not mean every cell below it must run again.

<div class="football-table">

| What changed | What needs to run again |
| --- | --- |
| Confidence threshold for displayed objects | Refilter stored predictions and redraw |
| Mask-pixel threshold | Binarize masks again and repeat affected display or evaluation |
| External image path | Read the image, run inference, and display results |
| Model weights | Generate new predictions and repeat necessary evaluation or display |
| Model architecture or training settings | Recreate affected model and optimizer objects and repeat relevant training stages |
| Kernel restart | Run required definitions, input preparation, and model restoration |

</div>

Deleting the old `optimizer` while clearing memory during restoration and then rerunning a training cell can cause a `NameError`. If the goal is to change a display threshold, run filtering and visualization rather than creating an optimizer again. If further training is actually intended, construct the optimizer from the current model's parameters.

An error does not automatically undo operations already executed in the cell. If `history` was cleared or a file was saved before the error, those changes may remain. Check how far execution progressed, then inspect the variables and files.

## 23. Connect a new photograph's path to prediction data

`"~/Downloads/football.jpg"` is a path string, not the image itself. Use `Path(...).expanduser()` to expand `~` to the home-directory path, and check whether the file is accessible on the computer running the current kernel. With remote Jupyter, do not assume that the download directory on the browser's computer is available to the kernel.

The following code opens the file, applies its stored orientation, converts it to RGB, and reduces it so that its longest side does not exceed 640 pixels. `thumbnail()` preserves aspect ratio and does not enlarge an image that is already smaller.[^pillow] `model` must already be correctly restored and placed on `device`, and `checkpoint` must contain that model's saved data. The code uses the previously defined `select_predictions()`.

~~~python
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np
import torch

class_names = checkpoint["class_names"]
image_path = Path("~/Downloads/football.jpg").expanduser()
if not image_path.is_file():
    raise FileNotFoundError(image_path)

with Image.open(image_path) as opened:
    rgb = ImageOps.exif_transpose(opened).convert("RGB")
    original_size = rgb.size  # Orientation-adjusted (width, height).
    rgb.thumbnail((640, 640), Image.Resampling.BILINEAR)
    image_array = np.array(rgb, dtype=np.uint8)

my_image = torch.from_numpy(image_array).permute(2, 0, 1).float() / 255.0

model.eval()
with torch.inference_mode():
    my_prediction = model([my_image.to(device)])[0]

my_prediction = {
    key: value.detach().cpu()
    for key, value in my_prediction.items()
}
my_selected = select_predictions(my_prediction, score_threshold=0.5)

print("Resized input:", tuple(my_image.shape))
print("Objects before filtering:", len(my_prediction["labels"]))
print("Objects to display:", len(my_selected["labels"]))

torch.save({
    "prediction": my_selected,
    "class_names": class_names,
    "image_shape": list(my_image.shape),
    "original_size": list(original_size),
    "source_image": image_path.name,
    "note": "boxes and masks use the preprocessed, resized image coordinates",
}, "my_football_prediction.pt")
~~~

These boxes and masks use the resized image passed to the model as their coordinate reference. Do not use them directly as coordinates on the original high-resolution photograph. To draw on the original, preserve the same orientation and map box coordinates and masks back to its dimensions. Drawing on the resized image needs no additional coordinate conversion.

Class names must also come from the restored checkpoint. Different uniforms or capture conditions in another match can reduce prediction quality, and the meaning of `Team A/B` learned during training does not automatically carry over to a new match.

Without ground truth for a new photograph, we can inspect predictions visually but cannot calculate that photograph's mAP. After running this code with the actual model, check returned object counts, confidence scores, mask positions, and class interpretation. Judge detection performance together with evaluation results on a test set that has ground truth.

## 24. Questions that transfer to unfamiliar code

The confusing points in this workflow can be organized around a few recurring questions.

<div class="football-table">

| Question to ask first | Example here | What to do next |
| --- | --- | --- |
| Is this the whole collection or one part? | Complete checkpoint versus model state | Extract the required part using its key |
| What does this number identify? | Image ID, class ID, or object index | Check its meaning and where it was created |
| Which relationship must remain intact? | Object order across boxes, labels, and masks | Apply selection, sorting, and deletion together |
| Is correspondence already established, or must it be found? | Prediction fields versus predictions and ground truth | Match objects in the latter case |
| What changes, and what is returned? | `update`, `load_state_dict`, and `append` | Inspect state changes and return values separately |
| What information is lost in a partial summary? | Confidence order lost in one AP score per batch | Accumulate what the overall metric needs |
| Where is the changed value first used? | A changed display threshold | Rerun that stage and the affected downstream stages |
| Does successful execution establish the desired result? | Successful saving versus detection quality | Check structure, meaning, metrics, and visual results together |

</div>

For example, `items.append(value)` changes the existing list and returns `None`. Writing `items = items.append(value)` makes `items` refer to `None` instead of the list. Rust's `Vec` also has a `push` method that changes the collection. The same principle applies across languages: identify the object being changed separately from the value returned.

~~~python
values = []
values.append(10)  # Change the existing list.
print(values)     # [10]
~~~

~~~rust
fn main() {
    let mut values = Vec::new(); // A collection whose length can change.
    values.push(10);             // Append a value to the existing collection.
    println!("{:?}", values);    // [10]
}
~~~

If the structure is uncertain, inspect actual values before guessing. Start with `type(value)`, a dictionary's `.keys()`, and a Tensor's `.shape`, `.dtype`, and `.device`. Then compare them with the next function's required input. Passing one length check does not establish that order and meaning are correct.

Practical progress at this stage does not depend on memorizing every name in the model architecture or the COCO interpolation formula. When you can inspect a new dataset's complete structure, choose the necessary transformations, restore a saved model to obtain predictions, and explain the evidence that the result is correct, you can move on to the next project.

## 25. What the verification script checks

[examples.py](/football-instance-segmentation/examples.py) downloads neither external images nor pretrained weights. It uses synthetic masks and a small model to verify the structures and calculations discussed here. Missing packages are reported as checks that could not be performed, not as passes.

<div class="football-table">

| Option | Required packages | Scope of verification |
| --- | --- | --- |
| `--core` | NumPy | Box boundaries for an empty mask, a single pixel, and a rectangle |
| `--torch` | PyTorch | Preserved axes for 0, 1, and 3 objects, joint filtering, evaluation inputs, and state saving and restoration |
| `--map` | NumPy, pycocotools | Duplicate-ranking and batch-average examples using the actual COCO evaluator |

</div>

In a macOS or Ubuntu terminal, run the desired option from the directory containing the file, using a Python environment with the required packages installed. The commands below assume that environment provides an executable named `python`.

~~~bash
python examples.py --core
python examples.py --torch
python examples.py --map
~~~

The following results were verified while preparing this article in a CPU environment with NumPy, PyTorch `2.15.0+cpu`, and pycocotools `2.0.11`. The AP values below use IoU `0.50`. These versions record the verification environment; they are not instructions to replace the reader's environment.

~~~text
Box boundaries: empty mask, single pixel, and rectangle verified
Tensor structure: object axis preserved for N=0, 1, 3
Saving and restoration: small-model outputs match before and after restoration
Duplicate after all TPs: AP = 1.000000
Duplicate between two TPs: AP = 0.834983
Mean of batch AP values: 0.750000
Whole-dataset AP: 0.666667
~~~

The small model used for save-and-restore verification is `nn.Linear(3, 2)`, which maps three input features to two outputs. It checks the state-dictionary principle, not the football Mask R-CNN's performance. TorchMetrics was not installed in this verification environment, so the optional comparison was not performed. The AP values were verified with the official COCO evaluator.

## References

This article was reconstructed from the supplied football instance segmentation study record. Library input and output formats and evaluation rules were checked against the official documentation and implementations below. The current documentation may differ from the reader's installed version; if behavior differs during execution, also inspect the function definitions in the installed version.

[^detection]: [PyTorch — TorchVision Object Detection Finetuning Tutorial](https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html). Detection Dataset inputs, background labels, and training and inference usage.
[^coco-mask]: [COCO API — annToMask in coco.py](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/coco.py). Implementation for decoding annotated regions into pixel masks.
[^maskrcnn]: [Torchvision — Mask R-CNN](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn.html). Model inputs, training losses, and inference outputs.
[^roi-heads]: [Torchvision — roi_heads.py](https://github.com/pytorch/vision/blob/main/torchvision/models/detection/roi_heads.py). Implementation of class-specific mask selection and inference postprocessing.
[^inference]: [PyTorch — inference_mode](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html). Gradient-tracking control and its distinction from evaluation mode.
[^coco-eval]: [COCO API — cocoeval.py](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py). Per-image matching, whole-dataset accumulation, and COCO AP calculation.
[^torchmetrics]: [TorchMetrics — MeanAveragePrecision](https://lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision). Mask-evaluation inputs, main outputs, and default evaluation conditions.
[^metric-state]: [TorchMetrics — Structure Overview](https://lightning.ai/docs/torchmetrics/stable/user-guide/overview). `update`, `compute`, `reset`, and internal state.
[^checkpoint]: [PyTorch — Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html). Saving and restoring state dictionaries and checkpoints.
[^torch-load]: [PyTorch — torch.load](https://docs.pytorch.org/docs/stable/generated/torch.load.html). The meaning of `map_location` and `weights_only`.
[^pillow]: [Pillow — Image.thumbnail](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.thumbnail), [ImageOps.exif_transpose](https://pillow.readthedocs.io/en/stable/reference/ImageOps.html#PIL.ImageOps.exif_transpose). Aspect-ratio-preserving reduction and applying stored orientation.

