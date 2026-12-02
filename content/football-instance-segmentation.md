+++
title = "축구 인스턴스 세그멘테이션: 데이터 구조부터 mAP 평가와 모델 복원까지"
description = "Mask R-CNN으로 축구 선수와 공을 개별 객체로 다룬다. COCO 정답 구조, 가변 길이 배치, 중복 검출과 mAP, 체크포인트 복원, 새 사진 추론을 하나의 흐름으로 연결한다."
date = 2026-12-02
slug = "football-instance-segmentation"

[extra]
toc = true
styles = ["football-instance-segmentation/article.css"]
+++

축구 사진에서 선수 영역을 칠하는 것과 선수 한 명씩을 구분하는 것은 다르다. 같은 팀 선수 세 명이 있다면 세 선수의 클래스는 같아도 객체는 세 개다. 모델이 한 선수를 두 번 찾아내거나 선수 한 명을 놓쳤다면, 각각의 마스크가 그럴듯해 보이는 것만으로는 결과가 맞다고 할 수 없다.

이번 글에서는 Mask R-CNN을 사용한 축구 인스턴스 세그멘테이션을 다룬다. 사진과 정답을 연결하는 방법부터 배치를 만들고 학습하는 과정, 예측을 평가하는 방법, 저장한 모델을 다시 사용하는 과정까지 이어서 살펴본다. 핵심은 함수 이름을 외우는 데 있지 않다. **지금 다루는 자료가 무엇을 나타내며, 다음 단계로 넘어가면서 어떤 대응 관계를 유지해야 하는지**를 확인하는 데 있다.

배열의 축과 마스크 표현이 낯설다면 [이미지 세그먼테이션 기초](/image-segmentation-mask-basics/)를 먼저 참고하면 된다. 이 글의 짧은 코드들은 각 단계의 핵심을 설명한다. 별도로 제공하는 [검증용 예제 코드](/football-instance-segmentation/examples.py)는 합성 데이터로 배열 변환과 평가 원리를 확인하는 파일이다. 축구 모델 전체를 학습하는 노트북이나 실제 학습 성능 보고서는 아니다.

## 01. 무엇을 입력받아 무엇을 만들어야 하는가

**시맨틱 세그멘테이션(Semantic Segmentation)**은 픽셀의 종류를 구분한다. **인스턴스 세그멘테이션(Instance Segmentation)**은 종류와 함께 개별 객체도 구분한다. 같은 팀 선수 세 명의 라벨이 모두 `1`이어도, 서로 다른 마스크 세 장이 있다면 객체는 세 개다.

이번 실습에서 구분하는 대상은 `Team A`, `Team B`, `Goalkeeper A`, `Goalkeeper B`, `Referee`, `Ball`이다. 모델은 사진을 입력받아 객체마다 클래스 번호, 사각형 박스, 마스크, 신뢰도 점수를 반환한다. 마스크는 이미지의 각 픽셀이 해당 객체에 속하는지를 나타내는 자료다.

전체 과정에서 먼저 구분할 것은 학습·평가·추론이다.

<div class="football-table">

| 작업 | 필요한 자료 | 하는 일 | 얻는 결과 |
| --- | --- | --- | --- |
| 학습 | 이미지와 정답 | 틀린 정도를 계산하고 모델의 가중치를 갱신한다 | 갱신된 모델과 손실 기록 |
| 평가 | 이미지와 정답 | 예측과 정답을 비교한다 | mAP 같은 성능 지표 |
| 추론 | 이미지 | 현재 모델로 예측한다 | 객체별 박스·라벨·마스크·점수 |

</div>

평가할 때도 먼저 추론한다. 다만 추론만 했다고 성능까지 평가한 것은 아니다. 새로운 사진에 정답 마스크가 없다면 예측을 표시할 수는 있어도 그 사진의 mAP는 계산할 수 없다.

<figure class="football-figure">
  <img src="/football-instance-segmentation/pipeline-ko.svg" alt="원본 데이터에서 이미지와 정답을 만들고 학습과 검증을 거쳐 모델을 저장한 뒤 새 이미지 추론으로 이어지는 과정" loading="lazy" />
  <figcaption>학습이 끝난 뒤에는 저장한 상태를 복원해 모델을 사용한다. 새 사진을 한 장 예측할 때마다 다시 학습하는 것은 아니다.</figcaption>
</figure>

## 02. 원본 데이터는 저장 순서가 아니라 ID로 연결한다

실습 자료의 데이터셋은 `sadhliroomyprime/football-semantic-segmentation`이며, 정답 파일 이름은 `COCO_Football Pixel.json`이다. 이름만 보고 데이터 구조를 단정하지 말고 실제 필드를 확인해야 한다. 이 실습에서는 객체별 정답을 이용해 인스턴스 마스크를 구성한다.

JSON을 읽은 전체 자료를 `raw_data`라는 Python 딕셔너리로 생각해 보자. 딕셔너리는 이름인 **키(key)**와 그 키에 대응하는 값을 저장한다. 전체 자료 안에는 서로 다른 역할의 목록이 들어 있다.

<div class="football-table">

| 목록 | 원소 하나의 의미 | 주요 필드 |
| --- | --- | --- |
| `raw_data["images"]` | 사진 한 장의 정보 | `id`, `file_name`, `width`, `height` |
| `raw_data["annotations"]` | 객체 하나의 정답 정보 | `id`, `image_id`, `category_id`, `segmentation`, `bbox` |
| `raw_data["categories"]` | 클래스 하나의 정보 | `id`, `name` |

</div>

`images`에는 실제 RGB 픽셀 배열이 들어 있는 것이 아니다. 파일 이름과 크기 같은 사진 정보가 들어 있다. 픽셀은 나중에 이미지 파일을 열어 읽는다. `segmentation`도 저장 형식에 따라 경계점이나 압축 표현일 수 있으므로, 필드를 조회한 것과 픽셀 마스크로 변환한 것을 구분해야 한다.

객체 정답의 `image_id`는 어느 사진에 속하는지 알려 준다. `category_id`는 어떤 클래스인지 알려 준다. `annotations`의 첫 번째 원소가 `images`의 첫 번째 사진에 대응한다고 가정할 근거는 없다.

반복해서 자료를 찾으려면 ID를 기준으로 조회할 딕셔너리를 만든다. `raw_data`는 이미 JSON 파일에서 읽은 전체 딕셔너리다.

~~~python
from collections import defaultdict

# 사진 ID로 해당 사진의 정보 딕셔너리를 찾는다.
images_by_id = {
    record["id"]: record
    for record in raw_data["images"]
}

# 사진 한 장에 객체 정답 여러 개가 연결될 수 있다.
annotations_by_image = defaultdict(list)
for annotation in raw_data["annotations"]:
    image_id = annotation["image_id"]
    annotations_by_image[image_id].append(annotation)
~~~

`images_by_id[image_id]`는 사진 정보 딕셔너리 하나다. `annotations_by_image[image_id]`는 그 사진에 속한 객체 정답들의 리스트다. 자료형이 둘 다 정수라는 이유로 사진 ID, 객체 ID, 클래스 ID, Dataset 인덱스를 서로 바꾸어 사용하면 안 된다.

다른 데이터셋에서도 먼저 물어볼 질문은 같다. **떨어져 저장된 두 자료를 연결하는 공통 식별자가 무엇인가?** 그 답을 찾은 뒤 조회 방법을 정한다.

## 03. 원본 클래스 ID와 모델의 클래스 번호를 구분한다

원본 데이터셋의 클래스 ID는 제작자가 정한 식별자다. 모델이 요구하는 번호와 같다는 보장은 없다. Torchvision의 Mask R-CNN에서 `0`은 배경에 해당하므로, 이 실습에서는 실제 대상 여섯 종류를 `1~6`으로 정한다.[^detection]

`selected_names`는 사용할 클래스 이름의 순서다. `class_names`는 모델 번호를 이름으로 바꿀 때 사용하는 목록이며, 맨 앞에 배경 이름을 추가한다.

~~~python
selected_names = [
    "Team A", "Team B", "Goalkeeper A",
    "Goalkeeper B", "Referee", "Ball",
]
class_names = ["background"] + selected_names
num_classes = len(class_names)  # 배경까지 포함하면 7개다.

name_to_category_id = {
    category["name"]: category["id"]
    for category in raw_data["categories"]
}

category_id_to_label = {
    name_to_category_id[name]: label
    for label, name in enumerate(selected_names, start=1)
}
~~~

`enumerate(..., start=1)`은 이름 옆에 붙여 주는 번호를 1부터 만들 뿐, 원래 리스트의 인덱스 규칙을 바꾸지는 않는다. 변환표를 만든 뒤 객체 정답의 원본 `category_id`로 모델 번호를 조회한다.

~~~python
if annotation["category_id"] in category_id_to_label:
    label = category_id_to_label[annotation["category_id"]]
~~~

배경을 `0`으로 둔다고 배경 전체를 객체 하나로 만들어 정답 목록에 추가하는 것은 아니다. 이번 정답 목록에는 실제 대상 객체들이 들어간다. 여러 객체를 하나의 집단으로 표시한 `iscrowd` 정답은 이번 전처리에서 제외한다. 집단 정답을 유지하는 작업에서는 그에 맞는 학습·평가 규칙을 따로 확인해야 한다.

번호를 바꾸는 것 자체가 문제는 아니다. **같은 객체의 의미가 변환 전후에 유지되며, 예측·정답·표시 이름이 모두 같은 규칙을 사용하는지**가 중요하다.

## 04. 이미지와 마스크를 함께 바꾸어야 하는 이유

이미지는 색을 저장하고, 정답 마스크는 객체 소속을 저장한다. 높이와 너비가 같아도 한쪽만 뒤집거나 다른 비율로 줄이면 같은 픽셀 위치가 더 이상 같은 대상을 가리키지 않는다.

COCO 자료를 읽는 `pycocotools`의 `COCO` 객체를 `coco`, 객체 하나의 정답 딕셔너리를 `annotation`이라고 하자. `coco.annToMask(annotation)`은 저장된 영역 표현을 높이 `H`, 너비 `W`인 픽셀 배열로 해독한다. 반환되는 `(H, W)` 배열에서 `0`은 객체 바깥, `1`은 객체에 속한 픽셀이다.[^coco-mask]

크기를 바꿀 때는 이미지와 마스크에 같은 목표 크기를 적용한다. 다만 값을 계산하는 방법은 다르다. RGB 이미지는 주변 색을 섞는 양선형 보간(Bilinear Interpolation)을 사용할 수 있다. 정답 마스크는 소속 번호 사이의 중간값을 만들지 않도록 최근접 이웃 보간(Nearest-neighbor Interpolation)을 사용한다.

<div class="football-table">

| 대상 | 순서 또는 shape | 값의 의미 |
| --- | --- | --- |
| Pillow의 `resize` 입력 | `(width, height)` | 바꿀 너비와 높이 |
| NumPy RGB 이미지 | `(H, W, 3)` | 픽셀마다 RGB 세 값 |
| 객체 하나의 정답 마스크 | `(H, W)` | 픽셀별 객체 소속 |
| 모델에 줄 이미지 Tensor | `(3, H, W)` | RGB 채널이 먼저 오는 실수 배열 |

</div>

**텐서(Tensor)**는 PyTorch에서 다루는 다차원 배열이다. `image_array`가 `uint8`, `(H, W, 3)`인 RGB 배열이라면 모델 입력은 다음 순서로 만든다.

~~~python
import torch

image = torch.from_numpy(image_array)
image = image.permute(2, 0, 1).float() / 255.0
~~~

`permute(2, 0, 1)`은 기존 2번 축인 RGB를 앞으로 옮긴다. `float()`는 값을 실수 자료형으로 바꾼다. `/ 255.0`은 색상 값의 범위를 `0~255`에서 `0~1`로 바꾼다. 축 순서, 자료형, 값의 범위는 각각 다른 변경이다.

작은 공은 이미지를 줄이는 과정에서 마스크가 사라질 수 있다. 그런 객체는 남은 픽셀이 있는지 확인한 뒤 처리해야 한다. 이번 실습에서는 빈 마스크 객체를 제외한다. 이 선택이 작은 객체를 얼마나 제외하는지도 함께 기록해야 전처리 결과를 해석할 수 있다.

## 05. 마지막 픽셀 인덱스와 박스의 종료 경계는 다르다

박스는 객체를 감싸는 사각형의 경계다. 여기서는 `[x1, y1, x2, y2]`로 저장하고, 오른쪽·아래쪽 좌표는 마지막 픽셀의 바깥 경계로 정한다.

먼저 `mask`에서 값이 0이 아닌 픽셀들의 행과 열 인덱스를 찾는다. `np.nonzero(mask)`가 반환하는 `ys[i]`와 `xs[i]`는 같은 픽셀의 위치다. 마스크가 비어 있다면 박스를 만들지 않는다.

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

`+1`은 단순히 인덱스가 0부터 시작하기 때문에 붙이는 값이 아니다. 픽셀 하나를 너비 1인 영역으로 보면, 마지막 픽셀의 인덱스는 그 영역의 시작 위치다. 그 픽셀까지 포함하는 사각형의 종료 경계는 한 칸 바깥에 있다.

예를 들어 객체가 열 `2, 3, 4, 5`를 차지하면 왼쪽 경계는 `2`, 오른쪽 경계는 `6`이다. 박스 너비는 `6 - 2 = 4`로 실제 차지한 열 수와 일치한다. 이는 **이번 코드가 채택한 픽셀 경계 규칙**이다. 다른 함수가 반환한 박스나 모델의 예측 좌표에 무조건 `+1`을 더하면 안 된다.

계산하기 전에 숫자의 정체부터 정하면 혼동이 줄어든다. 지금 값이 픽셀을 찾는 **인덱스**인지, 영역의 **경계 좌표**인지, 두 경계 사이의 **길이**인지부터 구분한다.

## 06. 객체마다 나누어 저장한 정보의 순서를 지킨다

한 객체에는 마스크, 박스, 라벨이 함께 있다. 모델에 전달하려고 필드별로 나누더라도 같은 객체의 정보라는 관계는 유지해야 한다.

~~~python
masks, boxes, labels = [], [], []

for mask, box, label in valid_objects:
    # 같은 객체의 정보를 같은 반복에서 함께 추가한다.
    masks.append(mask)
    boxes.append(box)
    labels.append(label)
~~~

`valid_objects`는 전처리를 통과한 `(마스크, 박스, 라벨)` 묶음들의 리스트다. 이 코드를 실행하면 `masks[i]`, `boxes[i]`, `labels[i]`가 같은 객체를 설명한다. 길이가 같다는 것만으로 대응이 보장되지는 않는다. 각 목록을 따로 정렬하면 길이는 그대로여도 객체 순서가 어긋날 수 있다.

사진 한 장의 정답을 `target`이라고 하자. `N_truth`는 그 사진의 실제 정답 객체 수다. `H`, `W`는 전처리한 이미지의 높이와 너비다.

<div class="football-table">

| `target`의 필드 | shape | 자료형 | 의미 |
| --- | --- | --- | --- |
| `boxes` | `(N_truth, 4)` | `float32` | 객체별 경계 좌표 |
| `labels` | `(N_truth,)` | `int64` | 객체별 모델 클래스 번호 |
| `masks` | `(N_truth, H, W)` | `uint8` | 객체별 정답 마스크 |
| `image_id` | 구현에서 정한 식별용 Tensor | 정수 | 원본 사진 식별자 |
| `area` | `(N_truth,)` | 실수 | 이 실습에서는 객체 마스크의 픽셀 수 |
| `iscrowd` | `(N_truth,)` | 정수 | 집단 정답 여부 |

</div>

학습에 직접 필요한 핵심 필드는 `boxes`, `labels`, `masks`다. 나머지는 식별과 평가에 사용하는 정보다. 정답에는 모델의 추측 점수인 `scores`가 없다.[^detection]

객체가 없는 사진도 구조를 유지해야 한다. 마스크는 `(0, H, W)`, 박스는 `(0, 4)`, 라벨은 `(0,)`이다. 빈 리스트에 `np.stack()`을 호출할 수 없으므로 그 경우를 나누어 처리한다.

~~~python
if masks:
    masks_array = np.stack(masks)  # 객체를 구분하는 새 축을 만든다.
else:
    masks_array = np.zeros((0, H, W), dtype=np.uint8)

boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
labels_tensor = torch.as_tensor(labels, dtype=torch.int64)
masks_tensor = torch.from_numpy(masks_array)
~~~

<figure class="football-figure">
  <img src="/football-instance-segmentation/correspondence-ko.svg" alt="한 예측 안의 박스와 라벨과 마스크는 같은 객체 인덱스로 연결되지만 예측과 정답의 객체 인덱스는 직접 연결되지 않는 구조" loading="lazy" />
  <figcaption>한 자료 안에서 이미 보장된 대응과, 서로 다른 자료 사이에서 새로 찾아야 하는 대응은 다르다.</figcaption>
</figure>

## 07. 배치를 Tensor 하나로 쌓지 않는 이유

**Dataset**은 인덱스를 받아 샘플 한 개를 반환하는 객체다. 여기서는 `(image, target)`을 반환한다. Dataset의 `index`로 사용할 이미지 ID를 찾고, 그 ID로 이미지 파일과 객체 정답을 조회한다. `index`와 원본 `image_id`는 별개다.

**DataLoader**는 Dataset에서 여러 샘플을 모아 배치를 만든다. `batch_size=2`일 때 묶기 함수가 받는 `batch`는 정수 `2`가 아니라 다음 자료다.

~~~python
batch = [
    (image0, target0),
    (image1, target1),
]
~~~

사진마다 객체 수가 달라서 모든 정답을 하나의 고정 크기 Tensor로 쌓기 어렵다. Torchvision 검출 모델은 사진별 Tensor와 정답 딕셔너리의 리스트를 받는다. 따라서 배치를 묶는 함수인 `collate_fn`에서 이미지끼리, 정답끼리 모은다.[^detection]

~~~python
def collate_fn(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)
~~~

`*batch`는 샘플 튜플들을 `zip`의 개별 인자로 펼친다. 그러면 `zip`이 각 튜플의 같은 위치에 있던 값을 묶는다. 첫 번째 위치의 이미지들이 한 묶음, 두 번째 위치의 정답들이 다른 묶음이 된다. 내부 이미지나 정답 값은 바꾸지 않는다.

배치가 사라진 것은 아니다. 이미지 수를 Tensor의 첫 축에 저장하는 대신 리스트의 인덱스로 구분한다. `images[i]`와 `targets[i]`는 같은 사진이고, `targets[i]["masks"][j]`는 그 사진의 `j`번째 객체 마스크다. 같은 코드를 모든 모델에 적용하는 것이 아니라, **샘플의 구조와 모델이 요구하는 배치 구조가 다를 때 그 사이를 연결한다.**

## 08. Mask R-CNN은 왜 박스와 마스크를 함께 만드는가

Mask R-CNN은 이미지에서 시각적 특징을 뽑은 뒤, 객체가 있을 만한 후보 영역을 찾는다. 후보를 바탕으로 클래스와 박스 위치를 판단하고, 각 객체 영역의 특징으로 마스크를 예측한다. 신경망 안의 계산 단위인 뉴런은 입력 특징과 가중치로 다음 값을 만들고, 이런 계산이 여러 층을 거쳐 최종 출력으로 이어진다.

이때 학습으로 바뀌는 값이 가중치다. 정답과 예측이 얼마나 다른지를 나타내는 **손실(loss)**에서 출발해 가중치를 어느 방향으로 바꿀지 계산한다. 박스 위치와 마스크 영역은 같은 목적을 위해 연결되어 있지만 각각 학습할 대상이다.

Torchvision Mask R-CNN을 학습 모드로 호출하면 이미지와 정답을 함께 받고, 다음 손실들을 딕셔너리로 반환한다. 내부에서 예측을 하지 않는다는 뜻이 아니라 최종 반환값이 손실 딕셔너리라는 뜻이다.[^maskrcnn]

<div class="football-table">

| 손실 키 | 학습시키는 판단 |
| --- | --- |
| `loss_classifier` | 객체의 클래스 |
| `loss_box_reg` | 최종 박스 위치 |
| `loss_mask` | 객체의 픽셀 영역 |
| `loss_objectness` | 후보 영역에 객체가 있는지 |
| `loss_rpn_box_reg` | 후보 박스 위치 |

</div>

각 값은 숫자 하나를 담은 스칼라 Tensor이며 `shape`는 `()`다. 여러 손실을 더해 가중치를 갱신할 하나의 목표를 만든다.

~~~python
model.train()
loss_dict = model(images_on_device, targets_on_device)
loss = sum(loss_dict.values())
~~~

`images_on_device`와 `targets_on_device`는 모델과 같은 계산 장치로 옮긴 배치다. 딕셔너리를 그대로 반복하면 키가 나오므로 값만 더할 때는 `.values()`를 쓴다. 키와 값이 모두 필요하면 `.items()`를 쓴다.

합한 계수가 모두 1이어도 각 손실이 가중치에 미치는 영향이 같다는 뜻은 아니다. 손실의 크기와 가중치 변화에 대한 민감도가 다르기 때문이다. 또한 마스크 성능만 평가하더라도, 모델 내부에서 마스크를 만들기 위해 박스를 계산한 과정까지 불필요해지는 것은 아니다.

## 09. 한 배치의 학습은 네 가지 동작을 구분해서 읽는다

**기울기(gradient)**는 손실을 줄이려면 각 가중치를 어느 방향으로 바꿔야 하는지 계산하는 데 쓰는 값이다. **옵티마이저(optimizer)**는 기울기를 이용해 실제 파라미터를 갱신한다. 파라미터는 가중치와 편향처럼 모델 계산에 사용되는 학습 대상 값이다.

기본적인 배치 학습에서는 이전 기울기를 비우고, 현재 손실을 계산하고, 기울기를 구하고, 파라미터를 갱신한다. 그 뒤 기록할 값만 Python 숫자로 바꾼다. 아래 함수의 `device`는 CPU나 CUDA 등 계산할 장치이며, `model`은 이미 해당 장치에 있어야 한다.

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
        raise RuntimeError("손실이 유한한 스칼라 Tensor인지 확인하세요.")

    loss.backward()
    optimizer.step()

    return float(loss.detach()), {
        name: float(value.detach())
        for name, value in loss_dict.items()
    }
~~~

여기서는 `target`의 모든 값이 Tensor라는 앞 절의 입력 구조를 사용한다. 문자열 같은 별도 메타데이터를 추가했다면 장치 이동 코드를 그 구조에 맞게 바꿔야 한다.

`model.train()`은 동작 모드를 바꾼다. `backward()`는 기울기를 계산한다. `optimizer.step()`이 파라미터를 갱신한다. 학습 모드로 전환하거나 손실을 계산한 것만으로 옵티마이저의 갱신이 실행되지는 않는다. 일부 계층이 학습 중 내부 통계를 갱신하는 동작은 별도로 구분한다.

손실을 합친 직후 `loss.item()`을 반환하면 이후 그 Python 숫자에 `backward()`를 호출할 수 없다. 미분 계산에 쓸 값은 Tensor로 유지하고, 출력·기록할 때만 `detach()`로 계산 연결을 분리한 뒤 숫자로 바꾼다. 위 함수의 반환값은 전체 손실 숫자와 개별 손실 딕셔너리를 담은 튜플 하나다.

## 10. 평가 모드에서는 사진별 예측 목록을 받는다

`model.eval()`은 모델을 평가 모드로 바꾼다. `torch.inference_mode()`는 미분 추적을 하지 않도록 한다. 역할이 다르므로 추론에서는 둘을 함께 사용한다. `eval()`만 호출했다고 미분 추적까지 꺼지지는 않는다.[^inference]

~~~python
model.eval()
with torch.inference_mode():
    predictions = model([image.to(device) for image in images])

prediction = predictions[0]  # 첫 번째 사진의 예측 딕셔너리
~~~

`predictions`는 배치 전체의 리스트이고, `prediction`은 그중 사진 한 장의 딕셔너리다. `N_pred`는 그 사진에서 모델이 반환한 예측 객체 수다.

<div class="football-table">

| 예측 필드 | shape | 저장하는 값 |
| --- | --- | --- |
| `boxes` | `(N_pred, 4)` | 객체별 실수 박스 좌표 |
| `labels` | `(N_pred,)` | 객체별 정수 클래스 번호 |
| `scores` | `(N_pred,)` | 객체 검출에 부여한 실수 신뢰도 |
| `masks` | `(N_pred, 1, H, W)` | 객체별 픽셀 소속을 나타내는 실수값 |

</div>

한 예측 딕셔너리 안에서는 `boxes[i]`, `labels[i]`, `scores[i]`, `masks[i]`가 같은 객체를 설명한다. 그러나 `prediction["masks"][i]`와 `target["masks"][i]`가 같은 선수를 가리킨다는 보장은 없다. 모델이 반환한 순서와 정답을 저장한 순서는 독립적이다. 놓친 객체나 추가 검출 때문에 `N_pred`와 `N_truth`가 다른 것도 정상적으로 발생한다.

예측 마스크의 두 번째 축이 `1`인 이유도 여기서 이해할 수 있다. 모델 내부에서는 클래스별 마스크를 계산하지만, 최종 반환에는 예측한 클래스에 해당하는 마스크 한 장씩을 선택한다. 클래스 번호는 이미 `labels`에 따로 있다.[^roi-heads]

따라서 시맨틱 세그멘테이션의 클래스별 점수처럼 `argmax()`로 클래스를 다시 고르지 않는다. 지금 마스크에서 필요한 것은 **각 픽셀을 해당 객체 영역에 포함할지 판단하는 것**이다.

## 11. 같은 0.5라도 판단하는 대상은 세 가지다

**임계값(threshold)**은 어떤 값을 남기거나 분류할 때 쓰는 기준값이다. 객체 신뢰도, 마스크 픽셀값, IoU가 모두 `0~1` 범위에 있다고 같은 의미는 아니다.

<div class="football-table">

| 기준 | 적용하는 대상 | 판단하는 질문 |
| --- | --- | --- |
| 객체 신뢰도 기준 | `scores[i]` 하나 | 이 예측 객체를 표시할 것인가? |
| 마스크 픽셀 기준 | `masks[i]`의 각 픽셀 | 이 픽셀을 해당 객체에 포함할 것인가? |
| IoU 기준 | 예측과 정답 영역의 겹침 | 이 정도 겹치면 올바른 검출로 인정할 것인가? |

</div>

객체 신뢰도가 낮아도 일부 마스크 픽셀값은 높을 수 있다. 점수 하나는 객체 검출에 관한 값이고, 마스크에는 그 객체 영역의 픽셀별 값이 들어 있기 때문이다. 높은 점수가 실제 정답을 보장하는 것도 아니다.

<figure class="football-figure">
  <img src="/football-instance-segmentation/thresholds-ko.svg" alt="객체 선택, 마스크 픽셀 선택, 예측과 정답의 겹침 판정에 사용하는 세 기준의 차이" loading="lazy" />
  <figcaption>숫자를 보기 전에 무엇을 판단하는 기준인지 확인한다. 세 기준의 값이 모두 0.5여도 역할은 서로 다르다.</figcaption>
</figure>

먼저 마스크의 크기 1인 채널 축만 제거하고 픽셀 기준을 적용한다. `probabilities`는 `(N_pred, 1, H, W)`인 실수 Tensor다. 반환값은 `(N_pred, H, W)`인 참·거짓 Tensor다.

~~~python
def binary_masks(probabilities, threshold=0.5):
    pixels = probabilities.squeeze(1)
    return pixels >= threshold
~~~

`squeeze(1)`은 1번 축만 제거한다. 객체가 하나일 때 원래 모양은 `(1, 1, H, W)`일 수 있다. 인자를 생략한 `squeeze()`는 객체 축까지 없애서 `(H, W)`로 만들 수 있지만, `squeeze(1)`은 `(1, H, W)`를 유지한다. 크기가 1인 축도 의미가 있는 축이다.

화면에 표시할 객체를 고를 때는 객체별 선택 여부를 한 번 만들고 모든 관련 필드에 함께 적용한다.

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

`keep`은 `(N_pred,)`인 불리언 Tensor다. 비교 연산은 선택 여부를 만들고, `[keep]`이 실제 데이터를 고른다. 각 필드의 전체 shape가 같을 필요는 없다. 첫 축이 같은 객체 순서여야 한다.

## 12. IoU를 계산하기 전에 비교할 객체부터 찾는다

**IoU(Intersection over Union)**는 두 영역의 합집합 중 교집합이 차지하는 비율이다. 마스크에서는 둘 다 포함한 픽셀 수를, 둘 중 하나 이상이 포함한 픽셀 수로 나눈다. 같은 사진·같은 좌표 기준·같은 높이와 너비라는 조건이 먼저 맞아야 한다.

`actual`과 `predicted`는 같은 장치에 있는 객체 하나의 `(H, W)` 마스크이며, 이미 `0/1` 또는 불리언 값으로 이진화되어 있다고 하자. `.bool()`은 0이 아닌 값을 모두 참으로 바꾸므로, 아직 실수값인 예측 마스크에는 앞 절의 `binary_masks()`를 먼저 적용한다. 아래 코드는 빈 합집합에 `0.0`을 반환하는 규칙을 선택한 개념 확인용 함수다.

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

하지만 실제 평가에는 정답 객체도 여러 개, 예측 객체도 여러 개 있다. 예측 첫 번째와 정답 첫 번째를 바로 비교하면 서로 다른 선수를 비교할 수 있다. 먼저 **매칭(matching)**, 즉 서로 대응하는 객체를 찾는 작업이 필요하다.

일반적인 개별 객체의 COCO 평가에서는 같은 사진과 같은 클래스 안에서 예측을 신뢰도 높은 순서로 처리한다. 아직 다른 예측에 연결되지 않은 정답 중에서 IoU 조건을 만족하는 가장 적합한 정답을 찾는다. 연결되면 올바른 검출이고, 연결할 정답이 없으면 잘못된 추가 검출이다.[^coco-eval]

가장 많이 겹친 정답이 이미 사용되었다고 바로 오답으로 끝내는 것도 정확하지 않다. 다른 미매칭 정답이 조건을 만족할 수 있으므로 그것도 확인한다. 집단 정답인 `iscrowd`나 평가 제외 대상에는 별도 규칙이 있다. 여기서 설명하는 일대일 대응은 일반 개별 객체를 평가하는 경우다.

## 13. 마스크가 잘 맞는데 중복 검출은 왜 오답인가

실제 선수 한 명에 대해 모델이 예측 두 개를 반환했다고 하자. 두 마스크가 모두 그 선수와 잘 겹치더라도, 최종 출력에는 독립적인 객체 예측이 두 개 존재한다.

인스턴스 세그멘테이션은 영역뿐 아니라 객체의 구분도 평가한다. 한 선수를 찾은 예측 하나를 인정한 뒤 다른 예측까지 같은 선수로 인정하면, 실제 한 명을 두 명 찾았다고 계산하게 된다. 그래서 일반 개별 객체의 정답 하나는 한 예측에만 대응한다. 남은 예측이 다른 정답과도 연결되지 못하면 중복 검출이다.

<div class="football-table">

| 용어 | 의미 | 선수 한 명을 두 번 검출한 경우 |
| --- | --- | --- |
| TP(True Positive) | 올바르게 찾은 객체 | 먼저 정답과 연결된 예측 1개 |
| FP(False Positive) | 잘못된 추가 검출 | 연결할 다른 정답이 없는 중복 예측 1개 |
| FN(False Negative) | 찾지 못한 정답 객체 | 이 예시에서는 0개 |

</div>

<figure class="football-figure">
  <img src="/football-instance-segmentation/duplicates-ko.svg" alt="실제 선수 한 명에 대한 두 예측 중 하나만 TP로 연결되고 남은 중복 예측은 FP가 되는 개념도" loading="lazy" />
  <figcaption>실험 결과가 아닌 설명용 그림이다. 평가기가 객체를 추가한 것이 아니라, 모델 출력에 존재하는 중복을 측정한다.</figcaption>
</figure>

이 관계는 객체 검출 밖에서도 반복된다. 파일 목록이나 검색 결과를 만들 때 각 항목이 개별적으로 옳더라도, 전체에는 중복이나 누락이 있을 수 있다. **항목 하나의 정확성과 전체 결과의 정확성을 따로 확인해야 한다.**

다만 FP 하나가 생길 때마다 AP가 반드시 내려가는 것은 아니다. AP는 신뢰도 순위까지 반영하므로, 같은 FP도 어느 위치에 있는지에 따라 최종 점수에 미치는 영향이 다르다.

## 14. 신뢰도로 정렬하는 이유와 AP의 의미

**정밀도(Precision)**는 채택한 예측 중 올바른 검출의 비율이고, **재현율(Recall)**은 실제 정답 중 찾아낸 객체의 비율이다. TP는 같지만 분모가 다르다.

~~~text
정밀도 = TP / (TP + FP)
재현율 = TP / (TP + FN)
~~~

중복 예측까지 두 개를 채택한 앞 절의 예시는 정밀도 `1/2`, 재현율 `1/1`이다. 선수는 찾았지만 불필요한 추가 검출도 있다는 뜻이다.

높은 신뢰도부터 정렬하는 데는 두 용도가 있다. 매칭에서는 어떤 예측에 먼저 정답과 연결될 기회를 줄지 정한다. AP 계산에서는 같은 클래스의 여러 이미지 결과를 모아, 신뢰도 높은 예측부터 더 포함했을 때 정밀도와 재현율이 어떻게 변하는지 살핀다.

서로 다른 신뢰도 `0.9`, `0.7`, `0.2`가 있다면 정렬한 앞부분을 하나씩 늘리는 것은 신뢰도 기준을 낮추며 채택 범위를 넓히는 것과 연결된다. 동점이 있을 때는 하나의 기준값으로 같은 점수의 일부만 선택할 수 없으므로, 두 절차를 모든 경우에 완전히 같다고 해서는 안 된다.

같은 정렬 결과에서 채택 범위를 넓히면 새 예측이 새로운 정답을 찾을 때 재현율이 올라가고, 그렇지 않으면 유지된다. 정밀도는 새 예측의 정오에 따라 오르거나 내리거나 그대로일 수 있다.

**AP(Average Precision, 평균 정밀도)**는 한 클래스와 한 IoU 조건에서, 더 많은 정답을 찾아내는 동안 높은 정밀도를 얼마나 유지하는지 종합한다. COCO 방식은 정해진 재현율 지점들에서 보간된 정밀도를 사용한다. 신뢰도 점수의 평균, IoU의 평균, 각 단계 정밀도의 단순평균과는 다른 계산이다.[^coco-eval]

모든 정답을 오답보다 먼저 찾으면 낮은 점수의 FP가 뒤에 남아 있어도 AP가 1일 수 있다. 따라서 `1 - AP`나 `1 - mAP`를 모든 예측의 오답률로 해석하면 안 된다. 실제 사용할 표시 기준에서의 중복과 누락도 함께 살펴야 한다.

정렬, 필터링, 매칭, 중복 억제도 구분해야 한다. 정렬은 순서를 정하고, 필터링은 일부를 남긴다. 매칭은 예측과 정답의 대응을 판정한다. **비최대 억제(NMS, Non-Maximum Suppression)**는 정답 없이 예측끼리의 겹침과 점수를 비교해 중복 가능성이 큰 예측을 줄이는 후처리다.

Torchvision이 반환한 결과에는 이미 내부 신뢰도 필터, NMS, 최대 검출 수 제한이 반영되어 있다.[^roi-heads] 노트북에서 `predict_raw()`라고 불렀더라도 보통은 별도의 표시용 필터를 적용하기 전이라는 뜻이다. 모델 내부의 모든 후보를 그대로 받았다고 해석하면 안 된다.

## 15. 평가기에 필요한 자료로 변환하고 전체를 누적한다

모델 출력과 평가기 입력의 형식은 다를 수 있다. 이 실습에서는 TorchMetrics의 `MeanAveragePrecision`으로 마스크 성능을 계산한다. `iou_type="segm"`은 마스크 평가이며, `"bbox"`는 박스 평가다.[^torchmetrics]

변환 함수 `metric_inputs()`는 우리가 작성하는 보조 함수다. 모델을 다시 호출하거나 매칭하지 않는다. 이미 있는 예측과 정답을 평가기가 요구하는 자료형과 shape로 바꾼다.

<div class="football-table">

| 항목 | 모델·Dataset 표현 | 이번 평가 경로의 표현 |
| --- | --- | --- |
| 예측 마스크 | 실수 `(N_pred, 1, H, W)` | 불리언 `(N_pred, H, W)` |
| 정답 마스크 | `uint8` `(N_truth, H, W)` | 불리언 `(N_truth, H, W)` |
| 클래스 번호 | 대상 클래스 `1~6` | 대상 클래스 `0~5` |
| 예측 신뢰도 | 객체별 실수 | 값과 순서를 그대로 유지 |
| 계산 장치 | 모델이 사용한 장치 | 이 구현에서는 CPU |

</div>

라벨에서 `1`을 빼는 것은 이번 번호 체계의 변환이다. 모든 평가 코드에서 무조건 1을 빼는 규칙이 아니다. 예측과 정답 양쪽에 같은 변환을 적용하며, 이 평가 경로의 `0`은 배경이 아니라 첫 번째 대상 클래스다.

~~~python
def metric_inputs(predictions, targets):
    if len(predictions) != len(targets):
        raise ValueError("사진별 예측과 정답의 개수가 다릅니다.")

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

`preds`와 `truths`는 각각 사진별 딕셔너리의 리스트다. 마스크 평가만 하므로 여기에는 박스를 전달하지 않는다. 박스와 마스크를 모두 평가하도록 설정했다면 박스도 입력에 포함해야 한다. 화면 표시용 신뢰도 기준은 이 함수에서 사용하지 않는다.

이제 모든 배치를 같은 평가 객체에 누적한다. `metric`이 내부 상태를 보유하므로 별도의 전체 예측 리스트를 직접 만들 필요는 없다.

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
        raise ValueError("평가할 이미지가 없습니다.")
    result = metric.compute()
    metric.reset()
    return result
~~~

`total_images`는 사진 개수이고, `metric`은 평가 자료를 관리하는 객체다. 둘의 역할은 다르다. `update()`는 내부 상태를 누적하므로 `metric = metric.update(...)`처럼 반환값으로 평가 객체를 덮어쓰지 않는다.

`compute()`는 지금까지 누적한 자료로 결과를 계산한다. 자동으로 상태를 비운다고 가정하면 안 된다. 같은 객체로 별도 평가를 시작할 때는 `reset()`을 호출한다. 위 코드는 평가할 때마다 새 객체를 만들므로 이전 평가 자료가 섞이지 않는다.[^metric-state]

## 16. 배치별 mAP를 평균하면 전체 mAP가 되지 않는다

전체 평가에서는 서로 다른 배치의 예측도 같은 클래스 안에서 신뢰도 순위로 함께 고려된다. 배치마다 최종 점수 하나만 남기면, 어떤 예측이 어떤 점수로 앞에 있었는지 잃어버린다. 이미지 수로 가중평균하더라도 그 순위 정보를 되살릴 수는 없다.

다음은 실제 축구 모델 성능이 아닌 **합성 데이터 예시**다. 이미지 두 장에 같은 클래스의 정답이 각각 하나씩 있다. TP의 마스크는 정답과 정확히 같고, FP는 정답과 겹치지 않는 영역이다. 표의 값은 IoU `0.50` 조건에서 계산한 COCO AP다.

<div class="football-table">

| 평가 범위 | 신뢰도 순서 | COCO AP |
| --- | --- | --- |
| 이미지 A만 | TP `0.4`, FP `0.3` | `1.0000` |
| 이미지 B만 | FP `0.9`, TP `0.8` | `0.5000` |
| 두 점수의 단순평균 | `(1.0 + 0.5) / 2` | `0.7500` |
| 두 이미지 전체 | FP `0.9`, TP `0.8`, TP `0.4`, FP `0.3` | 약 `0.6667` |

</div>

두 이미지에 같은 영향력을 주었는데도 결과가 다르다. 여기서는 분모의 크기만 다른 것이 아니라, 자료를 합쳤을 때 신뢰도 순서에 따라 정밀도·재현율을 다시 계산하기 때문이다. 대상별 영향력이 같은지는 중요한 단서지만, 그것만으로 계산 순서를 바꿔도 같은 결과라고 결론 내릴 수는 없다.

IoU에서도 비슷한 질문이 필요하다. 전체 교집합 픽셀 수를 전체 합집합 픽셀 수로 나누는 것과, 배치별 IoU에 같은 비중을 주어 평균하는 것은 다른 계산이다. 어떤 지표인지에 따라 보존해야 하는 정보가 달라진다.

원하는 전체 지표를 먼저 정하고, 그 계산에 필요한 자료를 누적한다. mAP에서는 `update()`를 배치 반복문 안에 두고 마지막 `compute()`를 반복문 밖에 두는 이유가 여기에 있다.

**mAP(mean Average Precision)**는 클래스별 AP 등을 정해진 평가 조건에 따라 평균한 값이다. TorchMetrics의 COCO 기본 설정에서 주요 출력은 다음과 같다.[^torchmetrics]

<div class="football-table">

| 결과 키 | 해석 |
| --- | --- |
| `map_50` | IoU `0.50`에서 클래스별 AP를 평균 |
| `map_75` | IoU `0.75`에서 클래스별 AP를 평균 |
| `map` | IoU `0.50, 0.55, …, 0.95`와 평가 가능한 클래스에 걸친 평균 |
| `map_per_class` | `class_metrics=True`로 요청한 클래스별 결과 |

</div>

`map_50`의 `0.50`은 표시 신뢰도가 아니라 IoU 기준이다. `class_metrics=True`가 전체 mAP를 계산하는 필수 조건인 것도 아니다. 계산 가능한 정답이 없는 항목 등에서 반환되는 `-1`은 음수 성능이 아니라 계산 불가 표시다. 모델의 최대 검출 수, 이미지 크기, 마스크 임계값처럼 결과에 영향을 주는 설정도 함께 기록해야 비교가 가능하다.

클래스별 결과에 이름을 붙일 때는 결과의 `classes` 필드로 평가용 번호를 확인한다. 이번 변환은 모델 번호에서 1을 뺐으므로, 평가용 번호 `label`의 이름은 `class_names[int(label) + 1]`로 찾는다. 결과 배열의 위치를 곧바로 원본 클래스 ID라고 생각하면 안 된다.

## 17. 검증으로 모델을 고르고 테스트로 마지막 성능을 확인한다

학습 데이터는 가중치 갱신에 사용한다. 검증 데이터는 학습 중 성능을 살피고 저장할 모델을 선택하는 데 사용한다. 테스트 데이터는 선택된 모델의 최종 성능을 확인한다. 테스트 점수를 보며 계속 모델을 고르면 테스트 자료도 선택 과정에 사용한 자료가 된다.

검증 mAP가 이전 최고값보다 높을 때 모델을 저장하는 기본 구조는 다음과 같다. `validation_map`은 이번 검증 결과에서 읽은 Python 숫자이고, `best_map`은 지금까지의 최고 기록이다.

~~~python
if validation_map > best_map:
    best_map = validation_map
    # 이 시점의 상태와 설정을 best.pt에 함께 저장한다.
~~~

`best.pt`는 정한 검증 기준으로 선택한 상태이고, `last.pt`는 가장 최근 저장한 상태다. 이전 실행의 `best.pt`가 폴더에 남아 있을 수 있으므로 파일 존재 여부만으로 이번 실행의 최고 모델이라고 판단하지 않는다. 실습에서는 `has_best_this_run`처럼 현재 실행에서 저장했는지를 별도로 기록했다.

데이터 분할도 같은 원리로 확인한다. 학습·검증·테스트의 이미지 ID가 겹치지 않는다는 것은 같은 ID를 중복 배정하지 않았다는 뜻이다. 연속 촬영한 거의 같은 장면이 서로 다른 분할에 들어가지 않았다는 뜻까지 보장하지는 않는다.

짧은 실습에서 에폭 수와 시간 예산을 제한하는 것은 실행 부담을 줄이는 선택이다. 그 안에 충분한 성능이 학습되었다는 보장은 없다. 다음 배치를 시작하기 전에 시간을 검사하는 코드라면, 이미 시작한 계산과 검증·저장 때문에 전체 실행은 설정 시간보다 길어질 수 있다.

## 18. 모델과 체크포인트는 같은 자료가 아니다

모델 객체는 신경망 계산을 수행하고 파라미터를 보유한다. 모델은 학습 파라미터 외에도 정규화 통계 같은 **버퍼(buffer)**를 관리할 수 있다. `model.state_dict()`는 파라미터와 저장 대상 버퍼를 이름과 Tensor의 대응으로 가져온다. 모델 구조를 만드는 코드 자체가 반환되는 것은 아니다.[^checkpoint]

**체크포인트(checkpoint)**는 나중에 상태를 다시 사용하기 위해 저장하는 정보 묶음이다. 모델 상태에 설정, 클래스 이름, 학습 기록 등을 함께 담을 수 있다. 실습에서 사용한 전체 저장 구조는 다음과 같다. `...`는 실제 값의 생략이며 실행용 데이터가 아니다.

~~~python
checkpoint = {
    "model_state": {
        "roi_heads.box_predictor.cls_score.weight": ...,
        "roi_heads.box_predictor.cls_score.bias": ...,
        # 다른 파라미터와 저장 대상 버퍼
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

`model_config`는 모델 이름, 클래스 수, 입력 크기와 검출 수 제한, 정규화 관련 설정 등을 담는다. `class_names`와 `category_id_to_label`은 번호의 의미를 복원하는 데 사용한다. `split_manifest`는 데이터 분할 기록이다. `history`는 에폭별 손실과 검증 결과이고, `versions`는 사용한 라이브러리 버전이다.

`checkpoint` 전체와 `checkpoint["model_state"]`는 모두 딕셔너리일 수 있다. 그러나 키와 값의 의미가 다르다. 그 안의 `"roi_heads.box_predictor.cls_score.weight"`도 마침표를 포함한 문자열 키 하나이지, 그 문자열 자체가 여러 겹의 딕셔너리는 아니다.

<figure class="football-figure">
  <img src="/football-instance-segmentation/checkpoint-ko.svg" alt="체크포인트에서 모델 설정은 구조 생성에, model_state는 상태 적용에, 클래스 이름은 예측 해석에 쓰이는 구조" loading="lazy" />
  <figcaption>같은 자료형이라는 사실만으로 서로 바꾸어 전달할 수는 없다. 받는 함수가 요구하는 내부 구조까지 맞아야 한다.</figcaption>
</figure>

## 19. 저장은 정보를 묶어 기록하고, 복원은 구조에 상태를 적용한다

저장할 때는 모델에서 상태를 가져오고 설정·기록과 묶은 다음 파일에 쓴다. 아래는 전체 체크포인트 중 핵심 정보만 담은 예시다. `model_config`와 `class_names`는 학습 때 사용한 설정과 이름 목록이다.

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

`detach()`는 미분 추적에서 분리하고, `cpu()`는 CPU 쪽 Tensor로 옮기며, `clone()`은 독립적인 복사본을 만든다. `state_dict()`만 호출했다고 모든 Tensor의 독립 복사본이 만들어졌다고 가정하면 안 된다. 특히 최고 상태를 메모리에 잡아 둔 채 추가 학습한다면 참조와 복사를 구분해야 한다.

`torch.save()`는 딕셔너리 구조와 Tensor 데이터를 나중에 다시 읽을 수 있는 파일로 기록한다. 이런 과정을 직렬화(Serialization)라고 한다. 텍스트 편집기로 열었을 때 딕셔너리 코드가 그대로 보인다는 뜻은 아니다. 이미 저장된 파일은 모델을 추가 학습한다고 자동으로 갱신되지 않는다.

원래 실습의 `atomic_torch_save()`는 임시 파일에 기록한 뒤 목적 파일로 교체하는 보조 함수다. 이를 쓸 때도 핵심은 `torch.save(저장할 객체, 경로)`이며, 중간 저장 파일과 최종 파일을 관리하는 부분이 추가된 것이다.

복원은 반대 방향이지만 단순히 파일만 읽고 끝나지 않는다. 파일을 읽고, 저장 당시와 호환되는 모델 구조를 만들고, 그 모델에 상태를 적용해야 한다.

아래 `restore_checkpoint()`는 모델 생성 함수를 `build_model`이라는 인자로 받는다. 여기에 **학습할 때 사용한 모델 생성 함수**를 전달한다. 그 함수는 설정 딕셔너리를 읽고 같은 모델 종류·클래스 수·정규화 계층·크기 설정을 구성하며, `pretrained=False`일 때 새 사전학습 가중치를 내려받지 않도록 작성되어 있어야 한다. 원본 실습에서는 이 역할을 `make_model()`이 맡았다.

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

여기서 세 반환값의 정체를 구분한다. `restored_model`은 상태가 적용된 모델, `checkpoint`는 읽은 전체 저장 자료, `restore_result`는 누락 키와 예상 밖 키에 대한 검사 결과다. `load_state_dict()`가 새 모델 자체를 반환하는 것은 아니다.

`load_state_dict(checkpoint)`처럼 전체 묶음을 넘기면 `epoch`, `history`, `model_config` 같은 키가 모델 파라미터 이름과 맞지 않는다. 이번 파일에서는 반드시 `checkpoint["model_state"]`를 꺼내 전달한다. 반대로 상태 딕셔너리만 저장한 파일이라면 `torch.load()`의 반환값 자체가 적용할 상태다. 저장할 때 넣은 구조를 보고 복원 방법을 정한다.

`weights_only=True`도 `model_state` 키만 골라 읽는 옵션은 아니다. 지원되는 Tensor, 기본 자료형, 딕셔너리 등의 전체 구조를 제한된 로딩 방식으로 읽는 설정이다.[^torch-load]

기본적인 `strict=True` 검사는 키와 Tensor 크기의 호환성을 확인한다. 클래스 이름의 의미나 정규화 계층의 모든 동작 설정까지 대신 검증하지는 않는다. 클래스 순서가 바뀌면 숫자 모양이 같아도 예측 해석이 틀린다. 구조 생성 코드와 클래스 대응표도 상태만큼 중요하다.

## 20. 파일 확장자와 변수 이름만으로 역할을 판단하지 않는다

실습 폴더에는 모델, 기록, 평가 결과, 그림이 함께 저장된다. 무엇을 저장했는지에 따라 필요한 입력과 사용법이 달라진다.

<div class="football-table">

| 파일 | 저장한 내용 | 모델 복원에 쓰는가? |
| --- | --- | --- |
| `best.pt` | 최고 검증 시점의 모델 상태와 관련 정보 | 선택한 모델이면 사용 |
| `last.pt` | 마지막 저장 시점의 모델 상태와 관련 정보 | 선택한 모델이면 사용 |
| `history.json` | 에폭별 손실·검증·시간 기록 | 이 실습의 상태 복원에는 불필요 |
| `test_metrics.json` | 테스트 평가 결과와 설정 | 성능을 확인하는 보고서 |
| `test_prediction.png` | 예측을 표시한 그림 | 시각적 확인용 |
| `my_football_prediction.pt` | 외부 사진의 예측 데이터 | 모델 가중치 파일이 아님 |

</div>

`.pt`는 `torch.save()`로 기록한 파일에 흔히 쓰는 이름이다. 확장자가 같아도 안에 모델 상태가 들어 있을 수도, 예측 마스크가 들어 있을 수도 있다. `torch.save()`에 어떤 객체를 전달했는지를 확인해야 한다.

일반 JSON에는 Tensor를 그대로 저장할 수 없으므로, 보고서에 넣을 값은 `float`, `int`, 리스트 등으로 변환한다. 모델과 기록을 묶어 보관하면서 기록만 편하게 읽으려고 `.pt` 안의 `history`를 `history.json`으로도 저장할 수 있다.

모델을 복원하는 것과 학습을 정확히 이어가는 것도 다르다. 이번 원본 체크포인트에는 옵티마이저 상태가 포함되지 않았다. 저장한 모델에 새 옵티마이저를 연결해 추가 학습할 수는 있지만, 이전 모멘텀처럼 옵티마이저가 누적한 값까지 이어지는 것은 아니다. 정확한 학습 재개가 목적이라면 옵티마이저와 필요한 진행 상태도 함께 저장·복원해야 한다.[^checkpoint]

옵티마이저는 `model`이라는 변수 이름을 추적하지 않는다. 생성할 때 전달한 실제 파라미터들을 참조한다. 새 모델을 만들어 `model` 변수에 대입했더라도 기존 옵티마이저가 자동으로 그 모델을 갱신하지는 않는다. 추론과 평가에는 옵티마이저가 필요하지 않다.

## 21. 화면에 objects=0이 보이면 어느 단계에서 0이 되었는지 확인한다

정답 그림과 예측 그림은 같은 사진 위에 서로 다른 정보를 올린 것이다. 정답 그림에는 데이터셋의 정답을, 예측 그림에는 모델 출력 중 표시 조건을 통과한 결과를 그린다.

`objects=0`이라는 문구는 현재 시각화에 전달한 객체가 없다는 뜻이다. 그 한 줄로 모델이 처음부터 아무것도 반환하지 않았는지, 표시 기준이 너무 높았는지, 복원에 문제가 있었는지는 구분할 수 없다.

먼저 표시 전후를 비교한다. `test_prediction`은 모델이 반환한 한 사진의 예측, `test_selected`는 표시용 필터를 적용한 결과라고 하자.

~~~python
print("필터 전:", len(test_prediction["labels"]))
print("필터 후:", len(test_selected["labels"]))
print("신뢰도:", test_prediction["scores"].detach().cpu())
~~~

필터 전에는 객체가 있는데 필터 후 0개라면 반환된 예측들이 표시 신뢰도 기준을 통과하지 못한 것이다. 필터 전부터 0개라면 표시 기준만 낮춰도 새 예측이 생기지 않는다. 이때는 모델이 반환하기 전의 조건과 학습·복원 상태를 조사한다.

기존 예측이 있다면 표시 기준을 바꾸는 데 재학습은 필요 없다.

~~~python
test_selected = select_predictions(
    test_prediction,
    score_threshold=0.1,
    mask_threshold=0.5,
)
# 이후 test_selected로 그림을 다시 그린다.
~~~

이것은 보이는 예측의 범위를 넓히는 작업이다. 모델의 가중치가 개선된 것은 아니다. 앞서 만든 평가 함수에는 이 표시용 신뢰도 필터가 없으므로, 표시 기준만 바꿔도 같은 평가 자료의 mAP는 변하지 않는다. 평가 입력에 필터를 적용하는 다른 구현에서는 점수가 달라질 수 있다.

## 22. 노트북에서는 바뀐 값을 사용하는 단계부터 다시 실행한다

Jupyter의 **커널(kernel)**은 변수와 함수, 모델이 실제로 존재하는 실행 환경이다. 화면에 남은 출력은 과거 결과일 수 있다. 이전 그림이 보인다고 현재 커널에 그 그림을 만든 변수가 남아 있다는 보장은 없다.

다시 실행할 범위는 셀의 위치보다 자료의 의존 관계로 정한다. 위쪽 설정 셀에 있는 값을 바꾸었다고 그 아래 전체를 다시 실행해야 하는 것은 아니다.

<div class="football-table">

| 바꾼 것 | 다시 필요한 작업 |
| --- | --- |
| 표시할 객체의 신뢰도 기준 | 저장된 예측 재필터링과 시각화 |
| 마스크 픽셀 기준 | 마스크 이진화와 관련 표시·평가 |
| 외부 이미지 경로 | 이미지 읽기부터 추론·표시 |
| 모델 가중치 | 새 예측 생성과 필요한 평가·표시 |
| 모델 구조나 학습 조건 | 영향을 받는 모델·옵티마이저 생성과 학습 단계 |
| 커널 재시작 | 필요한 정의·입력·모델 복원부터 실행 |

</div>

복원 과정에서 메모리를 정리하려고 기존 `optimizer`를 삭제한 뒤 학습 셀을 다시 실행하면 `NameError`가 날 수 있다. 이때 목적이 표시 기준 변경이라면 옵티마이저를 다시 만드는 대신 필터링과 시각화만 실행하는 것이 맞다. 정말 추가 학습할 때는 현재 모델의 파라미터로 옵티마이저를 구성한다.

오류가 났다고 그 셀에서 이미 실행한 작업이 자동으로 취소되는 것도 아니다. 오류 전에 `history`를 비웠거나 파일을 저장했다면 그 변경은 남을 수 있다. 어디까지 실행되었는지 보고 변수와 파일을 확인해야 한다.

## 23. 새 사진의 경로에서 예측 데이터까지 연결한다

`"~/Downloads/football.jpg"`는 이미지 자체가 아니라 파일 경로 문자열이다. `Path(...).expanduser()`로 `~`를 홈 디렉터리 경로로 바꾸고, 현재 커널이 실행되는 컴퓨터에서 파일이 보이는지 확인한다. 원격 Jupyter라면 브라우저를 연 컴퓨터의 다운로드 폴더가 그대로 보인다고 가정하면 안 된다.

다음 코드는 파일을 열고, 저장된 방향 정보를 반영하고, RGB로 바꾼 뒤 최대 변 길이가 640픽셀을 넘지 않게 줄인다. `thumbnail()`은 가로세로 비율을 유지하며, 이미 작은 이미지를 이 크기까지 확대하지 않는다.[^pillow] `model`은 이미 올바르게 복원되어 `device`에 올라가 있고, `checkpoint`는 그 모델의 저장 자료여야 한다. 앞에서 정의한 `select_predictions()`를 사용한다.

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
    original_size = rgb.size  # 방향을 반영한 (너비, 높이)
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

print("축소한 입력:", tuple(my_image.shape))
print("필터 전 객체:", len(my_prediction["labels"]))
print("표시할 객체:", len(my_selected["labels"]))

torch.save({
    "prediction": my_selected,
    "class_names": class_names,
    "image_shape": list(my_image.shape),
    "original_size": list(original_size),
    "source_image": image_path.name,
    "note": "boxes와 masks는 전처리한 축소 이미지 기준",
}, "my_football_prediction.pt")
~~~

여기의 박스와 마스크는 모델에 전달한 축소 이미지 기준이다. 원본 고해상도 사진의 좌표로 곧바로 사용하면 안 된다. 원본 위에 결과를 그리려면 같은 방향 기준을 유지한 채 박스 좌표와 마스크를 원본 크기로 대응시켜야 한다. 축소 이미지 위에 그릴 때는 추가 좌표 변환이 필요 없다.

클래스 이름도 복원한 체크포인트에서 가져와야 한다. 다른 경기의 유니폼과 촬영 조건이 달라지면 예측이 나빠질 수 있고, 학습 때의 `Team A/B` 의미가 새 경기에서도 자동으로 유지되는 것은 아니다.

새 사진에 정답이 없다면 화면을 보고 예측을 점검할 수는 있어도 그 사진의 mAP를 계산할 수는 없다. 위 코드를 실제 모델에 적용한 뒤에는 반환 객체 수, 신뢰도, 마스크 위치와 클래스 해석을 확인한다. 실제 검출 성능은 정답이 있는 테스트 데이터의 평가 결과와 함께 판단해야 한다.

## 24. 낯선 코드에서도 반복해서 사용할 판단 기준

이번 흐름에서 헷갈리는 지점들은 몇 가지 공통 질문으로 묶인다.

<div class="football-table">

| 먼저 생각할 질문 | 이번 예시 | 그래서 할 일 |
| --- | --- | --- |
| 전체인가, 일부인가? | 체크포인트 전체와 모델 상태 | 필요한 키로 해당 부분을 꺼낸다 |
| 이 번호는 무엇을 식별하는가? | 사진 ID·클래스 번호·객체 인덱스 | 값의 의미와 생성 경로를 확인한다 |
| 어떤 관계가 유지되어야 하는가? | 박스·라벨·마스크의 객체 순서 | 선택·정렬·삭제를 함께 적용한다 |
| 대응이 이미 있는가, 찾아야 하는가? | 예측 필드 내부와 예측·정답 사이 | 후자에는 객체 매칭을 한다 |
| 무엇을 변경하고 무엇을 반환하는가? | `update`, `load_state_dict`, `append` | 호출 후 상태와 반환값을 따로 확인한다 |
| 부분 결과로 줄이며 잃은 정보는 무엇인가? | 배치별 AP 하나에 사라진 신뢰도 순위 | 전체 지표에 필요한 자료를 누적한다 |
| 바뀐 값이 처음 사용되는 곳은 어디인가? | 표시 기준 변경 | 그 단계와 영향을 받는 뒤쪽만 재실행한다 |
| 실행 성공이 원하는 결과를 보장하는가? | 저장 성공과 실제 검출 성능 | 구조·의미·지표·시각 결과를 함께 확인한다 |

</div>

예를 들어 `items.append(value)`는 기존 리스트를 바꾸고 `None`을 반환한다. `items = items.append(value)`라고 쓰면 리스트 대신 `None`을 가리키게 된다. Rust의 `Vec`에서도 `push`는 목록을 변경하는 메서드다. 다른 언어에서도 변경 대상과 반환값을 따로 확인하는 원리는 같다.

~~~python
values = []
values.append(10)  # 기존 리스트를 변경한다.
print(values)     # [10]
~~~

~~~rust
fn main() {
    let mut values = Vec::new(); // 길이가 달라질 수 있는 목록
    values.push(10);             // 기존 목록에 값을 추가한다.
    println!("{:?}", values);    // [10]
}
~~~

구조가 불확실하면 추측하기 전에 실제 값을 조사한다. `type(value)`, 딕셔너리의 `.keys()`, Tensor의 `.shape`, `.dtype`, `.device`가 출발점이다. 그런 다음 다음 함수가 요구하는 입력과 비교한다. 길이 검사 하나를 통과했다고 순서와 의미까지 맞는다고 판단하지 않는다.

이 단계의 실무 학습은 모델 구조의 모든 이름이나 COCO 보간 공식을 암기하는 데서 끝나지 않는다. 새 자료를 받았을 때 전체 구조를 조사하고, 필요한 변환을 정하고, 저장한 모델을 복원해 예측을 얻고, 결과가 맞는지 확인할 근거를 설명할 수 있다면 다음 프로젝트로 넘어갈 수 있다.

## 25. 검증용 코드는 어디까지 확인하는가

[examples.py](/football-instance-segmentation/examples.py)는 외부 이미지나 사전학습 가중치를 다운로드하지 않는다. 합성 마스크와 작은 모델을 이용해 이 글의 구조와 계산을 확인한다. 패키지가 없으면 확인하지 못했다고 표시하며 통과 결과로 처리하지 않는다.

<div class="football-table">

| 실행 옵션 | 필요한 패키지 | 확인 범위 |
| --- | --- | --- |
| `--core` | NumPy | 빈 마스크·한 픽셀·사각형의 박스 경계 |
| `--torch` | PyTorch | 객체 0·1·3개의 축 유지, 동시 필터링, 평가 입력, 상태 저장·복원 |
| `--map` | NumPy, pycocotools | 실제 COCO 평가기로 중복 순위와 배치 평균 사례 확인 |

</div>

macOS·Ubuntu의 터미널에서는 파일이 있는 폴더에서, 해당 패키지가 설치된 Python으로 필요한 옵션을 실행한다. 다음 명령은 현재 환경에 `python`이라는 실행 명령이 있는 경우다.

~~~bash
python examples.py --core
python examples.py --torch
python examples.py --map
~~~

이 글을 작성하며 CPU 환경에서 NumPy, PyTorch `2.15.0+cpu`, pycocotools `2.0.11`로 다음 결과를 확인했다. 아래 AP는 IoU `0.50` 조건의 값이다. 이 버전 표시는 검증 환경의 기록이며 독자의 환경을 교체하라는 설치 지시가 아니다.

~~~text
박스 경계: 빈 마스크·한 픽셀·사각형 확인
Tensor 구조: N=0, 1, 3의 객체 축 유지 확인
저장·복원: 작은 모델의 복원 전후 출력 일치 확인
중복이 모든 TP 뒤에 있음: AP = 1.000000
중복이 두 TP 사이에 있음: AP = 0.834983
배치별 AP 평균: 0.750000
전체 데이터 AP: 0.666667
~~~

저장·복원 검증의 작은 모델은 입력 특성 3개를 출력 2개로 계산하는 `nn.Linear(3, 2)`다. 상태 딕셔너리의 원리를 검증하는 데 사용했으며 축구 Mask R-CNN의 성능을 검증한 것은 아니다. TorchMetrics는 이 검증 환경에 설치되어 있지 않아 선택적 대조는 수행하지 않았고, AP 숫자는 공식 COCO 평가기로 확인했다.

## 참고 자료

본문은 제공된 축구 인스턴스 세그멘테이션 학습 기록을 바탕으로 재구성했다. 라이브러리의 입력·출력과 평가 규칙은 아래 공식 문서와 구현을 대조했다. 문서의 현재 버전과 독자가 설치한 버전이 다를 수 있으므로, 실행 중 차이가 있다면 설치 버전의 함수 정의도 함께 확인한다.

[^detection]: [PyTorch — TorchVision Object Detection Finetuning Tutorial](https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html). 검출 Dataset의 입력 구조, 배경 라벨과 학습·추론 사용법.
[^coco-mask]: [COCO API — coco.py의 annToMask](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/coco.py). 정답 영역을 픽셀 마스크로 해독하는 구현.
[^maskrcnn]: [Torchvision — Mask R-CNN](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.maskrcnn_resnet50_fpn.html). 모델 입력과 학습 손실·추론 출력.
[^roi-heads]: [Torchvision — roi_heads.py](https://github.com/pytorch/vision/blob/main/torchvision/models/detection/roi_heads.py). 클래스별 마스크 선택과 추론 후처리의 실제 구현.
[^inference]: [PyTorch — inference_mode](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html). 미분 추적 제어와 평가 모드의 구분.
[^coco-eval]: [COCO API — cocoeval.py](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py). 이미지별 매칭, 전체 자료 누적, COCO AP 계산.
[^torchmetrics]: [TorchMetrics — MeanAveragePrecision](https://lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision). 마스크 평가 입력, 주요 출력값과 기본 평가 조건.
[^metric-state]: [TorchMetrics — Structure Overview](https://lightning.ai/docs/torchmetrics/stable/user-guide/overview). `update`, `compute`, `reset`과 내부 상태.
[^checkpoint]: [PyTorch — Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html). 상태 딕셔너리와 체크포인트 저장·복원.
[^torch-load]: [PyTorch — torch.load](https://docs.pytorch.org/docs/stable/generated/torch.load.html). `map_location`과 `weights_only`의 의미.
[^pillow]: [Pillow — Image.thumbnail](https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.Image.thumbnail), [ImageOps.exif_transpose](https://pillow.readthedocs.io/en/stable/reference/ImageOps.html#PIL.ImageOps.exif_transpose). 비율을 유지하는 축소와 저장된 방향 정보의 적용.
