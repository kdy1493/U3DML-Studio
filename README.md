# U3DML Studio

**Universal Open3D-ML Studio**

Open3D / Open3D-ML을 감싼 **3D 포인트 클라우드 도구**입니다.

- 여러 3D 포맷 읽기 · NPZ 변환
- **GT / Pred / Error** 비교 시각화
- (선택) Open3D-ML 학습 · 추론

> Open3D-ML 소스는 이 저장소에 없습니다. `pip`/`uv`로 설치된 `open3d`를 사용합니다.

---

## 빠른 시작

### 1. 설치 (최초 1회)

프로젝트 루트에서:

```powershell
uv venv
uv sync --extra torch --dev
```

### 2. 명령 실행

이 README의 모든 예시는 아래 형식을 씁니다.

```powershell
uv run u3dml <명령> ...
```
| 방식 | 예시 | 언제 쓰나 |
|------|------|-----------|
| **`uv run` (권장)** | `uv run u3dml app` | 터미널에서 바로 실행 |
| activate 후 실행 | `.\.venv\Scripts\Activate.ps1` → `u3dml app` | REPL·디버거처럼 같은 셸에서 여러 번 돌릴 때 |

둘 다 **같은 `.venv`** 를 사용합니다. 편한 쪽 하나만 쓰면 됩니다.

### 3. DA_0 GT/Pred 보기 (가장 흔한 예)

```powershell
uv run u3dml app .\data\DA_0_pointcloud
```

---

## 폴더 구조

```
open3d/
├── configs/     학습·추론 YAML
├── data/        데이터 (직접 배치)
├── outputs/     변환·예측 결과
├── runs/        학습 로그·체크포인트
├── scripts/     짧은 실행 스크립트
├── src/         라이브러리 (universal_open3d_ml)
└── tests/
```

---

## GT / Pred / Error

### 파일 이름

정답(GT)과 예측(Pred)은 **같은 이름(stem)** 으로 짝을 맞춥니다.

```
0_0_gt.ply   ←→   0_0_pred.ply     (stem = 0_0)
sample_gt.ply ←→  sample_pred.ply
```

**Error는 파일이 아닙니다.**  
GT·Pred를 읽은 뒤, 점마다 `‖GT − Pred‖` 거리를 색으로 칠합니다 (jet colormap).

- GT와 Pred **점 개수가 같아야** Error 표시 가능
- `--percentile` (기본 `95`): 색 상한 계산 시 극단값 완화

### 방법 A — GUI 앱 (추천)

```powershell
uv run u3dml app .\data\DA_0_pointcloud
```

| 폴더 내용 | 동작 |
|-----------|------|
| `*_gt.ply` + `*_pred.ply` 쌍 | GT · Pred · Error 3패널, 목록에서 샘플 선택 |
| `.ply`만 있음 (lychee 등) | 파일 목록에서 **하나씩** 표시 |

앱 UI 요약:

- **Open Dataset** — 폴더 선택
- **Previous / Next** — 샘플 이동
- **Error percentile** — Error 색 범위
- **GT / Pred / Error** — 레이어 on/off

### 방법 B — CLI `view`

**GT + Pred (2창)**

```powershell
uv run u3dml view .\data\DA_0_pointcloud\0_0_gt.ply .\data\DA_0_pointcloud\0_0_pred.ply
```

- `S` — 카메라 동기
- `C` — RGB / depth 색 전환

**GT + Pred + Error (3창)**

```powershell
# 폴더 전체
uv run u3dml view .\data\DA_0_pointcloud --error-map

# 특정 샘플만
uv run u3dml view .\data\DA_0_pointcloud --name 0_0 --error-map

# 색 상한 조절
uv run u3dml view .\data\DA_0_pointcloud --error-map --percentile 90
```

3창 모드: **Actions → Previous / Next** 로 샘플 이동.

**폴더만 넘길 때**

```powershell
uv run u3dml view .\data\DA_0_pointcloud
```

- GT/Pred **쌍 있음** → 샘플마다 2창
- **쌍 없음** → `.ply`를 순서대로 1개씩 (창 닫으면 다음)

**쌍 개수 확인**

```powershell
uv run u3dml scan .\data\DA_0_pointcloud
```

---

## 일반 PLY (GT/Pred 이름 없음)

lychee처럼 `*_gt.ply` 규칙이 없어도 됩니다.

```powershell
# 한 파일
uv run u3dml view ".\data\lychee\outputs\pointcloud\lychee\파일이름.ply"

# 폴더 순차 보기
uv run u3dml view ".\data\lychee\outputs\pointcloud\lychee"

# GUI
uv run u3dml app ".\data\lychee\outputs\pointcloud\lychee"
```

---

## 기타 명령

| 명령 | 용도 |
|------|------|
| `u3dml formats` | 지원 확장자 |
| `u3dml inspect <경로>` | 점 개수·feature·label |
| `u3dml convert <입력> <출력.npz>` | 단일 NPZ 변환 |
| `u3dml batch-convert <in> <out>` | 폴더 일괄 NPZ |
| `u3dml train --config <yaml>` | Open3D-ML 학습 |
| `u3dml infer --config <yaml> --input ...` | Open3D-ML 추론 |

**변환 예시**

```powershell
uv run u3dml inspect .\data\sample.ply
uv run u3dml convert .\data\sample.ply .\outputs\sample.npz
```

**학습·추론** — `configs/*.yaml`에 데이터셋 경로 맞춘 뒤:

```powershell
uv run u3dml train --config .\configs\semantic_segmentation_torch.yaml
```

PLY만으로는 학습 불가 (SemanticKITTI, KITTI 등 필요).

---

## 압축 해제

```powershell
tar -xzf .\data\파일명.tar.gz -C .\data
```

```powershell
Expand-Archive .\data\lychee.zip -DestinationPath .\data\lychee -Force
```

---

## 지원 포맷

**포인트 클라우드:** `.ply`, `.pcd`, `.xyz`, `.npz`, `.npy`, …  
**메시:** `.obj`, `.stl`, `.off`, `.gltf`, `.glb`

---

## Python API

```python
from universal_open3d_ml.io import load_any
from universal_open3d_ml.visualization import view_pair, view_triple

view_pair("data/DA_0_pointcloud/0_0_gt.ply", "data/DA_0_pointcloud/0_0_pred.ply")
view_triple("data/DA_0_pointcloud/0_0_gt.ply", "data/DA_0_pointcloud/0_0_pred.ply")
```

---

## 끝내기

- 뷰어 창 **X** 닫기
- 터미널 멈춤 → **Ctrl + C**

---

## TensorFlow (선택)

```powershell
uv sync --extra tf --dev
```
