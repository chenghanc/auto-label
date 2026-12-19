# auto-label 進階使用說明

[專案首頁與安裝](README.md) · [自動標註](#自動標註) · [重畫標註](#重畫標註) · [調整預覽尺寸](#調整預覽尺寸) · [輸出格式](#輸出格式) · [Python API](#python-api) · [參數說明](#參數說明) · [離線測試](#離線測試)

兩支程式可獨立執行。從原圖開始時，先用 [auto_label.py](auto_label.py) 產生標註。已有 YOLO TXT 時，可直接用 [visualize_yolo_labels.py](visualize_yolo_labels.py) 重畫，無需推論。

## 執行前準備

依 [README](README.md) 建立 Python 3.12 環境並安裝套件。請在專案根目錄執行範例，將原圖放在 `data/images/`。專案不附圖片、標註或模型權重。

| 用途 | 安裝套件 | 準備檔案 |
| --- | --- | --- |
| 自動標註或兩支程式共用環境 | [requirements_auto_label.txt](requirements_auto_label.txt) | 原圖、YOLO 偵測權重，分割另需 SAM 權重 |
| 只讀取 TXT 繪圖 | [requirements_visualize_yolo_labels.txt](requirements_visualize_yolo_labels.txt) | 原圖與 YOLO TXT，可另附 `classes.txt`。只需 NumPy 和 OpenCV |

<details>
<summary>使用 Python 內建 venv 安裝（macOS、Linux、Windows）</summary>

若已依 README 使用 uv 建立環境，可跳過這一步。從專案的上層目錄執行 `cd auto-label`，再依平台建立並啟用環境。

**macOS / Linux（Bash、Zsh）**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

**Windows（PowerShell）**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**自動標註或共用環境**

```bash
python -m pip install -r requirements_auto_label.txt
```

**只讀取 TXT 繪圖**

```bash
python -m pip install -r requirements_visualize_yolo_labels.txt
```

安裝其中一份清單後，確認 Python 版本、pip 路徑與套件相依性。

```bash
python --version
python -m pip --version
python -m pip check
```

</details>

- 範例中的 `\` 是 Bash / Zsh 的換行符號。在 PowerShell 請移除 `\`，將同一條指令寫成一行。
- 若圖片分散在子目錄，產生與重畫標註時都要加上 `--recursive`，以保留相對路徑。
- 預設不覆寫同名檔案。重跑時可換用新的 `--output-dir`。人工修正 TXT 後，請用繪圖指令加上 `--overwrite` 更新預覽，避免重新推論覆蓋修正內容。

## 自動標註

### 用自訂模型產生兩種標註與預覽

將自訂 YOLO 偵測權重 `best.pt` 與分割權重 `mobile_sam.pt` 放在專案根目錄，或用 `--det-model`、`--sam-model` 指定路徑。省略 `--classes` 會偵測所有類別。

以下範例使用 CPU，逐張顯示進度。若已依 README 產生 `output/`，可直接[重畫標註](#重畫標註)。

```bash
python auto_label.py --data data/images --det-model best.pt \
  --imgsz 960 --mode both --visualize --device cpu \
  --output-dir output --verbose
```

`--mode` 決定要寫入哪些 TXT，`--visualize` 決定要儲存哪些 PNG。三種標註模式都會寫入完整的 `classes.txt`。

### 只偵測指定類別

只保留 ID 0 和 3，信心門檻設為 0.4。請依模型調整 ID。此模式不需要 SAM。

```bash
python auto_label.py --data data/images --det-model best.pt \
  --mode detection --classes 0 3 --conf 0.4 --output-dir boxes
```

### 只分割第一張圖

`--limit 1` 選取路徑排序後的第一張圖。`--fill-alpha 0` 讓預覽只顯示多邊形輪廓與標籤。

```bash
python auto_label.py --data data/images --det-model best.pt \
  --mode segmentation --limit 1 --visualize --fill-alpha 0 \
  --output-dir polygons
```

### 保留兩種 TXT，只預覽分割輪廓

搜尋子目錄，儲存偵測框與多邊形 TXT。預覽圖只畫輪廓，隱藏填色與文字。

```bash
python auto_label.py --data data/images --det-model best.pt --imgsz 960 \
  --mode both --visualize segmentation --fill-alpha 0 --preview-labels none \
  --recursive --output-dir segment_contours
```

### 使用預訓練模型試跑

未指定權重時，預設使用 `yolo26n.pt` 與 `mobile_sam.pt`。首次執行時 Ultralytics 可能會下載權重。離線使用前請先備妥所需檔案。

第一條指令只檢查輸入與輸出路徑，第二條最多處理 5 張圖並儲存兩種預覽。

```bash
python auto_label.py --data data/images --recursive --output-dir sample --dry-run
python auto_label.py --data data/images --recursive --limit 5 \
  --output-dir sample --visualize --verbose
```

### 用預訓練模型只偵測瓶子

`yolo26n.pt` 的 [COCO 類別表](https://docs.ultralytics.com/datasets/detect/coco/) 中，`bottle` 的 ID 是 39。自訂模型請以自己的類別表為準。

```bash
python auto_label.py --data data/images --recursive --output-dir bottles \
  --mode detection --classes 39 --conf 0.4
```

### 在 NVIDIA GPU 上分批分割

需有支援 CUDA 的 NVIDIA GPU 與對應的 PyTorch。每張圖最多保留 100 個框，每批交給 SAM 最多 16 個框。記憶體不足時，可調低 `--boxes-per-pass`。

```bash
python auto_label.py --data data/images --recursive --output-dir gpu_segments \
  --mode segmentation --det-model best.pt --sam-model mobile_sam.pt \
  --device cuda --imgsz 960 --max-det 100 --boxes-per-pass 16
```

## 重畫標註

### 從標註根目錄讀取兩種 TXT

先用[自訂模型範例](#用自訂模型產生兩種標註與預覽)產生 `output/`，或將 `--from-labels` 指向已有標註的根目錄。程式會自動讀取該目錄下的 `classes.txt`，將標註畫在原圖副本上，保留原圖和 TXT。

```bash
python visualize_yolo_labels.py --data data/images \
  --from-labels output --output-dir review_named
```

| 標註類型 | 讀取 TXT | 儲存原尺寸 PNG |
| --- | --- | --- |
| 偵測框 | `output/labels/` | `review_named/previews/detection/` |
| 分割多邊形 | `output/labels-segment/` | `review_named/previews/segmentation/` |

預設 `--mode both` 會讀取兩種類型。只有一種標註或只想檢查其中一種時，請加上 `--mode detection` 或 `--mode segmentation`。若只想檢查配對與座標，可加上 `--dry-run`。

### 只畫指定類別的偵測框

篩選 ID 0 和 3，以 2 像素線寬畫框，只顯示類別 ID。

```bash
python visualize_yolo_labels.py --data data/images \
  --det-labels output/labels --classes 0 3 \
  --preview-labels id --line-width 2 --output-dir review_boxes
```

### 指定類別名稱檔

直接指定 `--det-labels` 或 `--seg-labels` 時，可搭配 `--class-names` 顯示類別名稱。

```bash
python visualize_yolo_labels.py --data data/images \
  --det-labels output/labels --class-names output/classes.txt \
  --output-dir review_detection
```

### 只畫單張圖片的分割輪廓

請把兩個路徑中的 `example` 換成實際檔名，並依原圖調整副檔名。

```bash
python visualize_yolo_labels.py \
  --data data/images/example.jpg \
  --seg-labels output/labels-segment/example.txt \
  --fill-alpha 0 --preview-labels none --output-dir contours
```

### 用 auto_label.py 重畫偵測框

只要指定標註來源，`auto_label.py` 就會跳過推論。此時也只需 NumPy 和 OpenCV。

```bash
python auto_label.py --data data/images \
  --from-labels output --mode detection --output-dir redraw
```

## 調整預覽尺寸

兩支程式預設都輸出原尺寸 PNG。`--preview-size` 讓原圖等比縮放，再依縮放後的寬高繪製偵測框、多邊形與文字。預設會置中補灰邊（letterbox），不拉伸或裁切。若原圖較小，也會等比放大。

以 1920×1080 的原圖為例，尺寸均以寬×高表示。

| 預覽選項 | 圖片內容 | 輸出 PNG |
| --- | --- | --- |
| 省略 | 1920×1080 | 1920×1080 |
| `--preview-size 640` | 640×360 | 640×640，上下各補 140 像素 |
| `--preview-size 640 --preview-no-pad` | 640×360 | 640×360 |
| `--preview-size 960x540` | 960×540 | 960×540 |

**自動標註時**，保留原本的推論設定，搭配 `--visualize` 指定預覽尺寸。下例以 `--imgsz 960` 推論，另存兩組 640×640 的預覽。

```bash
python auto_label.py --data data/images --det-model best.pt --imgsz 960 \
  --sam-model mobile_sam.pt --mode both --visualize --preview-size 640 \
  --output-dir output_640
```

**已有 TXT 時**，可直接重畫，無需載入模型。下例將較長的一邊縮放至 640 像素，不補邊。

```bash
python visualize_yolo_labels.py --data data/images --from-labels output \
  --preview-size 640 --preview-no-pad --output-dir review_640
```

兩個預覽選項只影響 PNG。YOLO TXT 仍依原圖寬高正規化，座標不含灰邊。訓練時請將 TXT 與原圖配對。若調整 `--imgsz`，模型的偵測結果可能不同。

## 輸出格式

以 `data/images/example.jpg` 搭配 `--mode both --visualize --output-dir output` 為例，每張圖會產生兩份標註和兩張預覽，所有圖片共用一份類別表。

```text
output/
├── classes.txt
├── labels/example.txt
├── labels-segment/example.txt
└── previews/
    ├── detection/example.png
    └── segmentation/example.png
```

### 類別表

`classes.txt` 使用 UTF-8，依偵測模型的類別 ID 排列，每行一個名稱，第一行對應 ID 0。假設模型有以下四個類別，`--classes 0 3` 只篩選 `cat` 和 `fish`，類別表仍會保留四行。

```text
cat
dog
bird
fish
```

- 類別 ID 不連續時，缺號處保留空行。即使沒有偵測到物件或未儲存預覽，也會輸出完整類別表。
- 分批輸出到同一目錄時可沿用相同的類別表。內容不同時，程式預設停止。請為不同模型選用不同目錄，避免舊標註套用錯誤的類別名稱。
- `--overwrite` 允許推論時更新類別表和本次同名輸出。`--dry-run` 不載入模型，也不比對模型類別。重畫時只讀取類別表，修改名稱後請重新繪圖。

### YOLO TXT 格式

每行代表一個物件，`class_id` 是從 0 開始的整數。座標、寬和高均依原圖尺寸正規化到 0～1。

| 類型 | 每行格式 | 限制 |
| --- | --- | --- |
| 偵測框 | `class_id x_center y_center width height` | 固定 5 欄，寬高須大於 0，不含信心分數 |
| 分割多邊形 | `class_id x1 y1 x2 y2 x3 y3 ...` | 至少 3 個頂點，座標成對 |

`--mode both` 對每張圖執行一次 YOLO 偵測。程式用 [`save_txt=True` 與 `save_conf=False`](https://docs.ultralytics.com/modes/predict/#inference-arguments) 儲存偵測框，依 [auto_annotate 的流程](https://docs.ultralytics.com/reference/data/annotator/) 將框交給 SAM，透過 SAM 回傳的框索引對應原始類別。

- 若未偵測到物件，程式會為每種選定的標註建立空 TXT，對應預覽圖沒有標記。
- 若 SAM 過濾了遮罩或輪廓少於 3 個頂點，程式會略過該多邊形。此時請依終端機列出的圖片路徑和數量複查。
- 訓練分割模型時，請另建資料集，將 `labels-segment/` 的內容放入與 `images/` 對應的 `labels/`，與偵測標註分開存放。

### 圖片配對與檔案檢查

- 圖片與 TXT 依相對路徑和主檔名配對。加上 `--recursive` 時，`data/images/train/a.jpg` 對應 `labels/train/a.txt` 和 `labels-segment/train/a.txt`。若原圖與偵測 TXT 放在一起，`--data` 和 `--det-labels` 可指向同一目錄。
- 同一目錄的 `a.jpg` 和 `a.png` 會對應同一個 TXT，請先改名或分開存放。
- 缺少 TXT 或格式有誤時，重畫會停止並指出檔案。格式錯誤會附上行號。可先用 `--dry-run` 檢查。

## Python API

兩個函式都回傳 `LabelStats`，可讀取圖片數、偵測框數與多邊形數。

`auto_label()` 和 `visualize_labels()` 都接受 `preview_size=640` 或 `preview_size=(960, 540)`（寬、高）。預設 `preview_size=None` 保留原尺寸。指定尺寸後可加上 `preview_pad=False` 取消補邊。推論時請搭配 `visualize=True` 或指定預覽類型。

### 自動標註並儲存兩種預覽

下例使用預訓練模型。若要使用自訂模型，改為 `det_model="best.pt"`。

```python
from auto_label import auto_label

stats = auto_label(
    data="data/images",
    output_dir="out_both",
    mode="both",
    det_model="yolo26n.pt",
    sam_model="mobile_sam.pt",
    conf=0.35,
    visualize="both",
    line_width=3,
    fill_alpha=0.2,
    preview_labels="name",
    recursive=True,
    verbose=True,
)
print(stats.images, stats.boxes, stats.polygons)
```

### 讀取既有標註並繪圖

下例讀取[自訂模型範例](#用自訂模型產生兩種標註與預覽)的 `output/`。若要接續上一段 Python 範例，請改用 `from_labels="out_both"`。

```python
from visualize_yolo_labels import visualize_labels

stats = visualize_labels(
    data="data/images",
    from_labels="output",
    output_dir="review_python",
    recursive=True,
)
print(stats.images, stats.boxes, stats.polygons)
```

使用自訂目錄時，可將 `from_labels="output"` 換成 `det_labels="output/labels"`、`seg_labels="output/labels-segment"` 和 `class_names="output/classes.txt"`。若只保留 `auto_label.py`，也可用 `from auto_label import visualize_labels` 匯入。兩種方式都不會載入模型。

## 參數說明

執行 `python auto_label.py --help` 或 `python visualize_yolo_labels.py --help` 查看用法，也可將 `--help` 簡寫為 `-h`。

### 共用參數

| 參數 | 預設值 | 用途 |
| --- | --- | --- |
| `--data` | 必填 | 單張圖片或圖片資料夾 |
| `--output-dir` | `auto_labels` | 輸出根目錄 |
| `--mode` | `both` | `detection` 只處理偵測框、`segmentation` 只輸出多邊形、`both` 同時處理兩種。重畫時用來選擇要讀取的類型 |
| `--classes` | 全部 | 以空格分隔要保留的類別 ID，例如 `--classes 0 3`。保留原本編號 |
| `--recursive` | 關閉 | 搜尋子資料夾，輸出時保留相對路徑 |
| `--limit` | 不限 | 只處理路徑排序後的前 N 張，N 為正整數 |
| `--overwrite` | 關閉 | 允許覆寫本次輸出的同名檔案。推論時可能覆寫人工修訂過的 TXT，建議另選輸出目錄 |
| `--dry-run` | 關閉 | 檢查路徑與輸出衝突，重畫時也檢查 TXT 內容。不解碼圖片、不載入權重、不寫檔 |
| `--verbose` | 關閉 | 逐張顯示進度 |
| `--preview-size` | 原圖尺寸 | 預覽邊長或寬高，例如 `640`、`960x540`。須為正整數，預設等比縮放並置中補灰邊 |
| `--preview-no-pad` | 關閉 | 搭配 `--preview-size` 使用，只做等比縮放，輸出尺寸不超過指定寬高 |
| `--line-width` | 自動 | 框線與輪廓線寬，以預覽圖像素為單位，須為正整數 |
| `--fill-alpha` | `0.2` | 多邊形填色不透明度，範圍 0～1。設為 `0` 只畫輪廓 |
| `--preview-labels` | `name` | `name` 顯示 ID 與類別名稱。若缺少名稱、名稱含非 ASCII 字元或物件太窄，則只顯示 ID。`id` 固定顯示 ID，`none` 隱藏文字 |

### 讀取既有 TXT 的參數（兩支程式共用）

`visualize_yolo_labels.py` 必須指定標註來源。`auto_label.py` 一旦指定來源就切換為重畫模式。以下兩種指定方式擇一使用。

1. 用 `--from-labels` 指定根目錄。若只有一種標註，請加上 `--mode detection` 或 `--mode segmentation`。
2. 用 `--det-labels`、`--seg-labels` 直接指定其中一種或兩種來源。只提供一種時，預設只畫該類型。這種方式適合自訂資料夾名稱。

| 參數 | 用途 |
| --- | --- |
| `--from-labels` | 從指定根目錄下的 `labels/` 和 `labels-segment/` 讀取，不能與下兩個參數混用 |
| `--det-labels` | 偵測框 TXT 資料夾，或對應單張原圖的一個 TXT |
| `--seg-labels` | 分割 TXT 資料夾，或對應單張原圖的一個 TXT |
| `--class-names` | 選填的類別名稱檔，每行一個名稱，第一行對應 ID 0。使用 `--from-labels` 時預設尋找標註根目錄下的 `classes.txt` |

`--class-names` 優先於根目錄的 `classes.txt`。若沒有類別表，預設只顯示 ID。可依原始模型的類別順序自行建立 `classes.txt`，參考[指定類別名稱檔](#指定類別名稱檔)。

### 模型與預覽參數（僅 auto_label.py）

| 參數 | 預設值 | 用途 |
| --- | --- | --- |
| `--det-model` | `yolo26n.pt` | YOLO 偵測權重名稱或路徑 |
| `--sam-model` | `mobile_sam.pt` | SAM 分割權重名稱或路徑，僅分割時使用 |
| `--device` | 自動 | 指定推論裝置，例如 `cpu`、`cuda`、`0` 或 `mps`，須有相應硬體與 PyTorch 支援 |
| `--conf` | `0.25` | 偵測信心門檻，範圍 0～1 |
| `--iou` | `0.45` | IoU 門檻，範圍 0～1，僅在使用非極大值抑制（NMS）時生效 |
| `--imgsz` | `640` | YOLO 推論尺寸，正整數 |
| `--max-det` | `300` | 每張圖片最多保留的偵測框數 |
| `--sam-conf` | `0.25` | SAM 遮罩分數門檻，範圍 0～1 |
| `--boxes-per-pass` | `32` | 每次交給 SAM 的框數，記憶體不足時可調低 |
| `--visualize` | 推論時關閉 | 單獨加上此旗標或指定 `auto` 就會依 `--mode` 繪圖。也可指定 `none`、`detection`、`segmentation` 或 `both` |

### 推論時如何選擇預覽

**預覽類型必須包含在 `--mode` 選定的標註類型內。** 兩種預覽都依實際寫出的 TXT 座標繪圖，使用相同的類別配色，無需額外推論。

以 `--data data/images --recursive --output-dir out` 處理 `data/images/train/a.jpg` 為例。

| 命令列選項 | `auto_label()` 的 Python 參數 | 預覽輸出 |
| --- | --- | --- |
| 省略或 `--visualize none` | `visualize=False` | 只儲存 TXT |
| `--visualize detection` | `visualize="detection"` | `out/previews/detection/train/a.png` |
| `--visualize segmentation` | `visualize="segmentation"` | `out/previews/segmentation/train/a.png` |
| `--visualize both` | `visualize="both"` | 搭配 `mode="both"`，分開儲存以上兩張 PNG |
| `--visualize` 或 `--visualize auto` | `visualize=True` | 隨 `mode` 為每種輸出的標註繪圖 |

讀取既有 TXT 時會自動繪圖，可省略 `--visualize`。`visualize_yolo_labels.py` 直接用 `--mode` 選擇繪圖類型，沒有 `--visualize` 參數。

## 離線測試

安裝 NumPy 和 OpenCV 後，可分別執行兩支程式的測試。自動標註測試使用模擬模型，無需下載權重或安裝 Ultralytics。

```bash
python -m unittest -v test_auto_label
python -m unittest -v test_visualize_yolo_labels
```
