# auto-label

用自訂 YOLO 模型 `best.pt` 自動產生偵測框。需要分割時，MobileSAM 會依偵測框產生多邊形。兩種標註皆沿用 `best.pt` 的類別 ID。

如需篩選類別、自訂預覽、分批分割或從 Python 呼叫，請參閱[進階使用說明](ADVANCED.md)。

```text
原始圖片 data/images/
   │
   ▼
auto_label.py --det-model best.pt --mode both --visualize
   │
   ├── output/classes.txt             完整類別表
   ├── output/labels/                 偵測框 TXT
   ├── output/labels-segment/         分割 TXT
   └── output/previews/               第一次檢查
           │
           ▼
      人工修正 TXT
           │
           ▼
visualize_yolo_labels.py --from-labels output
           │
           ▼
      review/previews/                第二次檢查
```

## 取得專案並建立 Python 3.12 環境

以下指令適用於已安裝 Git 和 [uv](https://docs.astral.sh/uv/) 的 macOS 或 Linux。

```bash
git clone https://github.com/chenghanc/auto-label.git
cd auto-label
uv python install 3.12
uv venv --python 3.12 --seed venv
source venv/bin/activate
```

下次開啟終端機時，在專案根目錄執行 `source venv/bin/activate` 即可。

## 安裝套件

依用途選擇一組指令。安裝 [自動標註所需套件](requirements_auto_label.txt) 即可使用兩支程式。

```bash
python -m pip install -r requirements_auto_label.txt
python -m pip check
```

若只用 `visualize_yolo_labels.py` 檢查既有標註，僅需安裝 [NumPy 和 OpenCV](requirements_visualize_yolo_labels.txt)，無需模型權重或 Ultralytics。

```bash
python -m pip install -r requirements_visualize_yolo_labels.txt
python -m pip check
```

## 用 auto_label.py 自動標註

本專案不附圖片或模型權重。請將原圖放入 `data/images/`，自訂 YOLO 偵測權重 `best.pt` 放在專案根目錄。分割時另需 `mobile_sam.pt`。若權重放在其他位置，請調整 `--det-model` 和 `--sam-model` 的路徑。

以下三種模式擇一執行。範例均省略 `--classes`，預設偵測**所有類別**。每種模式都會在輸出根目錄寫入完整的 `classes.txt`，每行一個類別名稱，第一行對應 ID 0。

### 只產生偵測框 TXT

```bash
python auto_label.py --data data/images --det-model best.pt --imgsz 960 \
  --mode detection --output-dir output_detection
```

偵測框寫入 `output_detection/labels/`，每行格式為 `class_id x_center y_center width height`。

### 只產生分割 TXT

```bash
python auto_label.py --data data/images --det-model best.pt --imgsz 960 \
  --sam-model mobile_sam.pt --mode segmentation --output-dir output_segmentation
```

多邊形寫入 `output_segmentation/labels-segment/`，每行格式為 `class_id x1 y1 x2 y2 x3 y3 ...`，至少 3 個頂點。

### 同時產生兩種 TXT 和兩組預覽圖

```bash
python auto_label.py --data data/images --det-model best.pt --imgsz 960 \
  --sam-model mobile_sam.pt --mode both --visualize --output-dir output
```

預覽預設保留原圖大小。加上 `--preview-size 640` 可等比縮放並置中補灰邊至 640×640，偵測框和多邊形會一起縮放。此選項只影響 PNG，原圖和 YOLO TXT 維持不變。`--imgsz` 控制模型推論尺寸，改動它可能改變標註結果。

## 第一次檢查與人工修正

以 `both` 模式為例，開啟 `output/previews/` 查看兩組預覽圖，再依原圖檔名修正對應的 TXT。**偵測框與多邊形不會自動同步**，請分別檢查。座標與框的寬高皆依原圖尺寸正規化至 0～1。

| 標註類型 | 人工修正的檔案 | 第一次檢查 | 第二次檢查 |
| --- | --- | --- | --- |
| 偵測框 | `output/labels/*.txt` | `output/previews/detection/` | `review/previews/detection/` |
| 分割多邊形 | `output/labels-segment/*.txt` | `output/previews/segmentation/` | `review/previews/segmentation/` |

## 用 visualize_yolo_labels.py 做第二次檢查

```bash
python visualize_yolo_labels.py --data data/images \
  --from-labels output --output-dir review
```

`--from-labels` 指向標註根目錄。程式會自動讀取 `classes.txt` 和修正後的標註，將預覽圖另存至 `review/previews/`，不重新推論，也不修改原圖或 TXT。

已有 TXT 時，也可在上面的指令加上 `--preview-size 640`。若不需要灰邊，再加上 `--preview-no-pad`。更多範例請見[調整預覽尺寸](ADVANCED.md#調整預覽尺寸)。

若只產生一種標註，將上方的 `--from-labels output` 換成 `--from-labels output_detection --mode detection` 或 `--from-labels output_segmentation --mode segmentation`。

預設不覆寫同名檔案。再次複查時，在繪圖指令加上 `--overwrite` 即可更新預覽圖。請勿用 `auto_label.py --overwrite` 覆蓋已人工修正的標註。

## 離線測試

安裝 NumPy 和 OpenCV 後，執行 `python -m unittest -v` 即可測試兩支程式。測試使用模擬模型和暫存資料，無需準備權重或原圖。
