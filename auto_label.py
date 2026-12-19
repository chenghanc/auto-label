#!/usr/bin/env python3
"""用 YOLO 和 SAM 產生圖片標註與 classes.txt，或直接從既有標註繪製預覽。"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
import logging
from pathlib import Path
from shutil import copyfileobj
import sys
from tempfile import TemporaryDirectory
import unicodedata


LABEL_DIRS = {"detection": "labels", "segmentation": "labels-segment"}
MODES = ("detection", "segmentation", "both")
PREVIEW_LABELS = ("name", "id", "none")
# BGR 色盤，兩種預覽依偵測類別使用相同顏色。
COLORS = ((50, 173, 255), (122, 239, 111), (204, 100, 255), (251, 222, 35),
          (88, 95, 255), (72, 243, 216), (255, 153, 90), (137, 214, 35),
          (255, 144, 188), (122, 122, 255), (204, 255, 101), (230, 211, 210))
IMAGE_TYPES = {"avif", "bmp", "dng", "heic", "heif", "jp2", "jpeg", "jpg",
               "mpo", "png", "tif", "tiff", "webp"}


@dataclass
class LabelStats:
    images: int
    boxes: int = 0
    polygons: int = 0


def check_target(target, overwrite):
    if target.parent.resolve() != target.parent or target.is_symlink():
        raise ValueError(f"輸出路徑包含符號連結：{target}")
    if target.parent.exists() and not target.parent.is_dir():
        raise NotADirectoryError(f"無法建立輸出資料夾：{target.parent}")
    if target.exists() and (not overwrite or not target.is_file()):
        raise FileExistsError(f"{target} 已存在，請更換輸出目錄或用 --overwrite 更新同名檔")


def plan_labels(data, output, folders, recursive, limit, overwrite, *, labels_root=None):
    """建立原圖到相對標註路徑的對照，處理前先檢查輸出衝突。"""
    source = Path(data).expanduser().resolve(strict=True)
    root = source if source.is_dir() else source.parent
    if source.is_file():
        files = [source]
    else:
        files = source.rglob("*") if recursive else source.iterdir()
    excluded = {output / "previews"}
    if labels_root is not None:
        excluded.add(labels_root / "previews")
    images = sorted(
        p for p in files
        if p.suffix[1:].lower() in IMAGE_TYPES and p.is_file()
        and excluded.isdisjoint(p.parents)
        and not any(part.startswith(".") for part in p.relative_to(root).parts)
    )[:limit]
    if not images:
        raise ValueError(f"{source} 找不到圖片，若圖片在子資料夾請加 --recursive")
    if output.exists() and not output.is_dir():
        raise NotADirectoryError(f"輸出根目錄須為資料夾：{output}")

    jobs = {}
    seen = {}
    for image in images:
        if not image.stat().st_size:
            raise ValueError(f"圖片檔案是空的：{image}")
        relative = image.relative_to(root).with_suffix(".txt")
        key = unicodedata.normalize("NFC", str(relative)).casefold()
        if key in seen:
            raise ValueError(f"標註檔名衝突：{seen[key]} 和 {image}")
        seen[key] = image
        for folder, suffix in folders.items():
            check_target(output / folder / relative.with_suffix(suffix), overwrite)
        jobs[image] = relative
    return jobs


def publish_file(source, dest, overwrite):
    check_target(dest, overwrite)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if overwrite:
        source.replace(dest)
    else:
        with source.open("rb") as src, dest.open("xb") as dst:
            copyfileobj(src, dst)


def publish_outputs(stage, output, folders, jobs, overwrite):
    """全部處理成功後再更新正式輸出，保護處理期間新增的同名檔。"""
    for relative in jobs.values():
        for folder, suffix in folders.items():
            path = Path(folder) / relative.with_suffix(suffix)
            publish_file(stage / path, output / path, overwrite)


def model_class_names(names):
    """將模型提供的字典或名稱清單轉成以整數 ID 為鍵的類別表。"""
    items = names.items() if isinstance(names, dict) else enumerate(names)
    by_id = {int(index): str(name).strip() for index, name in items}
    if not by_id or min(by_id) < 0:
        raise ValueError("偵測模型須提供非負整數 ID 的類別表")
    if any(len(name.splitlines()) > 1 for name in by_id.values()):
        raise ValueError("模型類別名稱不可包含換行字元")
    return by_id


def needs_class_file(path, text, overwrite):
    """分批標註可共用相同的類別表，避免混用不同的類別順序。"""
    check_target(path, overwrite=True)
    if overwrite or not path.exists():
        return True
    if path.read_text(encoding="utf-8-sig").splitlines() != text.splitlines():
        raise FileExistsError(f"{path} 與模型類別表不同，請更換輸出目錄或用 --overwrite 更新")
    return False


def draw_tag(image, points, text, color, occupied):
    """物件太窄時只顯示 ID，密集處優先避開其他文字。"""
    import cv2

    height, width = image.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.38, min(width, height) / 1900)
    thickness = max(1, round(scale * 2))
    pad = max(2, round(scale * 6))
    left, top, box_w, box_h = cv2.boundingRect(points)
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    if tw + 2 * pad > box_w:
        text = text.split()[0]
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    w, h = tw + 2 * pad, th + baseline + 2 * pad
    x = max(0, min(left, width - w))
    y = max(0, min(top, height - h))
    for candidate in (y, top - h - 2, top + box_h - h):
        if 0 <= candidate <= height - h and not any(
            x < r and x + w > l and candidate < b and candidate + h > t
            for l, t, r, b in occupied
        ):
            y = candidate
            break
    occupied.append((x, y, x + w, y + h))
    cv2.rectangle(image, (x, y), (x + w, y + h), color, -1)
    cv2.putText(image, text, (x + pad, y + pad + th), font, scale, (20, 20, 20),
                thickness, cv2.LINE_AA)


def read_label_rows(label, kind):
    """讀取正規化座標。空檔代表沒有物件，缺檔與格式錯誤則回報來源。"""
    rows = []
    with label.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            fields = line.split()
            if not fields:
                continue
            location = f"{label} 第 {number} 行"
            if not fields[0].isascii() or not fields[0].isdecimal():
                raise ValueError(f"{location} 的類別 ID 須為非負整數")
            if kind == "detection" and len(fields) != 5:
                raise ValueError(f"{location} 須為 class_id x_center y_center width height")
            if kind == "segmentation" and (len(fields) < 7 or len(fields) % 2 == 0):
                raise ValueError(f"{location} 的多邊形至少需要三組 x y 座標")
            try:
                coords = list(map(float, fields[1:]))
            except ValueError as exc:
                raise ValueError(f"{location} 含非數值座標") from exc
            if not all(0 <= value <= 1 for value in coords):
                raise ValueError(f"{location} 的座標須介於 0 和 1")
            if kind == "detection" and min(coords[2:]) <= 0:
                raise ValueError(f"{location} 的框寬和高須大於 0")
            rows.append((int(fields[0]), coords))
    return rows


def normalize_preview_size(size, pad):
    """將 CLI 的邊長、寬x高或 Python 的 (寬, 高) 轉成目標尺寸。"""
    if not isinstance(pad, bool):
        raise ValueError("preview_pad 須為布林值")
    if size is None:
        if not pad:
            raise ValueError("--preview-no-pad 須搭配 --preview-size")
        return None
    if isinstance(size, str):
        parts = size.lower().split("x")
        if len(parts) not in (1, 2) or not all(p.isdecimal() for p in parts):
            raise ValueError("--preview-size 須為正整數或寬x高，例如 640 或 960x540")
        size = (int(parts[0]), int(parts[-1]))
    elif isinstance(size, int):
        size = (size, size)
    if not isinstance(size, tuple) or len(size) != 2 or any(type(n) is not int or n < 1 for n in size):
        raise ValueError("preview_size 須為正整數或兩個正整數 (寬, 高)")
    return size


def resize_preview(original, size):
    """兩組預覽共用等比縮放後的底圖，保留原圖給模型。"""
    if size is None:
        return original
    import cv2

    height, width = original.shape[:2]
    scale = min(size[0] / width, size[1] / height)
    resized = (max(1, round(width * scale)), max(1, round(height * scale)))
    if resized == (width, height):
        return original
    return cv2.resize(original, resized, interpolation=cv2.INTER_LINEAR)


def save_preview(original, names, rows, destination, kind, line_width, fill_alpha, preview_labels,
                 canvas_size=None):
    """以底圖實際寬高換算正規化座標，畫完再置中補邊。"""
    import cv2
    import numpy as np

    image = original.copy()
    height, width = image.shape[:2]
    stroke = line_width or max(2, round(min(height, width) / 420))
    shapes = []
    for class_id, values in rows:
        coords = np.array(values, dtype=float)
        if kind == "detection":
            cx, cy, w, h = coords
            left, right = cx - w / 2, cx + w / 2
            top, bottom = cy - h / 2, cy + h / 2
            coords = np.array([[left, top], [right, top], [right, bottom], [left, bottom]])
        points = np.rint(coords.reshape(-1, 2) * (width, height))
        points = points.clip((0, 0), (width - 1, height - 1)).astype(np.int32)
        shapes.append((points, class_id, COLORS[class_id % len(COLORS)]))

    if kind == "segmentation" and shapes and fill_alpha:
        overlay = image.copy()
        for points, _, color in shapes:
            cv2.fillPoly(overlay, [points], color)
        cv2.addWeighted(overlay, fill_alpha, image, 1 - fill_alpha, 0, dst=image)

    for points, _, color in shapes:
        cv2.polylines(image, [points], True, (20, 20, 20), stroke + 2, cv2.LINE_AA)
        cv2.polylines(image, [points], True, color, stroke, cv2.LINE_AA)
    if preview_labels != "none":
        occupied = []
        for points, class_id, color in shapes:
            text = str(class_id)
            name = str(names.get(class_id, ""))
            if preview_labels == "name" and name and name.isascii() and name != text:
                text += f" {name}"
            draw_tag(image, points, text, color, occupied)

    if canvas_size is not None:
        dw, dh = canvas_size[0] - width, canvas_size[1] - height
        if dw or dh:
            left, top = dw // 2, dh // 2
            image = cv2.copyMakeBorder(image, top, dh - top, left, dw - left,
                                       cv2.BORDER_CONSTANT, value=(114, 114, 114))

    destination.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"無法編碼預覽圖：{destination}")
    destination.write_bytes(encoded)


def validate_preview_options(line_width, fill_alpha, preview_labels, limit, classes):
    if line_width is not None and (not isinstance(line_width, int) or line_width < 1):
        raise ValueError("line_width 須為正整數")
    if not 0 <= fill_alpha <= 1:
        raise ValueError("fill_alpha 須介於 0 和 1")
    if preview_labels not in PREVIEW_LABELS:
        raise ValueError(f"preview_labels 須為 {', '.join(PREVIEW_LABELS)}")
    if limit is not None and (not isinstance(limit, int) or limit < 1):
        raise ValueError("limit 須為正整數")
    if classes is not None and (not classes or any(not isinstance(c, int) or c < 0 for c in classes)):
        raise ValueError("classes 須包含至少一個非負類別 ID")


def label_sources(mode, root, det_labels, seg_labels):
    if mode not in MODES:
        raise ValueError(f"mode 須為 {', '.join(MODES)}")
    if root is not None:
        if det_labels is not None or seg_labels is not None:
            raise ValueError("--from-labels 和 --det-labels、--seg-labels 請擇一使用")
        if root.is_file():
            raise ValueError("--from-labels 須指定輸出根目錄。單一 TXT 請用 --det-labels 或 --seg-labels")
        return {kind: root / folder for kind, folder in LABEL_DIRS.items() if mode in (kind, "both")}
    paths = {"detection": det_labels, "segmentation": seg_labels}
    sources = {kind: Path(path).expanduser().resolve() for kind, path in paths.items()
               if path is not None and mode in (kind, "both")}
    if not sources:
        raise ValueError(f"請提供與 {mode} 對應的 --from-labels、--det-labels 或 --seg-labels")
    return sources


def visualize_labels(
    data: str | Path,
    output_dir: str | Path = "auto_labels",
    *,
    from_labels: str | Path | None = None,
    det_labels: str | Path | None = None,
    seg_labels: str | Path | None = None,
    mode: str = "both",
    class_names: str | Path | None = None,
    classes: list[int] | None = None,
    line_width: int | None = None,
    fill_alpha: float = 0.2,
    preview_labels: str = "name",
    preview_size: int | tuple[int, int] | str | None = None,
    preview_pad: bool = True,
    recursive: bool = False,
    limit: int | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    verbose: bool = False,
) -> LabelStats:
    """只從既有 TXT 繪製 PNG。from_labels 為自動輸出根目錄，也可分別傳檔案或目錄。"""
    validate_preview_options(line_width, fill_alpha, preview_labels, limit, classes)
    preview_size = normalize_preview_size(preview_size, preview_pad)
    canvas_size = preview_size if preview_pad else None
    root = Path(from_labels).expanduser().resolve() if from_labels is not None else None
    sources = label_sources(mode, root, det_labels, seg_labels)
    output = Path(output_dir).expanduser().resolve()
    folders = {f"previews/{kind}": ".png" for kind in sources}
    jobs = plan_labels(data, output, folders, recursive, limit, overwrite, labels_root=root)
    for source in sources.values():
        if not source.exists():
            raise FileNotFoundError(f"找不到標註來源：{source}")
        if source.is_file() and (source.suffix.lower() != ".txt" or len(jobs) != 1):
            raise ValueError(f"單一 .txt 標註檔只能搭配一張圖片：{source}")

    names = {}
    if class_names is None and root is not None and (root / "classes.txt").is_file():
        class_names = root / "classes.txt"
    if class_names is not None:
        lines = Path(class_names).expanduser().read_text(encoding="utf-8-sig").splitlines()
        names = {index: name.strip() for index, name in enumerate(lines)}

    stats = LabelStats(len(jobs))
    with ExitStack() as stack:
        if not dry_run:
            try:
                import cv2
                import numpy as np
            except ModuleNotFoundError as exc:
                if exc.name in ("cv2", "numpy"):
                    raise ImportError("重畫預覽需要 NumPy 和 OpenCV，請執行 python -m pip install numpy opencv-python") from exc
                raise

            output.mkdir(parents=True, exist_ok=True)
            stage = Path(stack.enter_context(TemporaryDirectory(dir=output, prefix=".previews-")))
        for number, (image, relative) in enumerate(jobs.items(), 1):
            if verbose:
                print(f"[{number}/{stats.images}] {image}", file=sys.stderr)
            if not dry_run:
                original = cv2.imdecode(np.fromfile(str(image), dtype=np.uint8), cv2.IMREAD_COLOR)
                if original is None:
                    raise ValueError(f"無法讀取圖片：{image}")
                preview = resize_preview(original, preview_size)
            for kind, source in sources.items():
                label = source / relative if source.is_dir() else source
                rows = read_label_rows(label, kind)
                if classes is not None:
                    rows = [row for row in rows if row[0] in classes]
                if kind == "detection":
                    stats.boxes += len(rows)
                else:
                    stats.polygons += len(rows)
                if not dry_run:
                    target = stage / "previews" / kind / relative.with_suffix(".png")
                    save_preview(preview, names, rows, target, kind, line_width, fill_alpha,
                                 preview_labels, canvas_size)
        if not dry_run:
            publish_outputs(stage, output, folders, jobs, overwrite)
    return stats


def output_folders(mode, visualize):
    """回傳每個輸出子目錄的副檔名，供預檢、寫入及 CLI 共用。"""
    if mode not in MODES:
        raise ValueError(f"mode 須為 {', '.join(MODES)}")
    if visualize is True or visualize == "auto":
        visualize = mode
    elif visualize is False:
        visualize = "none"
    if visualize not in (*MODES, "none"):
        raise ValueError("visualize 須為 none、auto、detection、segmentation 或 both")
    if mode != "both" and visualize not in ("none", mode):
        raise ValueError(f"mode={mode} 無法產生 {visualize} 預覽，請調整 mode 或 visualize")
    folders = {folder: ".txt" for kind, folder in LABEL_DIRS.items() if mode in (kind, "both")}
    for kind in LABEL_DIRS:
        if visualize in (kind, "both"):
            folders[f"previews/{kind}"] = ".png"
    return folders


def polygon_rows(sam, result, class_ids, device, sam_conf, boxes_per_pass):
    """以偵測框提示 SAM，依每批的原始框索引還原類別。"""
    boxes = result.boxes.xyxy.tolist()
    rows = []
    for start in range(0, len(boxes), boxes_per_pass):
        prompts = boxes[start:start + boxes_per_pass]
        prediction = sam.predict(
            result.orig_img, bboxes=prompts, device=device, conf=sam_conf,
            save=False, verbose=False,
        )[0]
        if prediction.masks is None:
            continue
        # SAM 可能過濾低分遮罩，不能直接將剩餘輪廓與 class_ids 逐列配對。
        indices = prediction.boxes.cls.int().tolist()
        segments = prediction.masks.xyn
        if len(indices) != len(segments) or len(set(indices)) != len(indices):
            raise ValueError(f"{result.path} 的 SAM 遮罩與框索引無法配對")
        for index, segment in sorted(zip(indices, segments)):
            if not 0 <= index < len(prompts):
                raise ValueError(f"{result.path} 的 SAM 框索引超出範圍：{index}")
            points = segment.tolist()
            if len(points) < 3:
                continue
            coords = [v for x, y in points for v in (x, y)]
            if not all(0 <= v <= 1 for v in coords):
                raise ValueError(f"{result.path} 的 SAM 座標須介於 0 和 1")
            rows.append(f"{class_ids[start + index]} " + " ".join(f"{v:.8g}" for v in coords) + "\n")
    return rows


def auto_label(
    data: str | Path,
    output_dir: str | Path = "auto_labels",
    *,
    mode: str = "both",
    det_model: str | Path = "yolo26n.pt",
    sam_model: str | Path = "mobile_sam.pt",
    device: str = "",
    conf: float = 0.25,
    iou: float = 0.45,
    imgsz: int = 640,
    max_det: int = 300,
    classes: list[int] | None = None,
    sam_conf: float = 0.25,
    boxes_per_pass: int = 32,
    visualize: str | bool = "none",
    line_width: int | None = None,
    fill_alpha: float = 0.2,
    preview_labels: str = "name",
    preview_size: int | tuple[int, int] | str | None = None,
    preview_pad: bool = True,
    recursive: bool = False,
    limit: int | None = None,
    overwrite: bool = False,
    dry_run: bool = False,
    verbose: bool = False,
) -> LabelStats:
    """輸出 YOLO 標註和 classes.txt。visualize=True 跟隨 mode，也可指定預覽類型。"""
    folders = output_folders(mode, visualize)
    preview_kinds = [kind for kind in LABEL_DIRS if f"previews/{kind}" in folders]
    validate_preview_options(line_width, fill_alpha, preview_labels, limit, classes)
    preview_size = normalize_preview_size(preview_size, preview_pad)
    canvas_size = preview_size if preview_pad else None
    if not all(0 <= v <= 1 for v in (conf, iou, sam_conf)):
        raise ValueError("conf、iou、sam_conf 須介於 0 和 1")
    sizes = (imgsz, max_det, boxes_per_pass)
    if any(not isinstance(n, int) or n < 1 for n in sizes):
        raise ValueError("imgsz、max_det、boxes_per_pass 須為正整數")

    output = Path(output_dir).expanduser().resolve()
    jobs = plan_labels(data, output, folders, recursive, limit, overwrite)
    class_file = output / "classes.txt"
    check_target(class_file, overwrite=True)  # 可沿用同一份類別表，載入模型後再比對內容。
    for image in jobs:
        if "*" in str(image) or len(str(image).splitlines()) != 1:
            raise ValueError(f"Ultralytics 圖片清單不支援此路徑：{image!r}")
    stats = LabelStats(len(jobs))
    if dry_run:
        return stats

    try:
        from ultralytics import YOLO
    except ModuleNotFoundError as exc:
        if exc.name == "ultralytics":
            raise ImportError("自動標註需要 Ultralytics，請執行 python -m pip install ultralytics") from exc
        raise

    detector = YOLO(str(det_model))
    if detector.task != "detect":
        raise ValueError("det_model 請指定 YOLO 物件偵測模型（detect）")
    names = model_class_names(detector.names)
    if classes is not None:
        unknown = set(classes).difference(names)
        if unknown:
            raise ValueError(f"偵測模型沒有這些類別 ID：{sorted(unknown)}")
    # 不因 --classes 重新編號。缺號要留空行，讓第 i + 1 行對應原始 ID i。
    class_text = "".join(names.get(i, "") + "\n" for i in range(max(names) + 1))
    needs_class_file(class_file, class_text, overwrite)
    sam = None
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output, prefix=".auto-label-") as tmp, ExitStack() as cleanup:
        stage = Path(tmp)
        # 移走 txt 後 Ultralytics 會回報暫存區剩 0 份標註，僅略過本次暫存路徑的提示。
        logger = logging.getLogger("ultralytics")

        def keep_message(record):
            return record.levelno != logging.INFO or tmp not in record.getMessage()

        logger.addFilter(keep_message)
        cleanup.callback(logger.removeFilter, keep_message)
        manifest = stage / "images.txt"
        manifest.write_text("".join(f"{image}\n" for image in jobs), encoding="utf-8")
        # 每次只產生一張圖的 txt，立即移出 Ultralytics 的平面目錄，避免同名檔追加。
        results = detector.predict(
            source=str(manifest), stream=True, batch=1, device=device,
            conf=conf, iou=iou, imgsz=imgsz, max_det=max_det, classes=classes,
            save=False, save_txt="labels" in folders, save_conf=False,
            project=str(stage), name="predict", exist_ok=True, verbose=False,
        )
        pending = jobs.copy()
        for number, result in enumerate(results, 1):
            relative = pending.pop(Path(result.path), None)
            if relative is None:
                raise ValueError(f"模型回傳重複或不在清單內的圖片：{result.path}")
            if verbose:
                print(f"[{number}/{stats.images}] {result.path}", file=sys.stderr)
            class_ids = result.boxes.cls.int().tolist()
            stats.boxes += len(class_ids)
            if "labels" in folders:
                target = stage / "labels" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                if class_ids:
                    Path(f"{detector.predictor.txt_path}.txt").replace(target)
                else:
                    target.touch()
            if "labels-segment" in folders:
                rows = []
                if class_ids:
                    if sam is None:
                        from ultralytics import SAM

                        sam = SAM(str(sam_model))
                    rows = polygon_rows(sam, result, class_ids, device, sam_conf, boxes_per_pass)
                    if len(rows) < len(class_ids):
                        print(f"{result.path} 有 {len(class_ids)} 個框，取得 {len(rows)} 個有效多邊形",
                              file=sys.stderr)
                stats.polygons += len(rows)
                target = stage / "labels-segment" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text("".join(rows), encoding="utf-8")
            if preview_kinds:
                preview = resize_preview(result.orig_img, preview_size)
                for kind in preview_kinds:
                    rows = read_label_rows(stage / LABEL_DIRS[kind] / relative, kind)
                    target = stage / "previews" / kind / relative.with_suffix(".png")
                    save_preview(preview, names, rows, target, kind, line_width, fill_alpha,
                                 preview_labels, canvas_size)

        if pending:
            raise ValueError(f"有 {len(pending)} 張圖片無法讀取，例如 {next(iter(pending))}")
        # 推論期間可能有另一個批次更新了類別表，寫出標註前再次確認。
        write_classes = needs_class_file(class_file, class_text, overwrite)
        if write_classes:
            (stage / "classes.txt").write_text(class_text, encoding="utf-8")
        publish_outputs(stage, output, folders, jobs, overwrite)
        if write_classes:
            publish_file(stage / "classes.txt", class_file, overwrite)
    return stats


def add_common_arguments(parser):
    """自動標註與讀取既有標註時都可使用的參數。"""
    parser.add_argument("--data", required=True, type=Path, help="單張圖片或圖片資料夾")
    parser.add_argument("--output-dir", type=Path, default=Path("auto_labels"), help="輸出根目錄")
    parser.add_argument("--mode", choices=MODES, default="both", help="偵測框 labels/、多邊形 labels-segment/ 或兩者")
    parser.add_argument("--classes", type=int, nargs="+", metavar="ID", help="只保留指定的類別 ID，空格分隔")
    parser.add_argument("--preview-size", metavar="N|WxH",
                        help="預覽等比縮放並置中補灰邊，例如 640 或 960x540。省略時保留原尺寸")
    parser.add_argument("--preview-no-pad", action="store_true",
                        help="搭配 --preview-size 等比縮放，不補邊")
    parser.add_argument("--line-width", type=int, help="預覽線寬（像素），省略時依預覽內容尺寸調整")
    parser.add_argument("--fill-alpha", type=float, default=0.2, help="多邊形填色不透明度 0–1，0 只畫輪廓")
    parser.add_argument("--preview-labels", choices=PREVIEW_LABELS, default="name",
                        help="顯示類別 ID 與名稱、只顯示 ID 或不顯示文字")
    parser.add_argument("--recursive", action="store_true", help="包含子資料夾，保留相對路徑")
    parser.add_argument("--limit", type=int, help="只處理路徑排序後的前 N 張圖")
    parser.add_argument("--overwrite", action="store_true", help="允許更新本次輸出的同名檔案")
    parser.add_argument("--dry-run", action="store_true", help="檢查路徑及既有標註格式，不寫檔")
    parser.add_argument("--verbose", action="store_true", help="逐張顯示進度")


def add_label_arguments(parser):
    existing = parser.add_argument_group("讀取既有標註，只輸出預覽圖")
    existing.add_argument("--from-labels", type=Path, help="先前的輸出根目錄，含 labels/ 或 labels-segment/")
    existing.add_argument("--det-labels", type=Path, help="偵測框標註目錄或單一 .txt")
    existing.add_argument("--seg-labels", type=Path, help="多邊形標註目錄或單一 .txt")
    existing.add_argument("--class-names", type=Path, help="classes.txt，每行一個名稱，從 ID 0 開始")


def run_visualization(args):
    """讀取既有 TXT，僅輸出預覽圖。"""
    stats = visualize_labels(
        args.data, args.output_dir, from_labels=args.from_labels,
        det_labels=args.det_labels, seg_labels=args.seg_labels, mode=args.mode,
        class_names=args.class_names, classes=args.classes, line_width=args.line_width,
        fill_alpha=args.fill_alpha, preview_labels=args.preview_labels,
        preview_size=args.preview_size, preview_pad=not args.preview_no_pad,
        recursive=args.recursive, limit=args.limit, overwrite=args.overwrite,
        dry_run=args.dry_run, verbose=args.verbose,
    )
    action = "已檢查標註，未寫檔" if args.dry_run else "已重畫預覽"
    print(f"{action}，共 {stats.images} 張圖片、{stats.boxes} 個框、{stats.polygons} 個多邊形。")
    for kind in label_sources(args.mode, args.from_labels, args.det_labels, args.seg_labels):
        print(args.output_dir.expanduser().resolve() / "previews" / kind)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog="範例：python auto_label.py --data data/images --det-model best.pt "
               "--imgsz 960 --sam-model mobile_sam.pt --mode both --visualize --output-dir output",
    )
    add_common_arguments(parser)
    add_label_arguments(parser)
    parser.add_argument("--det-model", default="yolo26n.pt", help="YOLO 偵測權重名稱或路徑")
    parser.add_argument("--sam-model", default="mobile_sam.pt", help="SAM 權重名稱或路徑")
    parser.add_argument("--device", default="", help="例如 cpu、cuda、0、mps，省略則自動選擇")
    parser.add_argument("--conf", type=float, default=0.25, help="偵測信心門檻")
    parser.add_argument("--iou", type=float, default=0.45, help="IoU 門檻，僅在使用 NMS 時生效")
    parser.add_argument("--imgsz", type=int, default=640, help="YOLO 推論尺寸")
    parser.add_argument("--max-det", type=int, default=300, help="每張圖片最多保留的框數")
    parser.add_argument("--sam-conf", type=float, default=0.25, help="SAM 遮罩分數門檻")
    parser.add_argument("--boxes-per-pass", type=int, default=32, help="每次送給 SAM 的框數")
    parser.add_argument("--visualize", nargs="?", const="auto", choices=("none", "auto", *MODES),
                        help="另存預覽圖到 previews/。推論時預設關閉，讀取 TXT 時預設開啟")
    args = parser.parse_args()
    redraw = any((args.from_labels, args.det_labels, args.seg_labels))
    if args.class_names and not redraw:
        parser.error("--class-names 請搭配 --from-labels、--det-labels 或 --seg-labels")
    try:
        if redraw:
            if args.visualize == "none":
                parser.error("重畫模式會輸出預覽圖，請移除 --visualize none")
            if args.visualize in MODES and args.mode not in ("both", args.visualize):
                parser.error("--visualize 選擇的種類超出 --mode 的範圍")
            if args.visualize in MODES:
                args.mode = args.visualize
            return run_visualization(args)

        options = vars(args).copy()
        options["preview_pad"] = not options.pop("preview_no_pad")
        for name in ("from_labels", "det_labels", "seg_labels", "class_names"):
            options.pop(name)
        options["visualize"] = args.visualize or "none"
        stats = auto_label(**options)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"處理失敗：{exc}\n")
    if args.dry_run:
        print(f"預計處理 {stats.images} 張圖片，尚未推論或寫檔。")
    else:
        print(f"已處理 {stats.images} 張圖片，偵測到 {stats.boxes} 個框。")
        if args.mode != "detection":
            print(f"已輸出 {stats.polygons} 個多邊形。")
    output = args.output_dir.expanduser().resolve()
    print(output / "classes.txt")
    for folder in output_folders(args.mode, options["visualize"]):
        print(output / folder)


if __name__ == "__main__":
    main()
