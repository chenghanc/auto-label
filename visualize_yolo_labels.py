#!/usr/bin/env python3
"""將 YOLO TXT 的偵測框與分割多邊形分別畫在原圖副本上，只需 NumPy 和 OpenCV。"""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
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


def publish_outputs(stage, output, folders, jobs, overwrite):
    """全部處理成功後再更新正式輸出，保護處理期間新增的同名檔。"""
    for relative in jobs.values():
        for folder, suffix in folders.items():
            path = Path(folder) / relative.with_suffix(suffix)
            source = stage / path
            dest = output / path
            check_target(dest, overwrite)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if overwrite:
                source.replace(dest)
            else:
                with source.open("rb") as src, dest.open("xb") as dst:
                    copyfileobj(src, dst)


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


def add_common_arguments(parser):
    """設定圖片來源、繪圖樣式與輸出選項。"""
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
    """讀取既有 TXT，輸出預覽圖及統計。"""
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
        epilog="範例：python visualize_yolo_labels.py --data data/images --from-labels output --output-dir review",
    )
    add_common_arguments(parser)
    add_label_arguments(parser)
    args = parser.parse_args()
    if not any((args.from_labels, args.det_labels, args.seg_labels)):
        parser.error("請用 --from-labels 指定根目錄，或用 --det-labels、--seg-labels 指定標註來源")
    try:
        run_visualization(args)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"繪圖失敗：{exc}\n")


if __name__ == "__main__":
    main()
