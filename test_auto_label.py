"""離線測試自動標註，不需安裝 Ultralytics 或下載權重。"""

import runpy
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from auto_label import auto_label, main, visualize_labels

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


class Array(list):
    def int(self):
        return self

    def tolist(self):
        return list(self)


class AutoLabelTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.images = Path(tmp.name) / "images"
        self.images.mkdir()
        self.output = Path(tmp.name) / "out"
        self.det = self.output / "labels"
        self.seg = self.output / "labels-segment"
        self.previews = self.output / "previews"
        self.classes_file = self.output / "classes.txt"
        self.orig_img = None
        self.yolo = Mock(task="detect", names={1: "a", 7: "b"})
        self.yolo.predict.side_effect = self.detect
        self.sam = Mock()
        self.api = SimpleNamespace(YOLO=Mock(return_value=self.yolo), SAM=Mock(return_value=self.sam))
        modules = patch.dict(sys.modules, {"ultralytics": self.api})
        modules.start()
        self.addCleanup(modules.stop)

    @staticmethod
    def mask(index):
        return [SimpleNamespace(
            boxes=SimpleNamespace(cls=Array([index])),
            masks=SimpleNamespace(xyn=[Array([[0.5, 0.5], [1, 0.5], [1, 1]])]),
        )]

    def detect(self, source, *, project, name, save_txt, save_conf, stream, **kwargs):
        self.assertTrue(stream)
        self.assertFalse(save_conf)
        for filename in Path(source).read_text(encoding="utf-8").splitlines():
            image = Path(filename)
            empty = image.parent.name == "val"
            ids = Array([] if empty else [1, 7])
            xyxy = Array([] if empty else [[0, 0, 50, 50], [50, 50, 100, 100]])
            if save_txt:
                base = Path(project) / name / "labels" / image.stem
                self.yolo.predictor.txt_path = base
                base.parent.mkdir(parents=True, exist_ok=True)
                if not empty:
                    with Path(f"{base}.txt").open("a", encoding="utf-8") as f:
                        f.write("1 0.25 0.25 0.5 0.5\n7 0.75 0.75 0.5 0.5\n")
            yield SimpleNamespace(path=filename, names=self.yolo.names,
                                  orig_img=image if self.orig_img is None else self.orig_img,
                                  boxes=SimpleNamespace(cls=ids, xyxy=xyxy))

    def run_standalone_cli(self, *args):
        root = self.images.parent
        script = copyfile(Path(__file__).with_name("auto_label.py"), root / "auto_label.py")
        result = subprocess.run(
            [sys.executable, "-I", "-B", script.name, "--data", "images", "--output-dir", "out", *args],
            cwd=root, capture_output=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        return script

    def test_standalone_dry_run_and_prediction(self):
        (self.images / "a.jpg").write_bytes(b"mock")
        script = self.run_standalone_cli("--dry-run", "--visualize", "both")
        self.assertFalse(self.output.exists())
        # 在同一個行程套用模擬模型，封鎖工作區的兩個模組，僅執行暫存副本。
        self.sam.predict.return_value = self.mask(0)
        with patch.dict(sys.modules, {"auto_label": None, "visualize_yolo_labels": None}):
            predict = runpy.run_path(str(script))["auto_label"]
            stats = predict(self.images, self.output, boxes_per_pass=1)
        self.assertEqual((stats.images, stats.boxes, stats.polygons), (1, 2, 2))
        for folder in (self.det, self.seg):
            self.assertEqual(len((folder / "a.txt").read_text().splitlines()), 2)

    @unittest.skipUnless(cv2 is not None, "預覽繪圖測試需要 OpenCV 和 NumPy")
    def test_standalone_redraw(self):
        original = np.zeros((80, 160, 3), dtype=np.uint8)
        (self.images / "a.png").write_bytes(cv2.imencode(".png", original)[1].tobytes())
        self.det.mkdir(parents=True)
        self.seg.mkdir()
        (self.det / "a.txt").write_text("1 0.25 0.5 0.3 0.5\n")
        (self.seg / "a.txt").write_text("7 0.6 0.2 0.9 0.2 0.9 0.8\n")
        self.run_standalone_cli("--from-labels", "out", "--preview-labels", "none")
        self.assertFalse(self.classes_file.exists())
        for kind in ("detection", "segmentation"):
            drawn = cv2.imread(str(self.previews / kind / "a.png"))
            self.assertEqual(drawn.shape, original.shape)
            self.assertEqual(drawn[:, :80].any(), kind == "detection")
            self.assertEqual(drawn[:, 80:].any(), kind == "segmentation")

    def test_both_recursive(self):
        for folder in ("train", "val"):
            (self.images / folder).mkdir()
            (self.images / folder / "圖.01.jpg").write_bytes(b"mock")
        # SAM 只保留第二個框，回傳的是框索引 1，原始類別為 7。
        self.sam.predict.return_value = self.mask(1)
        with redirect_stderr(StringIO()) as warnings:
            auto_label(self.images, self.output, recursive=True)
        self.assertIn("圖.01.jpg", warnings.getvalue())
        self.assertFalse(self.previews.exists())
        self.yolo.predict.assert_called_once()
        self.sam.predict.assert_called_once()
        boxes = (self.det / "train/圖.01.txt").read_text().splitlines()
        self.assertEqual([line.split()[0] for line in boxes], ["1", "7"])
        self.assertTrue(all(len(line.split()) == 5 for line in boxes))
        polygon = (self.seg / "train/圖.01.txt").read_text().split()
        self.assertEqual(polygon[0], "7")
        self.assertEqual(list(map(float, polygon[1:])), [0.5, 0.5, 1, 0.5, 1, 1])
        for folder in (self.det, self.seg):
            self.assertEqual((folder / "val/圖.01.txt").read_bytes(), b"")

    def test_preview_preflight(self):
        (self.images / "a.jpg").write_bytes(b"mock")
        for size in ("640x", "0x360", "-1", True, (640, 1.5)):
            with self.subTest(size=size), self.assertRaises(ValueError):
                auto_label(self.images, self.output, visualize=True, preview_size=size, dry_run=True)
        with self.assertRaises(ValueError):
            auto_label(self.images, self.output, visualize=True, preview_pad=False)
        self.assertFalse(self.output.exists())
        existing = self.previews / "segmentation/a.png"
        existing.parent.mkdir(parents=True)
        existing.write_bytes(b"manual")
        with self.assertRaises(FileExistsError):
            auto_label(self.images, self.output, visualize="both")
        with self.assertRaises(ValueError):
            auto_label(self.images, self.output, mode="detection", visualize="segmentation")
        auto_label(self.images, self.output, visualize="detection", dry_run=True)
        auto_label(self.images, self.output, visualize="both", overwrite=True, dry_run=True)
        self.api.YOLO.assert_not_called()
        self.assertEqual(existing.read_bytes(), b"manual")
        self.assertFalse(self.det.exists())

    def test_recursive_dry_run_skips_previews(self):
        (self.images / "a.jpg").write_bytes(b"mock")
        output = self.images / "generated"
        prior = output / "previews/detection/a.png"
        prior.parent.mkdir(parents=True)
        prior.write_bytes(b"old")
        stats = auto_label(self.images, output, recursive=True, visualize=True, overwrite=True, dry_run=True)
        self.assertEqual(stats.images, 1)
        self.assertEqual(prior.read_bytes(), b"old")
        self.api.YOLO.assert_not_called()

    @unittest.skipUnless(cv2 is not None, "預覽繪圖測試需要 OpenCV 和 NumPy")
    def test_independent_previews(self):
        original = np.full((100, 100, 3), (17, 28, 39), dtype=np.uint8)
        self.orig_img = original.copy()
        encoded = cv2.imencode(".png", original)[1].tobytes()
        for folder in ("train", "val"):
            (self.images / folder).mkdir()
            (self.images / folder / "圖.01.png").write_bytes(encoded)
        # 第一個框沒有遮罩。多邊形預覽的左上區域應保留原圖。
        self.sam.predict.return_value = self.mask(1)
        with redirect_stderr(StringIO()):
            auto_label(self.images, self.output, recursive=True, visualize="both", preview_labels="none")

        def read_preview(path):
            return cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)

        for kind in ("detection", "segmentation"):
            folder = self.previews / kind
            empty = read_preview(folder / "val/圖.01.png")
            np.testing.assert_array_equal(empty, original)
            drawn = read_preview(folder / "train/圖.01.png")
            self.assertEqual(drawn.shape, original.shape)
            # 左上框的下緣只在偵測圖中，右下三角形斜邊只在分割圖中。
            changed = np.any(drawn != original, axis=2)
            self.assertEqual(changed[45:55, 10:30].any(), kind == "detection")
            self.assertEqual(changed[70:80, 70:80].any(), kind == "segmentation")
        np.testing.assert_array_equal(self.orig_img, original)
        self.assertEqual((self.images / "train/圖.01.png").read_bytes(), encoded)
        self.yolo.predict.assert_called_once()

    @unittest.skipUnless(cv2 is not None, "預覽繪圖測試需要 OpenCV 和 NumPy")
    def test_select_preview(self):
        self.orig_img = np.zeros((100, 100, 3), dtype=np.uint8)
        (self.images / "a.jpg").write_bytes(cv2.imencode(".jpg", self.orig_img)[1].tobytes())
        self.sam.predict.return_value = self.mask(0)
        for mode, choice, kind in (("both", "detection", "detection"),
                                   ("both", "segmentation", "segmentation"),
                                   ("detection", "auto", "detection")):
            with self.subTest(mode=mode, visualize=choice):
                out = self.output / choice
                auto_label(self.images, out, mode=mode, visualize=choice, boxes_per_pass=1)
                self.assertEqual(list(out.rglob("*.png")), [out / "previews" / kind / "a.png"])

    @unittest.skipUnless(cv2 is not None, "預覽繪圖測試需要 OpenCV 和 NumPy")
    def test_preview_size_does_not_change_inference_or_labels(self):
        self.orig_img = np.full((100, 200, 3), 50, dtype=np.uint8)
        (self.images / "a.png").write_bytes(cv2.imencode(".png", self.orig_img)[1].tobytes())
        self.sam.predict.return_value = self.mask(0)
        baseline = self.output / "baseline"
        auto_label(self.images, baseline, imgsz=960, visualize=True, boxes_per_pass=1)
        argv = ["auto_label.py", "--data", str(self.images), "--output-dir", str(self.output),
                "--imgsz", "960", "--visualize", "--preview-size", "120", "--boxes-per-pass", "1"]
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
            main()
        self.assertEqual(self.yolo.predict.call_count, 2)
        self.assertEqual(self.yolo.predict.call_args.kwargs["imgsz"], 960)
        self.assertIs(self.sam.predict.call_args.args[0], self.orig_img)
        for relative in ("classes.txt", "labels/a.txt", "labels-segment/a.txt"):
            self.assertEqual((baseline / relative).read_bytes(), (self.output / relative).read_bytes())

        redraw = self.output / "redraw"
        visualize_labels(self.images, redraw, from_labels=self.output, preview_size=120, preview_pad=False)
        for kind in ("detection", "segmentation"):
            png = Path("previews") / kind / "a.png"
            self.assertEqual(cv2.imread(str(baseline / png)).shape, self.orig_img.shape)
            padded = cv2.imread(str(self.output / png))
            self.assertEqual(padded.shape, (120, 120, 3))
            self.assertTrue((padded[:30] == 114).all() and (padded[-30:] == 114).all())
            np.testing.assert_array_equal(padded[30:90], cv2.imread(str(redraw / png)))

    def test_all_modes_export_full_class_list_without_detections(self):
        # val 目錄的模擬推論不會偵測到物件，類別表仍須保留未選取的 ID。
        images = self.images / "val"
        images.mkdir()
        (images / "empty.jpg").write_bytes(b"mock")
        self.yolo.names = {7: "b", 0: "卡車", 1: "a"}
        for mode in ("detection", "segmentation", "both"):
            with self.subTest(mode=mode):
                out = self.output / mode
                stats = auto_label(images, out, mode=mode, classes=[7])
                self.assertEqual((stats.boxes, stats.polygons), (0, 0))
                names = (out / "classes.txt").read_text(encoding="utf-8").splitlines()
                self.assertEqual(names, ["卡車", "a", "", "", "", "", "", "b"])

    def test_class_list_reuse_and_overwrite(self):
        image = self.images / "a.jpg"
        image.write_bytes(b"mock")
        auto_label(image, self.output, mode="detection")
        original = self.classes_file.read_bytes()
        second = self.images / "b.jpg"
        second.write_bytes(b"mock")
        auto_label(second, self.output, mode="detection")
        self.assertEqual(self.classes_file.read_bytes(), original)

        self.yolo.names[7] = "changed"
        third = self.images / "c.jpg"
        third.write_bytes(b"mock")
        with self.assertRaisesRegex(FileExistsError, r"classes\.txt"):
            auto_label(third, self.output, mode="detection")
        self.assertEqual(self.classes_file.read_bytes(), original)
        self.assertFalse((self.det / "c.txt").exists())
        auto_label(third, self.output, mode="detection", overwrite=True)
        self.assertEqual(self.classes_file.read_text(encoding="utf-8").splitlines()[7], "changed")

    def test_detection_overwrite(self):
        (self.images / "a.jpg").write_bytes(b"mock")
        auto_label(self.images, self.output, mode="detection")
        self.api.SAM.assert_not_called()
        self.assertFalse(self.seg.exists())
        label = self.det / "a.txt"
        label.write_text("manual\n")
        with self.assertRaises(FileExistsError):
            auto_label(self.images, self.output, mode="detection")
        self.assertEqual(label.read_text(), "manual\n")
        auto_label(self.images, self.output, mode="detection", overwrite=True)
        self.assertEqual(len(label.read_text().splitlines()), 2)

    def test_segmentation_in_batches(self):
        (self.images / "a.png").write_bytes(b"mock")
        self.sam.predict.return_value = self.mask(0)
        auto_label(self.images, self.output, mode="segmentation", boxes_per_pass=1)
        self.assertFalse(self.det.exists())
        rows = (self.seg / "a.txt").read_text().splitlines()
        self.assertEqual([row.split()[0] for row in rows], ["1", "7"])

    def test_sam_failure_preserves_detection(self):
        (self.images / "a.jpg").write_bytes(b"mock")
        self.det.mkdir(parents=True)
        label = self.det / "a.txt"
        label.write_text("manual\n")
        self.classes_file.write_text("manual class\n", encoding="utf-8")
        self.sam.predict.return_value = self.mask(2)  # 只有索引 0、1
        with self.assertRaises(ValueError):
            auto_label(self.images, self.output, overwrite=True)
        self.assertEqual(label.read_text(), "manual\n")
        self.assertEqual(self.classes_file.read_text(encoding="utf-8"), "manual class\n")
        self.assertFalse(self.seg.exists())

    def test_stem_collision(self):
        for name in ("a.jpg", "a.png"):
            (self.images / name).write_bytes(b"mock")
        with self.assertRaises(ValueError):
            auto_label(self.images, self.output)
        self.api.YOLO.assert_not_called()

    def test_dry_run_and_empty_input(self):
        (self.images / "a.jpg").write_bytes(b"mock")
        (self.images / "b.jpg").touch()
        stats = auto_label(self.images, self.output, dry_run=True, limit=1)
        self.assertEqual(stats.images, 1)
        with self.assertRaisesRegex(ValueError, "b.jpg"):
            auto_label(self.images, self.output)
        self.api.YOLO.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_legacy_visualization_entry_points(self):
        (self.images / "a.jpg").write_bytes(b"mock")
        self.det.mkdir(parents=True)
        (self.det / "a.txt").write_text("0 0.5 0.5 0.25 0.25\n")
        stats = visualize_labels(self.images, self.output, det_labels=self.det, dry_run=True)
        self.assertEqual(stats.boxes, 1)
        argv = ["auto_label.py", "--data", str(self.images), "--det-labels", str(self.det),
                "--output-dir", str(self.output), "--dry-run"]
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()) as output:
            main()
        self.assertIn("1 個框", output.getvalue())
        self.assertFalse(self.classes_file.exists())
        self.api.YOLO.assert_not_called()
        self.api.SAM.assert_not_called()

    def test_label_created_during_prediction(self):
        (self.images / "a.jpg").write_bytes(b"mock")

        def predict(**kwargs):
            self.det.mkdir(parents=True)
            (self.det / "a.txt").write_text("manual\n")
            yield from self.detect(**kwargs)

        self.yolo.predict.side_effect = predict
        with self.assertRaises(FileExistsError):
            auto_label(self.images, self.output, mode="detection")
        self.assertEqual((self.det / "a.txt").read_text(), "manual\n")
        self.assertFalse(self.classes_file.exists())

    def test_class_file_created_during_prediction(self):
        (self.images / "a.jpg").write_bytes(b"mock")

        def predict(**kwargs):
            self.classes_file.write_text("manual\n", encoding="utf-8")
            yield from self.detect(**kwargs)

        self.yolo.predict.side_effect = predict
        with self.assertRaisesRegex(FileExistsError, r"classes\.txt"):
            auto_label(self.images, self.output, mode="detection")
        self.assertEqual(self.classes_file.read_text(encoding="utf-8"), "manual\n")
        self.assertFalse(self.det.exists())


if __name__ == "__main__":
    unittest.main()
