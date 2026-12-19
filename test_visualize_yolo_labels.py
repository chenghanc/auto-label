"""測試單檔 YOLO TXT 繪圖工具，不需自動標註程式或模型套件。"""

import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

from visualize_yolo_labels import main, visualize_labels

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


@patch.dict(sys.modules, {"auto_label": None, "ultralytics": None, "torch": None})
class VisualizeLabelsTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.images = root / "images"
        self.images.mkdir()
        self.labels = root / "saved"
        self.det = self.labels / "labels"
        self.seg = self.labels / "labels-segment"
        self.det.mkdir(parents=True)
        self.seg.mkdir()
        self.out = root / "redrawn"

    @unittest.skipUnless(cv2 is not None, "預覽繪圖測試需要 OpenCV 和 NumPy")
    def test_standalone_cli(self):
        # 只複製工具本身，並以隔離模式執行，避免從工作區或 PYTHONPATH 載入其他程式。
        root = self.images.parent
        script = Path(__file__).with_name("visualize_yolo_labels.py")
        copyfile(script, root / script.name)
        original = np.zeros((80, 160, 3), dtype=np.uint8)
        (self.images / "a.png").write_bytes(cv2.imencode(".png", original)[1].tobytes())
        (self.det / "a.txt").write_text("1 0.25 0.5 0.3 0.5\n")
        (self.seg / "a.txt").write_text("2 0.6 0.2 0.9 0.2 0.9 0.8\n")
        result = subprocess.run(
            [sys.executable, "-I", "-B", script.name, "--data", "images", "--from-labels", "saved",
             "--mode", "both", "--output-dir", "redrawn", "--preview-labels", "none"],
            cwd=root, capture_output=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for kind in ("detection", "segmentation"):
            path = self.out / "previews" / kind / "a.png"
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(image.shape, original.shape)
            self.assertEqual(image[:, :80].any(), kind == "detection")
            self.assertEqual(image[:, 80:].any(), kind == "segmentation")

    @unittest.skipUnless(cv2 is not None, "預覽繪圖測試需要 OpenCV 和 NumPy")
    def test_cli_reads_class_names_and_filters(self):
        original = np.zeros((120, 240, 3), dtype=np.uint8)
        (self.images / "a.png").write_bytes(cv2.imencode(".png", original)[1].tobytes())
        (self.labels / "classes.txt").write_text("truck\nbottle\n")
        (self.det / "a.txt").write_text("\ufeff0 0.3 0.5 0.5 0.5\n\n1 0.8 0.5 0.3 0.5\n", encoding="utf-8")
        argv = ["visualize_yolo_labels.py", "--data", str(self.images), "--from-labels", str(self.labels),
                "--mode", "detection", "--classes", "0", "--output-dir", str(self.out)]
        with patch.object(sys, "argv", argv), patch("visualize_yolo_labels.draw_tag") as tag, redirect_stdout(StringIO()):
            main()
        tag.assert_called_once()
        self.assertEqual(tag.call_args[0][2], "0 truck")
        self.assertEqual(list(self.out.rglob("*.png")), [self.out / "previews/detection/a.png"])

    @unittest.skipUnless(cv2 is not None, "預覽繪圖測試需要 OpenCV 和 NumPy")
    def test_redraw_recursive_without_models(self):
        original = np.zeros((80, 160, 3), dtype=np.uint8)
        encoded = cv2.imencode(".png", original)[1].tobytes()
        for split in ("train", "val"):
            for folder in (self.images, self.det, self.seg):
                (folder / split).mkdir()
            (self.images / split / "圖.01.png").write_bytes(encoded)
            (self.det / split / "圖.01.txt").write_text("3 0.25 0.5 0.25 0.5\n" if split == "train" else "")
            (self.seg / split / "圖.01.txt").write_text("3 0.6 0.2 0.9 0.2 0.9 0.8\n" if split == "train" else "")
        inputs = {p: p.read_bytes() for p in self.images.parent.rglob("*") if p.is_file()}
        stats = visualize_labels(self.images, self.out, from_labels=self.labels, recursive=True)
        self.assertEqual((stats.images, stats.boxes, stats.polygons), (2, 1, 1))
        for kind in ("detection", "segmentation"):
            for split in ("train", "val"):
                path = self.out / "previews" / kind / split / "圖.01.png"
                image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
                self.assertEqual(image.shape, original.shape)
                self.assertEqual(image[:, :80].any(), split == "train" and kind == "detection")
                self.assertEqual(image[:, 80:].any(), split == "train" and kind == "segmentation")
        self.assertEqual({p: p.read_bytes() for p in inputs}, inputs)
        self.assertFalse(list(self.out.rglob("*.txt")))

    @unittest.skipUnless(cv2 is not None, "預覽繪圖測試需要 OpenCV 和 NumPy")
    def test_single_label_file_and_overwrite(self):
        image, label = self.images / "a.png", self.seg / "a.txt"
        image.write_bytes(cv2.imencode(".png", np.zeros((80, 80, 3), np.uint8))[1].tobytes())
        label.write_text("2 0.1 0.1 0.9 0.1 0.9 0.9\n")
        visualize_labels(image, self.out, seg_labels=label)
        preview = self.out / "previews/segmentation/a.png"
        self.assertEqual(list(self.out.rglob("*.png")), [preview])
        before = preview.read_bytes()
        with self.assertRaises(FileExistsError):
            visualize_labels(image, self.out, seg_labels=label)
        label.write_text("2 0.1 0.1 0.9 0.1\n")
        with self.assertRaises(ValueError):
            visualize_labels(image, self.out, seg_labels=label, overwrite=True)
        self.assertEqual(preview.read_bytes(), before)

    @unittest.skipUnless(cv2 is not None, "預覽繪圖測試需要 OpenCV 和 NumPy")
    def test_preview_letterbox_alignment(self):
        image = self.images / "a.png"
        (self.det / "a.txt").write_text("0 0.5 0.5 0.5 0.5\n")
        (self.seg / "a.txt").write_text("0 0.25 0.25 0.75 0.25 0.75 0.75\n")
        # 橫圖上下補邊、直圖左右補邊。兩種標註的上緣應與白色矩形對齊。
        for h, w, size, shape, x, y in ((160, 320, 160, (160, 160), 0, 40),
                                       (320, 160, (192, 160), (160, 192), 56, 0)):
            with self.subTest(size=size):
                original = np.zeros((h, w, 3), np.uint8)
                original[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 255
                image.write_bytes(cv2.imencode(".png", original)[1].tobytes())
                inputs = {p: p.read_bytes() for p in (image, self.det / "a.txt", self.seg / "a.txt")}
                visualize_labels(self.images, self.out, from_labels=self.labels, preview_size=size,
                                 preview_labels="none", fill_alpha=0, overwrite=True)
                for kind in ("detection", "segmentation"):
                    preview = cv2.imread(str(self.out / "previews" / kind / "a.png"))
                    self.assertEqual(preview.shape[:2], shape)
                    self.assertTrue((preview[0, 0] == 114).all())
                    content = preview[y : y + h // 2, x : x + w // 2]
                    cy, cx = h // 4, w // 4
                    self.assertTrue((content[0, 0] == 0).all())
                    self.assertTrue((content[cy, cx - 10] == 255).all())
                    colored = content.max(axis=2) != content.min(axis=2)
                    self.assertTrue(colored[cy // 2, cx])
                    self.assertEqual(colored[cy, cx // 2], kind == "detection")
                    self.assertEqual(colored[cy, cx], kind == "segmentation")
                self.assertEqual({p: p.read_bytes() for p in inputs}, inputs)

    @unittest.skipUnless(cv2 is not None, "預覽繪圖測試需要 OpenCV 和 NumPy")
    def test_cli_preview_without_padding(self):
        original = np.full((160, 80, 3), 45, np.uint8)
        (self.images / "a.png").write_bytes(cv2.imencode(".png", original)[1].tobytes())
        (self.det / "a.txt").write_text("")
        argv = ["visualize_yolo_labels.py", "--data", str(self.images), "--det-labels", str(self.det),
                "--preview-size", "320x192", "--preview-no-pad", "--output-dir", str(self.out)]
        with patch.object(sys, "argv", argv), redirect_stdout(StringIO()):
            main()
        preview = cv2.imread(str(self.out / "previews/detection/a.png"))
        self.assertEqual(preview.shape, (192, 96, 3))
        self.assertTrue((preview == 45).all())

    def test_dry_run_rejects_invalid_preview_size(self):
        (self.images / "a.jpg").write_bytes(b"mock")
        (self.det / "a.txt").write_text("")
        for size in (0, -1, (640, 0), (320, 240, 3)):
            with self.subTest(size=size), self.assertRaises(ValueError):
                visualize_labels(self.images, self.out, det_labels=self.det, preview_size=size, dry_run=True)
        self.assertFalse(self.out.exists())

    def test_dry_run_checks_labels(self):
        (self.images / "a.jpg").write_bytes(b"mock")
        label = self.det / "a.txt"
        with self.assertRaisesRegex(FileNotFoundError, r"a\.txt"):
            visualize_labels(self.images, self.out, det_labels=self.det, dry_run=True)
        label.write_text("1 0.5 0.5 0.4 0.4\n")
        visualize_labels(self.images, self.out, from_labels=self.labels, mode="detection", dry_run=True)
        for row in ("0 0.1 0.2", "0 nan 0.3 0.5 0.6", "0 0.4 1.2 0.1 0.2"):
            with self.subTest(row=row):
                label.write_text(f"1 0.5 0.5 0.4 0.4\n{row}\n")
                with self.assertRaisesRegex(ValueError, r"a\.txt.*2"):
                    visualize_labels(self.images, self.out, det_labels=self.det, dry_run=True)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
