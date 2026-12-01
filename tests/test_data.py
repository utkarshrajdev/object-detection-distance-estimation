import json

import cv2
import numpy as np

from robonav.data.bdd100k import convert_bdd100k
from robonav.data.coco import convert_coco
from robonav.data.nuimages import convert_nuimages
from robonav.data.yolo_format import parse_class_map, write_dataset_yaml, xyxy_to_yolo

NAMES = ["cone", "barrier", "stop_sign"]


def _img(path, w, h):
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.zeros((h, w, 3), np.uint8))


def _labels(root, split, stem):
    return (root / "labels" / split / f"{stem}.txt").read_text().split()


def test_xyxy_to_yolo_clips():
    assert xyxy_to_yolo(-10, 0, 50, 100, 100, 100) == (0.25, 0.5, 0.5, 1.0)


def test_coco(tmp_path):
    _img(tmp_path / "img/a.jpg", 200, 100)
    _img(tmp_path / "img/b.jpg", 200, 100)
    ann = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 200, "height": 100},
                   {"id": 2, "file_name": "b.jpg", "width": 200, "height": 100}],
        "categories": [{"id": 13, "name": "stop sign"}, {"id": 3, "name": "car"}],
        "annotations": [{"image_id": 1, "category_id": 13, "bbox": [50, 25, 20, 50], "iscrowd": 0},
                        {"image_id": 2, "category_id": 3, "bbox": [0, 0, 10, 10], "iscrowd": 0}],
    }
    (tmp_path / "inst.json").write_text(json.dumps(ann))
    out = tmp_path / "out"
    stats = convert_coco(tmp_path / "inst.json", tmp_path / "img", out, "train", parse_class_map(["stop sign=stop_sign"], NAMES), negatives=1)
    assert stats["images"] == 2
    assert _labels(out, "train", "coco_a") == ["2", "0.300000", "0.500000", "0.100000", "0.500000"]
    assert _labels(out, "train", "coco_b") == []          # negative / background image
    assert (out / "images/train/coco_a.jpg").exists()


def test_nuimages(tmp_path):
    _img(tmp_path / "samples/CAM/x.jpg", 1600, 900)
    meta = tmp_path / "v1.0-mini"
    meta.mkdir()
    (meta / "category.json").write_text(json.dumps([{"token": "c1", "name": "movable_object.trafficcone"},
                                                    {"token": "c2", "name": "vehicle.car"}]))
    (meta / "sample_data.json").write_text(json.dumps([{"token": "s1", "filename": "samples/CAM/x.jpg", "width": 1600,
                                                        "height": 900, "is_key_frame": True}]))
    (meta / "object_ann.json").write_text(json.dumps([{"sample_data_token": "s1", "category_token": "c1", "bbox": [800, 450, 816, 486]},
                                                      {"sample_data_token": "s1", "category_token": "c2", "bbox": [0, 0, 100, 100]}]))
    out = tmp_path / "out"
    cmap = parse_class_map(["movable_object.trafficcone=cone"], NAMES)
    convert_nuimages(meta, tmp_path, out, "val", cmap)
    lab = _labels(out, "val", "nuim_x")
    assert lab[0] == "0" and len(lab) == 5


def test_bdd100k_default_classes(tmp_path):
    _img(tmp_path / "img/f.jpg", 1280, 720)
    frames = [{"name": "f.jpg", "labels": [{"category": "traffic sign", "box2d": {"x1": 0, "y1": 0, "x2": 128, "y2": 72}},
                                           {"category": "drivable area", "poly2d": []}]}]
    (tmp_path / "det.json").write_text(json.dumps(frames))
    out = tmp_path / "out"
    convert_bdd100k(tmp_path / "det.json", tmp_path / "img", out, "train")
    assert _labels(out, "train", "bdd_f")[0] == "9"
    y = write_dataset_yaml(out, NAMES).read_text()
    assert "stop_sign" in y and "images/train" in y


def test_voc(tmp_path):
    from robonav.data.voc import convert_voc

    _img(tmp_path / "img/7.jpg", 400, 200)
    (tmp_path / "ann").mkdir()
    (tmp_path / "ann/7.xml").write_text(
        "<annotation><filename>7</filename><size><width>400</width><height>200</height></size>"
        "<object><name>trafficcone</name><bndbox><xmin>100</xmin><ymin>50</ymin><xmax>140</xmax><ymax>150</ymax></bndbox></object>"
        "</annotation>")
    out = tmp_path / "out"
    stats = convert_voc(tmp_path / "ann", tmp_path / "img", out, parse_class_map(["trafficcone=cone"], NAMES), val_fraction=0)
    assert stats["images_train"] == 1
    assert _labels(out, "train", "voc_7") == ["0", "0.300000", "0.500000", "0.100000", "0.500000"]


def test_yolo_import_remaps_and_keeps_negatives(tmp_path):
    from robonav.data.yolo_import import import_yolo

    _img(tmp_path / "im/a.jpg", 10, 10)
    _img(tmp_path / "im/b.jpg", 10, 10)
    (tmp_path / "lb").mkdir()
    (tmp_path / "lb/a.txt").write_text("11 0.5 0.5 0.2 0.2\n0 0.1 0.1 0.1 0.1\n")
    (tmp_path / "lb/b.txt").write_text("0 0.5 0.5 0.2 0.2\n")
    out = tmp_path / "out"
    stats = import_yolo(tmp_path / "im", tmp_path / "lb", out, "train", {11: 2}, prefix="c")
    assert stats["images"] == 1 and stats["negatives"] == 1
    assert _labels(out, "train", "c_a") == ["2", "0.500000", "0.500000", "0.200000", "0.200000"]
    assert _labels(out, "train", "c_b") == []
