# -*- coding: utf-8 -*-
import argparse
import json
import math
from pathlib import Path
import re
import sys


BASE_DIR = Path(__file__).resolve().parent
PREDICTION_PATH = BASE_DIR / "student_submissions" / "111_张三_segmentation_predictions.json"
FILENAME_PATTERN = re.compile(r"[0-9]+_[^_\s]+_segmentation_predictions\.json")
CATEGORY_IDS = frozenset(range(1, 11))
REQUIRED_FIELDS = {"image_id", "category_id", "segmentation"}
ALLOWED_FIELDS = REQUIRED_FIELDS | {"score"}

TEST_IMAGE_IDS = frozenset({
    5, 7, 33, 34, 41, 47, 70, 71, 81, 90, 93, 99, 100,
    110, 119, 140, 142, 148, 160, 177, 189, 196, 203,
    211, 212, 223, 227, 232, 237, 247, 255, 256, 257,
    260, 279, 280, 282, 319, 324, 330, 356, 363, 391,
    394, 395, 396, 401, 405, 420, 422, 451, 472, 482,
    499, 503, 518, 531, 539, 561, 576, 582, 588, 595,
    603, 647,
})


class JsonFloat(float):
    """保留 JSON 数字原文，以检查 score 的小数位数。"""

    def __new__(cls, raw):
        value = super().__new__(cls, raw)
        value.raw = raw
        return value


def load_json(path):
    text = path.read_text(encoding="utf-8-sig")
    return json.loads(text, parse_float=JsonFloat), text


def is_number(value):
    try:
        return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
    except OverflowError:
        return False


def polygon_errors(segmentation, size):
    """返回相对于 segmentation 字段的错误位置和说明。"""
    if not isinstance(segmentation, list) or not segmentation:
        yield (), "segmentation 必须是非空的多边形数组 [[x1, y1, ...], ...]"
        return

    for index, polygon in enumerate(segmentation):
        if not isinstance(polygon, list) or len(polygon) < 6 or len(polygon) % 2:
            yield (index,), f"segmentation[{index}] 必须至少有三对 x、y 坐标"
            continue

        valid = True
        for offset, value in enumerate(polygon):
            limit = size[offset % 2] if size is not None else None
            if not is_number(value) or value < 0 or (limit is not None and value > limit):
                bounds = "非负有限数" if limit is None else f"[0, {limit}] 内的有限数"
                yield (index, offset), f"segmentation[{index}][{offset}] 必须是{bounds}"
                valid = False

        if valid:
            points = list(zip(polygon[::2], polygon[1::2]))
            try:
                twice_area = math.fsum(
                    x1 * y2 - x2 * y1
                    for (x1, y1), (x2, y2) in zip(points, points[1:] + points[:1])
                )
            except (OverflowError, ValueError):
                twice_area = math.inf
            if not math.isfinite(twice_area):
                yield (index,), f"segmentation[{index}] 的坐标数值过大"
            elif twice_area == 0:
                yield (index,), f"segmentation[{index}] 的多边形面积必须大于 0"


def validate_submission(data, image_sizes=None, *, strict=False):
    """返回记录、错误和有预测的图像 ID。"""
    # 批量评分兼容此前已收集的 COCO 对象。
    records = data.get("annotations") if isinstance(data, dict) and not strict else data
    if not isinstance(records, list):
        return [], [(None, "提交 JSON 的最外层须为预测数组")], set()

    errors = []
    seen_ids = set()
    for index, item in enumerate(records, 1):
        prefix = f"第 {index} 条预测"
        if not isinstance(item, dict):
            errors.append((index, f"{prefix}必须是对象"))
            continue

        missing = REQUIRED_FIELDS - item.keys()
        if missing:
            errors.append((index, f"{prefix}缺少字段 {', '.join(sorted(missing))}"))
        if strict:
            extra = item.keys() - ALLOWED_FIELDS
            if extra:
                errors.append((index, f"{prefix}包含多余字段 {', '.join(sorted(extra))}"))

        image_id = item.get("image_id")
        valid_id = type(image_id) is int and image_id in TEST_IMAGE_IDS
        if "image_id" in item:
            if not valid_id:
                errors.append((index, f"{prefix}的 image_id 必须是测试集中的整数 ID"))
            else:
                seen_ids.add(image_id)

        if "category_id" in item:
            category_id = item["category_id"]
            if type(category_id) is not int or category_id not in CATEGORY_IDS:
                errors.append((index, f"{prefix}的 category_id 必须是 1 至 10 的整数"))

        if "segmentation" in item:
            size = image_sizes[image_id] if image_sizes is not None and valid_id else None
            for _, message in polygon_errors(item["segmentation"], size):
                errors.append((index, f"{prefix}的 {message}"))

        if strict and "score" in item:
            score = item["score"]
            error = None
            if not is_number(score) or not 0 <= score <= 1:
                error = "必须是 [0, 1] 内的有限数值"
            elif re.fullmatch(r"-?\d+\.\d{3}", getattr(score, "raw", str(score))) is None:
                error = "必须保留 3 位小数，例如 0.950"
            if error:
                errors.append((index, f"{prefix}的 score {error}"))

    return records, errors, seen_ids


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prediction", type=Path, nargs="?", default=PREDICTION_PATH, help="待检查的预测 JSON")
    path = parser.parse_args(argv).prediction
    if not path.is_file():
        print(f"检查失败：文件不存在：{path}")
        return 1
    if FILENAME_PATTERN.fullmatch(path.name) is None:
        print("检查失败：文件名须为“学号_姓名_segmentation_predictions.json”")
        return 1

    try:
        data, _ = load_json(path)
        _, errors, seen_ids = validate_submission(data, strict=True)
        if errors:
            print(f"格式检查失败：{path}")
            for _, message in errors:
                print(f"- {message}")
            return 1
    except json.JSONDecodeError as error:
        print(f"检查失败：JSON 语法错误，第 {error.lineno} 行，第 {error.colno} 列：{error.msg}")
        return 1
    except UnicodeDecodeError:
        print("检查失败：文件必须使用 UTF-8 编码")
        return 1
    except (OSError, ValueError, RecursionError) as error:
        print(f"检查失败：{error}")
        return 1

    print("格式检查通过，可以提交。")
    missing_count = len(TEST_IMAGE_IDS - seen_ids)
    if missing_count:
        print(f"提示：{missing_count}/{len(TEST_IMAGE_IDS)} 张测试图像没有预测，其真实实例按漏检处理。")
    return 0


if __name__ == "__main__":
    sys.exit(main())

