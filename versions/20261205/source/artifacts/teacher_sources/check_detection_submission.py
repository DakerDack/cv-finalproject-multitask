# -*- coding: utf-8 -*-
"""检查目标检测预测 JSON 的基本格式 + 整体一致性。

无需读取标注文件，测试集的 65 个 image_id 已内置在 TEST_IMAGE_IDS 中：
  - 预测文件中所有 image_id 必须属于测试集
  - 所有 category_id ∈ [1, 10]
  - bbox 必须为长度 4 的 [x, y, w, h]，各分量非负有限，不允许 0 面积框
  - score ∈ [0, 1] 且保留 3 位小数
  - 空数组 [] 合法（表示模型对全部测试图像都未给出预测）
  - 内容错误报告原文件的行号、列号、记录序号及字段名

运行方式：
    python check_detection_submission.py "学号_姓名_detection_predictions.json"
也可以修改下方 PREDICTION_PATH 后直接运行脚本。
更换测试集时，需要同步修改 TEST_IMAGE_IDS。
"""

import argparse
from bisect import bisect_right
import json
import math
import re
import sys
from pathlib import Path


# ==================== 路径占位符(按需修改) ====================
PREDICTION_PATH = Path("check_detection/student_submissions/111_张三_detection_predictions.json")  # 例如 outputs/20230001_张三_detection_predictions.json
# ================================================================

TEST_IMAGE_IDS = frozenset({
    5, 7, 33, 34, 41, 47, 70, 71, 81, 90, 93, 99, 100,
    110, 119, 140, 142, 148, 160, 177, 189, 196, 203,
    211, 212, 223, 227, 232, 237, 247, 255, 256, 257,
    260, 279, 280, 282, 319, 324, 330, 356, 363, 391,
    394, 395, 396, 401, 405, 420, 422, 451, 472, 482,
    499, 503, 518, 531, 539, 561, 576, 582, 588, 595,
    603, 647,
})

CATEGORY_MIN = 1
CATEGORY_MAX = 10
REQUIRED_FIELDS = {"image_id", "category_id", "bbox", "score"}
FILENAME_PATTERN = re.compile(r"^[0-9]+_[^_\s]+_detection_predictions\.json$")
BBOX_LEN = 4
REQUIRED_DECIMALS = 3  # score 必须保留 3 位小数

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _is_number(value) -> bool:
    """JSON 数值类型，且是有限数；排除 bool。"""
    try:
        return (
            not isinstance(value, bool)
            and isinstance(value, (int, float))
            and math.isfinite(value)
        )
    except OverflowError:
        return False


class _JsonFloat(float):
    """保留 JSON 数字原文，仅在检查 score 小数位时使用。"""

    def __new__(cls, raw_text):
        value = super().__new__(cls, raw_text)
        value.raw_text = raw_text
        return value


class _JsonLocations:
    """在 JSON 语法校验后索引原文位置，支持换行、转义字段名和嵌套数组。"""

    def __init__(self, text):
        self.line_starts = [0] + [m.end() for m in re.finditer(r"\n", text)]
        self.values = {}
        self.keys = {}
        # 字符串必须作为完整 token，避免把字符串内的括号、逗号误当成结构。
        tokens = iter(re.finditer(r'"(?:[^"\\]|\\.)*"|[{}\[\]:,]|[^\s{}\[\]:,]+', text))

        def visit(token, path):
            self.values[path] = token.start()
            if token.group() == "{":
                key_token = next(tokens)
                if key_token.group() == "}":
                    return
                while True:
                    key = json.loads(key_token.group())
                    child = path + (key,)
                    self.keys[child] = key_token.start()
                    next(tokens)  # 冒号
                    visit(next(tokens), child)
                    if next(tokens).group() == "}":
                        break
                    key_token = next(tokens)
            elif token.group() == "[":
                item_token = next(tokens)
                if item_token.group() == "]":
                    return
                index = 0
                while True:
                    visit(item_token, path + (index,))
                    if next(tokens).group() == "]":
                        break
                    index += 1
                    item_token = next(tokens)

        visit(next(tokens), ())

    def describe(self, path=(), key=False):
        positions = self.keys if key else self.values
        position = positions[path]
        line = bisect_right(self.line_starts, position)
        column = position - self.line_starts[line - 1] + 1
        return f"第 {line} 行，第 {column} 列"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path, nargs="?", default=PREDICTION_PATH,
                        help="待检查的预测 JSON 路径")
    prediction_path = parser.parse_args(argv).prediction
    if not prediction_path.is_file():
        print(f"检查失败：文件不存在：{prediction_path}")
        return 1

    if FILENAME_PATTERN.fullmatch(prediction_path.name) is None:
        print("检查失败：文件名必须为“学号_姓名_detection_predictions.json”")
        print("示例：20230001_张三_detection_predictions.json")
        return 1

    # 读原始文本,用于小数位精确检查
    try:
        raw_text = prediction_path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as error:
        line = error.object[:error.start].count(b"\n") + 1
        print(f"检查失败：第 {line} 行包含非法 UTF-8 字节，文件必须使用 UTF-8 编码")
        return 1
    except OSError as error:
        print(f"检查失败：无法读取预测文件：{error}")
        return 1

    # JSON 语法校验
    try:
        predictions = json.loads(raw_text, parse_float=_JsonFloat)
    except json.JSONDecodeError as error:
        print(f"检查失败：JSON 语法错误，第 {error.lineno} 行，第 {error.colno} 列：{error.msg}")
        return 1

    locations = _JsonLocations(raw_text)
    errors = []
    warnings = []

    # ---------- 单条记录检查 ----------
    if not isinstance(predictions, list):
        errors.append(f"{locations.describe()}：JSON 最外层必须是数组 []")
    else:
        # 用于整体一致性检查
        seen_image_ids: set[int] = set()

        for index, item in enumerate(predictions, start=1):
            prefix = f"第 {index} 条记录"
            record_path = (index - 1,)

            def report(message, field=None, component=None, key=False):
                path = record_path
                if field is not None:
                    path += (field,)
                if component is not None:
                    path += (component,)
                errors.append(f"{locations.describe(path, key=key)}：{prefix}{message}")

            if not isinstance(item, dict):
                report("必须是对象 {}")
                continue

            missing = REQUIRED_FIELDS - set(item)
            extra = set(item) - REQUIRED_FIELDS

            if missing:
                report(f"缺少字段：{', '.join(sorted(missing))}（位置为该记录的起始处）")
            for field in sorted(extra):
                report(f"包含多余字段：{field}", field, key=True)

            # image_id
            if "image_id" in item:
                image_id = item["image_id"]
                if isinstance(image_id, bool) or not isinstance(image_id, int):
                    report("的 image_id 必须是整数", "image_id")
                else:
                    seen_image_ids.add(image_id)
                    if image_id not in TEST_IMAGE_IDS:
                        report(f"的 image_id={image_id} 不在测试集", "image_id")

            # category_id
            if "category_id" in item:
                category_id = item["category_id"]
                if isinstance(category_id, bool) or not isinstance(category_id, int):
                    report("的 category_id 必须是整数", "category_id")
                elif not (CATEGORY_MIN <= category_id <= CATEGORY_MAX):
                    report(f"的 category_id={category_id} 超出范围 [{CATEGORY_MIN}, {CATEGORY_MAX}]",
                           "category_id")

            # bbox
            if "bbox" in item:
                bbox = item["bbox"]
                if not isinstance(bbox, list):
                    report("的 bbox 必须是数组", "bbox")
                elif len(bbox) != BBOX_LEN:
                    report(f"的 bbox 必须是长度 {BBOX_LEN} 的数组 [x, y, w, h]，当前长度 {len(bbox)}",
                           "bbox")
                else:
                    for component, (name, value) in enumerate(zip(("x", "y", "width", "height"), bbox)):
                        if not _is_number(value) or value < 0:
                            report(f"的 bbox[{component}]（{name}）必须是非负有限数，当前值={value!r}",
                                   "bbox", component)
                        elif component >= 2 and value == 0:
                            report(f"的 bbox[{component}]（{name}）必须为正数，当前值={value}",
                                   "bbox", component)

            # score
            if "score" in item:
                score = item["score"]
                if not _is_number(score):
                    report("的 score 必须是有限数字", "score")
                elif not (0 <= score <= 1):
                    report(f"的 score={score} 必须在 [0, 1]", "score")
                elif re.fullmatch(rf"-?\d+\.\d{{{REQUIRED_DECIMALS}}}",
                                  getattr(score, "raw_text", str(score))) is None:
                    report(f"的 score 必须保留 {REQUIRED_DECIMALS} 位小数"
                           "（如 0.500 / 0.999 / 1.000），不能使用整数或科学计数法", "score")

        # 检测任务允许一张图没有预测框，不要求逐图提交占位记录。
        missing_count = len(TEST_IMAGE_IDS - seen_image_ids)
        if missing_count:
            warnings.append(
                f"测试集中有 {missing_count}/{len(TEST_IMAGE_IDS)} 张图像没有预测框；"
                "这不影响格式通过，评分时会按漏检处理实际存在的目标"
            )

        # 提示：是否完全空预测
        if not predictions:
            warnings.append("预测为空数组 []，请确认模型确实未输出任何预测")

    if errors:
        print(f"格式检查失败：{prediction_path}")
        for error in errors:
            print(f"- {error}")
        if warnings:
            print()
            print("提示：")
            for w in warnings:
                print(f"- {w}")
        return 1

    print("格式检查通过，可以提交。")
    if warnings:
        print()
        print("提示（非阻塞）：")
        for w in warnings:
            print(f"- {w}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
