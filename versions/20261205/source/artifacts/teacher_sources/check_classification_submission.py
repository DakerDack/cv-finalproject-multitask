# -*- coding: utf-8 -*-
"""检查分类预测格式，以及 image_id 是否与测试集一一对应。
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path


# ==================== 请填写文件位置 ====================
PREDICTION_PATH = Path(
    r"C:\Users\Legion\Desktop"
)
# ========================================================

CATEGORY_COUNT = 10
REQUIRED_FIELDS = {"image_id", "scores"}
FILENAME_PATTERN = re.compile(r"^[0-9]+_[^_\s]+_classification_predictions\.json$")
SCORE_PATTERN = re.compile(r"^(?:0\.\d{3}|1\.000)$")


EXPECTED_IMAGE_IDS = frozenset({
    5, 7, 33, 34, 41, 47, 70, 71, 81, 90, 93, 99, 100,
    110, 119, 140, 142, 148, 160, 177, 189, 196, 203,
    211, 212, 223, 227, 232, 237, 247, 255, 256, 257,
    260, 279, 280, 282, 319, 324, 330, 356, 363, 391,
    394, 395, 396, 401, 405, 420, 422, 451, 472, 482,
    499, 503, 518, 531, 539, 561, 576, 582, 588, 595,
    603, 647,
})

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def main(prediction_path=None):
    prediction_path = PREDICTION_PATH if prediction_path is None else Path(prediction_path)
    if not prediction_path.is_file():
        print(f"检查失败：文件不存在：{prediction_path}")
        return 1

    if FILENAME_PATTERN.fullmatch(prediction_path.name) is None:
        print("检查失败：文件名必须为“学号_姓名_classification_predictions.json”")
        print("示例：20230001_张三_classification_predictions.json")
        return 1

    try:
        raw_text = prediction_path.read_text(encoding="utf-8-sig")
        predictions = json.loads(raw_text)
        number_tokens = json.loads(raw_text, parse_float=str, parse_int=str)
    except json.JSONDecodeError as error:
        print(f"检查失败：JSON 语法错误，第 {error.lineno} 行，第 {error.colno} 列")
        return 1
    except UnicodeDecodeError:
        print("检查失败：文件必须使用 UTF-8 编码")
        return 1
    except OSError:
        print("检查失败：无法读取预测文件，请检查访问权限")
        return 1

    errors = []

    if not isinstance(predictions, list):
        errors.append("JSON 最外层必须是数组 []")
    else:
        image_ids = set()

        for index, item in enumerate(predictions, start=1):
            prefix = f"第 {index} 条记录"

            if not isinstance(item, dict):
                errors.append(f"{prefix}必须是对象 {{}}")
                continue

            missing = REQUIRED_FIELDS - set(item)
            extra = set(item) - REQUIRED_FIELDS

            if missing:
                errors.append(f"{prefix}缺少字段：{', '.join(sorted(missing))}")
            if extra:
                errors.append(f"{prefix}包含多余字段：{', '.join(sorted(extra))}")

            image_id = item.get("image_id")
            if isinstance(image_id, bool) or not isinstance(image_id, int):
                errors.append(f"{prefix}的 image_id 必须是整数")
            elif image_id in image_ids:
                errors.append(f"image_id={image_id} 重复")
            else:
                image_ids.add(image_id)

            scores = item.get("scores")
            if not isinstance(scores, list):
                errors.append(f"{prefix}的 scores 必须是数组")
                continue

            if len(scores) != CATEGORY_COUNT:
                errors.append(
                    f"{prefix}的 scores 必须有 10 个分数，当前有 {len(scores)} 个"
                )
                continue

            invalid_scores = [
                score
                for score in scores
                if (
                    isinstance(score, bool)
                    or not isinstance(score, (int, float))
                    or not math.isfinite(score)
                    or not 0 <= score <= 1
                )
            ]
            if invalid_scores:
                errors.append(
                    f"{prefix}包含非法分数，分数必须是 0 到 1 之间的数字"
                )

            token_item = number_tokens[index - 1]
            token_scores = token_item.get("scores") if isinstance(token_item, dict) else None
            if isinstance(token_scores, list) and len(token_scores) == CATEGORY_COUNT:
                invalid_decimal_positions = [
                    position
                    for position, token in enumerate(token_scores, start=1)
                    if not isinstance(token, str) or SCORE_PATTERN.fullmatch(token) is None
                ]
                if invalid_decimal_positions:
                    errors.append(
                        f"{prefix}的 scores 必须全部保留 3 位小数，"
                        f"不符合的位置：{invalid_decimal_positions}"
                    )

        missing_ids = sorted(EXPECTED_IMAGE_IDS - image_ids)
        extra_ids = sorted(image_ids - EXPECTED_IMAGE_IDS)
        if missing_ids:
            errors.append(f"缺少 {len(missing_ids)} 个测试图像的 image_id：{missing_ids}")
        if extra_ids:
            errors.append(f"存在 {len(extra_ids)} 个不属于测试集的 image_id：{extra_ids}")
        if len(predictions) != len(EXPECTED_IMAGE_IDS):
            errors.append(
                f"预测记录数量必须为 {len(EXPECTED_IMAGE_IDS)} 条，"
                f"当前有 {len(predictions)} 条；每个测试图像必须且只能出现一次"
            )

    if errors:
        print("提交检查失败：")
        for error in errors:
            print(f"- {error}")
        return 1

    print(
        f"检查通过：格式正确，{len(EXPECTED_IMAGE_IDS)} 个测试图像的 image_id "
        "全部一一对应（顺序不限），可以提交。"
    )
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="检查预测格式及测试图像 ID，不读取类别标签。")
    parser.add_argument("prediction_path", nargs="?", help="待检查的预测 JSON 文件路径")
    args = parser.parse_args()
    sys.exit(main(args.prediction_path))
