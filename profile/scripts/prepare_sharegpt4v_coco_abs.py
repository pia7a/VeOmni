#!/usr/bin/env python3
"""Prepare ShareGPT4V COCO records with absolute image paths for VeOmni VLM training."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-json",
        type=Path,
        default=Path("/workspace/dataset/ShareGPT4V/sharegpt4v_instruct_gpt4-vision_cap100k.json"),
        help="Original ShareGPT4V JSON containing relative image paths in the image field.",
    )
    parser.add_argument(
        "--image-root",
        type=Path,
        default=Path("/workspace/dataset/ShareGPT4V"),
        help="Filesystem root used to check whether relative image paths exist.",
    )
    parser.add_argument(
        "--container-image-root",
        type=Path,
        default=Path("/workspace/dataset/ShareGPT4V"),
        help="Image root written into output JSON records.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path(
            "pretrain_runs/data/sharegpt4v_instruct_gpt4-vision_cap100k_coco_abs_share_full.json"
        ),
        help="Output JSON path with images=[absolute_path] records.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional summary JSON path. Defaults to <output-json>.summary.json.",
    )
    parser.add_argument(
        "--check-readable",
        action="store_true",
        help="Verify images with PIL.Image.verify in addition to checking file existence.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Optional limit for quick validation. 0 means process all records.",
    )
    return parser.parse_args()


def valid_conversations(sample: dict[str, Any]) -> bool:
    conversations = sample.get("conversations")
    if not isinstance(conversations, list) or len(conversations) < 2:
        return False
    if conversations[0].get("from") != "human":
        return False
    return any(isinstance(item, dict) and item.get("from") == "gpt" for item in conversations)


def image_is_readable(path: Path) -> bool:
    try:
        from PIL import Image

        with Image.open(path) as image:
            image.verify()
        return True
    except Exception:
        return False


def prepare_record(
    sample: dict[str, Any],
    *,
    image_root: Path,
    container_image_root: Path,
    check_readable: bool,
) -> tuple[dict[str, Any] | None, str | None]:
    if not valid_conversations(sample):
        return None, "bad_conversations"

    image_rel = sample.get("image")
    if not isinstance(image_rel, str) or not image_rel:
        return None, "missing_image"

    image_rel_path = Path(image_rel)
    check_path = image_rel_path if image_rel_path.is_absolute() else image_root / image_rel_path
    if not check_path.is_file():
        return None, "missing_file"
    if check_readable and not image_is_readable(check_path):
        return None, "unreadable_image"

    output_path = image_rel_path if image_rel_path.is_absolute() else container_image_root / image_rel_path
    prepared = dict(sample)
    prepared.pop("image", None)
    prepared.pop("image_path", None)
    prepared["images"] = [output_path.as_posix()]
    return prepared, None


def main() -> None:
    args = parse_args()
    with args.input_json.open("r", encoding="utf-8") as input_file:
        records = json.load(input_file)
    if not isinstance(records, list):
        raise TypeError(f"Expected a JSON list in {args.input_json}, got {type(records).__name__}")

    selected: list[dict[str, Any]] = []
    skipped: dict[str, int] = {}
    processed = 0
    for sample in records:
        if args.limit and processed >= args.limit:
            break
        processed += 1
        if not isinstance(sample, dict):
            skipped["non_object"] = skipped.get("non_object", 0) + 1
            continue
        prepared, reason = prepare_record(
            sample,
            image_root=args.image_root,
            container_image_root=args.container_image_root,
            check_readable=args.check_readable,
        )
        if prepared is None:
            assert reason is not None
            skipped[reason] = skipped.get(reason, 0) + 1
            continue
        selected.append(prepared)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_output = args.output_json.with_suffix(args.output_json.suffix + ".tmp")
    with tmp_output.open("w", encoding="utf-8") as output_file:
        json.dump(selected, output_file, ensure_ascii=False, separators=(",", ":"))
        output_file.write("\n")
    os.replace(tmp_output, args.output_json)

    summary_path = args.summary_json or args.output_json.with_suffix(args.output_json.suffix + ".summary.json")
    summary = {
        "input_json": str(args.input_json),
        "output_json": str(args.output_json),
        "image_root": str(args.image_root),
        "container_image_root": str(args.container_image_root),
        "input_records": len(records),
        "processed_records": processed,
        "selected_records": len(selected),
        "skipped_records": skipped,
        "check_readable": bool(args.check_readable),
    }
    with summary_path.open("w", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, ensure_ascii=False, indent=2)
        summary_file.write("\n")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
