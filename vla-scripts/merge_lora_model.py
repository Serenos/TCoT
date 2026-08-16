"""Merge a PEFT LoRA adapter into a base VLA checkpoint."""

import argparse
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForVision2Seq, AutoProcessor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vla-path", default="openvla/openvla-7b", help="Base model path or Hugging Face ID")
    parser.add_argument("--adapter-path", type=Path, required=True, help="LoRA adapter checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for the merged checkpoint")
    parser.add_argument("--dataset-statistics", type=Path, help="dataset_statistics.json produced during training")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Merging adapter {args.adapter_path} into {args.vla_path}")
    base_vla = AutoModelForVision2Seq.from_pretrained(
        args.vla_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    merged_vla = PeftModel.from_pretrained(base_vla, args.adapter_path).merge_and_unload()
    merged_vla.save_pretrained(args.output_dir)
    AutoProcessor.from_pretrained(args.vla_path, trust_remote_code=True).save_pretrained(args.output_dir)
    if args.dataset_statistics is not None:
        shutil.copy2(args.dataset_statistics, args.output_dir / "dataset_statistics.json")


if __name__ == "__main__":
    main()
