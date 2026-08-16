"""Shared OpenVLA/TCoT inference helpers for robot evaluations."""

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import tensorflow as tf
import torch
from PIL import Image
from transformers import AutoConfig, AutoImageProcessor, AutoModelForVision2Seq, AutoProcessor

from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor

ACTION_DIM = 7
DATE = time.strftime("%Y_%m_%d")
DATE_TIME = time.strftime("%Y_%m_%d-%H_%M_%S")
DEVICE = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
np.set_printoptions(formatter={"float": lambda x: f"{x:0.3f}"})

OPENVLA_V01_SYSTEM_PROMPT = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)


def _generated_sequences(output: Any) -> torch.Tensor:
    """Return sequences from either a Tensor or a transformers GenerateOutput."""
    return output.sequences if hasattr(output, "sequences") else output


def _prepare_image(obs: dict, center_crop: bool) -> Image.Image:
    image = Image.fromarray(obs["full_image"]).convert("RGB")
    if not center_crop:
        return image

    image_tensor = tf.convert_to_tensor(np.asarray(image))
    original_dtype = image_tensor.dtype
    image_tensor = tf.image.convert_image_dtype(image_tensor, tf.float32)
    image_tensor = crop_and_resize(image_tensor, crop_scale=0.9, batch_size=1)
    image_tensor = tf.clip_by_value(image_tensor, 0, 1)
    image_tensor = tf.image.convert_image_dtype(image_tensor, original_dtype, saturate=True)
    return Image.fromarray(image_tensor.numpy()).convert("RGB")


def get_scores_results(generate_output: Any) -> torch.Tensor:
    """Return the maximum token probability for each generated step except EOS."""
    scores = generate_output.scores if hasattr(generate_output, "scores") else generate_output["scores"]
    if not scores:
        return torch.empty(0)
    probabilities = torch.stack([torch.softmax(step_logits, dim=-1)[0] for step_logits in scores])
    return torch.max(probabilities[:-1], dim=-1).values


def get_vla(cfg):
    """Load a base OpenVLA model from ``cfg.pretrained_checkpoint``."""
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction)

    vla = AutoModelForVision2Seq.from_pretrained(
        cfg.pretrained_checkpoint,
        attn_implementation=getattr(cfg, "attn_implementation", "flash_attention_2"),
        torch_dtype=torch.bfloat16,
        load_in_8bit=cfg.load_in_8bit,
        load_in_4bit=cfg.load_in_4bit,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    if not cfg.load_in_8bit and not cfg.load_in_4bit:
        vla = vla.to(DEVICE)

    statistics_path = Path(cfg.pretrained_checkpoint) / "dataset_statistics.json"
    if statistics_path.is_file():
        vla.norm_stats = json.loads(statistics_path.read_text())
    return vla


def get_processor(cfg):
    """Load the processor, optionally from a separate ``processor_path``."""
    processor_path = getattr(cfg, "processor_path", None) or cfg.pretrained_checkpoint
    return AutoProcessor.from_pretrained(processor_path, trust_remote_code=True)


def crop_and_resize(image, crop_scale, batch_size):
    """Center-crop by area and resize to the OpenVLA input resolution."""
    assert image.shape.ndims in (3, 4)
    expanded_dims = image.shape.ndims == 3
    if expanded_dims:
        image = tf.expand_dims(image, axis=0)

    crop_size = tf.reshape(tf.clip_by_value(tf.sqrt(crop_scale), 0, 1), shape=(batch_size,))
    offsets = (1 - crop_size) / 2
    bounding_boxes = tf.stack([offsets, offsets, offsets + crop_size, offsets + crop_size], axis=1)
    image = tf.image.crop_and_resize(image, bounding_boxes, tf.range(batch_size), (224, 224))
    return image[0] if expanded_dims else image


def get_vla_action(vla, processor, base_vla_name, obs, task_label, unnorm_key, center_crop=False):
    """Generate one continuous OpenVLA action."""
    image = _prepare_image(obs, center_crop)
    if "openvla-v01" in str(base_vla_name):
        prompt = (
            f"{OPENVLA_V01_SYSTEM_PROMPT} USER: What action should the robot take to "
            f"{task_label.lower()}? ASSISTANT:"
        )
    elif "ecot" in str(base_vla_name):
        prompt = (
            f"{OPENVLA_V01_SYSTEM_PROMPT} USER: What action should the robot take to "
            f"{task_label.lower()}? ASSISTANT: TASK:"
        )
    else:
        prompt = f"In: What action should the robot take to {task_label.lower()}?\nOut:"

    inputs = processor(prompt, image).to(DEVICE, dtype=torch.bfloat16)
    torch.manual_seed(0)
    result = vla.predict_action(**inputs, unnorm_key=unnorm_key, do_sample=False, max_new_tokens=1024)
    return result[0] if isinstance(result, tuple) else result


def get_ecot_action(cfg, model, obs, task_label, processor=None, center_crop=False):
    """Generate an ECoT action while reusing the frozen reasoning prefix."""
    image = _prepare_image(obs, center_crop)
    prompt = f"In: What action should the robot take to {task_label.lower()}\nOut: "
    if model.freezing_cot:
        if model.time_frozen <= 0:
            model.frozen_prompt = model.base_prompt
            model.time_frozen = model.max_freezing_time
        model.time_frozen -= 1
        prompt += model.frozen_prompt

    inputs = processor(prompt, image).to(DEVICE, dtype=torch.bfloat16)
    torch.manual_seed(0)
    action, generated_ids = model.predict_action(
        **inputs, unnorm_key=cfg.unnorm_key, do_sample=False, max_new_tokens=1024
    )
    generated_text = processor.batch_decode(generated_ids[:, 1:-1])[0]
    if model.freezing_cot:
        frozen_prompt = generated_text.split("\nOut: ")[-1]
        separator = " MOVE REASONING: " if " MOVE REASONING: " in frozen_prompt else " GRIPPER POSITION: "
        model.frozen_prompt = frozen_prompt.split(separator)[0]
    return action


def get_tcot_action(cfg, model, obs, task_label, processor=None, center_crop=False, output_score=False, traj=None):
    """Generate a TCoT trajectory and action, optionally returning its confidence score."""
    image = _prepare_image(obs, center_crop)
    trajectory_prompts = {
        "global": "Please predict the gripper global trajectory and the action.",
        "local": "Please predict the gripper local trajectory and the action.",
        "globalv4": "Please predict the gripper global trajectory (x,y,depth,gripper_state) and the action.",
        "localv4": "Please predict the gripper local trajectory (x,y,depth,gripper_state) and the action.",
    }
    request = trajectory_prompts.get(traj, "Please predict the gripper trajectory and the action.")
    prompt = f"In: What action should the robot take to {task_label.lower()}? {request}\nOut: "

    if model.freezing_cot:
        if model.time_frozen <= 0:
            model.frozen_prompt = model.base_prompt
            model.time_frozen = model.max_freezing_time
        model.time_frozen -= 1
        prompt += model.frozen_prompt

    inputs = processor(prompt, image).to(DEVICE, dtype=torch.bfloat16)
    torch.manual_seed(0)
    action, generated_ids, generate_output = model.predict_action(
        **inputs,
        unnorm_key=cfg.unnorm_key,
        do_sample=False,
        max_new_tokens=512,
        return_dict_in_generate=True,
        output_scores=output_score,
    )
    generated_ids = _generated_sequences(generated_ids)
    generated_text = processor.batch_decode(generated_ids[:, 1:-1])[0]

    if model.freezing_cot:
        frozen_prompt = generated_text.split("\nOut: ")[-1].split(" Action: ")[0]
        model.frozen_prompt = frozen_prompt + " Action: "

    if output_score:
        return action, generated_text, torch.sum(get_scores_results(generate_output))
    return action, generated_text


def get_fine_action(cfg, model, obs, task_label, processor=None, center_crop=False):
    """Generate only an action from a TCoT-compatible model."""
    image = _prepare_image(obs, center_crop)
    prompt = f"In: What action should the robot take to {task_label.lower()}?\nOut:"
    inputs = processor(prompt, image).to(DEVICE, dtype=torch.bfloat16)
    torch.manual_seed(0)
    action, _, _ = model.predict_action(
        **inputs, unnorm_key=cfg.unnorm_key, do_sample=False, tcot_status=False
    )
    return action


def get_fine_action_withscore(cfg, model, obs, task_label, processor=None, center_crop=False):
    """Generate an action and the summed maximum-token confidence."""
    image = _prepare_image(obs, center_crop)
    prompt = f"In: What action should the robot take to {task_label.lower()}?\nOut:"
    inputs = processor(prompt, image).to(DEVICE, dtype=torch.bfloat16)
    torch.manual_seed(0)
    action, _, generate_output = model.predict_action(
        **inputs,
        unnorm_key=cfg.unnorm_key,
        do_sample=False,
        return_dict_in_generate=True,
        output_scores=True,
        tcot_status=False,
    )
    return action, torch.sum(get_scores_results(generate_output))


def get_failure_detection(cfg, model, obs, task_label=None, processor=None, center_crop=False):
    """Ask the TCoT model whether the terminal observation is successful."""
    image = _prepare_image(obs, center_crop)
    prompt = "In: This is the terminal frame, is this task completed successfully?\nOut:"
    inputs = processor(prompt, image).to(DEVICE, dtype=torch.bfloat16)
    torch.manual_seed(0)
    generated_ids = model.predict_action(
        **inputs,
        unnorm_key=cfg.unnorm_key,
        do_sample=False,
        tcot_status=False,
        fail_det=True,
    )
    return processor.batch_decode(generated_ids)[-1]
