from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import os
import torch.distributed as dist

from transformers import AutoTokenizer, AutoModel
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode

from starVLA.training.trainer_utils import initialize_overwatch
from deployment.model_server.tools.image_tools import to_pil_preserve

from starVLA.model.framework.base_framework import baseframework
from starVLA.model.modules.action_model.LayerwiseFM_ActionHeader import (
    get_action_model,
    LayerwiseFlowmatchingActionHead,
)
from starVLA.training.trainer_utils.trainer_tools import resize_images
from starVLA.model.tools import FRAMEWORK_REGISTRY

logger = initialize_overwatch(__name__)
IGNORE_INDEX = -100

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = set(
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        split_img = resized_img.crop(box)
        processed_images.append(split_img)

    assert len(processed_images) == blocks

    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)

    return processed_images


def build_transform(input_size):
    return T.Compose(
        [
            T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
            T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
            T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class InternVLInterface(nn.Module):
    """
    Thin wrapper around InternVL3.5 model.

    We follow the same basic route as VLM4VLA:
      extract_feature(pixel_values)
      -> replace <IMG_CONTEXT> embeddings
      -> run language_model(inputs_embeds=...)
    """

    def __init__(self, model_path: str, input_size: int = 448):
        super().__init__()
        self.input_size = input_size

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            use_fast=False,
        )
        self.model = AutoModel.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            low_cpu_mem_usage=False,
        )

        # Match VLM4VLA / InternVL usage as closely as possible
        self.model.config.max_dynamic_patch = 1
        self.model.config.min_dynamic_patch = 1
        self.model.config.use_thumbnail = True

        self.model.img_context_token_id = self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")

    def build_internvl_inputs(self, images: List[List[Image.Image]], instructions: List[str]):
        """
        Args:
            images: [B, num_views], each item is a list of PIL.Image
            instructions: [B]

        Returns:
            dict:
                input_ids:      (B, L)
                attention_mask: (B, L)
                pixel_values:   (sum_views, 3, 448, 448)
        """
        device = next(self.model.parameters()).device
        transform = build_transform(self.input_size)
        num_image_token = self.model.num_image_token

        prompts = []
        all_pixel_values = []

        for views, instruction in zip(images, instructions):
            if not isinstance(views, (list, tuple)):
                views = [views]

            pixel_list = []
            for img in views:
                if not isinstance(img, Image.Image):
                    raise TypeError(f"Expected PIL.Image.Image, got {type(img)}")

                # Align with VLM4VLA handling
                processed = dynamic_preprocess(
                    img,
                    image_size=self.input_size,
                    use_thumbnail=True,
                    max_num=1,
                )
                pv = torch.stack([transform(x) for x in processed], dim=0)
                pixel_list.append(pv)

            pixel_values = torch.cat(pixel_list, dim=0)  # (num_views, 3, 448, 448)
            all_pixel_values.append(pixel_values)

            img_tags = "".join(
                [f"<img>{'<IMG_CONTEXT>' * num_image_token}</img>" for _ in views]
            )

            # Match VLM4VLA prompt template as closely as possible
            prompt = (
                "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
                f"<|im_start|>user\n{img_tags}{instruction}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
            prompts.append(prompt)

        enc = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=False,   # critical: never truncate IMG_CONTEXT
            add_special_tokens=False,
        )

        return {
            "input_ids": enc["input_ids"].to(device),
            "attention_mask": enc["attention_mask"].to(device),
            "pixel_values": torch.cat(all_pixel_values, dim=0).to(
                device=device, dtype=torch.bfloat16
            ),
        }

    def forward(
        self,
        input_ids,
        attention_mask,
        pixel_values,
        output_hidden_states=True,
        return_dict=True,
    ):
        """
        VLM4VLA-style multimodal forward:
          extract vision features -> replace IMG_CONTEXT embeddings -> run LM
        """
        vit_embeds = self.model.extract_feature(pixel_values)   # (sum_views, num_image_token, C)
        C = vit_embeds.shape[-1]

        input_embeds = self.model.language_model.get_input_embeddings()(input_ids).clone()

        selected = (input_ids == self.model.img_context_token_id)
        num_selected = int(selected.sum().item())
        num_vit = int(vit_embeds.numel() // C)

        assert num_selected == num_vit, (
            f"IMG_CONTEXT mismatch: selected={num_selected}, vit_tokens={num_vit}, "
            f"vit_shape={tuple(vit_embeds.shape)}, input_ids_shape={tuple(input_ids.shape)}"
        )

        input_embeds[selected] = vit_embeds.reshape(-1, C).to(input_embeds.dtype)

        outputs = self.model.language_model(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        return outputs


@FRAMEWORK_REGISTRY.register("InternPI")
class InternVL_PI(baseframework):
    """
    Multimodal vision-language-action model.

    Components:
      - InternVL3.5 interface for fused language/vision hidden states
      - Layer-wise cross DiT flow-matching action head

    Training / inference structure is intentionally aligned with starVLA QwenPI.
    """

    def __init__(self, config: Optional[dict] = None, **kwargs) -> None:
        super().__init__()
        self.config = config

        self.internvl_interface = InternVLInterface(
            model_path=config.framework.internvl.base_vlm,
            input_size=getattr(config.framework.internvl, "input_size", 448),
        )

        llm_cfg = self.internvl_interface.model.language_model.config
        num_vl_layers = llm_cfg.num_hidden_layers
        llm_hidden_size = llm_cfg.hidden_size

        logger.info(
            f"InternVL language model hidden_size={llm_hidden_size}, num_hidden_layers={num_vl_layers}"
        )

        # Sync config with actual backbone
        self.config.framework.internvl.vl_hidden_dim = llm_hidden_size
        self.config.framework.internvl.num_vl_layers = num_vl_layers
        self.config.framework.qwenvl.vl_hidden_dim = llm_hidden_size
        self.config.framework.qwenvl.num_vl_layers = num_vl_layers

        self.config.framework.action_model.hidden_size = llm_hidden_size
        self.config.framework.action_model.action_hidden_dim = llm_hidden_size
        self.config.framework.action_model.diffusion_model_cfg.cross_attention_dim = llm_hidden_size
        self.config.framework.action_model.diffusion_model_cfg.output_dim = llm_hidden_size

        self.action_model: LayerwiseFlowmatchingActionHead = get_action_model(config=self.config)

        self.future_action_window_size = config.framework.action_model.future_action_window_size
        self.past_action_window_size = config.framework.action_model.past_action_window_size
        self.chunk_len = self.past_action_window_size + 1 + self.future_action_window_size

        if getattr(config.trainer, "enable_gradient_checkpointing", False):
            self.internvl_interface.model.language_model.gradient_checkpointing_enable()

    def forward(self, examples: List[dict] = None, **kwargs) -> Tuple:
        batch_images = [example["image"] for example in examples]
        instructions = [example["lang"] for example in examples]
        actions = [example["action"] for example in examples]
        state = [example["state"] for example in examples] if "state" in examples[0] else None

        # if not hasattr(self, "_saved_debug_info"):
        #     example = examples[0]

        #     # save two views
        #     img0 = example["image"][0]
        #     img1 = example["image"][1]
        #     if not isinstance(img0, Image.Image):
        #         img0 = Image.fromarray(np.array(img0))
        #     if not isinstance(img1, Image.Image):
        #         img1 = Image.fromarray(np.array(img1))

        #     os.makedirs("/data/user_data/zhanqiug/internpi_debug", exist_ok=True)
        #     img0.save("/data/user_data/zhanqiug/internpi_debug/train_view0.png")
        #     img1.save("/data/user_data/zhanqiug/internpi_debug/train_view1.png")

        #     # print action stats
        #     a = np.asarray(example["action"], dtype=np.float32)   # (T, 7)
        #     np.save("/data/user_data/zhanqiug/internpi_debug/gt_actions.npy", a)
        #     print("Saved gt actions to /data/user_data/zhanqiug/internpi_debug/gt_actions.npy")
        #     print("=" * 80)
        #     print("Saved training views to /data/user_data/zhanqiug/internpi_debug/")
        #     print("action shape:", a.shape)
        #     print("first 10 actions:\n", a[:10])
        #     print("xyz   min:", a[:, :3].min(axis=0), "max:", a[:, :3].max(axis=0), "mean:", a[:, :3].mean(axis=0))
        #     print("rot   min:", a[:, 3:6].min(axis=0), "max:", a[:, 3:6].max(axis=0), "mean:", a[:, 3:6].mean(axis=0))
        #     print("grip  min:", a[:, 6].min(), "max:", a[:, 6].max(), "mean:", a[:, 6].mean())
        #     print("grip unique rounded:", np.unique(np.round(a[:, 6], 3))[:20])
        #     print("=" * 80)

        #     self._saved_debug_info = True

        # Step 1: InternVL input format
        intern_inputs = self.internvl_interface.build_internvl_inputs(
            images=batch_images,
            instructions=instructions,
        )

        # Step 2: InternVL encode in bf16
        with torch.autocast("cuda", dtype=torch.bfloat16):
            intern_outputs = self.internvl_interface(
                **intern_inputs,
                output_hidden_states=True,
                return_dict=True,
            )

            all_hidden = intern_outputs.hidden_states
            expected_layers = len(self.action_model.model.transformer_blocks)
            vl_embs_list = list(all_hidden[-expected_layers:])
            base_hidden = vl_embs_list[-1]

        # Step 3: Action expert in true fp32
        action_dtype = next(self.action_model.parameters()).dtype

        vl_embs_list_cast = [h.to(dtype=action_dtype) for h in vl_embs_list]

        actions = torch.tensor(
            np.array(actions), device=base_hidden.device, dtype=action_dtype
        )
        actions_target = actions[:, -(self.future_action_window_size + 1):, :]

        repeated_diffusion_steps = 2

        actions_target_repeated = actions_target.repeat(repeated_diffusion_steps, 1, 1)
        vl_embs_list_repeated = [
            h.repeat(repeated_diffusion_steps, 1, 1) for h in vl_embs_list_cast
        ]

        state_repeated = None
        if state is not None:
            state_t = torch.tensor(
                np.array(state), device=base_hidden.device, dtype=action_dtype
            )
            state_repeated = state_t.repeat(repeated_diffusion_steps, 1, 1)

        action_loss = self.action_model(
            vl_embs_list_repeated,
            actions_target_repeated,
            state_repeated,
        )

        return {"action_loss": action_loss}

    @torch.inference_mode()
    def predict_action(self, examples: List[dict] = None, **kwargs: str) -> np.ndarray:
        batch_images = [to_pil_preserve(example["image"]) for example in examples]
        instructions = [example["lang"] for example in examples]
        state = [example["state"] for example in examples] if "state" in examples[0] else None

        train_obs_image_size = getattr(self.config.datasets.vla_data, "image_size", None)
        if train_obs_image_size:
            batch_images = resize_images(batch_images, target_size=train_obs_image_size)

        # Step 1: InternVL input format
        intern_inputs = self.internvl_interface.build_internvl_inputs(
            images=batch_images,
            instructions=instructions,
        )

        # Step 2: InternVL encode in bf16
        with torch.autocast("cuda", dtype=torch.bfloat16):
            intern_outputs = self.internvl_interface(
                **intern_inputs,
                output_hidden_states=True,
                return_dict=True,
            )

            all_hidden = intern_outputs.hidden_states
            expected_layers = len(self.action_model.model.transformer_blocks)
            vl_embs_list = list(all_hidden[-expected_layers:])
            base_hidden = vl_embs_list[-1]

        # Step 3: Action expert predict in true fp32
        action_dtype = next(self.action_model.parameters()).dtype

        state_t = (
            torch.from_numpy(np.array(state)).to(base_hidden.device, dtype=action_dtype)
            if state is not None
            else None
        )

        vl_embs_list_cast = [h.to(dtype=action_dtype) for h in vl_embs_list]
        pred_actions = self.action_model.predict_action(vl_embs_list_cast, state_t)
        normalized_actions = pred_actions.detach().float().cpu().numpy()
        return {"normalized_actions": normalized_actions}