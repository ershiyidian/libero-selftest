from collections import deque
from dataclasses import dataclass
from pathlib import Path
import importlib.util
import os
import json
import sys
import numpy as np
import torch


@dataclass
class ContinuousChunk:
    step: int
    full_actions: np.ndarray
    tokens: np.ndarray
    context: np.ndarray


def load_source_module(name, path):
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def gripper_to_libero(actions):
    actions = np.asarray(actions, dtype=np.float32).copy()
    if actions.ndim != 2 or actions.shape[1] != 7 or not np.isfinite(actions).all():
        raise ValueError("Invalid unnormalized OFT action sequence")
    actions[:, 6] = -np.sign(2*actions[:, 6]-1)
    return actions


class OFTPolicy:
    def __init__(self, study, task, model_spec):
        self.study, self.task, self.spec = study, task, model_spec
        self.backend = model_spec['backend']
        self.queue = deque()
        self.execution_adapter = None
        self.device = torch.device('cuda:0')
        self.generator = torch.Generator(device=self.device)
        self.model = None
        if model_spec['dtype'] != 'bfloat16':
            raise ValueError("Both members of an OFT pair must use explicit bfloat16 inference")
        checkpoint = Path(model_spec['checkpoint']).resolve()
        if not checkpoint.is_dir():
            raise FileNotFoundError(checkpoint)
        if self.backend == 'ript_oft':
            self._load_ript(checkpoint)
        elif self.backend == 'simple_oft':
            self._load_simple(checkpoint)
        else:
            raise ValueError(self.backend)
        self.model.eval()

    def _load_ript(self, checkpoint):
        oft_root = Path(self.study['oft_code_root']).resolve()
        ript_root = Path(self.study['ript_code_root']).resolve()
        sys.path[:0] = [str(oft_root), str(ript_root)]
        import tensorflow as tf
        tf.config.set_visible_devices([], 'GPU')
        from ript.algos.rl_optimizers.openvla_oft_interface import OpenVLA_OFT_Policy
        from ript.env_runner.openvla_oft_libero_runner import get_vla_action_batch, prepare_observation
        header = Path(self.spec['scale_head']).resolve()
        if not header.is_file():
            raise FileNotFoundError(header)
        adapter = self.spec['adapter']
        if adapter is not None and not (Path(adapter)/'openvla_headers.pt').is_file():
            raise FileNotFoundError(Path(adapter)/'openvla_headers.pt')
        if adapter is not None:
            adapter = str(Path(adapter).resolve())
            adapter_cfg = json.loads((Path(adapter)/'adapter_config.json').read_text())
            if adapter_cfg['r'] != self.spec['lora_rank']:
                raise ValueError("Configured LoRA rank differs from the actual adapter")
        previous_directory = Path.cwd()
        # Official loader resolves model implementation files from the codebase root; resolve all paths before switching.
        try:
            os.chdir(oft_root)
            loaded = OpenVLA_OFT_Policy(
                pretrained_checkpoint=str(checkpoint), header_checkpoint=str(header),
                task_suite_name=self.task['suite'], lora_rank=self.spec['lora_rank'],
                lora_dropout=0., lora_adaptor_ckpt=adapter, device_id=0, seed=0,
                fix_scale_head=True)
        finally:
            os.chdir(previous_directory)
        self.ript_policy = loaded
        self.model = loaded.model
        self.predict_batch = get_vla_action_batch
        self.prepare_observation = prepare_observation

    def _load_simple(self, checkpoint):
        # Released model uses this environment variable to select the 8-step, 7-DoF LIBERO action specification.
        os.environ['ROBOT_PLATFORM'] = 'LIBERO'
        source_root = str(Path(self.study['simple_code_root']).resolve())
        if source_root not in sys.path:
            sys.path.insert(0, source_root)
        import tensorflow as tf
        from transformers import AutoModelForVision2Seq, AutoProcessor
        tf.config.set_visible_devices([], 'GPU')
        self.tf = tf
        self.libero_utils = load_source_module(
            'vbl_simple_libero_utils',
            Path(self.study['simple_code_root'])/'verl/utils/libero_utils.py')
        self.processor = AutoProcessor.from_pretrained(
            str(checkpoint), trust_remote_code=True, local_files_only=True)
        self.model = AutoModelForVision2Seq.from_pretrained(
            str(checkpoint), torch_dtype=torch.bfloat16,
            attn_implementation='sdpa', trust_remote_code=True,
            local_files_only=True, low_cpu_mem_usage=True).to(self.device)
        image_count = int(self.spec.get('num_images_in_input', 2))
        if image_count not in (1,2):
            raise ValueError('Simple LIBERO supports one external image or external+wrist images')
        self.model.vision_backbone.set_num_images_in_input(image_count)
        attention = self.model.language_model.model.layers[0].self_attn
        if type(attention).__name__ != 'LlamaSdpaAttention':
            raise TypeError(f"Expected the published OFT SDPA path, got {type(attention).__name__}")
        import inspect
        forward_source = inspect.getsource(attention.forward)
        if 'is_causal=False' not in forward_source:
            raise TypeError(
                f"Expected patched bidirectional SDPA attention from official fork, but {type(attention).__module__} is unpatched"
            )
        self.attention_class = f"{type(attention).__module__}.{type(attention).__name__}"
        statistics = checkpoint/'dataset_statistics.json'
        self.model.norm_stats = json.loads(statistics.read_text())
        if self.spec['unnorm_key'] not in self.model.norm_stats:
            raise ValueError("Explicit unnorm_key absent from this checkpoint")
        if not callable(self.model.generate_action_verl):
            raise TypeError("Expected the published SimpleVLA generate_action_verl API")

    def reset(self, seed, sampling, first_override=None):
        if first_override is not None:
            raise ValueError("OFT does not implement QueST token overrides")
        self.queue.clear()
        self.generator.manual_seed(seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.model.eval()

    def set_execution_context(self, applied, pending):
        return None

    def _simple_image(self, image):
        from PIL import Image
        from verl.workers.rollout.rob_rollout import center_crop_image
        return center_crop_image(Image.fromarray(image).convert('RGB'))

    def _simple_inputs(self, observation, language):
        utils = self.libero_utils
        prompt = f"In: What action should the robot take to {language.lower()}?\nOut:"
        images = [utils.get_libero_image(observation, 224)]
        if self.spec.get('num_images_in_input', 2) == 2:
            images.append(utils.get_libero_wrist_image(observation, 224))
        features = [self.processor(prompt, self._simple_image(image), return_tensors='pt')
                    for image in images]
        ids = features[0]['input_ids'].to(self.device)
        attention = features[0]['attention_mask'].to(self.device)
        if ids[0,-1].item() != 29871:
            ids = torch.cat([ids, ids.new_full((1,1),29871)], dim=1)
            attention = torch.cat([attention, attention.new_ones((1,1))],dim=1)
        pixels = torch.cat([f['pixel_values'] for f in features],dim=1).to(self.device)
        return {'input_ids': ids, 'attention_mask': attention, 'pixel_values': pixels}

    def _simple_actions(self, observation, language):
        inputs = self._simple_inputs(observation, language)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            actions, tokens = self.model.generate_action_verl(
                **inputs,
                proprio=None, padding_idx=self.processor.tokenizer.pad_token_id,
                do_sample=self.spec['do_sample'], temperature=self.spec['temperature'],
                unnorm_key=self.spec['unnorm_key'])
        actions = np.asarray(actions, dtype=np.float32).reshape(-1,7)
        tokens = tokens.detach().cpu().numpy().reshape(-1)
        return actions, tokens

    @torch.inference_mode()
    def act(self, observation, task_id, step):
        if self.queue:
            return self.queue.popleft(), None
        if task_id != self.task['task_id']:
            raise ValueError("Policy task does not match environment")
        if self.backend == 'ript_oft':
            p = self.ript_policy
            observed, _ = self.prepare_observation(observation, 224)
            result = self.predict_batch(
                p.cfg, p.model, p.processor, [observed], self.task['language'],
                action_head=p.action_head, proprio_projector=p.proprio_projector,
                scale_head=p.scale_head, use_film=False,
                use_laplace_sampling=self.spec['laplace_sampling'],
                scale_factor=self.spec['scale_factor'])
            actions = np.asarray(result[0][0], dtype=np.float32).reshape(-1,7)
            # Continuous-action models do not produce discrete skill tokens; empty array marks N/A.
            tokens = np.empty(0,dtype=np.int64)
        else:
            actions, tokens = self._simple_actions(observation, self.task['language'])
        actions = gripper_to_libero(actions)
        if len(actions) < 8:
            raise ValueError(f"OFT predicted {len(actions)} actions, fewer than the execution window")
        self.queue.extend(a.copy() for a in actions[1:8])
        chunk = ContinuousChunk(step, actions, tokens, np.empty(0,dtype=np.float32))
        return actions[0].copy(), chunk

    def close(self):
        if self.model is not None:
            try:
                self.model.to('cpu')
            except Exception:
                pass
            self.model = None
        if hasattr(self, 'ript_policy') and self.ript_policy is not None:
            self.ript_policy = None
