"""Check the real installed generation API without sampling or loading a second model."""

import torch
from transformers import AutoModelForCausalLM, AutoConfig, GenerationConfig
from src.study import PARAMS

cfg = AutoConfig.from_pretrained("data/model")
with torch.device("meta"):
    model = AutoModelForCausalLM.from_config(
        cfg, attn_implementation="eager", dtype=torch.bfloat16
    )
model.generation_config = GenerationConfig.from_pretrained("data/model")
gc = GenerationConfig(max_new_tokens=12000, **PARAMS)
effective, kwargs = model._prepare_generation_config(gc)
model._validate_model_kwargs(kwargs)
assert (
    all(getattr(effective, k) == v for k, v in PARAMS.items())
    and effective.max_new_tokens == 12000
)
assert (
    model.num_parameters() == 7730531328
    and model.model.layers[5].self_attn.head_dim == 512
)
print(effective.to_json_string(use_diff=False))
