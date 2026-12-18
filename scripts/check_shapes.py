"""Cross-check BF16 shard headers including persistent buffers and tied weights."""
from safetensors import safe_open
from pathlib import Path
from transformers import AutoModelForCausalLM,AutoConfig
import torch,json
with torch.device('meta'):
    model=AutoModelForCausalLM.from_config(AutoConfig.from_pretrained('data/model'),dtype=torch.bfloat16,attn_implementation='eager')
expected={k:list(v.shape) for k,v in model.state_dict().items()}
assert model.lm_head.weight is model.model.embed_tokens.weight
del expected['lm_head.weight']
files={}
for p in Path("data/model").glob('model-*.safetensors'):
    with safe_open(p,framework="pt",device="cpu") as f:
        for k in f.keys():
            sl=f.get_slice(k)
            assert sl.get_dtype()=='BF16' and k not in files
            files[k]=sl.get_shape()
print('Tensors',len(files),'expected',len(expected))
print('missing',list(expected.keys()-files.keys())[:5],'extra',list(files.keys()-expected.keys())[:5])
print('mismatches',[k for k in files if k in expected and files[k]!=expected[k]][:5])
assert files==expected
Path('environment/weight_shapes.json').write_text(json.dumps({'tensors':len(files),'parameters':model.num_parameters(),'dtype':'BF16','architecture':type(model).__name__,'matched':True}))
