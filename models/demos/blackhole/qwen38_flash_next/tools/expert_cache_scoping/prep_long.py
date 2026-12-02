"""D33: run after prep_workload.py: long set = code-8k + docs-20k (docs-32k's first 20000 ids + its question tail) +
code-24k (code-128k's first 24000 ids + its tail): the 32704 launch cannot serve docs-32k with a long reply."""
import json
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained('/data/models/Qwen3.8-Flash-Next')
acc = {p["label"]: p["prompt_token_ids"] for p in json.load(open("/data/q38fn-ws/validation/acc-gate/prompts-262k.json"))["prompts"]}
w = json.load(open('workload33.json'))
for lab, keep in (("docs-32k", 20000), ("code-128k", 24000)):
    ids = acc[lab]
    k = next(k for k in range(len(ids) - 200, len(ids)) if t.decode(ids[k:]).lstrip("\n").startswith("---\nAbove"))
    w["long"].append({"name": f"{lab.split('-')[0]}-{keep // 1000}k", "prompt": ids[:keep] + ids[k:]})
w["long"] = [x for x in w["long"] if x["name"] != "docs-32k"]
json.dump(w, open('workload33.json', 'w'))
