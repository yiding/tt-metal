"""D33: request lists (token ids) for the decode routing capture. CPU only (tokenizer / official chat template).

Sets (all sampled at the recommended settings by the client):
  thinking / instruct : from validation/d20/workload.json (IFBench + math + code; thinking with a trace prefix)
  code                : new coding prompts, thinking on and off
  json                : structured-output prompts (short inputs), thinking off, plus vim-qa-8k (json reply, 8k context)
  chat                : multi-turn conversations, thinking off: turn 1 prompt + follow-up user turns (the client appends
                        the model's own reply, then the follow-up's token suffix)
  long                : docs-32k (tutorial, 32k context) and code-8k (explain + example) from acc-gate/prompts-262k.json
Writes workload33.json next to this file.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, "/data/q38fn-ws/d33-expert-cache")
from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate  # noqa: E402

OUT = Path(__file__).resolve().parent / "workload33.json"
CKPT = "/data/models/Qwen3.8-Flash-Next"

CODE = [
    "Write a thread-safe bounded blocking queue in C++17 with push, pop, try_pop and a timed pop, using a mutex and two "
    "condition variables. Include a small test program with two producers and three consumers.",
    "Implement a trie in TypeScript that supports insert, exact search, prefix search returning all completions sorted "
    "by frequency, and delete. Add unit tests with a common test framework.",
    "I have a pandas DataFrame with columns user_id, event, timestamp. Write code to compute, per user, the median time "
    "between consecutive 'login' events and the longest streak of consecutive days with at least one event. Explain "
    "edge cases.",
    "Write a Go HTTP server with two endpoints: POST /shorten that stores a URL and returns a short code, and GET "
    "/{code} that redirects. Use an in-memory map guarded by a RWMutex, validate input, and add graceful shutdown.",
    "Refactor this Python into idiomatic, typed, testable code and explain each change:\n\n"
    "def p(d):\n    r=[]\n    for k in d:\n        if d[k]['a']>10 and d[k]['t']=='x' or d[k]['t']=='y':\n"
    "            r.append((k,d[k]['a']*1.1))\n    r.sort(key=lambda x:-x[1])\n    return r[:5]\n",
    "Write a Python asyncio web crawler that fetches pages concurrently with a limit of 10 in-flight requests, respects "
    "robots.txt, stays on one domain, and deduplicates URLs. Explain the design.",
    "Implement Dijkstra's algorithm in Java for a graph given as an adjacency list, returning both distances and the "
    "path to a target. Then explain how to adapt it to A* with an admissible heuristic.",
    "Write a SQL schema for a library system (books, authors, members, loans, holds) with constraints and indexes, and "
    "queries for: overdue loans, the most borrowed authors last year, and members with holds ready for pickup.",
]

JSON_TEXT = [
    "Extract every person, organization and date from the text below and reply with only a JSON object with keys "
    "\"people\", \"organizations\" and \"dates\" (lists of strings).\n\nText: On 3 March 2024, Maria Lopez joined "
    "Northwind Analytics as chief data officer after nine years at the Global Health Institute. She will report to "
    "CEO Daniel Okafor. The company said on Tuesday that its Lisbon office, opened in June 2021, will double in size "
    "by the end of 2025, and that it had signed a research agreement with the University of Porto.",
    "Convert this recipe into a JSON object with keys \"title\", \"servings\", \"ingredients\" (list of objects with "
    "\"item\", \"quantity\", \"unit\") and \"steps\" (list of strings). Reply with JSON only.\n\nRecipe: Lemon garlic "
    "pasta for four. Boil 400 g spaghetti in salted water. Meanwhile warm 3 tablespoons olive oil and fry 4 sliced "
    "garlic cloves for one minute. Add the zest and juice of 1 lemon, 50 g butter and a pinch of chili flakes. Toss "
    "with the drained pasta, half a cup of pasta water and 40 g grated parmesan. Season and serve with parsley.",
    "Design a JSON Schema (draft 2020-12) for an e-commerce order: order id, customer (id, name, email), shipping "
    "address, line items (sku, quantity, unit price), currency, discounts, and status from a fixed set. Then give one "
    "valid example document. Reply with a single JSON object with keys \"schema\" and \"example\".",
    "Classify each of these customer messages by intent (one of: refund, shipping, account, product_question, "
    "complaint, other) and sentiment (positive, neutral, negative). Reply with only a JSON array of objects with keys "
    "\"id\", \"intent\", \"sentiment\".\n1. My package says delivered but it's not here.\n2. Love the new headphones, "
    "do they work with Android?\n3. I want my money back, the blender broke after two days.\n4. How do I change the "
    "email on my account?\n5. Third time I'm asking. Nobody answers. Terrible.\n6. Can I pay with a gift card?",
    "Produce a JSON object describing a 5-day study plan for learning basic linear algebra: keys \"days\" (list of "
    "objects with \"day\", \"topics\", \"exercises\" (list), \"hours\"), and \"resources\" (list of objects with "
    "\"title\", \"type\"). Reply with JSON only.",
]

CHAT = [
    ["I'm planning a 4-day trip to Kyoto in late autumn. What should I prioritize?",
     "Which of those can I do on a rainy day?",
     "Make me a day-by-day itinerary with rough times, keeping travel between places short.",
     "Now give me a packing list as a short bullet list."],
    ["Can you explain how public-key cryptography works, simply?",
     "How does that relate to HTTPS in my browser?",
     "What is a certificate authority, and what happens if one is compromised?",
     "Summarize the whole conversation in five bullet points."],
    ["I want to start running. I'm 40 and haven't exercised in years. How should I begin?",
     "My knees sometimes hurt when I walk downstairs. Should I change the plan?",
     "What should I eat before and after a run?",
     "Write the first two weeks as a table: day, activity, duration."],
    ["What's the difference between a list and a tuple in Python?",
     "When would a dataclass be better than both?",
     "Show me a dataclass for a 2D point with a method for distance, and frozen=True. Explain what frozen changes.",
     "How would I make it work with numpy arrays efficiently?"],
]


def main():
    template = Qwen38OfficialChatTemplate(CKPT)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(CKPT)

    def render(messages, thinking):
        return template.render(messages, enable_thinking=thinking).input_ids.reshape(-1).tolist()

    def user(text):
        return [{"role": "user", "content": text}]

    d20 = json.load(open("/data/q38fn-ws/validation/d20/workload.json"))
    acc = {p["label"]: p["prompt_token_ids"] for p in json.load(open("/data/q38fn-ws/validation/acc-gate/prompts-262k.json"))["prompts"]}
    code = []
    for i, text in enumerate(CODE):
        code.append({"name": f"code{i}t", "prompt": render(user(text), True)})
        code.append({"name": f"code{i}i", "prompt": render(user(text), False)})
    js = [{"name": f"json{i}", "prompt": render(user(t), False)} for i, t in enumerate(JSON_TEXT)]
    js.append({"name": "vim-qa-8k", "prompt": acc["vim-qa-8k"]})
    # follow-up suffix: the rendered two-turn conversation minus the rendered first turn (with a placeholder reply)
    chat = []
    for i, turns in enumerate(CHAT):
        first = render(user(turns[0]), False)
        follows = [tok("\n<|im_start|>user\n" + t + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                       add_special_tokens=False)["input_ids"] for t in turns[1:]]
        chat.append({"name": f"chat{i}", "prompt": first, "follows": follows})
    long = [{"name": "docs-32k", "prompt": acc["docs-32k"]}, {"name": "code-8k", "prompt": acc["code-8k"]}]
    out = {"thinking": d20["thinking"], "instruct": d20["instruct"], "code": code, "json": js, "chat": chat,
           "long": long}
    a = render(user("A") + [{"role": "assistant", "content": "B"}], False)
    out["_check"] = {"two_turn_tail": a[-12:]}
    json.dump(out, open(OUT, "w"))
    for k in ("code", "json", "chat", "long"):
        print(k, [(x["name"], len(x["prompt"])) for x in out[k]])
    print("follow0", chat[0]["follows"][0][:40])


if __name__ == "__main__":
    main()
