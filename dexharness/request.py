"""One request of an episode, whole, as it was sent (all but the token): python request.py <episode folder> <n> [--data]
A model request or a compaction request (requests.jsonl says which in "purpose").

The episode folder is the one that holds session.jsonl and requests.jsonl. Pictures are shown as the files they were sent from;
--data puts them back as the data they were sent as. The instructions and tools are checked against the hashes the request
recorded."""
import base64, hashlib, json, sys
from pathlib import Path


def rebuild(folder: Path, n: int, data: bool = False) -> dict:
    folder = folder.resolve(strict=True)
    def local(name):
        path = (folder / name).resolve(strict=True)
        if not path.is_relative_to(folder) or not path.is_file():
            raise ValueError("Expected a regular file inside the episode")
        return path

    lines = [json.loads(l) for l in local("session.jsonl").read_text().splitlines()]
    meta = next(l["payload"] for l in lines if l["type"] == "session_meta")
    tools = next(l["payload"]["tools"][0]["tools"] for l in lines if l["type"] == "response_item" and l["payload"].get("type") == "additional_tools")
    items = {l["n"]: l["payload"] for l in lines if l["type"] == "response_item" and "n" in l}
    with local("requests.jsonl").open() as requests:
        row = next(r for r in map(json.loads, requests) if r["n"] == n)
    numbers = [k for a, b in row["context"] for k in range(a, b + 1)] + row["more"]
    sha = lambda v: hashlib.sha256((v if isinstance(v, str) else json.dumps(v, sort_keys=True)).encode()).hexdigest()[:12]
    instructions = meta["base_instructions"]["text"]
    assert sha(instructions) == row["instructions"] and (row["tools"] is None or sha(tools) == row["tools"]), "the record does not match this request"

    def back(v):
        if isinstance(v, list): return [back(x) for x in v]
        if not isinstance(v, dict): return v
        if v.get("type") == "input_image" and "image_file" in v:
            rest = {k: x for k, x in v.items() if k not in ("image_file", "image_mime")}
            url = f"data:{v['image_mime']};base64,{base64.b64encode(local(v['image_file']).read_bytes()).decode()}" if data else v["image_file"]
            return {"type": "input_image", "image_url": url, **{k: x for k, x in rest.items() if k != "type"}}
        return {k: back(x) for k, x in v.items()}
    base = {"type": "message", "role": "developer", "content": [{"type": "input_text", "text": instructions}]}  # no `instructions` field
    # no `tools` field; the tools are the first input item, then the developer text once (model_api.Model.body)
    head = [{"type": "additional_tools", "role": "developer", "tools": [{"type": "namespace", "name": "functions", "description": "", "tools": tools}]}, base]
    body = {"model": row["fields"]["model"], "input": head + [back(items[k]) for k in numbers]}
    return {**body, **{k: v for k, v in row["fields"].items() if k != "model"}}


if __name__ == "__main__":
    print(json.dumps(rebuild(Path(sys.argv[1]), int(sys.argv[2]), "--data" in sys.argv[3:]), indent=1, ensure_ascii=False))
