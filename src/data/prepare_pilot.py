import re
from pathlib import Path

import pandas as pd


def build_pilot(folder):
    source = pd.read_parquet(folder / "public.parquet").set_index("id")
    responses = pd.read_json(folder / "responses.jsonl", lines=True)
    prompts = (folder / "prompts.md").read_text(encoding="utf-8")
    tasks = re.findall(r"^\| (P\d+) \| (\w+) \| (ru|en) \| (\w+) \|", prompts, re.M)
    rows = []
    for prompt_id, group_id, lang, mode in sorted(tasks):
        original = source.loc[group_id]
        replies = responses[responses.prompt_id == prompt_id]
        if replies.empty:
            continue
        if original.label != 0 or original.lang != lang or replies.generator.duplicated().any():
            raise ValueError(prompt_id)
        meta = dict(group_id=group_id, lang=lang, url=original.url, prompt_id=prompt_id, split="train")
        rows.append(dict(**meta, id=group_id, label=0, generator="human",
                         generation_type="original", text=original.text))
        prefix = ""
        if mode == "continue":
            task = re.search(rf"^{prompt_id} [^\n]+\n[^\n]+\n\n(.*?)\n\n(?=P\d+ )", prompts, re.M | re.S)
            if not task or not original.text.startswith(task[1] + "\n\n"):
                raise ValueError(prompt_id)
            prefix = task[1] + "\n\n"
        for reply in replies.itertuples():
            rows.append(dict(**meta, id=f"{prompt_id}_{reply.generator}", label=1,
                             generator=reply.generator, generation_type=mode, text=prefix + reply.response))
    df = pd.DataFrame(rows)
    if len(rows) != len(responses) + responses.prompt_id.nunique() or df.id.duplicated().any():
        raise ValueError("Unexpected pilot composition")
    df["length"] = df.text.str.len()
    return df


if __name__ == "__main__":
    folder = Path("data/input")
    pilot = build_pilot(folder)
    pilot.to_json(folder / "pilot.jsonl", orient="records", lines=True, force_ascii=False)
    print(pd.crosstab(pilot.generator, pilot.lang))
    print(pilot.pivot(index="prompt_id", columns="generator", values="length"))
    targets = pilot[pilot.label == 0].set_index("group_id").length
    generated = pilot[pilot.label == 1]
    ratio = generated.length / generated.group_id.map(targets)
    print("Within 15% of original:", ratio.between(0.85, 1.15).sum())
    print("Duplicates:", pilot.text.duplicated().sum())
    print("Headings:", pilot.text.str.contains(r"(?m)^#{1,6}\s").groupby(pilot.generator).sum())
