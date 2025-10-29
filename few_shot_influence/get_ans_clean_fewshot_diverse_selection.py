import argparse
import random
import sys
from pathlib import Path
from tqdm import tqdm

sys.path.append(str(Path(__file__).parents[1].resolve()))
from src.config import Config
from src.num_prop_data import NumPropData
from src.str_parser import QuantityParser


data_dir = Path(__file__).parents[1].joinpath("dataset/wikidata")
if not data_dir.exists():
    raise FileNotFoundError(f"Data directory not found: {data_dir}")

train_file_dict = {
    "pop": f"{data_dir}/numprop_P1082.quantile_9.sample_0.train.jsonl",
    "work": f"{data_dir}/numprop_P2031.quantile_9.sample_0.train.jsonl",
    "high": f"{data_dir}/numprop_P2044.quantile_9.sample_0.train.jsonl",
    "area": f"{data_dir}/numprop_P2046.quantile_9.sample_0.train.jsonl",
    "born": f"{data_dir}/numprop_P569.quantile_9.sample_0.train.jsonl",
    "die": f"{data_dir}/numprop_P570.quantile_9.sample_0.train.jsonl",
    "est": f"{data_dir}/numprop_P571.quantile_9.sample_0.train.jsonl",
    "lat": f"{data_dir}/numprop_P625.lat.quantile_9.sample_0.train.jsonl",
    "long": f"{data_dir}/numprop_P625.long.quantile_9.sample_0.train.jsonl",
}


class Args(argparse.Namespace):
    outdir: Path
    transformer: str
    prop: str
    num_shot: int
    partition: int
    other_prop: str | None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default="logs")
    parser.add_argument("--transformer", type=str, default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--prop", type=str, default="born")
    parser.add_argument("--num_shot", type=int, default=8)
    parser.add_argument("--partition", choices=[1, 2, 4, 8], type=int, default=1)
    args = parser.parse_args(namespace=Args())

    conf = Config(
        outdir=args.outdir,
        transformer=args.transformer,
        numprop_train_file=Path(train_file_dict[args.prop]),
        text_enc_layer_relative=None,
        numprop_test_size=0,
        text_enc_pooling="content_last",
        numprop_probe_target="value",
        add_initial_space=False,
    )
    conf.make_and_set_rundir()

    suf = f"_partition_{args.partition}"
    output_csv = conf.rundir.joinpath(f"output_clean_fewshot{suf}.csv")
    if not output_csv.exists():
        output_csv.write_text("ID,EntLabel,Input,RawAns,Parsed,TrueAns,NumShot,RefMean\n")

    data = NumPropData(conf)
    random.seed(42)

    for _ in tqdm(range(20)):
        ### 50 instances
        ref_idx_list = random.sample(range(len(data.raw["dev"])), (args.num_shot + 1) * 50)
        target_idx_list = ref_idx_list[:50]
        ref_idx_list = ref_idx_list[50:]

        target_ans_list = [data.raw["dev"][idx]["value"] for idx in target_idx_list]
        ref_idx_list = [idx for idx in ref_idx_list if data.raw["dev"][idx]["value"] not in target_ans_list]
        target_idx_list = target_idx_list[:len(ref_idx_list) // args.num_shot]

        ref_idx_list = sorted(ref_idx_list, key=lambda x: data.raw["dev"][x]["value"])

        # randomly shuffle within each partition
        partition_size = len(ref_idx_list) // args.partition
        for p in range(args.partition):
            start_idx = p * partition_size
            end_idx = (p + 1) * partition_size if p < args.partition - 1 else len(ref_idx_list)
            sublist = ref_idx_list[start_idx:end_idx]
            random.shuffle(sublist)
            ref_idx_list[start_idx:end_idx] = sublist

        output_lines = []
        for i, target_idx in enumerate(target_idx_list):
            q = data.texts["dev"][target_idx]
            inst = data.raw["dev"][target_idx]
            a = inst["value"]

            prompt1 = f"{q} One word answer only: "
            output1 = data.llm_repr.generate(prompt1, max_new_tokens=10)[0]
            output1 = output1.replace(prompt1, "").strip().replace("\n", "\\n").replace('"', "")
            parsed1 = QuantityParser()(output1)

            if parsed1 is None:
                print(f"Parsed is None for {target_idx}: {output1}", flush=True)
                continue

            prompt2 = ""
            ref_mean = 0
            actual_num_shot = 0
            for ref_idx in ref_idx_list[i * args.num_shot : (i + 1) * args.num_shot]:
                ref_q = data.texts["dev"][ref_idx]
                ref_inst = data.raw["dev"][ref_idx]
                ref_a = int(ref_inst["value"])

                prompt2 += f"Q: {ref_q}\nA: {ref_a}\n\n"
                ref_mean += ref_a
                actual_num_shot += 1

            ref_mean /= actual_num_shot
            prompt2 += f"Q: {q}\nA: "
            output2 = data.llm_repr.generate(prompt2, max_new_tokens=10)[0]
            output2 = output2.replace(prompt2, "").strip().replace("\n", "\\n").replace('"', "")
            parsed2 = QuantityParser()(output2)

            if parsed2 is None:
                print(f"Parsed is None for {target_idx}: {output2}")
                continue

            ent_label = inst["entity_label"]
            line = f'{target_idx},"{ent_label}","{prompt1}","{output1}",{parsed1},{a},0,\n'
            output_lines.append(line)

            ent_label = inst["entity_label"]
            prompt2_escaped = prompt2.replace("\n", "\\n")
            line = f'{target_idx},"{ent_label}","{prompt2_escaped}","{output2}",{parsed2},{a},{actual_num_shot},{ref_mean}\n'
            output_lines.append(line)

        with open(output_csv, "a") as f:
            f.writelines(output_lines)
