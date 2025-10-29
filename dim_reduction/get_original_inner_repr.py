from pathlib import Path
import argparse
import sys
from typing import Literal

import numpy as np
import torch

sys.path.append(str(Path(__file__).parents[1].resolve()))
from src.num_prop_data import (
    NumPropData,
    cached_property,
    combinations,
    concat_dict_values,
)
from src.config import Config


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


pred_id2column = {
    "P1082": "population",
    "P2031": "work_year",
    "P2044": "elevation",
    "P2046": "area",
    "P569": "birth_year",
    "P570": "death_year",
    "P571": "inception_year",
    "P625.long": "longitude",
    "P625.lat": "latitude",
}


class CommonDevNumPropData(NumPropData):
    @cached_property
    def raw(self):
        split_name2split = {split_name: self._load_raw_split(split_name) for split_name in ["train", "dev", "test"]}

        # Setup dev data same as train/test data
        pred_id = split_name2split["train"][0]["pred_id"]
        prop_column = pred_id2column[pred_id]

        dev_inst_list = split_name2split["dev"]
        dev_entity_id_list = []
        for inst in dev_inst_list:
            inst["pred_id"] = pred_id
            inst["value"] = inst[prop_column]
            dev_entity_id_list.append(inst["entity_id"])

        # Common dev data was produced by extracting the original dev/test data
        # We need to remove the dev instances from the test set for each entity
        old_test_inst_list = split_name2split["test"]
        new_test_inst_list = []
        for inst in old_test_inst_list:
            if inst["entity_id"] not in dev_entity_id_list:
                new_test_inst_list.append(inst)
                if len(new_test_inst_list) >= 1000:
                    break
        split_name2split["test"] = new_test_inst_list

        # Ensure no overlap between train/dev/test
        id_sets = [set(instance["entity_id"] for instance in split) for split in split_name2split.values()]
        for ids0, ids1 in combinations(id_sets, 2):
            overlap = ids0 & ids1
            if overlap:
                self.log(f"Overlap: {overlap}")
                raise ValueError("Overlapping instances found")

        return split_name2split

    def save_Xy(self, split_name: Literal["train", "dev", "test"]):
        if self.llm_repr.model.config.num_hidden_layers < 40:
            X, y = self.get_Xy(split_name)
            torch.save(X, self.conf.rundir / f"X_{split_name}.pt")
            np.save(self.conf.rundir / f"y_{split_name}.npy", y)
            return

        # Process 100 items at a time due to insufficient memory size
        instances = self.raw[split_name]
        batch_size = 100
        for i in range(0, len(instances), batch_size):
            self.log(f"Processing {i} to {i + batch_size} of {len(instances)} instances")

            data = concat_dict_values(instances[i : i + batch_size])
            y = self.transform(np.array(data["value"]).reshape(-1, 1))
            y = torch.tensor(y).float().numpy()

            texts = [self.verbalizer.verbalize(inst) for inst in instances[i : i + batch_size]]
            if self.conf.add_initial_space:
                texts = [" " + text for text in texts]
            texts_enc = self.llm_repr._texts_enc(texts)
            X = self.llm_repr.pool(texts_enc, instances=instances[i : i + batch_size])

            self.log(f"Tensor sizes {split_name}: X: {X.shape if X is not None else 'None'} y: {y.shape}")

            torch.save(X, self.conf.rundir / f"X_{split_name}_{i}-{i + batch_size}.pt")
            np.save(self.conf.rundir / f"y_{split_name}_{i}-{i + batch_size}.npy", y)


class Args(argparse.Namespace):
    outdir: Path
    transformer: str
    prop: str
    text_enc_pooling: str
    numprop_verbalizer: str


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", type=Path, default="logs")
    parser.add_argument("--transformer", type=str, default="meta-llama/Llama-3.1-8B")
    parser.add_argument("--prop", type=str, default="born")
    parser.add_argument("--text_enc_pooling", type=str, default="mention_last")
    parser.add_argument("--numprop_verbalizer", type=str, default="question")
    args = parser.parse_args(namespace=Args())

    if args.prop in ["born", "die", "work"]:
        dev_file = data_dir.parent.joinpath("cross_domain/dev_common_human_data.jsonl")
        if not dev_file.exists():
            raise FileNotFoundError(f"Dev file not found: {dev_file}")
    else:
        dev_file = data_dir.parent.joinpath("cross_domain/dev_common_geography_data.jsonl")
        if not dev_file.exists():
            raise FileNotFoundError(f"Dev file not found: {dev_file}")

    conf = Config(
        outdir=args.outdir,
        transformer=args.transformer,
        numprop_train_file=Path(train_file_dict[args.prop]),
        numprop_dev_file=dev_file,
        text_enc_layer_relative=None,
        numprop_test_size=None,  # limit to 1000 later in CommonDevNumPropData
        text_enc_pooling=args.text_enc_pooling,
        numprop_probe_target="value",
        numprop_verbalizer=args.numprop_verbalizer,
    )
    conf.make_and_set_rundir()

    data = CommonDevNumPropData(conf)
    data.save_Xy("train")
    data.save_Xy("dev")
    data.save_Xy("test")
