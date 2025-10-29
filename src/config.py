import json
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path
from typing import Callable


@dataclass
class Config:
    seed: int = 42
    transformer: str = "meta-llama/Llama-2-7b-hf"

    text_enc_layer: int | None = None
    text_enc_layer_relative: float | None = None

    numprop_verbalizer: str = "question"  # "question", "mention"
    add_initial_space: bool = True
    text_enc_pooling: str = "mean_mention"  # "mention_last", ...

    max_seq_len: int = 48
    trf_enc_batch_size: int = 8

    numprop_train_file: Path = Path("none")
    numprop_dev_file: Path = Path("none")
    numprop_test_file: Path = Path("none")
    numprop_train_size: int | None = None
    numprop_dev_size: int | None = None
    numprop_test_size: int | None = None

    numprop_probe_target: str = "value"  # "value", "value_power" ...
    numprop_paraphrase_idx: int = 0  # 0 ~ 4

    outdir: Path = Path("out")
    runid: str = str(datetime.now().strftime("%Y%m%d_%H%M%S%f"))
    rundir: Path = Path("out") / runid

    def __post_init__(self):
        if self.text_enc_layer is not None and self.text_enc_layer_relative is not None:
            raise ValueError(
                "Both text_enc_layer and text_enc_layer_relative cannot be set at the same time."
            )
        if self.text_enc_layer is None and self.text_enc_layer_relative is None:
            print("No layer specified, attempting to get all layers.")

        self.runid = str(datetime.now().strftime("%Y%m%d_%H%M%S%f"))
        self.rundir = self.outdir / self.runid

        if self.numprop_train_file == Path("none"):
            raise ValueError(
                "numprop_train_file must be set to a valid file path."
            )

        if self.numprop_dev_file == Path("none"):
            if "global_dev" in self.numprop_train_file.name:
                self.numprop_dev_file = self.numprop_train_file
            else:
                self.numprop_dev_file = self.numprop_train_file.parent / (
                    self.numprop_train_file.name.replace("train", "dev")
                )

        if self.numprop_test_file == Path("none"):
            if "global_dev" in self.numprop_train_file.name:
                self.numprop_test_file = self.numprop_train_file
            else:
                self.numprop_test_file = self.numprop_train_file.parent / (
                    self.numprop_train_file.name.replace("train", "test")
                )

    def make_and_set_rundir(self, log: Callable[[str], None] | None = None):
        self.rundir.mkdir(parents=True, exist_ok=True)
        if log:
            log(f"Created rundir at {self.rundir}")

        initalized_fields = {
            field.name: getattr(self, field.name)
            for field in fields(self)
            if field.init
        }
        ordered_configs = {**initalized_fields, **asdict(self)}

        def convert(obj):
            if isinstance(obj, Path):
                return str(obj)
            raise TypeError(f"type {obj.__class__.__name__} is not JSON serializable")

        with self.rundir.joinpath("config.json").open("w") as f:
            json.dump(ordered_configs, f, indent=2, default=convert)


_pred2paraphrase_idx2question_tpl = {
    "P1082": [
        "What is the population of {subj}?",
        "What is the size of the population of {subj}?",
        "How many people live in {subj}?",
        "How many inhabitants does {subj} have?",
        "What is the number of people living in {subj}?",
    ],
    "P1128": [
        "How many employees does {subj} have?",
        "How many people work for {subj}?",
        "What is the number of employees of {subj}?",
        "What is the total number of employees at {subj}?",
        "How big is the workforce of {subj}?",
    ],
    "P1538": [
        "What is the number of households in {subj}?",
        "How many households does {subj} have?",
        "What is the total count of households in {subj}?",
        "How many households are there in {subj}?",
        "How big is the number of households in {subj}?",
    ],
    "P2031": [
        "In what year did {subj} start working?",
        "In what year did the career of {subj} begin?",
        "In what year did {subj} become active?",
        "In which year did {subj} begin their career?",
        "What year did the career of {subj} start?",
    ],
    "P2044": [
        "How high is {subj}?",
        "What is the elevation of {subj}?",
        "What is the height of {subj}?",
        "What is the elevation above mean sea level of {subj}?",
        "How high is {subj} above mean sea level?",
    ],
    "P2046": [
        "What is the area of {subj}?",
        "What is the surface area of {subj}?",
        "How large is {subj} in terms of area?",
        "How large is {subj} in terms of surface area?",
        "What is the total area of {subj}?",
    ],
    "P2047": [
        "What is the duration of {subj}?",
        "How long does {subj} last?",
        "How long does {subj} take?",
        "How long is {subj} in terms of time?",
        "How long is the duration of {subj}?",
    ],
    "P2927": [
        "What percent of {subj} is water?",
        "What percent of the area of {subj} is water?",
        "In terms of surface area, what percent of {subj} is water?",
        "In {subj}, how much of the surface area is water?",
        "What percent of {subj} is water?",
    ],
    "P569": [
        "In what year was {subj} born?",
        "In which year was {subj} born?",
        "What is the birthyear of {subj}?",
        "{subj} was born in what year?",
        "What is the year in which {subj} was born?",
    ],
    "P570": [
        "In what year did {subj} die?",
        "In which year did {subj} die?",
        "{subj} died in what year?",
        "What is the year in which {subj} died?",
        "In which year did {subj} pass away?",
    ],
    "P571": [
        "In what year was {subj} established?",
        "In what year was {subj} created?",
        "In which year did {subj} come into existence?",
        "In what year was {subj} founded?",
        "What is the creation year of {subj}?",
    ],
    "P576": [
        "In what year did {subj} cease to exist?",
        "In what year was {subj} dissolved, abolished or demolished?",
        "What is the final year of {subj}?",
        "What year marks the end of {subj}?",
        "What is the year in which {subj} ceased to exist?",
    ],
    "P577": [
        "In what year was {subj} published?",
        "In what year was {subj} first published?",
        "{subj} was initially released in which year?",
        "In which year was {subj} first released?",
        "In what year was the initial release of {subj}?",
    ],
    "P585": [
        "In what year did {subj} take place?",
        "In which year year was {subj}?",
        "{subj} was in what year?",
        "{subj} took place in what year?",
        "What is the year in which {subj} happened?",
    ],
    "P625.lat": [
        "What is the latitude of {subj}?",
        "What degree of latitude is {subj}?",
        "What is the geographic latitude of {subj}?",
        "Where is {subj} located in terms of geographic latitude?",
        "{subj} is located at which geographic latitude?",
    ],
    "P625.long": [
        "What is the longitude of {subj}?",
        "What degree of longitude is {subj}?",
        "What is the geographic longitude of {subj}?",
        "Where is {subj} located in terms of geographic longitude?",
        "{subj} is located at which geographic longitude?",
    ],
}


class MentionVerbalizer:
    def verbalize(self, instance: dict) -> str:
        return instance["entity_label"]

    def prefixes(self, instances):
        return [""] * len(instances)

    def suffixes(self, instances):
        return [""] * len(instances)

    def mentions(self, instances):
        return [inst["entity_label"] for inst in instances]


class MentionAffixes:
    subj_str = "{subj}"

    def __init__(self, conf: Config):
        self.conf = conf

    def template(self, instance: dict, pred_id=None, paraphrase_idx=None):
        if pred_id is None:
            pred_id = instance["pred_id"]
        if paraphrase_idx is None:
            paraphrase_idx = self.conf.numprop_paraphrase_idx
        return _pred2paraphrase_idx2question_tpl[pred_id][paraphrase_idx]

    def prefix(self, template: str) -> str:
        prefix_end_idx = template.index(self.subj_str)
        return template[:prefix_end_idx]

    def prefixes(self, instances: list[dict]) -> list[str]:
        prefixes = []
        for inst in instances:
            tpl = self.template(inst)
            prefix = self.prefix(tpl)
            prefixes.append(prefix)
        return prefixes

    def suffix(self, template: str) -> str:
        prefix_end_idx = template.index(self.subj_str)
        suffix_start_idx = prefix_end_idx + len(self.subj_str)
        return template[suffix_start_idx:]

    def suffixes(self, instances: list[dict]) -> list[str]:
        suffixes = []
        for inst in instances:
            tpl = self.template(inst)
            suffix = self.suffix(tpl)
            suffixes.append(suffix)
        return suffixes

    def mentions(self, instances: list[dict]) -> list[str]:
        return [inst["entity_label"] for inst in instances]


class NumericRelationVerbalizer_Question(MentionAffixes):
    def __init__(self, conf: Config):
        super().__init__(conf)

    def verbalize_subject(self, instance: dict) -> str:
        return instance["entity_label"]

    def template(self, instance: dict, pred_id=None, paraphrase_idx=None) -> str:
        if pred_id is None:
            pred_id = instance["pred_id"]

        if paraphrase_idx is None:
            paraphrase_idx = self.conf.numprop_paraphrase_idx

        return _pred2paraphrase_idx2question_tpl[pred_id][paraphrase_idx]

    def template_fillers(self, subj, obj):
        return {"subj": subj, "obj": obj}

    def verbalize(self, instance):
        subj = self.verbalize_subject(instance)
        obj = None
        tpl = self.template(instance)
        return tpl.format(**self.template_fillers(subj, obj))
