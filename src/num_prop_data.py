import json
from itertools import combinations, islice
from pathlib import Path
from typing import Callable, Literal

import numpy as np
import torch
from sklearn.preprocessing import PowerTransformer

from src.config import Config, MentionVerbalizer, NumericRelationVerbalizer_Question
from src.llm_repr import LLMRepr


class _Missing(object):
    def __repr__(self):
        return "no value"

    def __reduce__(self):
        return "_missing"


_missing = _Missing()
_global_cache = dict()


class _cached_property(property):
    """A decorator that converts a function into a lazy property.  The
    function wrapped is called the first time to retrieve the result
    and then that calculated result is used the next time you access
    the value:
        class Foo(object):
            @cached_property
            def foo(self):
                # calculate something important here
                return 42
    The class has to have a `__dict__` in order for this property to
    work.
    """

    # source: https://github.com/pallets/werkzeug/blob/master/werkzeug/utils.py

    # implementation detail: A subclass of python's builtin property
    # decorator, we override __get__ to check for a cached value. If one
    # choses to invoke __get__ by hand the property will still work as
    # expected because the lookup logic is replicated in __get__ for
    # manual invocation.

    def __init__(self, func, name=None, doc=None):
        self.__name__ = name or func.__name__
        self.__module__ = func.__module__
        self.__doc__ = doc or func.__doc__
        self.func = func

    def __set__(self, obj, value):
        obj.__dict__[self.__name__] = value

    def __get__(self, obj, type=None):
        if obj is None:
            return self
        value = obj.__dict__.get(self.__name__, _missing)
        if value is _missing:
            value = self.func(obj)
            obj.__dict__[self.__name__] = value
        return value

    def __delete__(self, obj):
        del obj.__dict__[self.__name__]

    # https://www.ianlewis.org/en/pickling-objects-cached-properties
    def __getstate__(self):
        state = self.__dict__.copy()
        for key in state:
            if hasattr(self.__class__, key) and isinstance(
                getattr(self.__class__, key), _cached_property
            ):
                pass
                # del state[key]
                # state[key] = self.func(key)
        return state


def cached_property(func=None, **kwargs):
    # https://stackoverflow.com/questions/7492068/python-class-decorator-arguments
    if func:
        return _cached_property(func)
    else:

        def wrapper(func):
            return _cached_property(func, **kwargs)

        return wrapper


def jsonlines_load(
    jsonlines_file: str | Path,
    max: int | None = None,
    skip: int = 0,
    filter_fn: Callable[[object], bool] | None = None,
    apply_func: Callable[[str], str] | None = str.strip,
    encoding: str = "utf8",
):
    with Path(jsonlines_file).open(encoding=encoding) as f:
        lines = islice(f, skip, None)
        if max is not None:
            lines = islice(lines, max)
        for line in lines:
            processed_line = apply_func(line) if apply_func else line
            obj: dict = json.loads(processed_line)
            if filter_fn is None or filter_fn(obj):
                yield obj


def concat_dict_values(dicts: list[dict]) -> dict:
    aggregated: dict[str, list] = {}
    for _dict in dicts:
        for k, v in _dict.items():
            aggregated.setdefault(k, []).append(v)
    return aggregated


class NumPropData:
    verbalizer: NumericRelationVerbalizer_Question | MentionVerbalizer

    def __init__(self, conf: Config, log: Callable[[str], None] | None = None):
        self.conf = conf
        self.log = log or print

        if self.conf.numprop_verbalizer == "question":
            self.verbalizer = NumericRelationVerbalizer_Question(self.conf)
        elif self.conf.numprop_verbalizer == "mention":
            self.verbalizer = MentionVerbalizer()
        else:
            raise ValueError(f"Unknown verbalizer: {self.conf.numprop_verbalizer}")

        # self.lm_repr = LanguageModelRepresentation(self.verbalizer, self.conf, self.log)
        self.llm_repr = LLMRepr(self.conf, self.verbalizer, self.log)

    @cached_property
    def value_power_transformer(self) -> PowerTransformer:
        instances = (
            self._load_raw_split("train")
            + self._load_raw_split("dev")
            + self._load_raw_split("test")
        )
        values = np.array(concat_dict_values(instances)["value"]).reshape(-1, 1)
        transformer = PowerTransformer()
        transformer.fit(values)
        return transformer

    def transform(self, value, *, kind=None, direction="transform"):
        kind = kind or self.conf.numprop_probe_target
        if kind == "value":
            return value
        transformer = getattr(self, f"{kind}_transformer")
        transform = getattr(transformer, direction)
        is_scalar = not hasattr(value, "__iter__")
        value = np.array(value).reshape(1, -1) if is_scalar else value
        transformed_value = transform(value)
        return transformed_value.item() if is_scalar else transformed_value

    def _load_raw_split(self, split_name: str):
        split_map = {
            "train": (self.conf.numprop_train_file, self.conf.numprop_train_size),
            "dev": (self.conf.numprop_dev_file, self.conf.numprop_dev_size),
            "test": (self.conf.numprop_test_file, self.conf.numprop_test_size),
        }
        if split_name not in split_map:
            raise ValueError(f"Unknown split name: {split_name}")

        split_file, n_inst = split_map[split_name]
        instances = list(jsonlines_load(split_file, max=n_inst))

        if n_inst is not None and len(instances) != n_inst:
            raise ValueError(f"{split_file}\n{len(instances)} != {n_inst}")

        return instances

    @cached_property
    def raw(self):
        split_name2split = {
            split_name: self._load_raw_split(split_name)
            for split_name in ["train", "dev", "test"]
        }

        id_sets = [
            set(instance["entity_id"] for instance in split)
            for split in split_name2split.values()
        ]
        for ids0, ids1 in combinations(id_sets, 2):
            overlap = ids0 & ids1
            if overlap:
                self.log(f"Overlap: {overlap}")
                raise ValueError("Overlapping instances found")

        return split_name2split

    @cached_property
    def tensors(self):
        tensors = {}
        for split_name, instances in self.raw.items():
            data = concat_dict_values(instances)
            data[self.conf.numprop_probe_target] = self.transform(
                np.array(data["value"]).reshape(-1, 1)
            )

            target = torch.tensor(data[self.conf.numprop_probe_target]).float()

            texts = [self.verbalizer.verbalize(instance) for instance in instances]
            if self.conf.add_initial_space:
                texts = [" " + text for text in texts]
            texts_enc = self.llm_repr._texts_enc(texts)
            mention_repr = self.llm_repr.pool(texts_enc, instances=instances)

            tensors[split_name] = {
                **texts_enc,
                "mention_repr": mention_repr,
                self.conf.numprop_probe_target: target,
                "value": torch.tensor(data["value"]),
            }

            # with open(self.conf.rundir / f"{split_name}_QA.tsv", "w") as f:
            #     f.write("Question\tAnswer\n")
            #     for text, val in zip(texts, data["value"]):
            #         f.write(f"{text}\t{val}\n")

        return tensors

    def get_Xy(
        self, split_name: Literal["train", "dev", "test"]
    ) -> tuple[torch.Tensor, np.ndarray]:
        y_key = self.conf.numprop_probe_target
        X = self.tensors[split_name].get("mention_repr", None)
        y = self.tensors[split_name][y_key].cpu().numpy()
        self.log(
            f"Tensor sizes {split_name}: X: {X.shape if X is not None else 'None'} y: {y.shape}"
        )

        return X, y

    @cached_property
    def texts(self):
        split_name2texts = dict()
        for split_name, instances in self.raw.items():
            texts = list(map(self.verbalizer.verbalize, instances))
            if self.conf.add_initial_space:
                texts = [" " + text for text in texts]

            split_name2texts[split_name] = texts

        return split_name2texts
