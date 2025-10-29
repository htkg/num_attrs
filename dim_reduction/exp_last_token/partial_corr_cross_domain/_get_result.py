import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pingouin as pg
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import PowerTransformer
from tqdm import tqdm

PROP_LIST = ["born", "die", "work", "area", "high", "pop", "lat", "long"]


def isin_same_group(source_prop: str, target_prop: str) -> bool:
    if source_prop in ["born", "die", "work"]:
        is_source_human = True
    else:
        is_source_human = False
    if target_prop in ["born", "die", "work"]:
        is_target_human = True
    else:
        is_target_human = False
    return is_source_human == is_target_human


def get_data_dir(model_name: str, source_prop: str) -> Path:
    return list(Path(__file__).parents[1].joinpath(f"{source_prop}_{model_name}_all").glob("2025*"))[-1]


def get_layer_num(dir_path: Path) -> int:
    if not dir_path.exists():
        raise FileNotFoundError(f"Data directory not found: {dir_path}")

    for file in sorted(dir_path.glob("X_train*.pt")):
        X: torch.Tensor = torch.load(file, weights_only=True)
        return X.shape[1]


def read_data(dir_path: Path, layer: int):
    if not dir_path.exists():
        raise FileNotFoundError(f"Data directory not found: {dir_path}")

    def load_Xy(X_pattern: str):
        X_np_list = []
        y_list = []
        for file in sorted(dir_path.glob(X_pattern)):
            X: torch.Tensor = torch.load(file, weights_only=True)
            X_np = X[:, layer, :].numpy().astype(np.float64)
            X_np_list.append(X_np)
            y_file = file.with_suffix(".npy")
            y_file = y_file.with_name(y_file.name.replace("X", "y"))
            y: np.ndarray = np.load(y_file).astype(np.float64)
            y_list.append(y)
        return np.concatenate(X_np_list, axis=0), np.concatenate(y_list, axis=0)

    X_train_np, y_train = load_Xy("X_train*.pt")
    X_dev_np, y_dev = load_Xy("X_dev*.pt")
    X_test_np, y_test = load_Xy("X_test*.pt")

    print(f"X_train shape: {X_train_np.shape}, y_train shape: {y_train.shape}")
    print(f"X_dev shape: {X_dev_np.shape}, y_dev shape: {y_dev.shape}")
    print(f"X_test shape: {X_test_np.shape}, y_test shape: {y_test.shape}")

    return X_train_np, X_dev_np, X_test_np, y_train, y_dev, y_test


@dataclass
class Record:
    source_prop: str
    target_prop: str
    layer: int
    n_components: int

    train_r2: float

    test_r2: float
    test_spearman_corr: float
    test_spearman_pval: float
    test_pearson_corr: float
    test_pearson_pval: float

    dev_r2: float
    dev_spearman_corr: float
    dev_spearman_pval: float
    dev_pearson_corr: float
    dev_pearson_pval: float

    partial_spearman_corr: float | None = None
    partial_spearman_pval: float | None = None
    inv_partial_spearman_corr: float | None = None
    inv_partial_spearman_pval: float | None = None
    partial_pearson_corr: float | None = None
    partial_pearson_pval: float | None = None
    inv_partial_pearson_corr: float | None = None
    inv_partial_pearson_pval: float | None = None

    se_reduced_spearman_corr: float | None = None
    se_reduced_spearman_pval: float | None = None
    se_reduced_pearson_corr: float | None = None
    se_reduced_pearson_pval: float | None = None


class Args(argparse.Namespace):
    model_name: str
    source_prop: str


def run_test_prop(args: Args, source_data_dir: Path, layer_num: int, test_prop: str):
    results = []

    for layer in tqdm(range(1, layer_num)):
        X_train, X_dev_source, _, y_train, y_dev_source, _ = read_data(source_data_dir, layer)

        test_data_dir = get_data_dir(args.model_name, test_prop)
        _, X_dev_target, X_test, _, y_dev_target, y_test = read_data(test_data_dir, layer)

        pt = PowerTransformer()
        y_train = pt.fit_transform(y_train).flatten()
        y_dev_source = pt.transform(y_dev_source).flatten()
        y_dev_target = pt.transform(y_dev_target).flatten()
        y_test = pt.transform(y_test).flatten()

        if args.source_prop == "work" and test_prop in ["lat", "long"]:
            # “work” and ‘lat’ and ‘long’ have such different scales that they are crushed to 0.
            # Therefore, we redo the preprocessing of the evaluation labels as follows.
            # The scores for test and dev can no longer be relied upon, but this does not affect the Spearman correlation evaluation.
            _, X_dev_target, X_test, _, y_dev_target, y_test = read_data(test_data_dir, layer)
            pt = PowerTransformer()
            y_test = pt.fit_transform(y_test).flatten()
            y_dev_target = pt.transform(y_dev_target).flatten()

        for n in range(1, 21):
            pls = PLSRegression(n_components=n)
            pls.fit(X_train, y_train)

            train_r2 = pls.score(X_train, y_train)

            test_r2 = pls.score(X_test, y_test)
            predicted_y_test = pls.predict(X_test)
            test_spearman = spearmanr(predicted_y_test, y_test)
            test_pearson = pearsonr(predicted_y_test, y_test)

            dev_r2 = pls.score(X_dev_target, y_dev_target)
            predicted_y_dev_target = pls.predict(X_dev_target)
            dev_spearman = spearmanr(predicted_y_dev_target, y_dev_target)
            dev_pearson = pearsonr(predicted_y_dev_target, y_dev_target)

            if (args.source_prop == test_prop) or (not isin_same_group(args.source_prop, test_prop)):
                results.append(
                    Record(
                        source_prop=args.source_prop,
                        target_prop=test_prop,
                        layer=layer,
                        n_components=n,
                        train_r2=train_r2,
                        test_r2=test_r2,
                        test_spearman_corr=test_spearman[0],
                        test_spearman_pval=test_spearman[1],
                        test_pearson_corr=test_pearson[0],
                        test_pearson_pval=test_pearson[1],
                        dev_r2=dev_r2,
                        dev_spearman_corr=dev_spearman[0],
                        dev_spearman_pval=dev_spearman[1],
                        dev_pearson_corr=dev_pearson[0],
                        dev_pearson_pval=dev_pearson[1],
                    )
                )
                continue

            target_df = pd.DataFrame({"pred": predicted_y_dev_target, "true": y_dev_target, "source": y_dev_source})
            partial_spearman = pg.partial_corr(data=target_df, x="pred", y="true", covar="source", method="spearman")
            partial_pearson = pg.partial_corr(data=target_df, x="pred", y="true", covar="source", method="pearson")

            inv_partial_spearman = pg.partial_corr(data=target_df, x="pred", y="source", covar="true", method="spearman")
            inv_partial_pearson = pg.partial_corr(data=target_df, x="pred", y="source", covar="true", method="pearson")

            predicted_y_dev_source = pls.predict(X_dev_source)
            source_df = pd.DataFrame({"pred": predicted_y_dev_source, "true": y_dev_source, "se": y_dev_target})
            se_reduced_spearman = pg.partial_corr(data=source_df, x="pred", y="true", covar="se", method="spearman")
            se_reduced_pearson = pg.partial_corr(data=source_df, x="pred", y="true", covar="se", method="pearson")

            results.append(
                Record(
                    source_prop=args.source_prop,
                    target_prop=test_prop,
                    layer=layer,
                    n_components=n,
                    train_r2=train_r2,
                    test_r2=test_r2,
                    test_spearman_corr=test_spearman[0],
                    test_spearman_pval=test_spearman[1],
                    test_pearson_corr=test_pearson[0],
                    test_pearson_pval=test_pearson[1],
                    dev_r2=dev_r2,
                    dev_spearman_corr=dev_spearman[0],
                    dev_spearman_pval=dev_spearman[1],
                    dev_pearson_corr=dev_pearson[0],
                    dev_pearson_pval=dev_pearson[1],
                    partial_spearman_corr=partial_spearman["r"].values[0],
                    partial_spearman_pval=partial_spearman["p-val"].values[0],
                    partial_pearson_corr=partial_pearson["r"].values[0],
                    partial_pearson_pval=partial_pearson["p-val"].values[0],
                    inv_partial_spearman_corr=inv_partial_spearman["r"].values[0],
                    inv_partial_spearman_pval=inv_partial_spearman["p-val"].values[0],
                    inv_partial_pearson_corr=inv_partial_pearson["r"].values[0],
                    inv_partial_pearson_pval=inv_partial_pearson["p-val"].values[0],
                    se_reduced_spearman_corr=se_reduced_spearman["r"].values[0],
                    se_reduced_spearman_pval=se_reduced_spearman["p-val"].values[0],
                    se_reduced_pearson_corr=se_reduced_pearson["r"].values[0],
                    se_reduced_pearson_pval=se_reduced_pearson["p-val"].values[0],
                )
            )

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--source_prop", type=str, required=True)
    args = parser.parse_args(namespace=Args())

    if args.source_prop not in PROP_LIST:
        raise ValueError(f"source_prop must be one of {PROP_LIST}, but got {args.source_prop}")

    source_data_dir = get_data_dir(args.model_name, args.source_prop)
    layer_num = get_layer_num(source_data_dir)

    record_list = []
    for test_prop in PROP_LIST:
        record_list.extend(run_test_prop(args, source_data_dir, layer_num, test_prop))

    result_df = pd.DataFrame([asdict(record) for record in record_list])
    result_df.to_csv(Path(__file__).parent.joinpath(f"result_{args.source_prop}_{args.model_name}.csv"), index=False)
