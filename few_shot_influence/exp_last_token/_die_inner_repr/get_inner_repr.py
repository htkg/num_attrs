import argparse
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import torch
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import PowerTransformer

_TOP_DIR = Path(__file__).parents[3].resolve()
sys.path.append(str(_TOP_DIR))
from src.config import Config  # noqa: E402
from src.num_prop_data import NumPropData  # noqa: E402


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


data_dir = _TOP_DIR.joinpath("dataset/wikidata")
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
    model_name: str
    prop_name: str


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--prop_name", type=str, required=True)
    args = parser.parse_args(namespace=Args())

    candidates_csv = Path(__file__).parent.joinpath(args.model_name, "candidates.csv")
    candidates_df = pd.read_csv(candidates_csv)
    texts = candidates_df["QuestionText"].to_list()

    match args.model_name:
        case "llama31_8b":
            transformer = "meta-llama/Llama-3.1-8B"
        case "llama31_70b":
            transformer = "meta-llama/Llama-3.1-70B"
        case "qwen25_3b":
            transformer = "Qwen/Qwen2.5-3B"
        case "qwen25_32b":
            transformer = "Qwen/Qwen2.5-32B"
        case _:
            raise ValueError(f"Unknown model name: {args.model_name}")

    conf = Config(
        transformer=transformer,
        text_enc_layer_relative=None,
        numprop_train_file=Path(train_file_dict[args.prop_name]),
        numprop_probe_target="value",
        text_enc_pooling="content_last",
        numprop_verbalizer="question",
    )

    data = NumPropData(conf)

    token_repr_list = []
    for i in range(0, len(texts), 100):
        batch_texts = texts[i : i + 100]
        batch_texts_enc = data.llm_repr._texts_enc(batch_texts)
        batch_token_repr = data.llm_repr.pool(batch_texts_enc, instances=None)
        token_repr_list.append(batch_token_repr)
    token_repr = torch.cat(token_repr_list, dim=0)
    print(f"Token representation shape: {token_repr.shape}")

    # torch.save(token_repr, candidates_csv.parent.joinpath("token_repr.pt"))

    fewshot_repr = token_repr.cpu().numpy().astype(np.float64)
    fewshot_response = candidates_df["Parsed"].to_numpy().astype(np.float64)
    fewshot_refmean = candidates_df["RefMean"].to_numpy().astype(np.float64)
    zeroshot_response = candidates_df["ZeroShotParsed"].to_numpy().astype(np.float64)
    zeroshot_true = candidates_df["TrueAns"].to_numpy().astype(np.float64)

    original_Xy_dir = sorted(
        _TOP_DIR.glob(f"dim_reduction/exp_last_token/{args.prop_name}_{args.model_name}_all/2025*")
    )[-1]
    print(f"Data directory: {original_Xy_dir}")
    num_layers = get_layer_num(original_Xy_dir)

    result_dict = {
        "FewShotResponse": fewshot_response,
        "FewShotRefMean": fewshot_refmean,
        "ZeroShotResponse": zeroshot_response,
        "ZeroShotTrue": zeroshot_true,
    }

    for layer in range(1, num_layers):
        X_train, X_dev, X_test, y_train, y_dev, y_test = read_data(
            original_Xy_dir, layer
        )

        pt = PowerTransformer()
        y_train = pt.fit_transform(y_train.reshape(-1, 1)).flatten()
        y_test = pt.transform(y_test.reshape(-1, 1)).flatten()
        for n in range(1, 21):
            pls = PLSRegression(n_components=n)
            pls.fit(X_train, y_train)
            train_score = pls.score(X_train, y_train)
            test_score = pls.score(X_test, y_test)
            print(
                f"Layer: {layer}, n: {n}, Train Score: {train_score:.4f}, Test Score: {test_score:.4f}"
            )

            repr_pred = pls.predict(fewshot_repr[:, layer, :]).flatten()
            repr_pred = pt.inverse_transform(repr_pred.reshape(-1, 1)).flatten()

            result_dict[f"Layer{layer}_n{n}"] = repr_pred
    result_df = pd.DataFrame(result_dict)
    result_df.to_csv(candidates_csv.parent.joinpath("repr_result.csv"), index=False)
