from pathlib import Path
import pandas as pd

cross_domain_human_data = pd.read_csv("make_cross_domain_human_data.csv")
cross_domain_human_data.dropna(subset=["birth_year", "death_year", "work_year"], inplace=True)
entity_id_list = set(cross_domain_human_data["entity_id"].tolist())

jsonl_list = sorted(Path.cwd().parent.joinpath("wikidata").glob("*.jsonl"))
train_entity_id_list = set()
dev_entity_id_list = set()
for jsonl in jsonl_list:
    # We ignore the test split and only regard the dev split for the evaluation in order to ensure computational
    # efficiency and consistency with https://github.com/bheinzerling/numeric-property-repr/tree/main/data/wikidata
    if "P569" in jsonl.name or "P570" in jsonl.name or "P2031" in jsonl.name:
        if "train" in jsonl.name:
            print(jsonl.name)

            train_data = pd.read_json(jsonl, lines=True)
            train_entity_id_list |= set(train_data["entity_id"].tolist())

        if ".dev." in jsonl.name:
            print(jsonl.name)

            dev_data = pd.read_json(jsonl, lines=True)
            dev_entity_id_list |= set(dev_data["entity_id"].tolist())

entity_for_evaluation = (entity_id_list - train_entity_id_list) & dev_entity_id_list
print(f"Number of entity IDs for evaluation: {len(entity_for_evaluation)}")
dev_common_human_data = cross_domain_human_data[cross_domain_human_data["entity_id"].isin(entity_for_evaluation)]
dev_common_human_data.to_json("dev_common_human_data.jsonl", orient="records", lines=True, force_ascii=False)

cross_domain_geography_data = pd.read_csv("make_cross_domain_geography_data.csv")
cross_domain_geography_data.dropna(subset=["longitude", "latitude", "elevation", "area", "population"], inplace=True)
entity_id_list = set(cross_domain_geography_data["entity_id"].tolist())

jsonl_list = sorted(Path.cwd().parent.joinpath("wikidata").glob("*.jsonl"))
train_entity_id_list = set()
dev_entity_id_list = set()
for jsonl in jsonl_list:
    if (
        "P625" in jsonl.name
        or "P2044" in jsonl.name
        or "P2046" in jsonl.name
        or "P1082" in jsonl.name
        # or "P571" in jsonl.name # We ignore the inception year because it contains too many missing values
    ):
        if "train" in jsonl.name:
            print(jsonl.name)

            train_data = pd.read_json(jsonl, lines=True)
            train_entity_id_list |= set(train_data["entity_id"].tolist())

        if ".dev." in jsonl.name:
            print(jsonl.name)

            dev_data = pd.read_json(jsonl, lines=True)
            dev_entity_id_list |= set(dev_data["entity_id"].tolist())
entity_for_evaluation = (entity_id_list - train_entity_id_list) & dev_entity_id_list
print(f"Number of entity IDs for evaluation: {len(entity_for_evaluation)}")
dev_common_geography_data = cross_domain_geography_data[cross_domain_geography_data["entity_id"].isin(entity_for_evaluation)]
dev_common_geography_data.to_json("dev_common_geography_data.jsonl", orient="records", lines=True, force_ascii=False)
