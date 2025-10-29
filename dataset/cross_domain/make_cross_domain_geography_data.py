import json
import re
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm


def parse_year(date_str):
    match = re.match(r"([+-])(\d{4,})-(\d{2})-(\d{2})", date_str)
    if match:
        sign, year, month, day = match.groups()
        year = int(year)
        if sign == "-":
            year = -year  # BC
        return year
    return ""


output_file = Path(__file__).parent / Path(__file__).name.replace(".py", ".csv")
if output_file.exists():
    output_df = pd.read_csv(output_file)
    completed_entity_id_list = output_df["entity_id"].tolist()
else:
    with open(output_file, "w") as f:
        f.write(
            "entity_id,en,zh,jp,longitude,latitude,elevation,area,population,inception_year\n"
        )
    completed_entity_id_list = []


# downloaded jsonl files from https://github.com/bheinzerling/numeric-property-repr/tree/main/data/wikidata
jsonl_list = sorted(Path(__file__).parents[1].joinpath("wikidata").glob("*.jsonl"))
entity_id_list = []

for jsonl in jsonl_list:
    if (
        "P625" in jsonl.name
        or "P2044" in jsonl.name
        or "P2046" in jsonl.name
        or "P1082" in jsonl.name
        or "P571" in jsonl.name
    ):
        print(jsonl.name)

        with open(jsonl, "r") as f:
            for line in f:
                data = json.loads(line)
                entity_id_list.append(data["entity_id"])

entity_id_list = sorted(set(entity_id_list))

for entity_id in tqdm(entity_id_list):
    if entity_id in completed_entity_id_list:
        continue

    url = f"https://www.wikidata.org/wiki/Special:EntityData/{entity_id}.json"

    response = requests.get(url)
    data = response.json()

    data_entity_id = list(data["entities"].keys())[0]
    if data_entity_id != entity_id and data_entity_id not in entity_id_list:
        entity_id = data_entity_id

    claims = data["entities"][entity_id]["claims"]
    print(entity_id)

    if "P625" in claims and "datavalue" in claims["P625"][0]["mainsnak"]:
        longitude = claims["P625"][0]["mainsnak"]["datavalue"]["value"]["longitude"]
        latitude = claims["P625"][0]["mainsnak"]["datavalue"]["value"]["latitude"]
    else:
        longitude = ""
        latitude = ""
    if "P2044" in claims and "datavalue" in claims["P2044"][0]["mainsnak"]:
        elevation = claims["P2044"][0]["mainsnak"]["datavalue"]["value"]["amount"]
    else:
        elevation = ""
    if "P2046" in claims and "datavalue" in claims["P2046"][0]["mainsnak"]:
        area = claims["P2046"][0]["mainsnak"]["datavalue"]["value"]["amount"]
    else:
        area = ""
    if "P1082" in claims and "datavalue" in claims["P1082"][0]["mainsnak"]:
        population = claims["P1082"][0]["mainsnak"]["datavalue"]["value"]["amount"]
    else:
        population = ""
    if "P571" in claims and "datavalue" in claims["P571"][0]["mainsnak"]:
        str_inception_date = claims["P571"][0]["mainsnak"]["datavalue"]["value"]["time"]
        inception_year = parse_year(str_inception_date)
    else:
        inception_year = ""

    if "en" in data["entities"][entity_id]["labels"]:
        en = data["entities"][entity_id]["labels"]["en"]["value"]
    else:
        en = ""
    if "zh" in data["entities"][entity_id]["labels"]:
        zh = data["entities"][entity_id]["labels"]["zh"]["value"]
    else:
        zh = ""
    if "ja" in data["entities"][entity_id]["labels"]:
        jp = data["entities"][entity_id]["labels"]["ja"]["value"]
    else:
        jp = ""

    with open(output_file, "a") as f:
        row = f'{entity_id},"{en}",{zh},{jp},{longitude},{latitude},{elevation},{area},{population},{inception_year}\n'
        f.write(row)

    completed_entity_id_list.append(entity_id)
