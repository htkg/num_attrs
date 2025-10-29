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
            "entity_id,en,zh,jp,birth_year,death_year,work_year,str_gender,str_nationality,str_birth_place,str_death_place\n"
        )
    completed_entity_id_list = []


# downloaded jsonl files from https://github.com/bheinzerling/numeric-property-repr/tree/main/data/wikidata
jsonl_list = sorted(Path(__file__).parents[1].joinpath("wikidata").glob("*.jsonl"))
entity_id_list = []

for jsonl in jsonl_list:
    if "P569" in jsonl.name or "P570" in jsonl.name or "P2031" in jsonl.name:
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

    if "P569" in claims and "datavalue" in claims["P569"][0]["mainsnak"]:
        str_birth_date = claims["P569"][0]["mainsnak"]["datavalue"]["value"]["time"]
        birth_year = parse_year(str_birth_date)
    else:
        birth_year = ""
    if "P570" in claims and "datavalue" in claims["P570"][0]["mainsnak"]:
        str_death_date = claims["P570"][0]["mainsnak"]["datavalue"]["value"]["time"]
        death_year = parse_year(str_death_date)
    else:
        death_year = ""
    if "P2031" in claims and "datavalue" in claims["P2031"][0]["mainsnak"]:
        str_work_date = claims["P2031"][0]["mainsnak"]["datavalue"]["value"]["time"]
        work_year = parse_year(str_work_date)
    else:
        work_year = ""

    if "P21" in claims and "datavalue" in claims["P21"][0]["mainsnak"]:
        str_gender = claims["P21"][0]["mainsnak"]["datavalue"]["value"]["id"]
    else:
        str_gender = ""
    if "P27" in claims and "datavalue" in claims["P27"][0]["mainsnak"]:
        str_nationality = claims["P27"][0]["mainsnak"]["datavalue"]["value"]["id"]
    else:
        str_nationality = ""
    if "P19" in claims and "datavalue" in claims["P19"][0]["mainsnak"]:
        str_birth_place = claims["P19"][0]["mainsnak"]["datavalue"]["value"]["id"]
    else:
        str_birth_place = ""
    if "P20" in claims and "datavalue" in claims["P20"][0]["mainsnak"]:
        str_death_place = claims["P20"][0]["mainsnak"]["datavalue"]["value"]["id"]
    else:
        str_death_place = ""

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

    if zh[-1] == ",":
        zh = zh[:-1]
    if "," in zh:
        zh = f'"{zh}"'
    with open(output_file, "a") as f:
        row = f'{entity_id},"{en}",{zh},{jp},{birth_year},{death_year},{work_year},{str_gender},{str_nationality},{str_birth_place},{str_death_place}\n'
        f.write(row)

    completed_entity_id_list.append(entity_id)
