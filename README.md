# Interpreting Multi-Attribute Confounding through Numerical Attributes in Large Language Models

This repository contains the source code used in the experiments, the results, and the plots in the paper: https://aclanthology.org/2025.ijcnlp-long.60/

## File Structure

```bash
.
├── dataset
│   ├── cross_domain
│   │   ├── dev_common_geography_data.jsonl
│   │   ├── dev_common_human_data.jsonl
│   │   ├── make_*_data.csv
│   │   ├── make_*_data.py
│   │   └── process_dev_common_data.py
│   ├── *.pdf
│   ├── plot_for_paper.ipynb
│   └── wikidata
│       └── numprop_P*.jsonl
├── dim_reduction
│   ├── exp_last_token
│   │   └── partial_corr_cross_domain
│   ├── get_original_inner_repr.py
│   ├── only_mention
│   │   └── partial_corr_cross_domain
│   └── usage.md
├── few_shot_influence
│   ├── exp_last_token
│   │   ├── _*_inner_repr
│   │   ├── *_*_*b
│   │   ├── *.pdf
│   │   ├── partial_corr.csv
│   │   ├── plot_for_paper.ipynb
│   │   └── plot.ipynb
│   ├── get_ans_clean_fewshot.py
│   ├── get_ans_corrupted_fewshot.py
│   └── usage.md
├── src
│   ├── config.py
│   ├── llm_repr.py
│   ├── num_prop_data.py
│   └── str_parser.py
├── LICENCE
├── README.md
├── pyproject.toml
└── uv.lock
```

- **dataset/wikidata**: Original Probing Corpus for numerical properties from Wikidata.

- **dataset/cross_domain**: The dataset used in the cross-attribute analysis. The `make_*_data.py` files are used to generate the data files, and the `process_dev_common_data.py` file is used to process the data.

- **dim_reduction**: The code for the multiple-attribute probing in which the structure of inner representations of LLMs is analyzed using PLS. See the [`usage.md`](dim_reduction/usage.md) file for instructions on how to use the code.

- **few_shot_influence**: The code for the experiment of using few-shot prompting to analyze confounding factors in the inner representations of LLMs. See the [`usage.md`](few_shot_influence/usage.md) file for instructions on how to use the code.

- **src**: The common source code for the project. The actual implementation of each experiment is in the `few_shot_influence` and `dim_reduction`.

- **LICENCE**: The license file. This repository inherits the MIT license of other repository that it is based on.

- **README.md**: This file.

- **pyproject.toml**: The project configuration file. We use uv for dependency management.

- **uv.lock**: The lock file for uv.

### Notes

All Python scripts and result files (CSV logs and Jupyter notebooks) used in the experiments are included.
Raw binary files such as latent representations from LLM evaluations are omitted due to storage limits.
Running the notebooks, by selecting hyperparameters and aggregating the results, reproduces the main figures and tables in the paper.

- **Figure 2, 7**: `dataset/`

- **Figure 3, 4, 8, 9, 10 and Table 1–2**: `dim_reduction/exp_last_token/partial_corr_cross_domain/`

- **Table 1–2 (latter part)**: `dim_reduction/only_mention/partial_corr_cross_domain/`

- **Figure 5, 6, 11**: `few_shot_influence/exp_last_token/`

Layer indices, component counts, and individual p-values can be checked from the result files if needed.
These details do not affect the main conclusions, as sufficient sample size and consistent results ensure robustness.

## Citation

```bibtex
@inproceedings{takagi-etal-2025-interpreting,
    title = "Interpreting Multi-Attribute Confounding through Numerical Attributes in Large Language Models",
    author = "Takagi, Hirohane  and
      Minegishi, Gouki  and
      Kizawa, Shota  and
      Sukeda, Issey  and
      Yanaka, Hitomi",
    editor = "Inui, Kentaro  and
      Sakti, Sakriani  and
      Wang, Haofen  and
      Wong, Derek F.  and
      Bhattacharyya, Pushpak  and
      Banerjee, Biplab  and
      Ekbal, Asif  and
      Chakraborty, Tanmoy  and
      Singh, Dhirendra Pratap",
    booktitle = "Proceedings of the 14th International Joint Conference on Natural Language Processing and the 4th Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics",
    month = dec,
    year = "2025",
    address = "Mumbai, India",
    publisher = "The Asian Federation of Natural Language Processing and The Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.ijcnlp-long.60/",
    pages = "1098--1115",
    ISBN = "979-8-89176-298-5",
    abstract = "Although behavioral studies have documented numerical reasoning errors in large language models (LLMs), the underlying representational mechanisms remain unclear. We hypothesize that numerical attributes occupy shared latent subspaces and investigate two questions: (1) How do LLMs internally integrate multiple numerical attributes of a single entity? (2) How does irrelevant numerical context perturb these representations and their downstream outputs? To address these questions, we combine linear probing with partial correlation analysis and prompt-based vulnerability tests across models of varying sizes. Our results show that LLMs encode real-world numerical correlations but tend to systematically amplify them. Moreover, irrelevant context induces consistent shifts in magnitude representations, with downstream effects that vary by model size. These findings reveal a vulnerability in LLM decision-making and lay the groundwork for fairer, representation-aware control under multi-attribute entanglement."
}
```
