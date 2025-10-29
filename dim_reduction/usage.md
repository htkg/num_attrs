# Get Inner Representation of a LLM for a given Attribute

```sh
# cd path/to/top-level/dir
outdir=path/to/your/output/dir
transformer=meta-llama/Llama-3.1-8B # or other model available in huggingface
prop=attribute_name # born, die, work, area, high, pop, long, lat

uv sync
uv run dim_reduction/get_original_inner_repr.py \
    --outdir $outdir \
    --transformer $transformer \
    --prop $prop \
    --text_enc_pooling content_last \
    --numprop_verbalizer question
```

### Options

- When using *Noun within Question* for the input prompt setting, specify `--numprop_verbalizer question`.

- When using *Only Noun* for the input prompt setting, specify `--numprop_verbalizer sentence`.

- To obtain the inner representation of the **last token** accross all layers, use `--text_enc_pooling content_last`.

- (To obtain the inner representation of the last **token in the entity's noun** accross all layers, use `--text_enc_pooling mention_last`.)

## Get Results for Correlations and Partial Correlation Analysis

- Run `_get_result.py`.

    - The directory where each expression is saved should have the model name and attribute name, so specify them as options and search for the directories with `get_data_dir`.
