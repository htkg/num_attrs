# Get Behavioral Results of the Few-Shot Confounding

```sh
# cd path/to/top-level/dir
outdir=path/to/your/output/dir
transformer=meta-llama/Llama-3.1-8B # or other model available in huggingface
prop=attribute_name # born, die, work, area, high, pop, long, lat
n=number_of_shots # 1, 2, 4, 8

uv run few_shot_influence/get_ans_clean_fewshot.py \
    --outdir $outdir \
    --transformer $transformer \
    --prop $prop \
    --num_shot $n \
    --shuffle
```

- If the `--shuffle` option is omitted, the examples referenced are sorted.

- Replacing it with `few_shot_influence/get_ans_corrupted_fewshot.py` enables question answering while providing examples in an unusual format without line breaks.

## Analyze in conjunction with hidden state

- Refer to `_*_inner_repr/make_dataset.ipynb`, which reconstructs the input prompt to create `candidates.csv`.

- Then, run `_*_inner_repr/get_inner_repr.py` to convert the hidden state of the LLM and calculate the prediction results using PLS fitted to the train split.

```sh
uv sync
uv run get_inner_repr.py \
    --model_name $transformer \
    --prop_name $prop
```

## Additional Experiments

Beyond variations in prompt formatting and example sequencing, we can conduct the following experiments by modifying the selection criteria for examples to make them more diverse:

```sh
outdir=diverse_selection/rebuttal
transformer=meta-llama/Llama-3.1-8B
prop=born # born, die, work, area, high, pop, long, lat
n=8 # 1, 2, 4, 8
partition=8 # 1, 2, 4, 8

uv run get_ans_clean_fewshot_diverse_selection.py \
    --outdir $outdir \
    --transformer $transformer \
    --prop $prop \
    --num_shot $n \
    --partition $partition
```
