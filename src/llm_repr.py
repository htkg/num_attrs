from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Callable

import torch
from boltons.iterutils import chunked
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config import Config


class LLMRepr:
    def __init__(
        self,
        conf: Config,
        verbalizer,
        log: Callable[[Any], None] | None = None,
    ):
        self.conf = conf
        self.verbalizer = verbalizer
        self.log = log if log is not None else print

        self.log("loading model weights: " + self.conf.transformer)
        if torch.cuda.device_count() > 1:
            device_map = "balanced_low_0"
        else:
            device_map = "auto"

        self.tokenizer = AutoTokenizer.from_pretrained(self.conf.transformer)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.conf.transformer,
            device_map=device_map,
            torch_dtype="auto",
        )
        self.model.eval()

        if self.conf.text_enc_layer is not None:
            self.text_enc_layer = self.conf.text_enc_layer
        elif (r := self.conf.text_enc_layer_relative) is not None:
            nl = self.model.config.num_hidden_layers
            self.text_enc_layer = int(
                Decimal(nl * r).to_integral_value(rounding=ROUND_HALF_UP)
            )
            self.log(f"Using layer {self.text_enc_layer} (relative to {nl} layers)")
        else:
            self.text_enc_layer = None

        self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.model.config.pad_token_id = self.tokenizer.pad_token_id

    def generate(self, prompt: str | list[str], *args, **kwargs) -> list[str]:
        if isinstance(prompt, str):
            tok_out = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
            attention_mask = tok_out.get("attention_mask", None)
        else:
            tok_out = self.tokenizer(prompt, return_tensors="pt", padding=True).to(self.model.device)
            attention_mask = tok_out.attention_mask

        with torch.no_grad():
            trf_out = self.model.generate(
                tok_out.input_ids,
                attention_mask=attention_mask,
                *args,
                pad_token_id=self.tokenizer.pad_token_id,
                **kwargs,
            )

        return self.tokenizer.batch_decode(
            trf_out,
            skip_special_tokens=True,
        )

    def _texts_enc(self, text: str | list[str]) -> dict[str, torch.Tensor]:
        if isinstance(text, str):
            text = [text]

        hidden_states_list = []
        attention_masks_list = []
        input_ids_list = []

        disable_tqdm = len(text) < 100
        batches = chunked(text, self.conf.trf_enc_batch_size)
        for chunk in tqdm(batches, disable=disable_tqdm):
            tok_out = self.tokenizer(
                chunk,
                return_tensors="pt",
                max_length=self.conf.max_seq_len,
                truncation=True,
                padding="max_length",
            ).to(self.model.device)

            with torch.no_grad():
                trf_out = self.model(**tok_out, output_hidden_states=True)

            # stack hidden states so that the shape becomes: (batch_size, n_layers, seq_len, hidden_size)
            hidden_states = torch.stack(trf_out.hidden_states, dim=1)

            if (idx := self.text_enc_layer) is not None:
                layer_states = hidden_states[:, idx : idx + 1, :, :].cpu()
                if torch.is_floating_point(layer_states):
                    layer_states = layer_states.float()
                hidden_states_list.append(layer_states)
            else:
                hidden_states = hidden_states.cpu()
                if torch.is_floating_point(hidden_states):
                    hidden_states = hidden_states.float()
                hidden_states_list.append(hidden_states)

            attention_masks_list.append(tok_out.attention_mask.cpu())
            input_ids_list.append(tok_out.input_ids.cpu())

        return {
            "hidden_state": torch.cat(hidden_states_list, dim=0),
            "attention_mask": torch.cat(attention_masks_list, dim=0),
            "input_ids": torch.cat(input_ids_list, dim=0),
        }

    @property
    def is_pad_left(self):
        return self.tokenizer.padding_side == "left"

    @property
    def bos_offset(self):
        uses_bos = (self.tokenizer.bos_token is not None) and (
            self.tokenizer("test")["input_ids"][0] == self.tokenizer.bos_token_id
        )
        uses_cls = self.tokenizer.cls_token is not None
        return int(uses_bos or uses_cls)

    @property
    def eos_offset(self):
        uses_eos = (self.tokenizer.eos_token is not None) and (
            self.tokenizer("test")["input_ids"][-1] == self.tokenizer.eos_token_id
        )
        return int(uses_eos)

    def _subw_len(self, text, disregard_initial_space=False):
        tokenized = self.tokenizer.tokenize(text, add_special_tokens=False)
        space = self.tokenizer.tokenize(" ")[0]
        if disregard_initial_space and tokenized and tokenized[0] == space:
            len_correction = 1
        else:
            len_correction = 0
        return len(tokenized) - len_correction

    def subw_len(
        self,
        text: str,
        disregard_initial_space=False,
        disregard_final_space=False,
        add_initial_space=False,
        ignore_whitespace=False,
    ) -> int:
        """Returns the number of subwords (tokens) in the input text."""
        if add_initial_space:
            text = " " + text
        if disregard_final_space:
            text = text.rstrip()
        if ignore_whitespace:
            text = text.strip()
            return min(
                self._subw_len(text, disregard_initial_space=True),
                self._subw_len(" " + text, disregard_initial_space=True),
            )
        return self._subw_len(text, disregard_initial_space=disregard_initial_space)

    def get_content_mask(self, enc_out: dict[str, torch.Tensor]) -> torch.Tensor:
        """Returns a tensor whose entries are 1 for 'content' input ids
        and zero for PAD, BOS, and EOS tokens
        """
        attn_mask = enc_out["attention_mask"]
        pool_mask = attn_mask.clone()
        # set postions of BOS and EOS tokens to 0, since we don't want to
        # include those in the pooled representation
        bos_id = self.tokenizer.bos_token_id
        eos_id = self.tokenizer.eos_token_id
        for token_id in (bos_id, eos_id):
            if token_id is not None:
                pool_mask[enc_out["input_ids"] == token_id] = 0
        # set postions of EOS tokens to 0, since we don't want to include it
        if self.eos_offset == 1:
            pool_mask.scatter_(1, attn_mask.sum(dim=1).unsqueeze(1) - 1, 0)
        return pool_mask

    def get_mention_mask(self, enc_out, *, instances, mode="all"):
        attn_mask = enc_out["attention_mask"]
        assert instances is not None

        prefixes: list[str] = self.verbalizer.prefixes(instances)
        mentions: list[str] = self.verbalizer.mentions(instances)
        prefix_len_list = [
            self.subw_len(prefix, ignore_whitespace=True) for prefix in prefixes
        ]

        # (batch_size, 1)
        prefix_len = torch.Tensor(prefix_len_list).unsqueeze(1).long()
        mention_len = (
            torch.Tensor(
                [
                    self.subw_len(
                        m,
                        disregard_final_space=True,
                        add_initial_space=self.conf.add_initial_space,
                    )
                    for m in mentions
                ]
            )
            .unsqueeze(1)
            .long()
        )

        if self.is_pad_left:
            assert attn_mask[:, -1].all()
            left_pad_lengths = (~(attn_mask.bool())).sum(dim=1).unsqueeze(1)
        else:
            assert attn_mask[:, 0].all()
            left_pad_lengths = torch.zeros_like(prefix_len)

        mention_start_idx = left_pad_lengths + self.bos_offset + prefix_len
        mention_end_idx = mention_start_idx + mention_len  # end exclusive
        assert (mention_start_idx < mention_end_idx).all(), breakpoint()

        pool_mask = self.get_content_mask(enc_out)  # (batch_size, seq_len)
        all_idxs = torch.arange(pool_mask.size(1)).unsqueeze(0)  # (1, seq_len)
        seq_len = attn_mask.shape[-1]

        if mode == "all":
            # broadcast mention_start_idx and mention_end_idx to (batch_size, seq_len)
            pre_mention_mask = all_idxs < mention_start_idx
            post_mention_mask = all_idxs >= mention_end_idx
            pool_mask[pre_mention_mask] = 0
            pool_mask[post_mention_mask] = 0
            assert pool_mask.sum(dim=1).min() > 0, breakpoint()

            # mention_len = lengths - prefix_len - suffix_len
            pooling_is_inconsistent = pool_mask.sum(dim=1) != mention_len.squeeze(1)
            if pooling_is_inconsistent.any():
                inconsistency = pooling_is_inconsistent.float().mean()
                n_inconsistent = pooling_is_inconsistent.sum()
                self.log(
                    f"mention pooling inconsistency: {n_inconsistent} / {len(mentions)} = {inconsistency:.4f}"
                )
                assert inconsistency < self.conf.mention_pooling_inconsistency_tolerance

        elif mode == "last":
            mention_end_idx.clamp_(max=seq_len)
            # mention_end_idx is end-exclusive
            mention_last_idx = mention_end_idx - 1
            # NOTE: this is not really a mask
            pool_mask = mention_last_idx.squeeze(-1)

        else:
            raise NotImplementedError(mode)
        return pool_mask

    def pool(self, enc_out: dict[str, torch.Tensor], instances) -> torch.Tensor:
        # shape: (batch_size, n_layers, seq_len, hidden_size)
        hidden_states = enc_out["hidden_state"]

        if self.conf.text_enc_pooling == "mean_mention":
            pool_mask = self.get_mention_mask(
                enc_out,
                instances=instances,
                mode="all",
            )
            # retain only the all hidden states corresponding the content tokens,
            # set all hidden states corresponding to BOS, EOS, or PAD tokens to 0
            hidden_masked = hidden_states * pool_mask.unsqueeze(1).unsqueeze(-1)

            # the sequence lengths of all inputs, excluding BOS and EOS tokens
            lengths = pool_mask.sum(dim=1, keepdim=True)
            assert lengths.min() > 0, breakpoint()

            # mean pooling along the sequence axis
            # shape: (n_reprs x layers x n_hidden)
            hidden_pooled = hidden_masked.sum(dim=2) / lengths.view(-1, 1, 1)

        elif self.conf.text_enc_pooling == "mention_last":
            idx = self.get_mention_mask(
                enc_out,
                instances=instances,
                mode="last",
            )
            hidden_pooled = torch.take_along_dim(
                input=hidden_states,
                indices=idx.view(-1, 1, 1, 1),
                dim=2,
            ).squeeze(2)

        elif self.conf.text_enc_pooling == "content_last":
            content_mask = self.get_content_mask(enc_out)  # shape: (batch_size, seq_len)

            idx = content_mask.flip(dims=[1]).float().argmax(dim=1)
            idx = (content_mask.size(1) - 1 - idx)

            hidden_pooled = torch.take_along_dim(
                input=hidden_states,
                indices=idx.view(-1, 1, 1, 1),
                dim=2,
            ).squeeze(2)

        else:
            raise NotImplementedError(
                f"Pooling method {self.conf.text_enc_pooling} not implemented"
            )

        if self.text_enc_layer is not None:
            assert hidden_pooled.shape[1] == 1
            hidden_pooled = hidden_pooled.squeeze(1)

        return hidden_pooled
