"""Mask-local head ablation and activation patching in frozen BERT-base."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import BertForMaskedLM, BertTokenizerFast

from stimuli import generate

MODEL = "google-bert/bert-base-uncased"
REVISION = "86b5e0934494bd15c9632b12f734a8a67f723594"
CONTROL_SEED = 363


class Experiment:
    """Cache an intact frame so each intervention can reuse the earlier BERT layers."""

    def __init__(self, checkpoint, device):
        source = checkpoint or MODEL
        kwargs = {} if checkpoint else {"revision": REVISION}
        self.tokenizer = BertTokenizerFast.from_pretrained(source, **kwargs)
        self.model = BertForMaskedLM.from_pretrained(
            source, attn_implementation="eager", **kwargs
        ).eval().to(device)
        self.model.requires_grad_(False)
        self.device = device
        self.layers = self.model.bert.encoder.layer
        self.verb_ids = self.tokenizer.convert_tokens_to_ids(["is", "are"])
        assert len(self.layers) == 12 and self.model.config.num_attention_heads == 12

    def log_odds(self, mask_state):
        """Return logit(are) minus logit(is) at the masked verb."""
        prediction_head = self.model.cls.predictions
        transformed = prediction_head.transform(mask_state)
        scores = torch.nn.functional.linear(
            transformed, prediction_head.decoder.weight[self.verb_ids], prediction_head.bias[self.verb_ids]
        )
        return scores[:, 1] - scores[:, 0]

    def prepare(self, frame):
        # No padding within a frame. All number changes preserve token positions.
        ids = self.tokenizer(frame.sentence.tolist(), return_tensors="pt").input_ids.to(self.device)
        i, positions = (ids == self.tokenizer.mask_token_id).nonzero(as_tuple=True)
        assert i.numel() == len(frame) and positions.unique().numel() == 1
        self.mask_position = int(positions[0])
        for row, tokens in zip(frame.itertuples(), ids.tolist()):
            expected = ["[CLS]", "the", row.noun_token, *row.phrase.split(), "the",
                        row.attractor_token, "[MASK]", row.predicate, ".", "[SEP]"]
            assert self.tokenizer.convert_ids_to_tokens(tokens) == expected
        self.ids = ids
        # Capture the input to each output projection: the 12 head vectors side by side.
        self.context = []

        def save_context(_module, arguments):
            self.context.append(arguments[0][:, self.mask_position].contiguous())

        handles = [
            layer.attention.output.dense.register_forward_pre_hook(save_context)
            for layer in self.layers
        ]
        try:
            out = self.model.bert(ids, output_attentions=True, output_hidden_states=True)
        finally:
            for handle in handles:
                handle.remove()
        self.states = out.hidden_states
        self.intact_log_odds = self.log_odds(self.states[-1][:, self.mask_position])
        # In every validated template, [CLS] is token 0, "the" is 1, and the subject is 2.
        self.subject_attention = torch.stack([v[:, :, self.mask_position, 2] for v in out.attentions], dim=1)
        self.batch_size = len(frame)

    def intervene(self, layer_id, head_id, donor=None):
        """Change only one 64-vector at [MASK]; then propagate every downstream token."""
        layer = self.layers[layer_id]
        head_slice = slice(64 * head_id, 64 * (head_id + 1))
        context = self.context[layer_id].clone()
        context[:, head_slice] = 0 if donor is None else self.context[layer_id][donor, head_slice]
        # The rest of this layer is positionwise. Reuse intact states elsewhere.
        attention = layer.attention.output(context, self.states[layer_id][:, self.mask_position])
        local = layer.feed_forward_chunk(attention)
        if layer_id == len(self.layers) - 1:
            return self.log_odds(local)
        hidden = self.states[layer_id + 1].clone()
        hidden[:, self.mask_position] = local
        for downstream in self.layers[layer_id + 1:]:
            hidden = downstream(hidden)[0]
        return self.log_odds(hidden[:, self.mask_position])

    def validate(self, opposite_donors):
        """Compare optimized replay with a complete hooked BERT forward, including its MLM head."""
        idx = torch.arange(self.batch_size, device=self.device)
        for layer_id, head_id, donor in [(0, 1, None), (6, 2, opposite_donors), (11, 0, idx)]:
            def replace(_module, arguments):
                full = arguments[0].clone()
                block = slice(head_id * 64, (head_id + 1) * 64)
                full[:, self.mask_position, block] = 0 if donor is None else arguments[0][donor, self.mask_position, block]
                return (full,)
            handle = self.layers[layer_id].attention.output.dense.register_forward_pre_hook(replace)
            try:
                logits = self.model(self.ids).logits[:, self.mask_position, self.verb_ids]
            finally:
                handle.remove()
            expected = logits[:, 1] - logits[:, 0]
            actual = self.intervene(layer_id, head_id, donor)
            torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-4)
            if layer_id == 11:
                torch.testing.assert_close(actual, self.intact_log_odds, rtol=2e-5, atol=1e-4)


def as_numpy(tensor):
    return tensor.detach().cpu().numpy()


def select_heads(raw_dir, development):
    """Rank heads by their mean margin drop on development conflicts."""
    effects = []
    for frame_id, frame in development.groupby("frame", sort=False):
        conflict_rows = frame["condition"].eq("conflict").to_numpy()
        with np.load(raw_dir / f"dev-{frame_id:02}.npz") as saved:
            effects.append(saved["drop"][conflict_rows])
    scores = np.concatenate(effects).mean(axis=0)
    order = np.argsort(-scores.reshape(-1), kind="stable")[:3]
    selected = [tuple(map(int, np.unravel_index(i, scores.shape))) for i in order]
    rng = np.random.default_rng(CONTROL_SEED)
    tests = []
    for layer_index, head_index in selected:
        pool = [j for j in range(12) if (layer_index, j) not in selected]
        controls = rng.choice(pool, size=3, replace=False)
        tests.append(dict(layer=layer_index, head=head_index, controls=list(map(int, controls))))
    return tests


def donor_rows(frame, device):
    """Find both donors in the same frame with the same intervening noun."""
    lookup = {
        (row.subgroup, row.variant, row.subject_number, row.attractor_number): position
        for position, row in enumerate(frame.itertuples())
    }
    opposite_number = []
    same_number = []
    for row in frame.itertuples():
        # Each subgroup pairs two subject lemmas (variant 0 or 1) with one attractor.
        opposite_key = (row.subgroup, row.variant, 1 - row.subject_number, row.attractor_number)
        same_key = (row.subgroup, 1 - row.variant, row.subject_number, row.attractor_number)
        opposite_number.append(lookup[opposite_key])
        same_number.append(lookup[same_key])
    return torch.tensor(opposite_number, device=device), torch.tensor(same_number, device=device)


@torch.inference_mode()
def run(args):
    out = Path(args.out)
    raw = out / "raw"
    raw.mkdir(exist_ok=True, parents=True)
    sentences = generate()
    sentences.to_csv(out / "stimuli.csv", index=False)
    torch.set_num_threads(args.threads)
    engine = Experiment(args.checkpoint, args.device)
    # Experiment 1: save a margin drop for every sentence and every head.
    start = time.monotonic()
    for (split, frame_id), frame in sentences.groupby(["split", "frame"], sort=False):
        engine.prepare(frame)
        if frame_id == 0:
            opposite_donors, _ = donor_rows(frame, args.device)
            engine.validate(opposite_donors)
        drop = np.empty((len(frame), 12, 12), dtype=np.float32)
        # The correct margin is are minus is for plurals and is minus are for singulars.
        sign = torch.tensor(2 * frame.subject_number.to_numpy() - 1, device=args.device)
        for layer in range(12):
            for head in range(12):
                drop[:, layer, head] = as_numpy(
                    sign * (engine.intact_log_odds - engine.intervene(layer, head))
                )
        np.savez_compressed(
            raw / f"{split}-{frame_id:02}.npz",
            log_odds=as_numpy(engine.intact_log_odds),
            attention=as_numpy(engine.subject_attention),
            drop=drop,
        )
        print(f"Completed {split} frame {frame_id + 1}/10 after {time.monotonic()-start:.0f}s.", flush=True)
    # Experiment 2: choose heads using development sentences, then swap on held-out sentences.
    tests = select_heads(raw, sentences[sentences.split == "dev"])
    (out / "selection.json").write_text(json.dumps(tests, indent=2) + "\n")
    records = []
    for frame_id, frame in sentences[sentences.split == "test"].groupby("frame", sort=False):
        engine.prepare(frame)
        opposite, same = donor_rows(frame, args.device)
        for j, row in enumerate(frame.itertuples()):
            opposite_donor = frame.iloc[int(opposite[j])]
            same_number_donor = frame.iloc[int(same[j])]
            assert opposite_donor.set_id == row.set_id and opposite_donor.subject_number != row.subject_number
            assert same_number_donor.subject != row.subject and same_number_donor.subject_number == row.subject_number
            assert opposite_donor.attractor_token == same_number_donor.attractor_token == row.attractor_token
        sign = torch.tensor(2 * frame.subject_number.to_numpy() - 1, device=args.device)
        for test in tests:
            layer_index, selected_head = test["layer"], test["head"]
            for head_index in [selected_head, *test["controls"]]:
                for kind, donor in [("opposite", opposite), ("same", same)]:
                    # Orient both donor conditions toward the opposite of the recipient number.
                    shifts = as_numpy(
                        -sign * (engine.intervene(layer_index, head_index, donor) - engine.intact_log_odds)
                    )
                    for j, value in enumerate(shifts):
                        records.append(dict(
                            row=int(frame.index[j]),
                            source_row=int(frame.index[int(donor[j])]),
                            selected_layer=layer_index + 1,
                            selected_head=selected_head + 1,
                            patched_head=head_index + 1,
                            role="selected" if head_index == selected_head else "control",
                            donor=kind,
                            shift=float(value),
                        ))
    pd.DataFrame(records).to_csv(out / "patches.csv", index=False)
    print("Completed patching.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="Local snapshot of the pinned Hugging Face checkpoint")
    parser.add_argument("--device", default="cpu", help="cpu, cuda, or mps")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", default="results")
    run(parser.parse_args())

