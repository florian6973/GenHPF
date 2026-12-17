"""The MEDS collator drops token columns that are padding in every event of the batch; the model's outputs and
gradients must not change."""

import torch
import torch.nn.functional as F

from genhpf.datasets.meds_dataset import HierarchicalMEDSDataset
from genhpf.models.genhpf_predictor import GenHPFPredictor, GenHPFPredictorConfig

TOKENS = 64


def make_dataset():
    ds = HierarchicalMEDSDataset.__new__(HierarchicalMEDSDataset)
    ds.max_events, ds.dummy_token_id, ds.pad_token_id = 12, 101, 0
    ds.simclr, ds.label, ds.tasks = False, True, ["meds_binary_classification"]
    return ds


def make_sample(rng, num_events, longest):
    ids = torch.zeros(num_events, TOKENS, dtype=torch.long)
    for e in range(num_events):
        n = int(torch.randint(3, longest + 1, (1,), generator=rng))
        ids[e, :n] = torch.randint(1000, 2000, (n,), generator=rng)
    types = (ids > 0).long() * 2
    dpes = (ids > 0).long()
    return {"id": 0, "input_ids": ids, "type_ids": types, "dpe_ids": dpes,
            "meds_binary_classification": torch.tensor([1.0])}


def test_collator_trims_to_longest_real_event():
    rng = torch.Generator().manual_seed(0)
    batch = make_dataset().collator([make_sample(rng, 15, 20), make_sample(rng, 5, 9)])
    ids = batch["net_input"]["input_ids"]
    assert ids.shape == (2, 12, 20)
    assert ids[:, :, -1].ne(0).any()
    assert all(v.shape == ids.shape for v in batch["net_input"].values())


def test_trimming_leaves_outputs_and_gradients_unchanged():
    rng = torch.Generator().manual_seed(1)
    torch.manual_seed(0)
    cfg = GenHPFPredictorConfig(
        tasks=["meds_binary_classification"], num_labels=[1], encoder_max_seq_len=TOKENS, agg_max_seq_len=12,
        structure="hierarchical", embedding_method="text", vocab_size=28996, debug=False,
    )
    model = GenHPFPredictor(cfg).double()
    for m in model.modules():  # dropout draws depend on tensor shapes; switch it off to compare exactly
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
        if isinstance(m, torch.nn.MultiheadAttention):
            m.dropout = 0.0
    model.train()
    net = make_dataset().collator([make_sample(rng, 15, 20), make_sample(rng, 5, 9), make_sample(rng, 12, 30)])[
        "net_input"
    ]
    full = {k: F.pad(v, (0, TOKENS - v.size(-1))) for k, v in net.items()}
    results = []
    for inp in (net, full):
        model.zero_grad()
        out = model(**inp)["meds_binary_classification"]
        out.sum().backward()
        results.append((out.detach(), [p.grad.clone() for p in model.parameters() if p.grad is not None]))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=1e-12)
    for a, b in zip(results[0][1], results[1][1]):
        torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-12)
