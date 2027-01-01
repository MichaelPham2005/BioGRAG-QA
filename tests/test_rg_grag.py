from __future__ import annotations

import ast
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.dataset.medqa_umls import MedQAUMLSDataset, permute_umls_sample
from src.dataset.preprocess.medqa_umls_medcpt import (
    build_global_cui_metadata,
    build_name_to_cui_index,
    build_reranked_meta_text,
    build_role_mask,
    build_semantic_bridges,
    compute_graph_stats,
    compute_tier,
    extract_facts_from_view_rel,
    recover_t1_options,
    restore_unconnected_q_nodes,
)
from src.model.gnn import EdgeAwareGATv2
from src.model.graph_llm import RGGraphBranch, RGGraphLLM
from src.model.llm import LLM, build_prompt_token_ids, compute_choice_level_loss, prompt_template
from src.utils.ckpt import (
    _checkpoint_path,
    _extract_trainable_state_dict,
    _load_gnn_init_checkpoint,
    _save_checkpoint,
)
from src.utils.collate import collate_fn, make_graph_data
from src.utils.config import parse_args_llama
from src.utils.evaluate import (
    apply_aux_fusion,
    bootstrap_accuracy_ci,
    cyclic_calibrate_probs,
    exact_mcnemar_test,
    get_accuracy_medqa_umls,
    stratified_tier_metrics,
    tune_aux_fusion_alpha,
    tune_aux_fusion_params,
)
from src.utils.lr_schedule import adjust_all_learning_rates, adjust_learning_rate


class _TinyTokenizer:
    """Deterministic single-token tokenizer for fast CPU end-to-end model tests."""

    def __init__(self):
        self.vocab: dict[str, int] = {"<pad>": 0, "<eos>": 1, "A": 2, "B": 3, "C": 4, "D": 5, " A": 6, " B": 7, " C": 8, " D": 9}
        self.inv: dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.padding_side = "left"

    def _tok_one(self, text: str) -> list[int]:
        if text in self.vocab:
            return [self.vocab[text]]
        ids = []
        for word in text.split():
            if word not in self.vocab:
                idx = len(self.vocab)
                self.vocab[word] = idx
                self.inv[idx] = word
            ids.append(self.vocab[word])
        return ids or [0]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._tok_one(text)

    def __call__(self, texts, add_special_tokens: bool = False, return_tensors=None):
        if isinstance(texts, str):
            ids = self._tok_one(texts)
            if return_tensors == "pt":
                return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))
            return SimpleNamespace(input_ids=ids)
        batch_ids = [self._tok_one(t) for t in texts]
        if return_tensors == "pt":
            return SimpleNamespace(input_ids=torch.tensor(batch_ids, dtype=torch.long))
        return SimpleNamespace(input_ids=batch_ids)

    def batch_decode(self, seqs, skip_special_tokens: bool = True) -> list[str]:
        out = []
        for seq in seqs:
            toks = [self.inv.get(int(t), "") for t in seq.tolist() if not (skip_special_tokens and int(t) in (0, 1))]
            out.append(" ".join(t for t in toks if t).strip())
        return out


class _TinyCausalLM(nn.Module):
    """Minimal CausalLM supporting inputs_embeds, labels, logits_to_keep, and generate()."""

    def __init__(self, vocab_size: int = 512, hidden_size: int = 32):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size, vocab_size=vocab_size)
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.proj = nn.Linear(hidden_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.device = torch.device("cpu")

    def get_input_embeddings(self):
        return self.embed

    def forward(self, inputs_embeds=None, attention_mask=None, return_dict=True, labels=None, logits_to_keep=None):
        h = torch.tanh(self.proj(inputs_embeds))
        # Tiny causal mix with previous token so position matters
        h_prev = torch.cat([torch.zeros_like(h[:, :1, :]), h[:, :-1, :]], dim=1)
        logits = self.lm_head(h + 0.5 * h_prev)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        if logits_to_keep is not None:
            logits = logits[:, -logits_to_keep:, :]
        return SimpleNamespace(logits=logits, loss=loss)

    @torch.no_grad()
    def generate(
        self,
        inputs_embeds,
        max_new_tokens=3,
        attention_mask=None,
        pad_token_id=0,
        eos_token_id=1,
        do_sample=False,
        use_cache=True,
        return_dict_in_generate=False,
        output_scores=False,
    ):
        cur_embeds = inputs_embeds
        scores = []
        gen_ids = []
        for _ in range(max_new_tokens):
            out = self.forward(inputs_embeds=cur_embeds, attention_mask=attention_mask, return_dict=True)
            step_logits = out.logits[:, -1, :]
            next_tok = step_logits.argmax(dim=-1)
            scores.append(step_logits)
            gen_ids.append(next_tok)
            cur_embeds = torch.cat([cur_embeds, self.embed(next_tok).unsqueeze(1)], dim=1)
            if attention_mask is not None:
                attention_mask = torch.cat([attention_mask, torch.ones((attention_mask.size(0), 1), dtype=attention_mask.dtype)], dim=1)
        seq = torch.stack(gen_ids, dim=1)
        if return_dict_in_generate:
            return SimpleNamespace(sequences=seq, scores=tuple(scores))
        return seq


def _make_sample(idx: int, label: str, n_nodes: int, n_edges: int, linked_opts: list[int], tier: str, dim: int = 16):
    x = torch.randn((n_nodes, dim), dtype=torch.float16) if n_nodes > 0 else torch.empty((0, dim), dtype=torch.float16)
    if n_edges > 0 and n_nodes >= 2:
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        edge_attr = torch.randn((2, dim), dtype=torch.float16)
        edge_kind = torch.tensor([0, 1], dtype=torch.int8)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, dim), dtype=torch.float16)
        edge_kind = torch.empty((0,), dtype=torch.int8)

    role_mask = torch.zeros((n_nodes, 5), dtype=torch.bool)
    if n_nodes > 0:
        role_mask[0, 0] = True
        for oi in linked_opts:
            role_mask[min(oi, n_nodes - 1), 1 + oi] = True

    graph_stats = torch.zeros((1, 5, 4), dtype=torch.float32)
    graph_stats[0, 0, 0] = 1.0 if n_nodes > 0 else 0.0
    for oi in linked_opts:
        graph_stats[0, 1 + oi, 0] = 1.0
        graph_stats[0, 1 + oi, 1] = 1.0
        graph_stats[0, 1 + oi, 2] = 0.5

    q_emb = torch.randn((1, dim), dtype=torch.float16)
    return {
        "id": f"s-{idx}",
        "idx": idx,
        "stem": f"Clinical vignette number {idx} describing a unique patient case.",
        "choices": [{"label": l, "text": f"choice_{idx}_{l}"} for l in "ABCD"],
        "answerKey": label,
        "tier": tier,
        "reranked_meta_text": f"Related Facts:\n- Fact A for {idx}",
        "neutral_meta_text": f"Neutral Fact for {idx}",
        "x": x,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
        "edge_kind": edge_kind,
        "role_mask": role_mask,
        "graph_stats": graph_stats,
        "q_emb": q_emb,
    }


def _default_rg_args(**overrides):
    defaults = dict(
        max_txt_len=64,
        max_new_tokens=3,
        use_graph_text="True",
        eval_mode="dual",
        question_first="True",
        use_conf_gate="True",
        aux_loss_weight=0.3,
        choice_loss_weight=0.8,
        label_smoothing=0.05,
        gnn_in_dim=16,
        gnn_hidden_dim=16,
        gnn_num_layers=2,
        gnn_num_heads=4,
        gnn_dropout=0.0,
        llm_model_name="llama3_8b_instruct",
        dataset="medqa_umls",
        run_name="unit_test",
        output_dir="/tmp",
        lr=5e-5,
        lr_gnn=2e-4,
        min_lr_ratio=0.05,
        warmup_epochs=0.2,
        num_epochs=2,
        rg_grag="True",
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class Phase3RGGRAGTests(unittest.TestCase):
    def test_1_collate_preserves_shapes_and_empty_graphs(self):
        s_empty = _make_sample(0, "A", n_nodes=0, n_edges=0, linked_opts=[], tier="T0", dim=16)
        s_full = _make_sample(1, "B", n_nodes=4, n_edges=2, linked_opts=[0, 1, 2, 3], tier="T4a", dim=16)
        ds = MedQAUMLSDataset(records=[s_empty, s_full], split="test")
        batch = collate_fn([ds[0], ds[1]])
        g = batch["graph"]
        self.assertEqual(g.num_graphs, 2)
        self.assertEqual(tuple(g.graph_stats.shape), (2, 5, 4))
        self.assertEqual(tuple(g.q_emb.shape), (2, 16))
        self.assertEqual(tuple(g.x.shape), (4, 16))
        self.assertEqual(tuple(g.edge_index.shape), (2, 2))
        self.assertEqual(g.batch.tolist(), [1, 1, 1, 1])

        # Regression check: vanilla shim keeps edge_index, edge_attr, and edge_kind strictly aligned
        s_no_edge = _make_sample(2, "C", n_nodes=3, n_edges=0, linked_opts=[0, 2], tier="T2", dim=16)
        ds_van = MedQAUMLSDataset(records=[s_empty, s_no_edge], split="train", ensure_non_empty_for_vanilla=True)
        b_van = collate_fn([ds_van[0], ds_van[1]])
        gv = b_van["graph"]
        self.assertEqual(gv.edge_index.size(1), gv.edge_attr.size(0))
        self.assertEqual(gv.edge_index.size(1), gv.edge_kind.size(0))
        branch = RGGraphBranch(gnn_in_dim=16, gnn_hidden_dim=16, gnn_num_layers=2, gnn_num_heads=4, gnn_dropout=0.0)
        role_h, aux_logits, _ = branch(gv, batch_size=2)
        self.assertEqual(tuple(role_h.shape), (2, 5, 16))
        self.assertEqual(tuple(aux_logits.shape), (2, 4))

    def test_2_option_permutation_and_cyclic_calibration_exactness(self):
        s = _make_sample(0, "B", n_nodes=5, n_edges=2, linked_opts=[0, 1, 2, 3], tier="T4a", dim=16)
        perm = [2, 0, 3, 1]  # new slot 0=C, 1=A, 2=D, 3=B (gold moves to slot 3 -> 'D')
        new_choices, new_label, new_rm, new_gs = permute_umls_sample(
            s["choices"], s["answerKey"], s["role_mask"], s["graph_stats"], perm
        )
        self.assertEqual([c["text"] for c in new_choices], ["choice_0_C", "choice_0_A", "choice_0_D", "choice_0_B"])
        self.assertEqual(new_label, "D")
        torch.testing.assert_close(new_rm[:, 1 + 3], s["role_mask"][:, 1 + 1])
        torch.testing.assert_close(new_gs[:, 1 + 3, :], s["graph_stats"][:, 1 + 1, :])

        # Cyclic calibration recovers exact canonical distribution under any rotation
        canon = [0.10, 0.55, 0.25, 0.10]
        shift_probs = []
        for c in range(4):
            # In shift c, perm[j] = (j + c) % 4 -> slot j holds canonical option (j + c) % 4
            rotated = [[canon[(j + c) % 4] for j in range(4)]]
            shift_probs.append(rotated)
        avg_probs, preds = cyclic_calibrate_probs(shift_probs)
        for k in range(4):
            self.assertAlmostEqual(avg_probs[0][k], canon[k], places=6)
        self.assertEqual(preds, ["B"])

    def test_3_post_projector_gate_zero_and_init(self):
        torch.manual_seed(0)
        tok = _TinyTokenizer()
        llm = _TinyCausalLM(vocab_size=512, hidden_size=32)
        args = _default_rg_args()
        model = RGGraphLLM(args, llm_model=llm, tokenizer=tok)

        s = _make_sample(0, "C", n_nodes=4, n_edges=2, linked_opts=[0, 1, 2, 3], tier="T4a", dim=16)
        ds = MedQAUMLSDataset(records=[s], split="test")
        batch = collate_fn([ds[0]])

        soft_init, _, _, gates_init = model.encode_soft_tokens(batch, force_gate_zero=False)
        expected_gate = float(torch.sigmoid(torch.tensor(-3.0)).item())
        self.assertTrue(torch.allclose(gates_init, torch.full_like(gates_init, expected_gate), atol=1e-4))
        self.assertGreater(float(soft_init.abs().max().item()), 0.0)

        # Post-projector gate == 0 MUST yield exact zero soft_tokens (proves no LayerNorm cancellation)
        soft_zero, _, _, gates_zero = model.encode_soft_tokens(batch, force_gate_zero=True)
        self.assertTrue(torch.all(gates_zero == 0.0))
        self.assertTrue(torch.all(soft_zero == 0.0))

    def test_4_aux_loss_masks_t0_and_t1_and_unlinked_distractors(self):
        torch.manual_seed(0)
        branch = RGGraphBranch(gnn_in_dim=16, gnn_hidden_dim=16, gnn_num_layers=2, gnn_num_heads=4, gnn_dropout=0.0)
        # T0: no options linked
        s_t0 = _make_sample(0, "A", n_nodes=0, n_edges=0, linked_opts=[], tier="T0", dim=16)
        # T1: gold is B (1), only A (0) and C (2) linked
        s_t1 = _make_sample(1, "B", n_nodes=4, n_edges=2, linked_opts=[0, 2], tier="T1", dim=16)
        ds_bad = MedQAUMLSDataset(records=[s_t0, s_t1], split="train")
        b_bad = collate_fn([ds_bad[0], ds_bad[1]])
        _, aux_bad, gs_bad = branch(b_bad["graph"], batch_size=2)
        loss_bad, n_valid_bad = branch.compute_aux_loss(aux_bad, b_bad["label"], gs_bad)
        self.assertEqual(n_valid_bad, 0)
        self.assertEqual(float(loss_bad.item()), 0.0)

        # T4: gold is B (1), only A (0) and B (1) linked -> C, D masked to -1e4
        s_t4 = _make_sample(2, "B", n_nodes=4, n_edges=2, linked_opts=[0, 1], tier="T4a", dim=16)
        ds_ok = MedQAUMLSDataset(records=[s_t1, s_t4], split="train")
        b_ok = collate_fn([ds_ok[0], ds_ok[1]])
        _, aux_ok, gs_ok = branch(b_ok["graph"], batch_size=2)
        loss_ok, n_valid_ok = branch.compute_aux_loss(aux_ok, b_ok["label"], gs_ok)
        self.assertEqual(n_valid_ok, 1)
        self.assertTrue(torch.isfinite(loss_ok))
        loss_ok.backward()
        self.assertIsNotNone(branch.aux_head[0].weight.grad)
        self.assertGreater(float(branch.aux_head[0].weight.grad.abs().sum().item()), 0.0)
        # Confirm unlinked distractor options C and D have near-zero probability on T4
        probs_ok = branch.compute_aux_probs(aux_ok, gs_ok)
        self.assertLess(float(probs_ok[1, 2].item()), 1e-6)
        self.assertLess(float(probs_ok[1, 3].item()), 1e-6)

    def test_5_edge_aware_gatv2_handles_empty_and_is_edge_sensitive(self):
        torch.manual_seed(0)
        enc = EdgeAwareGATv2(in_channels=16, hidden_channels=16, out_channels=16, num_layers=2, num_heads=4, edge_dim=16, dropout=0.0)
        enc.eval()

        # Empty nodes
        h_empty = enc(torch.empty((0, 16)), torch.empty((2, 0), dtype=torch.long), torch.empty((0,), dtype=torch.long), torch.randn(1, 16))
        self.assertEqual(tuple(h_empty.shape), (0, 16))

        # Nodes with zero edges
        x = torch.randn(3, 16)
        b = torch.zeros(3, dtype=torch.long)
        q = torch.randn(1, 16)
        h_no_edge = enc(x, torch.empty((2, 0), dtype=torch.long), b, q)
        self.assertEqual(tuple(h_no_edge.shape), (3, 16))
        self.assertTrue(torch.isfinite(h_no_edge).all())

        # Edge attribute & edge_kind sensitivity
        ei = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
        ea1 = torch.randn(2, 16)
        ea2 = ea1 * -1.5
        ek1 = torch.tensor([0, 0], dtype=torch.long)
        ek2 = torch.tensor([1, 1], dtype=torch.long)
        h1 = enc(x, ei, b, q, edge_attr=ea1, edge_kind=ek1)
        h2 = enc(x, ei, b, q, edge_attr=ea2, edge_kind=ek1)
        h3 = enc(x, ei, b, q, edge_attr=ea1, edge_kind=ek2)
        self.assertFalse(torch.allclose(h1, h2))
        self.assertFalse(torch.allclose(h1, h3))

    def test_6_rg_graph_llm_e2e_and_left_pad_choice_loss_index(self):
        torch.manual_seed(0)
        tok = _TinyTokenizer()
        llm = _TinyCausalLM(vocab_size=512, hidden_size=32)
        args = _default_rg_args(max_txt_len=16)
        model = RGGraphLLM(args, llm_model=llm, tokenizer=tok)

        s0 = _make_sample(0, "A", n_nodes=4, n_edges=2, linked_opts=[0, 1, 2, 3], tier="T4a", dim=16)
        s0["stem"] = "Short stem"
        s1 = _make_sample(1, "D", n_nodes=4, n_edges=2, linked_opts=[0, 1, 2, 3], tier="T4b", dim=16)
        s1["stem"] = "Much longer clinical vignette with many extra tokens to force asymmetric left padding"
        ds = MedQAUMLSDataset(records=[s0, s1], split="train")
        batch = collate_fn([ds[0], ds[1]])

        # Verify left-padded pred_pos logits match unpadded single-sample next-token logits
        model.eval()
        with torch.no_grad():
            inp, mask, _, label_lens, max_len, _, _, _ = model._assemble_embeddings(batch, include_labels=True)
            out_batched = model.model(inputs_embeds=inp, attention_mask=mask, return_dict=True)
            pos0 = max_len - label_lens[0] - 1
            pos1 = max_len - label_lens[1] - 1

            b0 = collate_fn([ds[0]])
            inp0, mask0, _, ll0, ml0, _, _, _ = model._assemble_embeddings(b0, include_labels=True)
            out0 = model.model(inputs_embeds=inp0, attention_mask=mask0, return_dict=True)
            torch.testing.assert_close(out_batched.logits[0, pos0], out0.logits[0, ml0 - ll0[0] - 1], atol=1e-5, rtol=1e-5)

            b1 = collate_fn([ds[1]])
            inp1, mask1, _, ll1, ml1, _, _, _ = model._assemble_embeddings(b1, include_labels=True)
            out1 = model.model(inputs_embeds=inp1, attention_mask=mask1, return_dict=True)
            torch.testing.assert_close(out_batched.logits[1, pos1], out1.logits[0, ml1 - ll1[0] - 1], atol=1e-5, rtol=1e-5)

        # Train step + dual inference + gate_zero
        model.train()
        loss = model(batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIn("choice_loss", model.last_loss_components)
        self.assertIn("aux_loss", model.last_loss_components)

        model.eval()
        out_std = model.inference(batch, force_gate_zero=False)
        out_gz = model.inference(batch, force_gate_zero=True)
        self.assertEqual(len(out_std["probs_raw"]), 2)
        self.assertEqual(len(out_std["probs_gnn"]), 2)
        self.assertEqual(out_gz["gate_means"], [[0.0] * 5, [0.0] * 5])

        # Verify Graph-Shuffle produces a derangement (no sample keeps its own graph)
        ds_shuf = MedQAUMLSDataset(records=[s0, s1], split="test", shuffle_graphs_seed=123)
        self.assertNotEqual(ds_shuf.graph_shuffle_map[0], 0)
        self.assertNotEqual(ds_shuf.graph_shuffle_map[1], 1)

        # Verify Qwen2.5 ChatML template selection
        qwen_bos, qwen_eu, qwen_eos = prompt_template(SimpleNamespace(llm_model_name="qwen25_7b_instruct"))
        self.assertIn("<|im_start|>", qwen_bos)
        self.assertIn("<|im_end|>", qwen_eos)
        self.assertIn("assistant", qwen_eu)

    def test_7_ckpt_strips_bnb_buffers_handoff_and_lr_schedule(self):
        class _FakeBNBQuantSub(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.ones(4), requires_grad=False)
                self.register_buffer("absmax", torch.zeros(4))
                self.register_buffer("quant_state_bitsandbytes__nf4", torch.zeros(2))

        class _FakeBNBModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.graph_branch = RGGraphBranch(gnn_in_dim=16, gnn_hidden_dim=16, gnn_num_layers=2, gnn_num_heads=4)
                self.frozen_w = _FakeBNBQuantSub()

        with tempfile.TemporaryDirectory() as td:
            m = _FakeBNBModel()
            sd = _extract_trainable_state_dict(m)
            self.assertFalse(any("absmax" in k or "bitsandbytes" in k or k.startswith("frozen_w") for k in sd))
            self.assertTrue(any(k.startswith("graph_branch.") for k in sd))

            args = _default_rg_args(output_dir=td, run_name="stage1")
            opt = torch.optim.AdamW(m.graph_branch.parameters(), lr=1e-3)
            ckpt_path = _save_checkpoint(m.graph_branch, opt, 0, args, suffix="gnn_pretrain_best")
            self.assertTrue(Path(ckpt_path).is_file())

            m2 = _FakeBNBModel()
            with torch.no_grad():
                for p in m2.graph_branch.parameters():
                    p.zero_()
            _load_gnn_init_checkpoint(m2, ckpt_path)
            for p1, p2 in zip(m.graph_branch.parameters(), m2.graph_branch.parameters()):
                torch.testing.assert_close(p1, p2)

            # Empty/mismatched checkpoint raises RuntimeError
            bad_path = Path(td) / "bad.pt"
            torch.save({"model": {"wrong_key": torch.zeros(1)}}, bad_path)
            with self.assertRaises(RuntimeError):
                _load_gnn_init_checkpoint(m2, str(bad_path))

        # LR scheduler handles warmup_epochs=0 and multiple param groups cleanly
        sched_args = SimpleNamespace(warmup_epochs=0.0, num_epochs=2, min_lr_ratio=0.05, lr_gnn=2e-4, rg_grag="True")
        g0 = {"params": [torch.nn.Parameter(torch.zeros(1))], "lr": 5e-5, "base_lr": 5e-5}
        g1 = {"params": [torch.nn.Parameter(torch.zeros(1))], "lr": 2e-4, "base_lr": 2e-4}
        fake_opt = SimpleNamespace(param_groups=[g0, g1])
        lrs_start = adjust_all_learning_rates(fake_opt, 5e-5, 0.0, sched_args)
        lrs_end = adjust_all_learning_rates(fake_opt, 5e-5, 2.0, sched_args)
        self.assertAlmostEqual(lrs_start[0], 5e-5, places=8)
        self.assertAlmostEqual(lrs_start[1], 2e-4, places=8)
        self.assertAlmostEqual(lrs_end[0], 5e-5 * 0.05, places=8)
        self.assertAlmostEqual(lrs_end[1], 2e-4 * 0.05, places=8)

    def test_8_stage0_helpers_preserve_0hop_restore_q_and_conditional_t2_profiles(self):
        rec = {
            "answerKey": "A",
            "choices": [
                {"label": "A", "text": "Aspirin therapy"},
                {"label": "B", "text": "Unlinked option"},
                {"label": "C", "text": "Beta blocker"},
                {"label": "D", "text": "Statin"},
            ],
            "q_cuis": ["C001", "C002"],
            "opt_cuis": {"A": ["C010"], "B": [], "C": ["C020"], "D": ["C030"]},
            "opt_min_dist": {"A": 0, "B": None, "C": None, "D": None},
            "opt_non_hub_dist": {"A": 0, "B": None, "C": None, "D": None},
            "graph_nodes": [
                {"node_id": 0, "cui": "C010", "name": "Aspirin", "sty": "Pharmacologic Substance", "def": "Pain reliever.", "roles": ["Q", "opt_A", "bridge"]},
            ],
            "graph_edges": [],
            "view_rel": "[Option A: Aspirin therapy]\n- Exact concept match: Aspirin\n",
            "view_meta": "Concept Definitions & Semantic Types:\n- Aspirin (Pharmacologic Substance): Pain reliever.\n- Unused Concept (Disease): Should be filtered out.\n",
            "option_concept_notes": ["Aspirin (Drug): Short def.", "Statin (Drug): Lipid lowering."],
        }
        other_rec = {
            "graph_nodes": [
                {"node_id": 0, "cui": "C002", "name": "Chest pain", "sty": "Sign or Symptom", "def": "Pain in chest.", "roles": ["Q"]},
                {"node_id": 1, "cui": "C999", "name": "Unlinked option", "sty": "Finding", "def": "Fallback concept.", "roles": ["opt_C"]},
            ]
        }
        meta = build_global_cui_metadata({"train": [rec], "dev": [other_rec]})
        nodes, restored = restore_unconnected_q_nodes(rec, meta)
        self.assertEqual(restored, 1)
        self.assertEqual(nodes[-1]["cui"], "C002")
        self.assertNotIn("bridge", nodes[0]["roles"])

        name_idx = build_name_to_cui_index(meta)
        nodes, opt_cuis_new, n_rec = recover_t1_options(rec, nodes, meta, name_idx)
        self.assertEqual(n_rec, 1)
        self.assertEqual(opt_cuis_new["B"], ["C999"])

        facts = extract_facts_from_view_rel(rec["view_rel"])
        self.assertEqual(facts, ["Exact concept match: Aspirin"])

        # < 4 facts -> includes Option Concept Profiles, filters out Unused Concept
        text_sparse = build_reranked_meta_text(facts, [0.9], nodes, rec["view_meta"], rec["option_concept_notes"], top_k=8)
        self.assertIn("Exact concept match: Aspirin", text_sparse)
        self.assertIn("Aspirin (Pharmacologic Substance)", text_sparse)
        self.assertNotIn("Unused Concept", text_sparse)
        self.assertIn("Option Concept Profiles:", text_sparse)

        # >= 4 facts -> skips Option Concept Profiles
        many_facts = [f"Fact {i} about Aspirin" for i in range(5)]
        text_dense = build_reranked_meta_text(many_facts, [0.1, 0.9, 0.5, 0.8, 0.2], nodes, rec["view_meta"], rec["option_concept_notes"], top_k=4)
        self.assertNotIn("Option Concept Profiles:", text_dense)

        self.assertEqual(compute_tier(rec), "T4a")
        rm = build_role_mask(nodes)
        embs = torch.eye(len(nodes), len(nodes))
        # Force high similarity between restored Q node (index 1) and recovered B node (index 2)
        embs[1] = torch.tensor([0.0, 1.0, 0.0])
        embs[2] = torch.tensor([0.0, 0.99, 0.14])
        pairs, bcounts = build_semantic_bridges(embs, rm, rec["opt_min_dist"], tau=0.70, max_bridges_per_opt=2)
        self.assertEqual(bcounts["B"], 1)
        self.assertEqual(len(pairs), 2)
        gs = compute_graph_stats(rm, rec["opt_min_dist"], bcounts)
        self.assertEqual(tuple(gs.shape), (1, 5, 4))
        self.assertEqual(float(gs[0, 0, 3].item()), 1.0)
        self.assertEqual(float(gs[0, 2, 3].item()), 1.0)

    def test_9_notebook_and_evaluate_helpers(self):
        nb_dir = Path(__file__).resolve().parents[1] / "notebook"
        for nb_name in ("phase3_rg_grag_kaggle.ipynb", "phase3_rg_grag_colab.ipynb"):
            nb_path = nb_dir / nb_name
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            self.assertEqual(nb["nbformat"], 4)
            full_src = []
            for i, cell in enumerate(nb["cells"]):
                if cell["cell_type"] == "code":
                    src = "".join(cell["source"])
                    ast.parse(src, filename=f"{nb_name}_cell_{i}")
                    full_src.append(src)
            joined = "\n".join(full_src)
            self.assertIn("https://github.com/MichaelPham2005/BioGRAG-QA.git", joined)
            self.assertNotIn("tman3110/BioGRAG-QA.git", joined)
            self.assertIn('"--batch_size", str(BATCH_SIZE)', joined)
            self.assertIn('"--grad_steps", str(GRAD_STEPS)', joined)
            self.assertIn("BATCH_SIZE = 1", joined)
            self.assertIn("GRAD_STEPS = 16", joined)
            self.assertIn('"--gnn_pretrain_epochs", "50"', joined)
            self.assertIn('RUN_OWNER = "myan"', joined)
            self.assertIn("full_umls_phase2", joined)
            self.assertIn("medqa-umls2026ab_v1-grag_medcpt_{TAU_TAG}_all-splits", joined)
            if "kaggle" in nb_name:
                self.assertIn("FORCE_PRETRAIN = False", joined)
                self.assertIn("SYNC_COPIED_PREV_TO_DRIVE = False", joined)
                self.assertIn("_run_dir_score", joined)
                self.assertIn("sync_from_drive_if_newer", joined)
                self.assertIn('GPU0_QUEUE = ["run4_rg_grag"]', joined)
                self.assertIn('GPU1_QUEUE = ["run3_vanilla_grag"]', joined)
                self.assertIn("connect_drive", joined)
                self.assertIn("DriveFolder", joined)
                self.assertIn("legacy_aliases", joined)
                self.assertNotIn('INPUT_DIR.mkdir', joined)
                self.assertNotIn('BASE_DIR.mkdir', joined)

        # Verify nested Kaggle-extracted plain .jsonl discovery and loading
        from src.dataset.preprocess.medqa_umls_medcpt import _find_split_file, _load_jsonl_gz

        with tempfile.TemporaryDirectory() as td:
            nested = Path(td) / "medqa_full_umls_2026AB_v1_grag_train.jsonl.gz"
            nested.mkdir(parents=True)
            plain_fp = nested / "medqa_full_umls_2026AB_v1_grag_train.jsonl"
            plain_fp.write_text('{"id":"x","stem":"s"}\n', encoding="utf-8")
            found = _find_split_file(Path(td), "medqa_full_umls_2026AB_v1_grag_{split}.jsonl.gz", "train")
            self.assertEqual(found, plain_fp)
            loaded_rows = _load_jsonl_gz(found)
            self.assertEqual(len(loaded_rows), 1)
            self.assertEqual(loaded_rows[0]["id"], "x")

        # Verify force_mc_logits switches eval_mode temporarily and restores it
        with patch.dict(sys.modules, {"wandb": SimpleNamespace()}):
            if "train" in sys.modules:
                del sys.modules["train"]
            from train import _eval_medqa_umls_loader

        class _DummyEvalModel:
            def __init__(self):
                self.eval_mode = "dual"
                self.seen_modes = []

            def eval(self):
                return self

            def inference(self, batch, force_gate_zero=False):
                self.seen_modes.append(self.eval_mode)
                return {
                    "id": batch["id"],
                    "label": batch["label"],
                    "pred": ["A"] * len(batch["id"]),
                    "pred_logits": ["A"] * len(batch["id"]),
                    "probs_raw": [[0.9, 0.05, 0.03, 0.02]] * len(batch["id"]),
                }

        dummy_m = _DummyEvalModel()
        dummy_loader = [{"id": ["0"], "label": ["A"]}]
        _, acc_mc, _ = _eval_medqa_umls_loader(dummy_m, dummy_loader, force_mc_logits=True)
        self.assertEqual(acc_mc, 1.0)
        self.assertEqual(dummy_m.seen_modes, ["mc_logits"])
        self.assertEqual(dummy_m.eval_mode, "dual")

        # McNemar + Bootstrap + Fusion + get_accuracy_medqa_umls (incl. orig_tier)
        mcn = exact_mcnemar_test([True, True, False, False], [True, False, True, True])
        self.assertEqual(mcn["net"], 1)
        self.assertGreater(mcn["p_value"], 0.0)
        ci = bootstrap_accuracy_ci([True, True, True, False], n_resamples=200, seed=7)
        self.assertLessEqual(ci["ci_low"], ci["mean"])
        self.assertLessEqual(ci["mean"], ci["ci_high"])

        alpha = tune_aux_fusion_alpha(
            [[0.4, 0.6, 0.0, 0.0], [0.6, 0.4, 0.0, 0.0]],
            [[0.9, 0.1, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0]],
            ["A", "A"],
            tiers=["T4a", "T4b"],
        )
        self.assertGreater(alpha, 0.0)

        with tempfile.TemporaryDirectory() as td:
            out_csv = str(Path(td) / "test.csv")
            eval_out = [{
                "id": ["0", "1"],
                "idx": [0, 1],
                "label": ["A", "B"],
                "pred": ["A", "B"],
                "pred_logits": ["A", "B"],
                "probs_raw": [[0.8, 0.1, 0.05, 0.05], [0.1, 0.7, 0.1, 0.1]],
                "probs_gnn": [[0.7, 0.1, 0.1, 0.1], [0.2, 0.6, 0.1, 0.1]],
                "aux_pred": ["A", "B"],
                "gate_means": [[0.1] * 5, [0.2] * 5],
                "tier": ["T4a", "T2"],
                "orig_tier": ["T4a", "T1"],
            }]
            acc = get_accuracy_medqa_umls(eval_out, out_csv, cyclic_probs=eval_out[0]["probs_raw"], fusion_alpha=0.1)
            self.assertEqual(acc, 1.0)
            self.assertTrue((Path(td) / "test.preds.jsonl").is_file())
            preds_rows = [json.loads(l) for l in (Path(td) / "test.preds.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(preds_rows[1]["orig_tier"], "T1")
            metrics = json.loads((Path(td) / "test.metrics.json").read_text(encoding="utf-8"))
            self.assertIn("by_tier_cyclic", metrics)
            self.assertIn("by_orig_tier_cyclic", metrics)
            self.assertIn("T1", metrics["by_orig_tier_cyclic"])
            self.assertIn("gate_means_by_tier", metrics)

    def test_10_rg_grag_v3_gate_pcc_fusion_and_lr_gate(self):
        # 1. Gate bias init -1.0 + exact 0.0 masking on unlinked slots
        args = SimpleNamespace(
            max_txt_len=128,
            max_new_tokens=3,
            use_graph_text="True",
            eval_mode="dual",
            question_first="True",
            use_conf_gate="True",
            gate_bias_init=-1.0,
            gate_mask_unlinked="True",
            aux_loss_weight=0.3,
            choice_loss_weight=0.8,
            label_smoothing=0.05,
            gnn_in_dim=16,
            gnn_hidden_dim=16,
            gnn_num_layers=2,
            gnn_num_heads=2,
            gnn_dropout=0.0,
            llm_model_name="llama3_8b_instruct",
            lr=5e-5,
            lr_gnn=2e-4,
            lr_gate=1e-3,
            wd=0.05,
        )
        tok = _TinyTokenizer()
        lm = _TinyCausalLM(vocab_size=512, hidden_size=32)
        model = RGGraphLLM(args, llm_model=lm, tokenizer=tok)

        s_t0 = _make_sample(0, "A", n_nodes=0, n_edges=0, linked_opts=[], tier="T0", dim=16)
        s_t1 = _make_sample(1, "B", n_nodes=3, n_edges=2, linked_opts=[0, 2], tier="T1", dim=16)
        ds = MedQAUMLSDataset(records=[s_t0, s_t1], split="test")
        batch = collate_fn([ds[0], ds[1]])
        soft_tokens, _, _, gates = model.encode_soft_tokens(batch)
        # T0: all 5 slots unlinked => exact zero gate and exact zero soft tokens
        self.assertTrue(torch.all(gates[0] == 0.0))
        self.assertTrue(torch.all(soft_tokens[0] == 0.0))
        # T1: Q (0), opt_A (1), opt_C (3) linked => sigmoid(-1.0) ≈ 0.2689; opt_B (2), opt_D (4) => 0.0
        self.assertAlmostEqual(float(gates[1, 0, 0].item()), torch.sigmoid(torch.tensor(-1.0)).item(), places=4)
        self.assertAlmostEqual(float(gates[1, 1, 0].item()), torch.sigmoid(torch.tensor(-1.0)).item(), places=4)
        self.assertEqual(float(gates[1, 2, 0].item()), 0.0)
        self.assertAlmostEqual(float(gates[1, 3, 0].item()), torch.sigmoid(torch.tensor(-1.0)).item(), places=4)
        self.assertEqual(float(gates[1, 4, 0].item()), 0.0)

        # 2. Dedicated lr_gate param group in _build_optimizer (wd=0.0)
        with patch.dict(sys.modules, {"wandb": SimpleNamespace()}):
            if "train" in sys.modules:
                del sys.modules["train"]
            import train as train_mod

        opt = train_mod._build_optimizer(model, args)
        group_map = {g["name"]: g for g in opt.param_groups}
        self.assertEqual(set(group_map.keys()), {"llm_lora", "gnn_branch", "conf_gate"})
        self.assertAlmostEqual(group_map["llm_lora"]["lr"], 5e-5)
        self.assertAlmostEqual(group_map["gnn_branch"]["lr"], 2e-4)
        self.assertAlmostEqual(group_map["conf_gate"]["lr"], 1e-3)
        self.assertEqual(group_map["conf_gate"]["weight_decay"], 0.0)

        # 3. Partial-Coverage Conditioned (PCC) fusion preserves unlinked options & T0/1-linked items
        p_llm = [
            [0.35, 0.30, 0.20, 0.15],  # partial T1 (opt B unlinked)
            [0.25, 0.45, 0.20, 0.10],  # T0 (uniform GNN)
            [0.50, 0.20, 0.20, 0.10],  # 1-linked only
            [0.40, 0.45, 0.10, 0.05],  # high-conf GNN favoring A
            [0.40, 0.45, 0.10, 0.05],  # low-conf GNN slightly favoring A
        ]
        p_gnn = [
            [0.80, 0.00, 0.10, 0.10],
            [0.25, 0.25, 0.25, 0.25],
            [1.00, 0.00, 0.00, 0.00],
            [0.95, 0.02, 0.02, 0.01],
            [0.28, 0.24, 0.24, 0.24],
        ]
        fused, preds = apply_aux_fusion(p_llm, p_gnn, alpha=0.4, fusion_mode="pcc", gamma=1.0)
        self.assertAlmostEqual(fused[0][1], p_llm[0][1], places=7)  # exact unlinked preservation
        self.assertAlmostEqual(sum(fused[0]), 1.0, places=6)
        self.assertEqual(fused[1], p_llm[1])  # T0 uniform untouched
        self.assertEqual(fused[2], p_llm[2])  # 1-linked untouched
        self.assertGreater(fused[3][0], fused[4][0])  # higher confidence => stronger GNN shift
        self.assertEqual(preds[3], "A")

        # 4. tune_aux_fusion_params returns valid (alpha, gamma) improving synthetic dev acc
        alpha_pcc, gamma_pcc = tune_aux_fusion_params(
            [[0.42, 0.48, 0.05, 0.05], [0.44, 0.46, 0.05, 0.05]],
            [[0.92, 0.04, 0.02, 0.02], [0.85, 0.05, 0.05, 0.05]],
            ["A", "A"],
            fusion_mode="pcc",
        )
        self.assertGreater(alpha_pcc, 0.0)
        self.assertIn(gamma_pcc, (0.0, 0.5, 1.0, 2.0))

        # 5. Verify generated Phase 3B Kaggle v3 notebook parses cleanly & uses all v3 flags
        v3_path = Path(__file__).resolve().parents[1] / "notebook" / "phase3b_rg_grag_v3_kaggle.ipynb"
        self.assertTrue(v3_path.is_file(), f"Missing {v3_path}")
        nb = json.loads(v3_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_src = []
        for i, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                ast.parse(src, filename=f"phase3b_rg_grag_v3_kaggle_cell_{i}")
                code_src.append(src)
        joined = "\n".join(code_src)
        for token in (
            "--gate_bias_init",
            "--gate_mask_unlinked",
            "--lr_gate",
            "--fusion_mode",
            "ncbi/MedCPT-Cross-Encoder",
            "rg_grag_cache_ce",
            'GPU0_QUEUE = ["run4_rg_grag_v3"]',
            'GPU1_QUEUE = ["run2_text_ce"]',
        ):
            self.assertIn(token, joined)


if __name__ == "__main__":
    unittest.main()
