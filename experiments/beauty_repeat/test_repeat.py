"""CPU regression tests. Run with python experiments/beauty_repeat/test_repeat.py."""
from itertools import product
from pathlib import Path
import sys
import unittest

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "model"))
from main import TIGER, train
from repetition import history_presence, normalize_repeat_shift, prefix_presence, prefix_frequency_mse
from catalog import catalog_search, catalog_tables
from motivation import pair_counts, summarize


RESIDUAL = {"prefix_only": True, "token_residual": True}
R2 = dict(RESIDUAL, residual_l2_only=True)
N12 = dict(RESIDUAL, normalize_residual=True)
N2 = dict(R2, normalize_residual=True)
FEATURE_RUNS = [dict(RESIDUAL, residual_levels=levels, residual_features=features)
                for levels, features in [([2], 'fr'), ([2], 'p'), ([1, 2, 3], 'fr'),
                                         ([1], 'fr'), ([3], 'fr'), ([1], 'frp'),
                                         ([1], 'p'), ([1, 2], 'fr')]]
GATE_RUNS = [dict(RESIDUAL, residual_levels=[1], residual_features='fr', shared_gates=g)
             for g in ('deep', 'none')]
ATTN = dict(RESIDUAL, residual_levels=[1], residual_features='attn')
CONCAT = dict(ATTN, residual_features='attn_concat')
VARIANTS = ({"split_levels": [2]}, {"split_levels": [2, 3]}, {"prefix_only": True},
            RESIDUAL, R2, N12, N2, *FEATURE_RUNS, ATTN, CONCAT)


def activate_residual(net):
    if net.residual is not None:
        for head in net.residual.heads:
            head[-1].weight.normal_(std=.25)


def toy_model(levels=None, **options):
    torch.manual_seed(42)
    return TIGER(dict(num_layers=2, num_decoder_layers=2, d_model=16, d_ff=32,
                      num_heads=2, d_kv=8, dropout_rate=0, vocab_size=13,
                      pad_token_id=0, eos_token_id=0, feed_forward_proj="relu",
                      repeat_levels=levels, **options)).eval()


class TestRepeat(unittest.TestCase):
    def setUp(self):
        self.x = torch.tensor([[0, 0, 0, 0, 1, 4, 7, 11, 2, 4, 9, 12],
                               [3, 5, 8, 10, 2, 5, 8, 12, 3, 6, 7, 10]])
        self.mask = self.x.ne(0).long()
        self.y = torch.tensor([[3, 4, 9, 10], [1, 5, 7, 11]])

    def test_prefix_frequency_mse(self):
        # The fifth item would match the target exactly, but is masked out.
        x = torch.tensor([[1,4,7,10, 1,6,7,11, 2,4,7,10, 1,4,8,12, 1,4,7,11]])
        y = torch.tensor([[1,4,7,11]])
        mask = torch.ones_like(x)
        mask[:, -4:] = 0
        logits = torch.randn(1, 4, 13, requires_grad=True)
        p = logits.softmax(-1)[0]
        expected = torch.stack([3*p[0,1]+p[0,2], 2*p[1,4]+p[1,6],
                                p[2,7]+p[2,8], p[3,10]]) / 4
        true = torch.tensor([.75, .5, .25, 0.])
        mse = prefix_frequency_mse(logits, x, mask, y)
        torch.testing.assert_close(mse, (expected - true).square())
        mse.mean().backward()
        self.assertTrue((logits.grad.norm(dim=-1) > 0).all())
        # A second, shorter history with no matching L1 contributes zero at L2-L4.
        x2 = torch.zeros_like(x)
        x2[:, -4:] = torch.tensor([2,4,7,11])
        batch = prefix_frequency_mse(logits.repeat(2,1,1), torch.cat([x,x2]),
                                     torch.cat([mask,x2.ne(0)]), y.repeat(2,1))
        other = torch.zeros(4)
        other[0] = p[0,2].square()
        torch.testing.assert_close(batch, (mse + other) / 2)

    def test_a_loss_weight_and_gradients(self):
        net = toy_model()
        opt = torch.optim.SGD(net.parameters(), lr=0.)
        batch = dict(history=self.x, attention_mask=self.mask, target=self.y)
        for weight in (0., .1, .5, 3.):
            ce, logits = net(self.x, self.mask, self.y)
            mse = prefix_frequency_mse(logits, self.x, self.mask, self.y)
            expected = ce + weight * mse.mean()
            grad = torch.autograd.grad(expected, net.model.shared.weight)[0]
            actual = train(net, [batch], opt, 'cpu', weight)
            self.assertAlmostEqual(actual, expected.item(), places=6)
            torch.testing.assert_close(net.model.shared.weight.grad, grad)

    def test_f_loss_uses_corrected_logits(self):
        net = toy_model([1, 2, 3, 4], prefix_only=True)
        with torch.no_grad():
            net.model.repeat_bias.fill_(0.5)
        labels = self.x[:, -4:]
        ce, logits = net(self.x, self.mask, labels)
        mse = prefix_frequency_mse(logits, self.x, self.mask, labels).mean()
        gate = net.model.repeat_bias
        self.assertTrue((torch.autograd.grad(mse, gate, retain_graph=True)[0].abs() > 0).all())
        expected = ce + 3 * mse
        grad = torch.autograd.grad(expected, gate)[0]
        batch = dict(history=self.x, attention_mask=self.mask, target=labels)
        actual = train(net, [batch], torch.optim.SGD(net.parameters(), lr=0.), 'cpu', 3.)
        self.assertAlmostEqual(actual, expected.item(), places=6)
        torch.testing.assert_close(gate.grad, grad)

    def test_seen_set_and_padding(self):
        mask = self.mask.clone()
        mask[0, -4:] = 0
        seen = history_presence(self.x, 13, mask)
        self.assertFalse(seen[:, :, 0].any())
        self.assertEqual(seen[0].nonzero().tolist(), [[0, 1], [1, 4], [2, 7], [3, 11]])
        self.assertEqual(seen[1].sum(1).tolist(), [2, 2, 2, 2])

    def test_zero_init_gradient_and_signed_gates(self):
        base, net = toy_model(), toy_model([1, 2, 3, 4])
        loss, logits = net(self.x, self.mask, self.y)
        raw = base(self.x, self.mask, self.y)[1]
        torch.testing.assert_close(raw, logits, rtol=0, atol=0)
        loss.backward()
        self.assertTrue((net.model.repeat_weight.grad.norm(dim=1) > 0).all())
        with torch.no_grad():
            net.model.repeat_bias.copy_(torch.tensor([1., -.75, .5, -.1]))
        loss, adjusted = net(self.x, self.mask, self.y)
        seen = history_presence(self.x, 13)
        torch.testing.assert_close(adjusted, raw + net.model.repeat_bias[:, None] * seen)
        # Token 4 occurs twice, never below prefix 3. Apply the shift once.
        self.assertAlmostEqual((adjusted - raw)[0, 1, 4].item(), -.75, places=6)
        torch.testing.assert_close(loss, F.cross_entropy(adjusted.flatten(0, 1), self.y.flatten()))

    def test_selected_levels(self):
        net = toy_model([1, 3])
        with torch.no_grad():
            net.model.repeat_bias.fill_(1)
        delta = net(self.x, self.mask, self.y)[1] - toy_model()(self.x, self.mask, self.y)[1]
        self.assertEqual(delta.ne(0).any(2)[0].tolist(), [True, False, True, False])

    def test_prefix_variants(self):
        # 4 appears under both roots. 8 follows 4, but under the wrong root.
        x = torch.tensor([[1, 4, 7, 10, 2, 4, 8, 11, 2, 5, 9, 12, 3, 6, 7, 10]])
        mask = torch.ones_like(x)
        mask[:, -4:] = 0
        y = torch.tensor([[1, 4, 7, 12]])
        raw = toy_model()(x, mask, y)[1]
        for options in VARIANTS:
            net = toy_model([1, 2, 3, 4], **options)
            loss, initial = net(x, mask, y)
            torch.testing.assert_close(initial, raw, rtol=0, atol=0)
            loss.backward()
            self.assertTrue((net.model.repeat_weight.grad.norm(dim=1) > 0).all())
            with torch.no_grad():
                net.model.repeat_bias.fill_(1.)
                if net.model.split_levels:
                    self.assertTrue((net.model.cross_weight.grad.norm(dim=1) > 0).all())
                    net.model.cross_bias.fill_(-2.)
            expected = torch.zeros_like(raw)
            expected[0, 0, [1, 2]] = 1.
            expected[0, 1, 4] = expected[0, 2, 7] = expected[0, 3, 10] = 1.
            if not net.model.prefix_only:
                expected[0, 1, 5] = -2.
                expected[0, 2, [8, 9]] = -2. if 3 in net.model.split_levels else 1.
                expected[0, 3, [11, 12]] = 1.
            torch.testing.assert_close(net(x, mask, y)[1] - raw, expected)

    def test_residual_features_and_gradients(self):
        # For parent 1, token 4 occurs at distances 3 and 1, not 2 (parent 2).
        x = torch.tensor([[0, 0, 0, 0, 1, 4, 7, 10, 2, 4, 8, 11,
                           1, 4, 9, 12, 1, 5, 7, 10]])
        mask = x.ne(0).long()
        y = torch.tensor([[1, 4, 7, 11]])
        base = toy_model([1, 2, 3, 4], prefix_only=True)
        net = toy_model([1, 2, 3, 4], **RESIDUAL)
        res = net.model.residual
        loss, initial = net(x, mask, y)
        torch.testing.assert_close(initial, base(x, mask, y)[1], rtol=0, atol=0)
        loss.backward()
        for head in res.heads:
            self.assertGreater(head[-1].weight.grad.norm(), 0)
        net.zero_grad()
        with torch.no_grad():
            activate_residual(net.model)
            net.model.repeat_bias.fill_(.3)
            base.model.repeat_bias.fill_(.3)
        loss, actual = net(x, mask, y)
        loss.backward()
        self.assertGreater(res.position.weight.grad.norm(), 0)
        with torch.no_grad():
            expected = base(x, mask, y)[1].clone()
            h = net.model(input_ids=x, attention_mask=mask, labels=y).decoder_hidden_states[-1]
            for k, token, distances in [(0, 1, [0, 1, 3]), (0, 2, [2]),
                                         (1, 4, [1, 3]), (1, 5, [0])]:
                features = torch.cat([h[0, k], torch.tensor([len(distances), min(distances)]).log1p(),
                                      res.position.weight[distances].mean(0)])
                expected[0, k, token] += res.heads[k](features).squeeze()
            torch.testing.assert_close(actual, expected)
            torch.testing.assert_close(actual[:, 2:], base(x, mask, y)[1][:, 2:], rtol=0, atol=0)

    def test_feature_and_level_ablations(self):
        # Only the oldest and newest items share both target parents.
        x = torch.tensor([[1, 4, 7, 10, 2, 4, 7, 11, 1, 5, 7, 11, 1, 4, 7, 12]])
        y = torch.tensor([[1, 4, 7, 11]])
        mask = torch.ones_like(x)
        levels = [1, 2, 3, 4]
        base = toy_model(levels, prefix_only=True)
        raw = base(x, mask, y)[1].detach()
        ref = toy_model(levels, **FEATURE_RUNS[2]).model.residual
        for cfg in FEATURE_RUNS:
            net = toy_model(levels, **cfg)
            res = net.model.residual
            features = cfg['residual_features']
            fr = features == 'fr'
            self.assertEqual(res.levels, tuple(cfg['residual_levels']))
            self.assertEqual(res.position is None, fr)
            self.assertEqual(len(res.heads), len(res.levels))
            for level, head in zip(res.levels, res.heads):
                self.assertEqual(head[0].in_features, 16 + {'fr': 2, 'p': 16, 'frp': 18}[features])
                if fr:
                    torch.testing.assert_close(head[0].weight, ref.heads[level-1][0].weight)
            with torch.no_grad():
                activate_residual(net.model)
                expected = raw.clone()
                h = net.model(input_ids=x, attention_mask=mask, labels=y).decoder_hidden_states[-1]
                for k, token, ds in [(1, 1, [0, 1, 3]), (1, 2, [2]), (2, 4, [0, 3]),
                                     (2, 5, [1]), (3, 7, [0, 3])]:
                    if k in res.levels:
                        parts = [h[0, k-1]]
                        if features != 'p':
                            parts.append(torch.tensor([len(ds), min(ds)]).log1p())
                        if features != 'fr':
                            parts.append(res.position.weight[ds].mean(0))
                        head = res.heads[res.levels.index(k)]
                        expected[0, k-1, token] += head(torch.cat(parts)).squeeze()
            loss, actual = net(x, mask, y)
            torch.testing.assert_close(actual, expected)
            loss.backward()
            for head in res.heads:
                self.assertGreater(head[-1].weight.grad.norm(), 0)
            if not fr:
                self.assertGreater(res.position.weight.grad.norm(), 0)

    def test_normalization_edges_and_gradients(self):
        logits = torch.tensor([[1000., 999., 998.], [1., 2., 3.], [2., 2., 1.]], requires_grad=True)
        present = torch.tensor([[True, True, False], [False, True, False], [False]*3])
        shift = torch.tensor([[-2., 1., 0.], [0., 1., 0.], [0.]*3], requires_grad=True)
        delta = normalize_repeat_shift(logits, shift, present)
        self.assertFalse(delta[1:].any())
        self.assertFalse(delta[~present].any())
        changed = (logits + delta).softmax(-1)
        self.assertGreater(changed[0, 1], changed[0, 0])
        torch.testing.assert_close(changed[~present], logits.softmax(-1)[~present], atol=1e-5, rtol=1e-5)
        F.cross_entropy(logits + delta, torch.tensor([0, 1, 2])).backward()
        self.assertTrue(torch.isfinite(logits.grad).all() and torch.isfinite(shift.grad).all())
        self.assertFalse(shift.grad[1:].any())
        self.assertGreater(shift.grad[0].norm(), 0)

    def test_residual_scope_and_probability_mass(self):
        levels = [1, 2, 3, 4]
        x = torch.tensor([[1, 4, 7, 10, 2, 4, 9, 12, 1, 5, 8, 11]]).repeat(3, 1)
        y = torch.tensor([[1, 4, 7, 11], [2, 4, 8, 11], [3, 6, 9, 12]])
        mask = x.ne(0).long()
        base = toy_model(levels, prefix_only=True)
        ref = toy_model(levels, **RESIDUAL).model.residual
        with torch.no_grad():
            base.model.repeat_bias.fill_(.7)
        raw = base(x, mask, y)[1].detach()
        for option in (R2, N12, N2):
            net = toy_model(levels, **option)
            res = net.model.residual
            first = 2 if option.get('residual_l2_only') else 1
            self.assertEqual(len(res.heads), 3-first)
            torch.testing.assert_close(res.heads[-1][0].weight, ref.heads[1][0].weight)
            with torch.no_grad():
                net.model.repeat_bias.fill_(.7)
                activate_residual(net.model)
            loss, z = net(x, mask, y)
            torch.testing.assert_close(z[:, 2:], raw[:, 2:], rtol=0, atol=0)
            if first == 2:
                torch.testing.assert_close(z[:, 0], raw[:, 0], rtol=0, atol=0)
            for k in range(first, 3):
                p = prefix_presence(x, net.model._shift_right(y), k, z.size(-1))
                before, after = raw[:, k-1], z[:, k-1]
                self.assertFalse(torch.allclose(before[0], after[0]))
                torch.testing.assert_close(before[~p], after[~p])
                if option.get('normalize_residual'):
                    torch.testing.assert_close((before.softmax(-1)*p).sum(-1),
                                               (after.softmax(-1)*p).sum(-1))
                    torch.testing.assert_close(before.softmax(-1)[~p], after.softmax(-1)[~p])
                    if k == 2:
                        torch.testing.assert_close(before[1:], after[1:], rtol=0, atol=0)
                else:
                    self.assertFalse(torch.allclose(before[1], after[1]))
            loss.backward()
            for head in res.heads:
                self.assertGreater(head[-1].weight.grad.norm(), 0)
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))

    def test_candidate_attention(self):
        residual = toy_model([1, 2, 3, 4], **ATTN).model.residual
        with torch.no_grad():
            for projection in residual.attention.children():
                torch.nn.init.eye_(projection.weight)
        # Two matches of token 1, a singleton 2 and a padding item.
        history = torch.tensor([[0, 0, 0, 0, 1, 4, 7, 10, 2, 4, 8, 11, 1, 5, 9, 12]])
        path = torch.zeros(1, 1, dtype=torch.long)
        encoded = torch.zeros(1, 16, 16)
        encoded[0, :, 0] = torch.tensor([100., 1., 50., 3.]).repeat_interleave(4)
        encoded.requires_grad_()
        hidden = torch.zeros(1, 16)
        hidden[0, 0] = 4.
        features = []
        hook = residual.heads[0].register_forward_pre_hook(lambda _, args: features.append(args[0]))
        with torch.no_grad():
            residual.heads[0][-1].bias.fill_(1.)
        shift = residual(hidden, history, path, 1, 13, encoder_hidden=encoded)
        empty = residual(hidden, history * 0, path, 1, 13, encoder_hidden=encoded)
        hook.remove()
        torch.testing.assert_close(shift, history_presence(history, 13)[:, 0].float())
        self.assertTrue((empty == 0).all())
        pooled = torch.tensor([1., 3.]).softmax(0) @ torch.tensor([1., 3.])
        torch.testing.assert_close(features[0][0, :, 0], torch.tensor([pooled, 50., pooled, 0.]))
        torch.testing.assert_close(features[0][0, :2, -2:], torch.tensor([[2., 0.], [1., 1.]]).log1p())
        features[0][0, 0, 0].backward()
        self.assertEqual(encoded.grad[0, :4].abs().sum(), 0)
        self.assertEqual(encoded.grad[0, 8:12].abs().sum(), 0)
        self.assertTrue(all(p.grad.norm() > 0 for p in residual.attention.parameters()))

    def test_concat_inputs(self):
        # A singleton has fixed attention weight 1, but the direct h path remains.
        residual = toy_model([1, 2, 3, 4], **CONCAT).model.residual
        hidden = torch.randn(1, 16, requires_grad=True)
        encoded = torch.randn(1, 8, 16, requires_grad=True)
        history = torch.tensor([[1, 4, 7, 10, 2, 4, 9, 11]])
        features = []
        hook = residual.heads[0].register_forward_pre_hook(lambda _, args: features.append(args[0]))
        residual(hidden, history, torch.zeros(1, 1, dtype=torch.long), 1, 13, encoder_hidden=encoded)
        hook.remove()
        value = residual.attention.value(encoded[:, 4:].mean(1))
        expected = torch.cat([hidden, value, torch.tensor([[1., 0.]]).log1p()], -1)
        torch.testing.assert_close(features[0][:, 0], expected)
        features[0][:, 0].sum().backward()
        torch.testing.assert_close(hidden.grad, torch.ones_like(hidden))
        self.assertEqual(encoded.grad[:, :4].abs().sum(), 0)
        self.assertGreater(encoded.grad[:, 4:].norm(), 0)

    def test_gate_ablation(self):
        x = torch.tensor([[1, 4, 7, 10, 2, 4, 9, 11]])
        mask = torch.ones_like(x)
        y = torch.tensor([[1, 4, 7, 12]])
        raw = toy_model()(x, mask, y)[1].detach()
        ref = toy_model([1, 2, 3, 4], **FEATURE_RUNS[3]).model.residual
        for options in GATE_RUNS:
            net = toy_model([1, 2, 3, 4], **options)
            model = net.model
            deep = options['shared_gates'] == 'deep'
            self.assertEqual(model.gate_levels, (2, 3, 4) if deep else ())
            torch.testing.assert_close(model.residual.state_dict(), ref.state_dict())
            torch.testing.assert_close(net(x, mask, y)[1], raw, rtol=0, atol=0)
            expected = raw.clone()
            expected[0, 0, [1, 2]] += .5
            with torch.no_grad():
                model.residual.heads[0][-1].bias.fill_(.5)
                if deep:
                    model.repeat_bias.copy_(torch.tensor([1., 2., 3.]))
                    for k, token in enumerate([4, 7, 10], 1):
                        expected[0, k, token] += k
                else:
                    self.assertIsNone(model.repeat_weight)
                    self.assertIsNone(model.repeat_bias)
            loss, actual = net(x, mask, y)
            torch.testing.assert_close(actual, expected)
            loss.backward()
            self.assertGreater(model.residual.heads[0][-1].weight.grad.norm(), 0)
            if deep:
                self.assertTrue((model.repeat_weight.grad.norm(dim=1) > 0).all())

    def test_cached_vs_teacher_forcing(self):
        for options in ({}, *VARIANTS, *GATE_RUNS):
            self.check_cache(toy_model([1, 2, 3, 4], **options).model)

    def check_cache(self, net):
        with torch.no_grad():
            if net.repeat_weight is not None:
                net.repeat_weight.normal_()
            activate_residual(net)
            if net.split_levels:
                net.cross_weight.normal_()
        raw = net(self.x, attention_mask=self.mask, labels=self.y).logits
        seen = history_presence(self.x, 13)
        encoded = net.encoder(self.x, attention_mask=self.mask)
        decoder_ids = net._shift_right(self.y)
        cache = None
        for k in range(4):
            inputs = net.prepare_inputs_for_generation(
                decoder_ids[:, :k + 1], attention_mask=self.mask, past_key_values=cache,
                encoder_outputs=encoded, decoder_seen=seen, decoder_history=self.x, use_cache=True)
            result = net(**inputs)
            torch.testing.assert_close(result.logits[:, -1], raw[:, k], rtol=1e-5, atol=1e-5)
            cache = result.past_key_values

    def test_constrained_beams_match_transformers(self):
        # Fewer valid roots than beams, as in Beauty (26 roots, beam 30).
        catalog = dict(enumerate(product([1, 2, 3], [4, 5, 6], [7, 8], [10, 11, 12])))
        def allowed(_, prefix):
            p = tuple(prefix.tolist()[1:])
            return sorted({sid[len(p)] for sid in catalog.values() if sid[:len(p)] == p})
        tables = catalog_tables(catalog, 13, 'cpu')
        configs = [(None, {}), ([1, 2, 3, 4], {}), ([2, 3, 4], {})]
        for levels, options in configs + [([1, 2, 3, 4], v) for v in (*VARIANTS, *GATE_RUNS)]:
            net = toy_model(levels, **options)
            if levels:
                with torch.no_grad():
                    if net.model.repeat_weight is not None:
                        net.model.repeat_weight.normal_(std=.25)
                    activate_residual(net.model)
                    if net.model.split_levels:
                        net.model.cross_weight.normal_(std=.25)
            fast = catalog_search(net.model, self.x, self.mask, tables, 5)
            reference = net.generate(self.x, self.mask, 5, prefix_allowed_tokens_fn=allowed)
            self.assertTrue(torch.equal(fast, reference[:, 1:].reshape(2, 5, 4)))

    def test_leave_one_out_pairs_and_jackknife(self):
        keys = np.array([0, 0, 1, 0, 2])
        h = np.array([[0, 1, 3], [0, 0, 2], [0, 2, 4], [2, 3, 4]])
        y = np.array([3, 2, 1, 2])
        counts = pair_counts(keys, h, y)
        brute = np.array([[keys[t] in keys[row[row > 0]] for row in h] for t in y])
        np.testing.assert_array_equal(counts[0], brute.diagonal())
        np.fill_diagonal(brute, False)
        np.testing.assert_array_equal(counts[1], brute.sum(1))
        np.testing.assert_array_equal(counts[2], brute.sum(0))
        result = summarize(counts)
        self.assertAlmostEqual(result["other_rate"], brute.sum() / 12)


if __name__ == "__main__":
    unittest.main()
