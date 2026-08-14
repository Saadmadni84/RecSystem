"""Unit tests for RecSystem-PyTorch model implementations."""

import unittest
import torch
from models import BaseCTR, DIN, DIEN, ESMM, MoE, MMoE, CGC, PLE, AITM, KuaishouEBR, SIM, ETA


class TestRecommendationModels(unittest.TestCase):

    def setUp(self):
        self.batch_size = 16
        self.user_num = 100
        self.item_num = 500
        self.cate_num = 20
        self.seq_len = 10

        self.users = torch.randint(0, self.user_num, (self.batch_size,))
        self.items = torch.randint(0, self.item_num, (self.batch_size,))
        self.cates = torch.randint(0, self.cate_num, (self.batch_size,))
        self.hist_items = torch.randint(0, self.item_num, (self.batch_size, self.seq_len))
        self.hist_cates = torch.randint(0, self.cate_num, (self.batch_size, self.seq_len))
        self.times = torch.randint(0, 24, (self.batch_size,))
        self.hist_times = torch.randint(0, 24, (self.batch_size, self.seq_len))

    def test_base_ctr(self):
        model = BaseCTR(self.user_num, self.item_num, self.cate_num, 32)
        out = model(self.users, self.hist_items, self.items, self.cates)
        self.assertEqual(out.shape, (self.batch_size, 1))

    def test_din(self):
        model = DIN(self.user_num, self.item_num, self.cate_num, 32)
        out = model(self.users, self.hist_items, self.items, self.cates)
        self.assertEqual(out.shape, (self.batch_size, 1))

    def test_dien(self):
        model = DIEN(self.user_num, self.item_num, self.cate_num, 32, 64)
        out = model(self.users, self.hist_items, self.hist_cates, self.items, self.cates)
        self.assertEqual(out.shape, (self.batch_size, 1))

    def test_esmm(self):
        model = ESMM(self.user_num, self.item_num, 32, 32, 32)
        pctr, pctcvr = model(self.users, self.items)
        self.assertEqual(pctr.shape, (self.batch_size, 1))
        self.assertEqual(pctcvr.shape, (self.batch_size, 1))

    def test_mmoe(self):
        model = MMoE(expert_num=4, task_num=2, hidden_size=32, input_size=64)
        x = torch.randn(self.batch_size, 64)
        preds = model(x)
        self.assertEqual(len(preds), 2)
        self.assertEqual(preds[0].shape, (self.batch_size, 1))

    def test_ple(self):
        model = PLE(expert_list=[2, 2], common_expert_num=2, task_num=2, hidden_size=32, input_size=64)
        x = torch.randn(self.batch_size, 64)
        preds = model(x)
        self.assertEqual(len(preds), 2)
        self.assertEqual(preds[0].shape, (self.batch_size, 1))

    def test_sim(self):
        model = SIM(self.user_num, self.item_num, self.cate_num, 24, 32)
        out = model(self.users, self.hist_items, self.hist_cates, self.hist_times, self.items, self.cates, self.times)
        self.assertEqual(out.shape, (self.batch_size, 1))

    def test_eta(self):
        model = ETA(self.user_num, self.item_num, hash_size=16, hidden_size=32, top_k=5)
        long_term = torch.randint(0, self.item_num, (self.batch_size, 30))
        short_term = torch.randint(0, self.item_num, (self.batch_size, 10))
        out = model(self.users, self.items, long_term, short_term)
        self.assertEqual(out.shape, (self.batch_size, 1))


if __name__ == "__main__":
    unittest.main()
