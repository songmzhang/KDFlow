import unittest

import torch

from kdflow.loss.adaptive_kl_div import compute_adaptive_kl_div


class AdaptiveKLDivergenceTest(unittest.TestCase):
    def test_matching_token_has_zero_loss_and_gradient(self):
        student = torch.tensor([[0.5, -0.25, 1.0], [0.0, 1.0, 2.0]], requires_grad=True)
        teacher = student.detach().clone()
        teacher[1, 0] = 1.0

        losses = compute_adaptive_kl_div(student, teacher)
        losses.sum().backward()

        self.assertEqual(losses[0].item(), 0.0)
        self.assertGreater(losses[1].item(), 0.0)
        self.assertTrue(torch.isfinite(student.grad).all())
        torch.testing.assert_close(student.grad[0], torch.zeros_like(student.grad[0]))
        self.assertGreater(student.grad[1].abs().sum().item(), 0.0)
