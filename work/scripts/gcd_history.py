"""Inference-only known-latent projection for Euler EDM; no learned history branch."""
import torch

class HistoryProjection:
    def __init__(self, sampler):
        assert type(sampler).__name__ == 'EulerEDMSampler'
        assert sampler.s_churn == 0
        self.original = sampler.sampler_step
        self.history = self.noise = None
        self.calls = 0
        sampler.sampler_step = self.step

    def set_history(self, history, noise):
        assert history.shape == noise.shape == (4, 4, 32, 48)
        self.history = history.detach().clone()
        self.noise = noise.detach().clone()
        self.calls = 0

    def project(self, x, sigma):
        y = x.clone()
        s = sigma[:4].reshape(4, 1, 1, 1)
        y[:4] = self.history + s * self.noise
        return y

    def step(self, sigma, next_sigma, denoiser, x, cond, uc=None, gamma=0.0):
        if self.history is None:
            return self.original(sigma, next_sigma, denoiser, x, cond, uc, gamma)
        assert gamma == 0
        x = self.project(x, sigma)
        result = self.original(sigma, next_sigma, denoiser, x, cond, uc, gamma)
        self.calls += 1
        return self.project(result, next_sigma)
