"""Trusted numeric-only memory gate for concurrent evaluation.

This is sampled operational protection, not a hard memory cap or attribution of
system swap to the inference server. It never opens task or response files.
"""
import math


class MemoryGate:
    RSS_LIMIT=36_000_000_000
    SWAP_GROWTH_LIMIT=2_000_000_000
    MISSING_LIMIT=3

    def __init__(self):
        self.samples=0;self.missing=0;self.complete=0
        self.swap_baseline=None;self.peak_rss=0;self.swap_growth=0

    @staticmethod
    def _counter(value):
        return type(value) in (int,float) and math.isfinite(value) and value>=0

    def check(self,sample):
        self.samples+=1
        rss=sample.get('tree_rss_bytes');swap=sample.get('system_swap_bytes')
        rss_valid=sample.get('rss_available') is True and self._counter(rss) and rss>0
        swap_valid=self._counter(swap)
        if rss_valid:
            self.peak_rss=max(self.peak_rss,rss)
            if rss>self.RSS_LIMIT:raise RuntimeError('concurrent memory safety: RSS exceeds 36e9 bytes')
        if swap_valid:
            if self.swap_baseline is None:self.swap_baseline=swap
            self.swap_growth=max(self.swap_growth,swap-self.swap_baseline)
            if self.swap_growth>self.SWAP_GROWTH_LIMIT:
                raise RuntimeError('concurrent memory safety: system swap growth exceeds 2e9 bytes')
        if not rss_valid or not swap_valid:
            self.missing+=1
            if self.missing>=self.MISSING_LIMIT:
                raise RuntimeError('concurrent memory safety: required RSS/system-swap counters missing for three samples')
            return
        self.missing=0;self.complete+=1

    def finish(self):
        if not self.complete or self.missing:
            raise RuntimeError('concurrent memory safety: required counters unavailable at completion')
        return dict(rss_limit_bytes=self.RSS_LIMIT,system_swap_growth_limit_bytes=self.SWAP_GROWTH_LIMIT,samples=self.samples,complete_samples=self.complete,peak_tree_rss_bytes=self.peak_rss,system_swap_baseline_bytes=self.swap_baseline,peak_system_swap_growth_bytes=self.swap_growth,missing_sample_limit=self.MISSING_LIMIT,note='Sampled memory gate, not a hard limit; system swap is not process attribution.')
