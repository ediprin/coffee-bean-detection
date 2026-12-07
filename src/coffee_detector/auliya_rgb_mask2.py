"""Matched identity-frontend control for the historical HAAR_MASK2 arm."""

from torch import nn

from coffee_detector.auliya_mask2 import HaarMask2Model


RGB_MASK2_ARM = 'RGB_MASK2'
RGB_MASK2_PROTOCOL = 'auliya-official-fold-a-rgb-mask2-factorial-v1'


class RgbMask2Model(HaarMask2Model):
    """Reuse the identical subpixel head and replace only the fixed Haar frontend."""

    def __init__(self, cfg, *, ch=3, nc=None, verbose=True):
        super().__init__(cfg, ch=ch, nc=nc, verbose=verbose)
        self.input_enhancer = nn.Identity()
        self.frequency_arm = RGB_MASK2_ARM
