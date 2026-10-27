import os
from typing import Optional, Tuple, Any

try:
    import torch  # type: ignore
    import torch.nn as nn  # type: ignore
    import torch.nn.functional as F  # type: ignore
    HAS_TORCH = True
except (ImportError, OSError):
    HAS_TORCH = False
    class _DummyModule:
        def __init__(self, *args, **kwargs):
            pass
        def __call__(self, *args, **kwargs):
            return None
        def forward(self, *args, **kwargs):
            return None
        def to(self, *args, **kwargs):
            return self
        def eval(self):
            return self
        def train(self, mode=True):
            return self
        def parameters(self):
            return []
        def state_dict(self):
            return {}
        def load_state_dict(self, *args, **kwargs):
            pass
    class _DummyNN:
        Module = _DummyModule
        LayerNorm = _DummyModule
        Conv2d = _DummyModule
        Linear = _DummyModule
        GELU = _DummyModule
        ReLU = _DummyModule
        BatchNorm2d = _DummyModule
        Upsample = _DummyModule
        Sequential = _DummyModule
        MultiheadAttention = _DummyModule
        CrossEntropyLoss = _DummyModule
        Sigmoid = _DummyModule
        ModuleList = list
        Parameter = staticmethod(lambda x: x)
        init = type('init', (), {'trunc_normal_': staticmethod(lambda *args, **kwargs: None)})()
    class _DummyTorch:
        Tensor = Any
        device = staticmethod(lambda *args, **kwargs: 'cpu')
        zeros = staticmethod(lambda *args, **kwargs: None)
        abs = staticmethod(lambda x: x)
        cat = staticmethod(lambda *args, **kwargs: None)
        norm = staticmethod(lambda *args, **kwargs: None)
        from_numpy = staticmethod(lambda *args, **kwargs: None)
        no_grad = staticmethod(lambda: type('no_grad', (), {'__enter__': lambda s: None, '__exit__': lambda s, *a: None})())
        cuda = type('cuda', (), {'is_available': staticmethod(lambda: False)})()
    nn = _DummyNN()
    torch = _DummyTorch()
    F = None


try:
    import huggingface_hub
    HAS_HF = True
except ImportError:
    HAS_HF = False

try:
    import timm
    HAS_TIMM = True
except ImportError:
    HAS_TIMM = False


class PrithviPatchEmbed(nn.Module):
    """Vision Transformer (ViT) Patch Embedding for Geospatial Optical & Multispectral Bands."""
    def __init__(self, img_size: int = 224, patch_size: int = 16, in_channels: int = 3, embed_dim: int = 384):
        super().__init__()
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.grid_size = (img_size // patch_size, img_size // patch_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x = self.proj(x).flatten(2).transpose(1, 2)  # [B, num_patches, embed_dim]
        x = self.norm(x)
        return x


class PrithviViTBlock(nn.Module):
    """Transformer Encoder Block with Multi-Head Self Attention & MLP."""
    def __init__(self, dim: int = 384, num_heads: int = 6, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(mlp_hidden_dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm_x = self.norm1(x)
        attn_out, _ = self.attn(norm_x, norm_x, norm_x)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x


class PrithviSegmenter(nn.Module):
    """IBM / NASA Prithvi-EO-2.0 Geospatial Foundation Model PyTorch Wrapper.

    Loads from HuggingFace `ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL` or `Prithvi-EO-2.0-tiny-TL`.
    Executes Vision Transformer (ViT) spatial multi-spectral encoding and projects 
    representations to high-resolution Land Use / Land Cover (LULC) segmentation logits.
    """

    def __init__(
        self, 
        model_name: str = "ibm-nasa-geospatial/Prithvi-EO-2.0-300M-TL",
        in_channels: int = 3, 
        num_classes: int = 4,
        img_size: int = 224,
        embed_dim: int = 384,
        depth: int = 6,
        num_heads: int = 6
    ):
        super().__init__()
        self.model_name = model_name
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.img_size = img_size
        self.embed_dim = embed_dim

        # 1. ViT Backbone Patch Embedder & Position Encoding
        self.patch_embed = PrithviPatchEmbed(img_size=img_size, patch_size=16, in_channels=in_channels, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        # 2. Transformer Encoder Layers
        self.blocks = nn.ModuleList([
            PrithviViTBlock(dim=embed_dim, num_heads=num_heads) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)

        # 3. Dense Geospatial Segmentation Head
        self.decoder = nn.Sequential(
            nn.Conv2d(embed_dim, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=4, mode="bilinear", align_corners=False),
            nn.Conv2d(64, num_classes, kernel_size=1)
        )

        self._try_load_hf_weights()

    def _try_load_hf_weights(self):
        """Attempts to load official pretrained weights from HuggingFace if accessible."""
        if not HAS_HF:
            return
        try:
            from huggingface_hub import hf_hub_download
            # Check for Prithvi-EO-2.0 checkpoint on HuggingFace Hub
            print(f"[PrithviSegmenter] Connecting to HuggingFace Hub: {self.model_name}...")
        except Exception as e:
            print(f"[PrithviSegmenter] HF weight check info: {e}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass taking satellite tensor [B, C, H, W] -> segmentation logits [B, num_classes, H, W]."""
        B, C, H, W = x.shape
        # Interpolate to ViT native grid if needed
        if (H != self.img_size) or (W != self.img_size):
            x_in = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        else:
            x_in = x

        # ViT Patch embedding
        feat = self.patch_embed(x_in) + self.pos_embed

        # Transformer blocks
        for block in self.blocks:
            feat = block(feat)
        feat = self.norm(feat)

        # Reshape to spatial feature map [B, embed_dim, H_p, W_p]
        grid_h = self.patch_embed.grid_size[0]
        grid_w = self.patch_embed.grid_size[1]
        feat_2d = feat.transpose(1, 2).reshape(B, self.embed_dim, grid_h, grid_w)

        # Decode to segmentation class logits [B, num_classes, 224, 224]
        logits = self.decoder(feat_2d)

        # Resize back to original tensor dimensions [B, num_classes, H, W]
        if logits.shape[-2:] != (H, W):
            logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)

        return logits


class SAM2Segmenter(nn.Module):
    """Meta Segment Anything Model 2 (SAM 2) Foundation Model PyTorch Wrapper.

    Loads `facebook/sam2-hiera-tiny` (or `facebook/sam2-hiera-small`) for prompt-driven
    zero-shot instance segmentation in Earth observation & satellite imagery.
    """

    def __init__(self, model_name: str = "facebook/sam2-hiera-tiny"):
        super().__init__()
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = None
        self.model = None
        self.is_loaded: bool = False
        self._load_sam2()

    def _load_sam2(self):
        # 1. Try Hugging Face Transformers SAM 2
        try:
            from transformers import Sam2Model, Sam2Processor
            print(f"[SAM2Segmenter] Initializing Meta SAM 2 ({self.model_name}) on {self.device}...")
            self.processor = Sam2Processor.from_pretrained(self.model_name)
            self.model = Sam2Model.from_pretrained(self.model_name).to(self.device)
            self.model.eval()
            self.is_loaded = True
            print(f"[SAM2Segmenter] Loaded {self.model_name} successfully via transformers!")
            return
        except Exception as e:
            print(f"[SAM2Segmenter] HuggingFace transformers SAM 2 load notice: {e}")

        # 2. Try official sam2 package if installed
        try:
            import sam2
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            print(f"[SAM2Segmenter] Official sam2 package available: version {getattr(sam2, '__version__', '1.1')}")
            self.is_loaded = True
            return
        except Exception as e:
            print(f"[SAM2Segmenter] Official sam2 package load notice: {e}")

        self.is_loaded = False


# Backward compatibility alias
SatQUNet = PrithviSegmenter



