"""
Embedding extraction. Every backend turns one audio clip into ONE fixed-length vector.

There is no training here: these are pretrained networks used as frozen feature
extractors. Each network was trained on a different objective, so comparing them
tells you something:
  - panns  : CNN14 trained to tag AudioSet's 527 sound classes (2048-d)
  - clap   : LAION-CLAP, audio encoder trained to match audio with text captions (512-d)
  - vggish : older AudioSet-trained CNN from Google (128-d); runs anywhere, good sanity check
  - mfcc   : NOT deep learning. Mean+std of 20 MFCCs (40-d). This is the baseline:
             if the deep models don't beat it, the "deep" part isn't adding anything.

Models that produce one vector per short frame are mean-pooled over time.
"""
import numpy as np
import torch

from .data import load_audio


class Embedder:
    name = "base"
    sr = 16000
    dim = None

    def embed(self, y: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def embed_files(self, paths, verbose=True):
        out = []
        for i, p in enumerate(paths):
            out.append(self.embed(load_audio(p, self.sr)))
            if verbose and (i + 1) % 50 == 0:
                print(f"  [{self.name}] {i + 1}/{len(paths)}")
        return np.stack(out).astype(np.float32)


class MFCCEmbedder(Embedder):
    name, sr, dim = "mfcc", 22050, 40

    def embed(self, y):
        import librosa
        m = librosa.feature.mfcc(y=y, sr=self.sr, n_mfcc=20)
        return np.concatenate([m.mean(1), m.std(1)])


class VGGishEmbedder(Embedder):
    name, sr, dim = "vggish", 16000, 128

    def __init__(self, device="cpu"):
        from torchvggish import vggish, vggish_input
        self._to_examples = vggish_input.waveform_to_examples
        # postprocess=False -> raw 128-d embeddings (skip PCA + 8-bit quantization)
        self.model = vggish(postprocess=False).eval().to(device)
        self.device = device

    @torch.no_grad()
    def embed(self, y):
        ex = self._to_examples(y, self.sr, return_tensor=True).to(self.device)  # (frames,1,96,64)
        return self.model(ex).mean(0).cpu().numpy()


class PANNsEmbedder(Embedder):
    """CNN14 from panns_inference. First run downloads ~300 MB from Zenodo to ~/panns_data."""
    name, sr, dim = "panns", 32000, 2048

    def __init__(self, device="cpu"):
        from panns_inference import AudioTagging
        self.model = AudioTagging(checkpoint_path=None, device=device)

    def embed(self, y):
        _, emb = self.model.inference(y[None, :])
        return emb[0]


class CLAPEmbedder(Embedder):
    """LAION-CLAP via Hugging Face transformers. First run downloads weights from the HF Hub."""
    name, sr, dim = "clap", 48000, 512

    def __init__(self, device="cpu", checkpoint="laion/clap-htsat-unfused"):
        from transformers import ClapModel, ClapProcessor
        self.processor = ClapProcessor.from_pretrained(checkpoint)
        self.model = ClapModel.from_pretrained(checkpoint).eval().to(device)
        self.device = device

    @torch.no_grad()
    def embed(self, y):
        try:
            inputs = self.processor(audio=y, sampling_rate=self.sr, return_tensors="pt")
        except TypeError:  # older transformers used `audios=`
            inputs = self.processor(audios=y, sampling_rate=self.sr, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        feats = self.model.get_audio_features(**inputs)
        if not torch.is_tensor(feats):  # transformers >= 5 returns an output object
            feats = feats.pooler_output
        return feats[0].cpu().numpy()


BACKENDS = {"mfcc": MFCCEmbedder, "vggish": VGGishEmbedder, "panns": PANNsEmbedder, "clap": CLAPEmbedder}


def get_embedder(name, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cls = BACKENDS[name]
    return cls() if name == "mfcc" else cls(device=device)
