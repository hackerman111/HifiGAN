from dataclasses import dataclass
from functools import lru_cache
from math import prod
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from torch.nn import functional as F

SAMPLE_RATE = 16000
SPEAKER_CHANNELS = 192
MIN_REFERENCE_SAMPLES = SAMPLE_RATE
SPEAKER_MODEL = "speechbrain/spkrec-ecapa-voxceleb"
SPEAKER_REVISION = "0f99f2d0ebe89ac095bcc5903c4dd8f72b367286"
ENCODER_CACHE = Path("data/hifivc_backbones")
CONFORMER_ASR = "conformer"
WAV2VEC2_ASR = "wav2vec2"
CONFORMER_CHECKPOINT = "stt_en_conformer_ctc_large_ls.nemo"
CONFORMER_URL = (
    "https://api.ngc.nvidia.com/v2/models/nvidia/nemo/"
    "stt_en_conformer_ctc_large_ls/versions/1.0.0/files/" + CONFORMER_CHECKPOINT
)


@dataclass(frozen=True)
class ASRSpec:
    channels: int
    upsample_rates: tuple[int, ...]

    @property
    def hop_length(self):
        return prod(self.upsample_rates)


ASR_SPECS = {
    CONFORMER_ASR: ASRSpec(512, (8, 5, 4, 4)),
    WAV2VEC2_ASR: ASRSpec(29, (8, 5, 4, 2)),
}


@lru_cache(maxsize=8)
def _resampler(sample_rate):
    return torchaudio.transforms.Resample(sample_rate, SAMPLE_RATE)


def read_voice_audio(path):
    samples, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    audio = torch.from_numpy(samples).mean(dim=1).unsqueeze(0)
    if not audio.numel() or not torch.isfinite(audio).all():
        raise ValueError(f"Expected finite, nonempty audio in {path}")
    if sample_rate != SAMPLE_RATE:
        audio = _resampler(sample_rate)(audio)
    return audio


def _load_asr(asr, cache_dir):
    if asr == WAV2VEC2_ASR:
        return torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H.get_model(
            dl_kwargs={"model_dir": str(cache_dir / WAV2VEC2_ASR)}
        )

    from nemo.collections.asr.models import EncDecCTCModelBPE

    checkpoint = cache_dir / CONFORMER_ASR / CONFORMER_CHECKPOINT
    if not checkpoint.is_file():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(CONFORMER_URL, str(checkpoint))
    return EncDecCTCModelBPE.restore_from(str(checkpoint.resolve()), map_location="cpu")


class VoiceEncoders:
    def __init__(self, device, cache_dir=ENCODER_CACHE, asr=CONFORMER_ASR):
        from speechbrain.inference.speaker import SpeakerRecognition
        from speechbrain.utils.fetching import FetchConfig, LocalStrategy

        cache_dir = Path(cache_dir)
        self.device = device
        self.asr_name = asr
        self.asr_spec = ASR_SPECS[asr]
        self.asr = _load_asr(asr, cache_dir).to(device).eval().requires_grad_(False)
        self.sv = SpeakerRecognition.from_hparams(
            source=SPEAKER_MODEL,
            savedir=str(cache_dir / "ecapa"),
            local_strategy=LocalStrategy.COPY,
            fetch_config=FetchConfig(
                revision=SPEAKER_REVISION, huggingface_cache_dir=str(cache_dir / "hub")
            ),
            run_opts={"device": device},
        )
        self.sv.mods.eval().requires_grad_(False)

    @torch.inference_mode()
    def content(self, audio):
        hop_length = self.asr_spec.hop_length
        tail = -audio.size(-1) % hop_length
        audio = audio.to(self.device)
        if self.asr_name == WAV2VEC2_ASR:
            context = 40
            logits, _ = self.asr(F.pad(audio, (context, context + tail)))
            return logits.log_softmax(dim=-1).clamp_min(-20).transpose(1, 2) / 10

        audio = F.pad(audio, (0, tail))
        lengths = torch.full((audio.size(0),), audio.size(-1), device=audio.device)
        features, lengths = self.asr.preprocessor(input_signal=audio, length=lengths)
        encoded, lengths = self.asr.encoder(audio_signal=features, length=lengths)
        frames = audio.size(-1) // hop_length
        if encoded.size(1) != self.asr_spec.channels or int(lengths.min()) < frames:
            raise ValueError(f"Unexpected Conformer output shape: {encoded.shape}")
        return encoded[..., :frames]

    @torch.inference_mode()
    def speaker(self, audio):
        if audio.size(-1) < MIN_REFERENCE_SAMPLES:
            raise ValueError("The speaker reference must be at least one second long")
        embedding = self.sv.encode_batch(audio.to(self.device)).squeeze(1)
        return F.normalize(embedding, dim=-1)
