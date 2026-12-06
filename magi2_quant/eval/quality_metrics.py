"""Quality evaluation metrics comparing quantized MAGI-2 outputs against BF16 reference.

Covers all three output domains:
  1. Diffusion latents (video + audio): Cosine similarity, Relative L2, SNR (dB), Max Abs Diff
  2. Rendered 1080p MP4 video: Frame-level PSNR (dB), SSIM, Temporal-diff PSNR
  3. Rendered audio track: SI-SNR (dB), Log-Spectral Distance (STFT-LSD), Mel Cosine Similarity
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def compare_tensors(cand: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    c = cand.detach().float().reshape(-1)
    r = ref.detach().float().reshape(-1)
    diff = c - r
    ref_norm = r.norm().item()
    diff_norm = diff.norm().item()
    rel_l2 = diff_norm / max(ref_norm, 1e-12)
    snr_db = 20.0 * math.log10(max(ref_norm, 1e-12) / max(diff_norm, 1e-12))
    cos = F.cosine_similarity(c, r, dim=0).item()
    max_abs = diff.abs().max().item()
    return {
        "cosine": round(cos, 6),
        "rel_l2": round(rel_l2, 6),
        "snr_db": round(snr_db, 3),
        "max_abs": round(max_abs, 6),
    }


def compare_latents(cand_path: str, ref_path: str) -> dict[str, Any]:
    """Compare saved `.pt` latent files produced by MAGI-2."""
    cand = torch.load(cand_path, map_location="cpu", weights_only=False)
    ref = torch.load(ref_path, map_location="cpu", weights_only=False)
    if isinstance(ref, torch.Tensor):
        return {"latent": compare_tensors(cand, ref)}
    results = {}
    for k, rv in ref.items():
        if isinstance(rv, torch.Tensor) and k in cand and isinstance(cand[k], torch.Tensor):
            if rv.shape == cand[k].shape and rv.is_floating_point():
                results[k] = compare_tensors(cand[k], rv)
    return results


def _frame_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute mean structural similarity (SSIM) on float32 [H, W, C] in [0, 255]."""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    # Fast 11x11 uniform-box approximation via PyTorch avg_pool2d for speed on 1080p frames
    t1 = torch.from_numpy(img1).permute(2, 0, 1).unsqueeze(0).float()
    t2 = torch.from_numpy(img2).permute(2, 0, 1).unsqueeze(0).float()
    mu1 = F.avg_pool2d(t1, 11, stride=1, padding=5)
    mu2 = F.avg_pool2d(t2, 11, stride=1, padding=5)
    mu1_sq, mu2_sq, mu12 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sig1_sq = F.avg_pool2d(t1 * t1, 11, stride=1, padding=5) - mu1_sq
    sig2_sq = F.avg_pool2d(t2 * t2, 11, stride=1, padding=5) - mu2_sq
    sig12 = F.avg_pool2d(t1 * t2, 11, stride=1, padding=5) - mu12
    ssim_map = ((2 * mu12 + c1) * (2 * sig12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sig1_sq + sig2_sq + c2)
    )
    return float(ssim_map.mean().item())


def _decode_video_frames(mp4_path: str, max_frames: int = 240, stride: int = 4) -> list[np.ndarray]:
    import av

    frames = []
    with av.open(mp4_path) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i % stride == 0:
                frames.append(frame.to_ndarray(format="rgb24").astype(np.float32))
            if len(frames) >= max_frames:
                break
    return frames


def _decode_audio_pcm(mp4_path: str) -> tuple[np.ndarray | None, int]:
    import av

    with av.open(mp4_path) as container:
        if not container.streams.audio:
            return None, 0
        stream = container.streams.audio[0]
        sr = stream.rate
        chunks = []
        for frame in container.decode(audio=0):
            arr = frame.to_ndarray()
            if arr.ndim == 2:
                arr = arr.mean(axis=0)
            chunks.append(arr.astype(np.float32))
        if not chunks:
            return None, sr
        wav = np.concatenate(chunks, axis=0)
        # Normalize integer PCM if needed
        if np.abs(wav).max() > 2.0:
            wav = wav / 32768.0
        return wav, sr


def compare_audio_waveforms(cand_wav: np.ndarray, ref_wav: np.ndarray) -> dict[str, float]:
    n = min(len(cand_wav), len(ref_wav))
    c = torch.from_numpy(cand_wav[:n]).float()
    r = torch.from_numpy(ref_wav[:n]).float()

    # Scale-Invariant SNR (SI-SNR)
    c_zm = c - c.mean()
    r_zm = r - r.mean()
    proj = (torch.dot(c_zm, r_zm) / (r_zm.pow(2).sum() + 1e-12)) * r_zm
    noise = c_zm - proj
    si_snr = 10.0 * math.log10((proj.pow(2).sum().item() + 1e-12) / (noise.pow(2).sum().item() + 1e-12))

    # Log-Spectral Distance (STFT-LSD) & Magnitude Spectrum Cosine
    win = torch.hann_window(1024)
    sc = torch.stft(c, n_fft=1024, hop_length=256, window=win, return_complex=True).abs()
    sr = torch.stft(r, n_fft=1024, hop_length=256, window=win, return_complex=True).abs()
    log_c = torch.log10(sc.pow(2).clamp_min(1e-10))
    log_r = torch.log10(sr.pow(2).clamp_min(1e-10))
    lsd = torch.sqrt((log_c - log_r).pow(2).mean(dim=0)).mean().item()
    spec_cos = F.cosine_similarity(sc.flatten(), sr.flatten(), dim=0).item()

    return {
        "si_snr_db": round(si_snr, 3),
        "stft_lsd": round(lsd, 4),
        "spec_cosine": round(spec_cos, 6),
        "rms_ratio": round(float(c.pow(2).mean().sqrt() / (r.pow(2).mean().sqrt() + 1e-12)), 4),
    }


def compare_videos(cand_mp4: str, ref_mp4: str, frame_stride: int = 4) -> dict[str, Any]:
    """Compare candidate MP4 against BF16 reference MP4 (video + audio)."""
    c_frames = _decode_video_frames(cand_mp4, stride=frame_stride)
    r_frames = _decode_video_frames(ref_mp4, stride=frame_stride)
    n_frames = min(len(c_frames), len(r_frames))
    assert n_frames > 0, f"No frames decoded from {cand_mp4} / {ref_mp4}"

    psnrs, ssims = [], []
    for cf, rf in zip(c_frames[:n_frames], r_frames[:n_frames]):
        mse = float(np.mean((cf - rf) ** 2))
        psnr = 100.0 if mse < 1e-12 else 10.0 * math.log10((255.0 ** 2) / mse)
        psnrs.append(psnr)
        ssims.append(_frame_ssim(cf, rf))

    # Temporal consistency: frame-to-frame difference similarity
    temp_psnrs = []
    for i in range(1, n_frames):
        cd = c_frames[i] - c_frames[i - 1]
        rd = r_frames[i] - r_frames[i - 1]
        mse_d = float(np.mean((cd - rd) ** 2))
        temp_psnrs.append(100.0 if mse_d < 1e-12 else 10.0 * math.log10((255.0 ** 2) / mse_d))

    result: dict[str, Any] = {
        "frames_compared": n_frames,
        "video_psnr_db": round(float(np.mean(psnrs)), 3),
        "video_psnr_min_db": round(float(np.min(psnrs)), 3),
        "video_ssim": round(float(np.mean(ssims)), 5),
        "video_ssim_min": round(float(np.min(ssims)), 5),
        "temporal_psnr_db": round(float(np.mean(temp_psnrs)), 3) if temp_psnrs else 0.0,
    }

    c_wav, c_sr = _decode_audio_pcm(cand_mp4)
    r_wav, r_sr = _decode_audio_pcm(ref_mp4)
    if c_wav is not None and r_wav is not None:
        result["audio"] = compare_audio_waveforms(c_wav, r_wav)
        result["audio_sr"] = c_sr
    return result
