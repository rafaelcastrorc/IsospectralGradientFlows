"""Shared spectral prior for the noisy-flow experiments."""
import numpy as np
import scipy.linalg
import torch

from ..solvers.spectral import _pair_alignment, _single_threaded, spectral_alignment


@_single_threaded
def flow_prior(A, B, tolerance=1e-7):
    """Keep the original block tolerance without rejecting different spectra."""
    scores = []
    for a, b in zip(A.cpu().double(), B.cpu().double()):
        try:
            pair = _pair_alignment(a[None], b[None], tolerance, compare_spectra=False)
        except torch.linalg.LinAlgError:
            # The SVD of the eigenvector magnitudes can fail on repeated spectra.
            # Retry the same alignment with LAPACK SYEVR eigenbases.
            _, u = scipy.linalg.eigh(a.numpy(), driver="evr")
            w, v = scipy.linalg.eigh(b.numpy(), driver="evr")
            threshold = tolerance * max(1.0, float(np.abs(w).max()))
            pair = spectral_alignment(torch.from_numpy(w)[None], torch.from_numpy(u)[None],
                                      torch.from_numpy(v)[None], [threshold])
        scores.append(pair)
    return torch.cat(scores).to(A.device, A.dtype)
