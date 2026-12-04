"""Per-pair scores for a predicted permutation P_hat (A ~ P_hat B P_hat^T)."""
import numpy as np


def _mismatches(A, B, P):
    return int(np.count_nonzero(np.triu(A != P @ B @ P.T, 1)))


def _overlap(A, B, P):
    return int(np.count_nonzero(np.triu((A == 1) & ((P @ B @ P.T) == 1), 1)))


def is_permutation(P):
    return P is not None and np.isin(P, [0, 1]).all() and (P.sum(0) == 1).all() and (P.sum(1) == 1).all()


def score(case, P_hat):
    """
    clean_match: P_hat is an isomorphism between A and the clean B.
    as_good_as_planted: P_hat has no more mismatched vertex pairs on (A, noisy B) than the planted P.
    edge_correctness: fraction of edges of A mapped onto edges of noisy B.
    node_accuracy: fraction of vertices mapped as by the planted P (asymmetric graphs only).
    """
    A, B_noisy, B_clean, P = case["A_raw"], case["B_raw"], case["B_clean_raw"], case["P"]
    edges_a = int(np.triu(A, 1).sum())
    planted = _mismatches(A, B_noisy, P)
    row = dict(planted_mismatches=planted, planted_edge_correctness=_overlap(A, B_noisy, P) / edges_a)
    if not is_permutation(P_hat):
        return dict(row, valid=False, clean_match=False, as_good_as_planted=False, mismatches=np.nan,
                    edge_correctness=0.0, node_accuracy=0.0 if case["unique"] else np.nan)
    P_hat = np.asarray(P_hat, dtype=A.dtype)
    mismatches = _mismatches(A, B_noisy, P_hat)
    return dict(
        row, valid=True,
        clean_match=bool(np.array_equal(A, P_hat @ B_clean @ P_hat.T)),
        as_good_as_planted=mismatches <= planted,
        mismatches=mismatches,
        edge_correctness=_overlap(A, B_noisy, P_hat) / edges_a,
        node_accuracy=float((P_hat.argmax(1) == P.argmax(1)).mean()) if case["unique"] else np.nan,
    )
