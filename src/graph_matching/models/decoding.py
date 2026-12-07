"""Models that recover the permutation of each pair from their own output."""
from torch import nn


class DecodingModel(nn.Module):
    """A model with its own recovery rule.

    Evaluation calls `decode` on each pair, in training validation and in every
    comparison, instead of the Hungarian or Sinkhorn recovery applied to other models.

    Attributes:
        recovery_label: Name of the model's recovery rule, recorded in the `recovery`
            column of its result rows.
    """

    recovery_label = None

    def decode(self, case, output):
        """Permutation matrix of one pair, or None when the model has none.

        Args:
            case: The pair, with its binary adjacency matrices A_raw and B_raw.
            output: The model's output for this pair, each array as a NumPy array.
        """
        raise NotImplementedError
