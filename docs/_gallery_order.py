"""Order of the gallery: the featured examples first, then the others by file name.

``docs/conf.py`` names :class:`FeaturedFirst` as the ``within_subsection_order`` of
sphinx-gallery, by its import path, so that Sphinx can cache the configuration.
"""

from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"

# Shown first, in this order: real data that reproduces published results, features
# that only this library has, and the broadest comparisons.
FEATURED = (
    "plot_certified_robustness.py",
    "plot_doctor_visits.py",
    "plot_identifiable_vae.py",
    "plot_survival_times.py",
    "plot_gene_functions.py",
    "plot_sparse_gp_classification.py",
    "plot_ordered_classes.py",
    "plot_classifier_comparison.py",
    "plot_overdispersed_counts.py",
    "plot_stack_loss.py",
    "plot_embedding_retrieval.py",
)


class FeaturedFirst:
    """Sort key of sphinx-gallery: the examples of ``FEATURED`` first, then the others.

    Parameters
    ----------
    src_dir : str or Path
        The directory of the examples, which sphinx-gallery passes. It also passes an
        empty one once, to check the configuration, so the check below reads
        ``examples/`` itself.

    Raises
    ------
    ValueError
        If an example of ``FEATURED`` is not in ``examples/``, for example after a
        rename.
    """

    def __init__(self, src_dir: str | Path) -> None:
        self.src_dir = Path(src_dir)
        missing = [name for name in FEATURED if not (EXAMPLES / name).exists()]
        if missing:
            raise ValueError(
                f"docs/_gallery_order.py features examples that do not exist in "
                f"examples/: {missing}. Rename or remove them in FEATURED."
            )

    def __call__(self, filename: str | Path) -> tuple[int, str]:
        """Return the rank of ``filename`` in ``FEATURED`` (or after it) and its name."""
        name = Path(filename).name
        rank = FEATURED.index(name) if name in FEATURED else len(FEATURED)
        return rank, name

    def __repr__(self) -> str:
        """Return a stable representation, which Sphinx compares between builds."""
        return f"<{type(self).__name__}: {', '.join(FEATURED)}>"
