"""Estimate whole-file ORC weights from one file per listing task.

File size -> footer (or one Arrow batch) -> decoded/disk ratio for round robin.
"""

from typing import Optional

import numpy as np
import pyarrow as pa
import pyarrow.dataset as pds
import pyarrow.orc as orc
from pyarrow.fs import FileSystem

from ray._common.retry import call_with_retry
from ray._common.utils import add_exception_note
from ray.data._internal.datasource_v2.common.size_estimators import OnDiskSizeEstimator
from ray.data._internal.datasource_v2.formats.orc.orc_batch_size_estimator import (
    estimate_decoded_size,
)
from ray.data._internal.datasource_v2.interfaces.file_manifest import FileManifest
from ray.data._internal.datasource_v2.interfaces.in_memory_size_estimator import (
    InMemorySizeEstimator,
)
from ray.data._internal.untrusted_unpickling import forbid_untrusted_unpickling
from ray.data.context import DataContext

# Bound returned rows, not ORC stream reads or decoder memory.
_SAMPLE_ROWS = 1024


class OrcInMemorySizeEstimator(InMemorySizeEstimator):
    """Estimate physical Arrow bytes assuming similar encoding across files.

    A skewed prefix or mixed compression can bias the estimate. It is a grouping
    hint, independent of output projection, filtering and peak decoder memory.
    """

    def __init__(self, filesystem: FileSystem):
        self._filesystem = filesystem
        self._encoding_ratio: Optional[float] = None

    def estimate_in_memory_sizes(self, manifest: FileManifest) -> np.ndarray:
        """Use disk sizes when errors are allowed, otherwise sample once per task."""
        # A failed probe could cost the entire listing task. Leave errors to
        # ReadFiles and keep grouping independent of transient failures.
        if DataContext.get_current().max_errored_blocks != 0:
            return OnDiskSizeEstimator().estimate_in_memory_sizes(manifest)

        sizes = manifest.file_sizes.astype(np.float64)
        if self._encoding_ratio is None:
            for path, size in zip(manifest.paths, sizes):
                if size > 0:  # Skip zero and unknown (NaN) sizes.
                    self._encoding_ratio = self._estimate_ratio(path, size)
                    break
        if self._encoding_ratio is not None:
            sizes *= self._encoding_ratio
        return sizes

    def _estimate_ratio(self, path: str, size: float) -> float:
        """Use the footer or one batch from the same open file."""
        # Don't expose credentials in errors or logs from an optional probe.
        if "?" in path or ("://" in path and "@" in path):
            return 1.0

        def read() -> float:
            with self._filesystem.open_input_file(path) as source:
                reader = orc.ORCFile(source)
                if not reader.nrows:
                    return 1.0
                decoded = estimate_decoded_size(reader)
                if decoded is not None:
                    return decoded / size
                fragment = pds.OrcFileFormat().make_fragment(source)
                scanner = fragment.scanner(
                    schema=reader.schema,
                    batch_size=_SAMPLE_ROWS,
                    batch_readahead=0,
                    use_threads=False,
                )
                with scanner.to_reader() as batches:
                    batch = next(batches, None)
                    if batch is None or not batch.num_rows or not batch.nbytes:
                        return 1.0
                    return batch.nbytes * reader.nrows / batch.num_rows / size

        ctx = DataContext.get_current()
        with forbid_untrusted_unpickling():
            try:
                return call_with_retry(
                    read,
                    description="estimate decoded ORC size",
                    match=ctx.retried_io_errors,
                    max_attempts=ctx.io_retry_max_attempts,
                )
            except (OSError, pa.ArrowException) as error:
                add_exception_note(error, f"Failed to size ORC file {path}")
                raise
