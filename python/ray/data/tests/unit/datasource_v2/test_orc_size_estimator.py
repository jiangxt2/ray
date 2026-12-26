"""Exercise whole-file grouping using real ORC bytes in memory."""

import errno
import io
import re
from unittest.mock import Mock

import numpy as np
import pyarrow as pa
import pyarrow.orc as orc
import pytest
from pyarrow.fs import FileSystem

from ray.data._internal.datasource_v2.formats.orc.orc_size_estimator import (
    OrcInMemorySizeEstimator,
)
from ray.data._internal.datasource_v2.interfaces.file_manifest import FileManifest


def _encode(table):
    sink = pa.BufferOutputStream()
    orc.write_table(table, sink, compression="zlib")
    return sink.getvalue()


def _manifest(**files):
    return FileManifest.construct_manifest(
        paths=list(files),
        sizes=list(files.values()),
        chunk_metadatas=[None] * len(files),
    )


@pytest.fixture
def fs():
    return Mock(spec=FileSystem)


def test_whole_file_statistics_cover_skew_without_scanning_rows(fs):
    class CountingBuffer(io.BytesIO):
        bytes_read = 0

        def read(self, size=-1):
            data = super().read(size)
            self.bytes_read += len(data)
            return data

    data = _encode(pa.table({"s": ["a"] * 70_000 + ["b" * 64] * 70_000}))
    baseline = CountingBuffer(data)
    with pa.PythonFile(baseline, mode="r") as handle:
        reader = orc.ORCFile(handle)
        assert reader.nrows == 140_000
    actual = orc.ORCFile(pa.BufferReader(data)).read().nbytes
    source = CountingBuffer(data)
    fs.open_input_file.return_value = pa.PythonFile(source, mode="r")
    estimate = OrcInMemorySizeEstimator(fs).estimate_in_memory_sizes(
        _manifest(skew=len(data))
    )
    assert estimate[0] == pytest.approx(actual, rel=0.01)
    assert source.closed and source.bytes_read == baseline.bytes_read


def test_empty_sample_uses_disk_sizes_without_opening_more_files(fs):
    empty = _encode(pa.table({"id": pa.array([], type=pa.int64())}))
    fs.open_input_file.return_value = pa.BufferReader(empty)
    estimator = OrcInMemorySizeEstimator(fs)
    for manifest in (
        _manifest(unknown=None, zero=0),
        _manifest(empty=len(empty), other=200),
        _manifest(later=300),
    ):
        np.testing.assert_equal(
            estimator.estimate_in_memory_sizes(manifest), manifest.file_sizes
        )
    fs.open_input_file.assert_called_once_with("empty")


def test_prefix_retry_after_close_reuses_only_a_successful_sample(
    restore_data_context, monkeypatch, fs
):
    prefix = pa.array([[None, 1]] * 1024)
    wide = pa.array([[None] + [2] * 31] * 1024)
    failed = _encode(pa.table({"a": pa.concat_arrays([wide, prefix])}))
    data = _encode(pa.table({"a": pa.concat_arrays([prefix, wide])}))

    class FailOnClose(io.BytesIO):
        def close(self):
            super().close()
            raise OSError("transient close failure")

    fs.open_input_file.side_effect = [
        pa.PythonFile(FailOnClose(failed), mode="r"),
        pa.BufferReader(data),
    ]
    restore_data_context.retried_io_errors = ["transient close failure"]
    monkeypatch.setattr("ray._common.retry.time.sleep", lambda _: None)
    estimator = OrcInMemorySizeEstimator(fs)
    first = estimator.estimate_in_memory_sizes(_manifest(nested=len(data)))
    assert first[0] == pytest.approx(prefix.nbytes * 2, rel=0.01)
    more = estimator.estimate_in_memory_sizes(
        _manifest(other=2 * len(data), unknown=None)
    )
    assert more[0] == 2 * first[0] and np.isnan(more[1])
    assert fs.open_input_file.call_count == 2


@pytest.mark.parametrize(
    "path",
    [
        pytest.param("https://example.invalid/data.orc?sig=private-query", id="query"),
        pytest.param("https://user@example.invalid/data.orc", id="userinfo"),
    ],
)
def test_signed_url_does_not_reach_the_optional_probe(path, fs):
    manifest = _manifest(**{path: 100})
    sizes = OrcInMemorySizeEstimator(fs).estimate_in_memory_sizes(manifest)
    assert sizes.tolist() == [100]
    fs.open_input_file.assert_not_called()


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(PermissionError(errno.EACCES, "denied"), id="io"),
        pytest.param(pa.ArrowTypeError("invalid schema"), id="arrow"),
    ],
)
def test_strict_probe_names_file_without_replacing_error(error, fs):
    fs.open_input_file.side_effect = error
    with pytest.raises(type(error), match=re.escape(str(error))) as exc:
        OrcInMemorySizeEstimator(fs).estimate_in_memory_sizes(_manifest(sample=100))
    assert exc.value is error
    assert "Failed to size ORC file sample" in exc.value.__notes__


def test_tolerant_read_uses_disk_sizes_without_probing(fs, restore_data_context):
    estimator = OrcInMemorySizeEstimator(fs)
    restore_data_context.max_errored_blocks = -1
    manifest = _manifest(first=100, unknown=None, last=200)
    np.testing.assert_equal(
        estimator.estimate_in_memory_sizes(manifest), manifest.file_sizes
    )
    fs.open_input_file.assert_not_called()


def test_optional_tail_io_failure_uses_a_prefix(monkeypatch, fs):
    table = pa.table({"id": range(2048)})
    data = _encode(table)
    native = orc.ORCFile

    def broken_tail(source):
        reader = native(source)
        proxy = Mock(wraps=reader, nrows=reader.nrows, schema=reader.schema)
        proxy.reader.serialized_file_tail.side_effect = OSError("metadata unavailable")
        return proxy

    monkeypatch.setattr(orc, "ORCFile", broken_tail)
    fs.open_input_file.return_value = pa.BufferReader(data)
    sizes = OrcInMemorySizeEstimator(fs).estimate_in_memory_sizes(
        _manifest(data=len(data))
    )
    assert sizes[0] == table.nbytes


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main(["-v", __file__]))
