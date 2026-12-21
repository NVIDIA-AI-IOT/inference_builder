# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for BaseTensorOutput.collect() stashed metadata draining."""

import logging
from pathlib import Path
from queue import Empty, Full, Queue


def _load_base_tensor_output():
    """Load BaseTensorOutput directly from templates/backend/deepstream.jinja.py."""
    template_path = (
        Path(__file__).resolve().parents[1] / "templates" / "backend" / "deepstream.jinja.py"
    )
    source = template_path.read_text()
    start = source.index("class BaseTensorOutput(")
    end = source.index("\nclass ", start + 1)
    class_source = source[start:end]

    class _BufferRetriever:
        pass

    class _BatchMetadataOperator:
        pass

    namespace = {
        "BufferRetriever": _BufferRetriever,
        "BatchMetadataOperator": _BatchMetadataOperator,
        "Queue": Queue,
        "Empty": Empty,
        "Full": Full,
        "List": list,
        "logger": logging.getLogger("test_deepstream_drain"),
    }
    exec(class_source, namespace)  # noqa: S102
    return namespace["BaseTensorOutput"]


BaseTensorOutput = _load_base_tensor_output()


def _drain_all(output, indices, timeout=0.01):
    """Collect every round until BaseTensorOutput.collect returns None."""
    rounds = []
    while True:
        batch = output.collect(indices, timeout=timeout)
        if batch is None:
            break
        rounds.append(batch)
    return rounds


class TestBaseTensorOutputDrain:
    """Verify _drain() preserves unconsumed stashed metadata across rounds."""

    def test_unequal_duration_sources_after_shorter_eos(self):
        """A longer source's remaining frames must not be truncated after a shorter source ends."""
        output = BaseTensorOutput(n_outputs=2)
        # Pad 0 has 2 frames; pad 1 has 5 frames.
        output._deposit([{"id": "p0_0"}, {"id": "p1_0"}])
        output._deposit([{"id": "p0_1"}, {"id": "p1_1"}])
        output._deposit([None, {"id": "p1_2"}])
        output._deposit([None, {"id": "p1_3"}])
        output._deposit([None, {"id": "p1_4"}])
        output._deposit(None)  # EOS sentinel

        rounds = _drain_all(output, [0, 1])
        pad0 = [r[0]["id"] for r in rounds if r[0] is not None]
        pad1 = [r[1]["id"] for r in rounds if r[1] is not None]

        assert pad0 == ["p0_0", "p0_1"]
        assert pad1 == ["p1_0", "p1_1", "p1_2", "p1_3", "p1_4"]
        assert output._stashed == []

    def test_unequal_arrival_burst_preserves_fifo_order(self):
        """Multiple stashed batches for a faster pad must be emitted in FIFO order without loss."""
        output = BaseTensorOutput(n_outputs=2)
        output._deposit([None, {"id": "p1_0"}])
        output._deposit([None, {"id": "p1_1"}])
        output._deposit([None, {"id": "p1_2"}])
        output._deposit([{"id": "p0_0"}, {"id": "p1_3"}])
        output._deposit([{"id": "p0_1"}, {"id": "p1_4"}])
        output._deposit(None)

        rounds = _drain_all(output, [0, 1])
        pad0 = [r[0]["id"] for r in rounds if r[0] is not None]
        pad1 = [r[1]["id"] for r in rounds if r[1] is not None]

        assert pad0 == ["p0_0", "p0_1"]
        assert pad1 == ["p1_0", "p1_1", "p1_2", "p1_3", "p1_4"]
        assert output._stashed == []

    def test_four_unequal_sources_preserve_every_frame(self):
        """Four sources of lengths 2, 4, 5, and 6 must retain 100% of frames in order."""
        lengths = [2, 4, 5, 6]
        output = BaseTensorOutput(n_outputs=4)
        for step in range(max(lengths)):
            batch = [
                {"id": f"p{pad}_{step}"} if step < lengths[pad] else None
                for pad in range(4)
            ]
            output._deposit(batch)
        output._deposit(None)

        rounds = _drain_all(output, [0, 1, 2, 3])
        for pad, expected_len in enumerate(lengths):
            collected = [r[pad]["id"] for r in rounds if r[pad] is not None]
            assert collected == [f"p{pad}_{step}" for step in range(expected_len)]
        assert output._stashed == []

    def test_equal_duration_sources_collect_in_lockstep(self):
        """Equal-duration sources continue to collect cleanly with no leftover stash."""
        output = BaseTensorOutput(n_outputs=3)
        for step in range(4):
            output._deposit([{"id": f"p{pad}_{step}"} for pad in range(3)])
        output._deposit(None)

        rounds = _drain_all(output, [0, 1, 2])
        assert len(rounds) == 4
        for step, batch in enumerate(rounds):
            assert [item["id"] for item in batch] == [f"p{pad}_{step}" for pad in range(3)]
        assert output._stashed == []

    def test_metadata_output_name_wrapping_with_unequal_sources(self):
        """Wrapped metadata outputs preserve all frames when sources have unequal lengths."""
        output = BaseTensorOutput(n_outputs=2, metadata_output_name="meta")
        output._deposit([{"id": "p0_0"}, {"id": "p1_0"}])
        output._deposit([None, {"id": "p1_1"}])
        output._deposit([None, {"id": "p1_2"}])
        output._deposit([None, {"id": "p1_3"}])
        output._deposit(None)

        rounds = _drain_all(output, [0, 1])
        pad0 = [r[0]["meta"]["id"] for r in rounds if r[0]["meta"] is not None]
        pad1 = [r[1]["meta"]["id"] for r in rounds if r[1]["meta"] is not None]

        assert pad0 == ["p0_0"]
        assert pad1 == ["p1_0", "p1_1", "p1_2", "p1_3"]

    def test_synced_image_and_metadata_unequal_sources(self):
        """Metadata and synced image drains both preserve remaining frames for longer sources."""
        output = BaseTensorOutput(
            n_outputs=2, metadata_output_name="meta", image_output_name="image"
        )
        # Pad 0 has 1 frame, pad 1 has 4 frames with matching timestamps.
        output._deposit([{"id": "p0_0", "timestamp": 100}, {"id": "p1_0", "timestamp": 100}])
        output._image_queue.put([("img_p0_0", 100), ("img_p1_0", 100)])
        for step in range(1, 4):
            pts = (step + 1) * 100
            output._deposit([None, {"id": f"p1_{step}", "timestamp": pts}])
            output._image_queue.put([None, (f"img_p1_{step}", pts)])
        output._deposit(None)
        output._image_queue.put(None)

        rounds = _drain_all(output, [0, 1])
        pad0_meta = [r[0]["meta"]["id"] for r in rounds if r[0] is not None and "meta" in r[0]]
        pad0_img = [r[0]["image"] for r in rounds if r[0] is not None and "image" in r[0]]
        pad1_meta = [r[1]["meta"]["id"] for r in rounds if r[1] is not None and "meta" in r[1]]
        pad1_img = [r[1]["image"] for r in rounds if r[1] is not None and "image" in r[1]]

        assert pad0_meta == ["p0_0"]
        assert pad0_img == ["img_p0_0"]
        assert pad1_meta == ["p1_0", "p1_1", "p1_2", "p1_3"]
        assert pad1_img == ["img_p1_0", "img_p1_1", "img_p1_2", "img_p1_3"]
