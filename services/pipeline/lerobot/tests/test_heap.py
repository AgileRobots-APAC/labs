"""The sidecar keeps loaded weights out of Python's full collections, yet still frees them on Unload."""

from __future__ import annotations

import gc
import threading
import weakref
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import heap
import inference_pb2
import server
from server import PolicyServicer


class _CyclicWrapper:
    """A session wrapper only the cycle collector can free, as a model's module graph is."""

    def __init__(self) -> None:
        self.self_ref = self
        self.closed = False

    def close(self) -> None:
        self.closed = True


@pytest.fixture(autouse=True)
def _unfrozen() -> Iterator[None]:
    gc.unfreeze()
    yield
    gc.unfreeze()
    gc.collect()


def _cyclic_garbage_after_settle() -> weakref.ref[_CyclicWrapper]:
    survivor = _CyclicWrapper()
    heap.settle()
    ref = weakref.ref(survivor)
    del survivor
    return ref


def test_a_settled_object_is_skipped_by_full_collections() -> None:
    ref = _cyclic_garbage_after_settle()

    gc.collect()

    assert ref() is not None


def test_an_object_dropped_inside_a_thawed_block_is_freed() -> None:
    ref = _cyclic_garbage_after_settle()

    with heap.thawed():
        pass

    assert ref() is None


def test_a_settle_waits_for_a_thawed_block_so_it_cannot_refreeze_what_the_block_is_releasing() -> None:
    settled = threading.Event()
    racing_load = threading.Thread(target=lambda: (heap.settle(), settled.set()))

    with heap.thawed():
        racing_load.start()
        settled_inside = settled.wait(timeout=0.2)
    racing_load.join(timeout=5)

    assert not settled_inside
    assert settled.is_set()


def _servicer_loading(*wrappers: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> PolicyServicer:
    (tmp_path / "molmoact2" / "pick").mkdir(parents=True)
    # Handed over once: a reference kept by the fake factory would hold the wrapper alive
    pending = list(wrappers)
    monkeypatch.setattr(server, "LeRobotPolicyWrapper", lambda *_args: pending.pop(0))
    return PolicyServicer(MagicMock(checkpoints_mount_dir=str(tmp_path)))


def _load(servicer: PolicyServicer) -> inference_pb2.LoadReply:
    context = MagicMock()
    context.is_active.return_value = True
    return servicer.Load(inference_pb2.LoadRequest(policy_type="molmoact2", checkpoint="pick"), context)


def test_load_leaves_the_loaded_weights_frozen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    servicer = _servicer_loading(_CyclicWrapper(), tmp_path=tmp_path, monkeypatch=monkeypatch)

    assert _load(servicer).ok

    assert gc.get_freeze_count() > 0


@pytest.mark.parametrize("unload", ["Unload", "UnloadAll"])
def test_unload_frees_the_weights_load_froze(unload: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wrapper = _CyclicWrapper()
    ref = weakref.ref(wrapper)
    servicer = _servicer_loading(wrapper, tmp_path=tmp_path, monkeypatch=monkeypatch)
    session_id = _load(servicer).session_id
    del wrapper

    if unload == "Unload":
        servicer.Unload(inference_pb2.UnloadRequest(session_id=session_id), MagicMock())
    else:
        servicer.UnloadAll(inference_pb2.UnloadAllRequest(), MagicMock())
    gc.collect()

    assert ref() is None


def test_unload_keeps_the_remaining_sessions_frozen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    servicer = _servicer_loading(_CyclicWrapper(), _CyclicWrapper(), tmp_path=tmp_path, monkeypatch=monkeypatch)
    first = _load(servicer).session_id
    _load(servicer)

    servicer.Unload(inference_pb2.UnloadRequest(session_id=first), MagicMock())

    assert gc.get_freeze_count() > 0
