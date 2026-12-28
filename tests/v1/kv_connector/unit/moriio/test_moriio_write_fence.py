# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""write_fence: a decode fences a prefill that looks dead (lease run out,
notify port refused or unanswered) and frees the blocks of its receives only
when every decode worker's MoRI fence of every writer key is ok."""

import os
import queue
import threading
import time
from types import SimpleNamespace

import msgpack
import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.moriio import (
    moriio_common,
    moriio_connector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
    MoRIIOConnectorMetadata,
    MoRIIOConnectorWorkerMetadata,
    WriteFenceOrder,
    WriterManifest,
    moriio_engine_key,
)
from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_engine import (
    MoRIIOWrapper,
)
from vllm.v1.request import RequestStatus

from ..utils import create_model_runner_output, create_scheduler
from .test_moriio_connector import create_vllm_config as create_moriio_config
from .test_moriio_write_abort import _run
from .test_moriio_write_abort import _setup as _setup_writer
from .test_moriio_write_lease import EXTENSION_S, INTERVAL_S, _Sock
from .test_moriio_write_lease import _Decode as _LeaseDecode
from .test_moriio_write_recv_timeout import BLOCK_SIZE, TP_SIZE

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

P = WriterManifest("127.0.0.1", 9000, 0, 2, 1, "boot-x")
P_RESTARTED = WriterManifest("127.0.0.1", 9000, 0, 2, 1, "boot-y")


# ---------------------------------------------------------------- keys


def test_incarnation_is_stable_in_a_process_and_names_its_engine():
    one = moriio_common.process_incarnation("123")
    assert one == moriio_common.process_incarnation("123")
    assert one.startswith(f"123.{os.getppid()}.")


def test_prefill_key_names_its_incarnation():
    assert moriio_engine_key("consumer", "10.0.0.2", 7, 1, 0) == (
        "consumer:10.0.0.2:7:tp1:dp0"
    )
    assert moriio_engine_key("producer", "10.0.0.1", 7, 3, 2, 1, 2, "123") == (
        "producer:10.0.0.1:7:tp3:dp2:pp1:i123"
    )
    m = WriterManifest.parse(P.to_msg())
    assert m == P and m.key(1, 0) == "producer:127.0.0.1:9000:tp1:dp0:iboot-x"
    assert P_RESTARTED.key(1, 0) != P.key(1, 0)


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"ip": "h", "hs": 1, "dp": 0, "tp": 0, "pp": 1, "boot": "b"},
        {"ip": "h", "hs": 1, "dp": 0, "tp": 1, "pp": 1, "boot": ""},
        {"ip": "h", "hs": "x", "dp": 0, "tp": 1, "pp": 1, "boot": "b"},
    ],
)
def test_malformed_manifest_is_ignored(bad):
    assert WriterManifest.parse(bad) is None


def test_heartbeat_carries_the_manifest_to_the_decode(role):
    role(moriio_common.ROLE.CONSUMER)
    wrapper = MoRIIOWrapper()
    wrapper._handle_message(
        msgpack.dumps(
            {"type": "heartbeat", "transfer_ids": ["a"], "writers": P.to_msg()}
        )
    )
    wrapper._handle_message(
        msgpack.dumps({"type": "heartbeat", "transfer_ids": ["b"], "writers": {"x": 1}})
    )
    manifests, acks = wrapper.pop_fence_state()
    assert manifests == {"a": P} and acks == []
    assert wrapper.pop_heartbeat_transfer_ids() == {"a", "b"}


@pytest.fixture
def role():
    previous = moriio_common.get_role()
    yield moriio_common.set_role
    moriio_common.set_role(previous)


# ----------------------------------------------------- writer coverage


def _decode_worker(tp_rank, tp_size, *, mla=False, heads=8, mamba=False):
    worker = moriio_connector.MoRIIOConnectorWorker.__new__(
        moriio_connector.MoRIIOConnectorWorker
    )
    vars(worker).update(
        tp_rank=tp_rank,
        world_size=tp_size,
        use_mla=mla,
        _has_mamba=mamba,
        kv_caches={"layer.0": None},
        _is_mamba_layer=lambda name: False,
        _is_mla_cache_layer=lambda name: False,
        _layer_total_num_kv_heads=lambda name: heads,
    )
    return worker


@pytest.mark.parametrize(
    "p_tp, d_tp, d_rank, mla, writers",
    [
        (2, 2, 1, False, [1]),  # equal TP
        (4, 2, 0, False, [0, 1]),  # P > D: two head shards each
        (4, 1, 0, True, [0]),  # MLA: only the first holder writes
        (1, 2, 1, False, [0]),  # D > P: P rank 0 writes both
        (8, 2, 1, False, [4, 5, 6, 7]),
    ],
)
def test_decode_rank_fences_exactly_the_prefill_ranks_that_write_to_it(
    p_tp, d_tp, d_rank, mla, writers
):
    worker = _decode_worker(d_rank, d_tp, mla=mla)
    manifest = WriterManifest("h", 1, 0, p_tp, 2, "b", decode_tp=d_tp)
    keys = worker._fence_writer_keys(manifest)
    assert keys == [manifest.key(p, s) for p in writers for s in range(2)]


@pytest.mark.parametrize("decode_tp", [0, 4])
def test_prefill_that_maps_onto_another_decode_tp_holds(decode_tp):
    """P mapped its writes onto a decode TP size this decode does not have
    (wrong or missing request metadata): its writers are not the ones the
    decode would derive, so nothing is freed."""
    worker = _decode_worker(1, 2)
    manifest = WriterManifest("h", 1, 0, 2, 1, "b", decode_tp=decode_tp)
    assert worker._fence_writer_keys(manifest) is None


def test_mamba_makes_every_candidate_a_writer():
    worker = _decode_worker(0, 1, mla=True, mamba=True)
    manifest = WriterManifest("h", 1, 0, 4, 1, "b", decode_tp=1)
    assert worker._fence_writer_keys(manifest) == [manifest.key(p, 0) for p in range(4)]


def test_unmappable_topology_holds():
    worker = _decode_worker(0, 2, heads=3)
    manifest = WriterManifest("h", 1, 0, 3, 1, "b", decode_tp=2)
    assert worker._fence_writer_keys(manifest) is None


# ------------------------------------------------- decode worker fences


class _Engine:
    """A MoRI engine whose fence results are scripted per key."""

    def __init__(self, results=None, delay=0.0):
        self.results = results or {}
        self.delay = delay
        self.calls: list[tuple[str, str]] = []
        self.lock = threading.Lock()

    def fence_remote_engine(self, key):
        time.sleep(self.delay)
        with self.lock:
            self.calls.append(("fence", key))
            r = self.results.get(key, True)
            ok = r.pop(0) if isinstance(r, list) else r
        return SimpleNamespace(
            ok=ok,
            peer_known=True,
            endpoints_fenced=1,
            endpoints_failed=int(not ok),
            message="",
        )

    def unfence_remote_engine(self, key):
        with self.lock:
            self.calls.append(("unfence", key))
        return True


def _fencer(engine, delay=0.0):
    worker = _decode_worker(0, 1)
    vars(worker).update(
        moriio_engine=engine,
        moriio_config=SimpleNamespace(write_fence_free_delay=delay),
        _fence_lock=threading.Lock(),
        _fence_q=queue.Queue(),
        _fence_thread=None,
        _fence_refs={},
        _fence_ready=[],
        _fence_api_warned=False,
    )
    return worker


def _wait_ready(worker, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if due := worker._pop_fenced_write_recvs():
            return due
        time.sleep(0.01)
    return set()


M1 = WriterManifest("h", 1, 0, 1, 1, "b", decode_tp=1)  # one key, TP1 decode


def test_ok_fence_frees_after_the_delay():
    worker = _fencer(_Engine(), delay=0.2)
    worker._submit_fence(("fence", WriteFenceOrder("f1", M1, {"a", "b"})))
    time.sleep(0.1)
    assert worker._pop_fenced_write_recvs() == set()
    assert _wait_ready(worker) == {"a", "b"}


def test_not_ok_holds_and_is_retried_until_ok():
    """Over xGMI a fence can be not ok first and ok later (a copy in flight
    finished): the blocks stay held, the key stays fenced, it is retried."""
    engine = _Engine({M1.key(0, 0): [False, True]})
    worker = _fencer(engine)
    worker._submit_fence(("fence", WriteFenceOrder("f1", M1, {"a"})))
    time.sleep(0.3)
    assert worker._pop_fenced_write_recvs() == set()
    assert _wait_ready(worker, timeout=3) == {"a"}
    assert [c for c, _ in engine.calls] == ["fence", "fence"]


def test_never_ok_holds_for_good():
    engine = _Engine({M1.key(0, 0): False})
    worker = _fencer(engine)
    worker._submit_fence(("fence", WriteFenceOrder("f1", M1, {"a"})))
    assert _wait_ready(worker, timeout=1.5) == set()
    assert ("unfence", M1.key(0, 0)) not in engine.calls
    engine.results[M1.key(0, 0)] = True  # end the retries
    assert _wait_ready(worker, timeout=70) == {"a"}


def test_unfence_waits_for_a_fence_still_being_retried():
    """The prefill acked while this worker's fence was not ok yet: the key
    stays fenced and the fence retried; once ok the blocks are freed, and
    only then is it lifted."""
    engine = _Engine({M1.key(0, 0): [False, True]})
    worker = _fencer(engine)
    worker._submit_fence(("fence", WriteFenceOrder("f1", M1, {"a"})))
    worker._submit_fence(("unfence", "f1"))
    time.sleep(0.3)
    assert ("unfence", M1.key(0, 0)) not in engine.calls
    assert _wait_ready(worker, timeout=3) == {"a"}
    end = time.monotonic() + 3
    while ("unfence", M1.key(0, 0)) not in engine.calls and time.monotonic() < end:
        time.sleep(0.01)
    assert engine.calls[-1] == ("unfence", M1.key(0, 0))


def test_slow_fence_call_does_not_block_the_step():
    engine = _Engine(delay=0.5)
    worker = _fencer(engine)
    start = time.monotonic()
    worker._submit_fence(("fence", WriteFenceOrder("f1", M1, {"a"})))
    assert worker._pop_fenced_write_recvs() == set()
    assert time.monotonic() - start < 0.1
    assert _wait_ready(worker) == {"a"}


def test_mori_without_the_fence_api_holds():
    worker = _fencer(SimpleNamespace())
    worker._submit_fence(("fence", WriteFenceOrder("f1", M1, {"a"})))
    assert _wait_ready(worker, timeout=0.5) == set()
    assert worker._fence_api_warned


def test_unfence_is_reference_counted_per_key():
    """MoRI keeps one fenced flag per key: a key two fences hold is unfenced
    only when both are lifted."""
    engine = _Engine()
    worker = _fencer(engine)
    worker._submit_fence(("fence", WriteFenceOrder("f1", M1, {"a"})))
    worker._submit_fence(("fence", WriteFenceOrder("f2", M1, {"b"})))
    assert _wait_ready(worker) | _wait_ready(worker, 0.5) == {"a", "b"}
    worker._submit_fence(("unfence", "f1"))
    time.sleep(0.2)
    assert ("unfence", M1.key(0, 0)) not in engine.calls
    worker._submit_fence(("unfence", "f2"))
    time.sleep(0.2)
    assert engine.calls.count(("unfence", M1.key(0, 0))) == 1


def test_a_receive_already_reported_is_never_reported_again():
    """D0 reported "a" done; its terminal history forgot it. A fence report
    for "a" must not count D0 twice (the aggregator counts reports, not
    ranks)."""
    worker = moriio_connector.MoRIIOConnectorWorker.__new__(
        moriio_connector.MoRIIOConnectorWorker
    )
    wrapper = MoRIIOWrapper()
    vars(worker).update(
        moriio_wrapper=wrapper,
        transfer_id_to_request_id={"a": "ra", "b": "rb"},
        _cancelled_write_recvs=set(),
        _unmatched_write_completions=set(),
        _reported_write_recvs={"a"},
    )
    worker._cancel_write_recvs({"a", "b"})
    assert worker._unmatched_write_completions == {"b"}


# -------------------------------------------------------- prefill abort


def test_prefill_aborts_resets_then_acks_with_its_incarnation():
    h = _setup_writer()
    engine = _Engine()
    h.worker.moriio_engine = engine
    h.wrapper.writer_rank = (0, 0, 1)
    h.wrapper.boot_id = "boot-x"
    sent = []
    vars(h.wrapper).update(
        send_notify=lambda tid, host, port, message_type, message_fields=None: (
            sent.append((tid, message_type, message_fields))
        )
    )
    h.writer.submit_fence_abort("f1", ["transfer"], ["consumer:k"], ("d", 1))
    assert "transfer" not in h.wrapper.done_remote_allocate_req_dict
    assert [a.transfer_id for a in h.wrapper.done_req_ids] == ["transfer"]
    assert not h.writer.schedule_write(h.task)  # can never post again
    item = h.writer._write_task_q.get_nowait()
    assert sent == []
    h.writer._run_fence_abort(item)
    assert engine.calls == [("fence", "consumer:k"), ("unfence", "consumer:k")]
    assert sent == [
        ("f1", "fence_ack", {"sender": [0, 0], "num_writers": 1, "boot": "boot-x"})
    ]
    # A re-sent abort is acked again without resetting newer connections.
    h.writer._run_fence_abort(item)
    assert len(engine.calls) == 2 and len(sent) == 2


def test_xgmi_abort_acks_without_fencing_the_decode():
    """XGMI has no connection to reset: a fence of the decode never turns ok,
    so asking for one would keep this rank fenced forever."""
    h = _setup_writer()
    engine = _Engine()
    h.worker.moriio_engine = engine
    h.worker.moriio_config.backend = "xgmi"
    sent = []
    vars(h.wrapper).update(send_notify=lambda *a, **k: sent.append(k["message_type"]))
    h.writer.submit_fence_abort("f1", ["transfer"], ["consumer:k"], ("d", 1))
    h.writer._run_fence_abort(h.writer._write_task_q.get_nowait())
    assert engine.calls == [] and sent == ["fence_ack"]


def test_no_ack_if_the_reset_failed():
    h = _setup_writer()

    def boom(key):
        raise RuntimeError("nic")

    h.worker.moriio_engine = SimpleNamespace(
        fence_remote_engine=boom, unfence_remote_engine=lambda k: True
    )
    sent = []
    vars(h.wrapper).update(send_notify=lambda *a, **k: sent.append(a))
    h.writer.submit_fence_abort("f1", ["transfer"], ["consumer:k"], ("d", 1))
    h.writer._run_fence_abort(h.writer._write_task_q.get_nowait())
    assert sent == [] and "f1" not in h.writer._handled_fences


def test_no_ack_if_the_reset_could_not_cut_every_connection():
    h = _setup_writer()
    h.worker.moriio_engine = SimpleNamespace(
        fence_remote_engine=lambda key: SimpleNamespace(
            endpoints_failed=1, message="uncut"
        ),
        unfence_remote_engine=lambda key: True,
    )
    sent = []
    vars(h.wrapper).update(send_notify=lambda *a, **k: sent.append(a))
    h.writer.submit_fence_abort("f1", ["transfer"], ["consumer:k"], ("d", 1))
    h.writer._run_fence_abort(h.writer._write_task_q.get_nowait())
    assert sent == []


def test_fenced_write_failing_at_seal_fails_only_its_transfer():
    """A decode fenced this rank mid-transfer: the completion wait reached
    from the engine thread (seal) fails. The transfer is released without a
    write_done; the engine does not crash."""
    h = _setup_writer()
    sent = []
    vars(h.wrapper).update(send_notify=lambda *a, **k: sent.append(k))

    def flushed(statuses, fail_fast=True):
        raise moriio_common.TransferError("Work Request Flushed Error")

    vars(h.wrapper).update(waiting_for_transfer_complete=flushed)
    _run(h)
    h.writer.seal_pending_transfers()
    assert [a.transfer_id for a in h.wrapper.done_req_ids] == ["transfer"]
    assert all(k.get("message_type") != "write_done" for k in sent)


def test_prefill_without_the_fence_api_does_not_ack():
    """It cannot reset its connections; both sides need MoRI v1.2.6+."""
    h = _setup_writer()
    h.worker.moriio_engine = SimpleNamespace()
    sent = []
    vars(h.wrapper).update(send_notify=lambda *a, **k: sent.append(a))
    h.writer.submit_fence_abort("f1", ["transfer"], ["consumer:k"], ("d", 1))
    h.writer._run_fence_abort(h.writer._write_task_q.get_nowait())
    assert sent == []


def test_started_transfer_with_writes_in_flight_is_kept_until_they_end():
    """A posted write the reset did not complete yet may still read the
    source blocks: no release and no ack until it is over; the re-sent
    abort then finishes it."""
    h = _setup_writer()
    h.worker.moriio_engine = _Engine()
    done = {"v": False}
    pending = SimpleNamespace(Failed=lambda: False, Succeeded=lambda: done["v"])
    h.wrapper._transfer_timeout = 0.05
    sent = []
    vars(h.wrapper).update(send_notify=lambda *a, **k: sent.append(a))
    _run(h)  # one write posted
    h.allocation.transfer_statuses[:] = [pending]
    h.writer.submit_fence_abort("f1", ["transfer"], ["consumer:k"], ("d", 1))
    abort = h.writer._write_task_q.get_nowait()
    h.writer._run_fence_abort(abort)
    assert sent == [] and h.wrapper.done_req_ids == []
    done["v"] = True
    h.writer._run_fence_abort(abort)
    assert [a.transfer_id for a in h.wrapper.done_req_ids] == ["transfer"]
    assert len(sent) == 1


def test_abort_is_acked_only_after_a_post_in_progress_returned():
    """The write thread posts; the abort runs on it, so neither the ack nor
    the release of the source blocks can pass a post of an aborted
    transfer."""
    h = _setup_writer()
    h.worker.moriio_engine = _Engine()
    reached, resume = threading.Event(), threading.Event()
    order = []

    def pause():
        reached.set()
        assert resume.wait(5)
        order.append("posted")

    h.controls.on_submit = pause
    vars(h.wrapper).update(
        send_notify=lambda *a, **k: order.append(k.get("message_type"))
    )
    assert h.writer.schedule_write(h.task)
    task = h.writer._write_task_q.get_nowait()
    t = threading.Thread(target=h.writer._execute_write_task, args=(task,))
    t.start()
    assert reached.wait(5)
    h.writer.submit_fence_abort("f1", ["transfer"], [], ("d", 1))
    abort = h.writer._write_task_q.get_nowait()
    assert h.wrapper.done_req_ids == []  # source blocks still in use
    # The write thread is busy with the post: the abort waits behind it.
    resume.set()
    t.join(5)
    h.writer._run_fence_abort(abort)
    assert order.index("posted") < order.index("fence_ack")
    assert [a.transfer_id for a in h.wrapper.done_req_ids] == ["transfer"]


def test_prefill_listener_hands_valid_aborts_to_the_writer(role):
    role(moriio_common.ROLE.PRODUCER)
    wrapper = MoRIIOWrapper()
    wrapper.boot_id = "boot-x"
    got, acks = [], []
    wrapper.fence_abort_handler = lambda *a: got.append(a)
    vars(wrapper).update(
        send_notify=lambda fid, h, p, message_type, message_fields: acks.append(
            (fid, message_type, message_fields["boot"])
        )
    )
    good = {
        "type": "fence_abort",
        "boot": "boot-x",
        "fence_id": "f",
        "transfer_ids": ["t"],
        "consumer_keys": ["k"],
        "reply_host": "d",
        "reply_port": 1,
    }
    wrapper._handle_message(msgpack.dumps(good))
    wrapper._handle_message(msgpack.dumps(good | {"transfer_ids": [1]}))
    wrapper._handle_message(msgpack.dumps(good | {"reply_port": "1"}))
    assert got == [("f", ["t"], ["k"], ("d", 1))] and acks == []
    # An abort for an earlier incarnation: answered with this one's boot id,
    # and nothing of this process is touched.
    wrapper._handle_message(msgpack.dumps(good | {"boot": "boot-old"}))
    assert len(got) == 1 and acks == [("f", "fence_ack", "boot-x")]


# -------------------------------------------------- decode scheduler


def _connector_scheduler(scheduler):
    connector = scheduler.connector
    assert isinstance(connector, moriio_connector.MoRIIOConnector)
    assert connector.connector_scheduler is not None
    return connector.connector_scheduler


class _Decode(_LeaseDecode):
    fences: list
    unfences: set

    def step(self, *args, fenced_ranks=range(TP_SIZE), manifests=None, acks=(), **kw):
        """As the lease decode, plus: worker ranks in fenced_ranks report the
        receives of this step's fence orders done (their fence was ok), and
        rank 0 forwards writer manifests and fence acks."""
        connector = _connector_scheduler(self.scheduler)
        out = self.scheduler.schedule()
        scheduled = [self.scheduler.requests[i] for i in out.num_scheduled_tokens]
        meta = out.kv_connector_metadata
        assert isinstance(meta, MoRIIOConnectorMetadata)
        self.fences += meta.write_fences
        self.unfences |= meta.write_unfences
        mapping = connector.transfer_id_to_request_id
        cancelled = {mapping[t] for t in meta.write_cancelled}
        fenced = {mapping[t] for o in meta.write_fences for t in o.transfer_ids}
        heartbeat = kw.get("heartbeat", ())
        outputs = []
        for rank in range(TP_SIZE):
            done = set(kw.get("write_done", ())) | cancelled
            if rank in fenced_ranks:
                done |= fenced
            wmeta = None
            if rank == 0 and (heartbeat or manifests or acks):
                wmeta = MoRIIOConnectorWorkerMetadata(
                    set(),
                    heartbeat_transfer_ids=set(heartbeat),
                    writer_manifests=dict(manifests or {}),
                    fence_acks=list(acks),
                )
            outputs.append(
                create_model_runner_output(
                    scheduled,
                    finished_recving=done or None,
                    kv_connector_worker_meta=wmeta,
                )
            )
        return self.scheduler.update_from_output(
            out, self.aggregator.aggregate(outputs)
        )


@pytest.fixture
def fence(monkeypatch, role):
    role(moriio_common.ROLE.CONSUMER)
    decode = _Decode(monkeypatch)
    decode.fences, decode.unfences = [], set()
    connector = _connector_scheduler(decode.scheduler)
    connector._write_fence = True
    sent: list[dict] = []
    monkeypatch.setattr(moriio_connector, "make_zmq_socket", lambda **kw: _Sock(sent))
    granted: list[str] = []
    monkeypatch.setattr(
        connector,
        "send_notify_block",
        lambda **kw: granted.append(kw["transfer_id"]),
    )
    return SimpleNamespace(decode=decode, sent=sent, granted=granted, conn=connector)


def _renew(f, tid, manifest=P):
    f.decode.step(heartbeat={tid}, manifests={tid: manifest})


def _expire(f, request, steps=60):
    f.decode.clock.now += EXTENSION_S + 1
    for _ in range(steps):
        f.decode.step()
        if request.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
            f.decode.step()  # the order goes out with the next step
            return
        f.decode.clock.now += INTERVAL_S / 10
        time.sleep(0.01)


def test_dead_prefill_is_fenced_and_its_blocks_freed(fence):
    f = fence
    free = f.decode.pool.get_num_free_blocks()
    a = f.decode.add("a")
    _renew(f, "a")
    _expire(f, a)
    assert a.status == RequestStatus.FINISHED_ERROR
    [order] = f.decode.fences
    assert order.manifest == P and order.transfer_ids == {"a"}
    aborts = [m for m in f.sent if m["type"] == "fence_abort"]
    assert aborts and aborts[0]["transfer_ids"] == ["a"]
    for _ in range(3):
        f.decode.step()
    assert f.decode.pool.get_num_free_blocks() == free


def test_one_decode_worker_not_ok_keeps_the_blocks(fence):
    f = fence
    a = f.decode.add("a")
    _renew(f, "a")
    f.decode.clock.now += EXTENSION_S + 1
    for _ in range(60):
        f.decode.step(fenced_ranks=[0])
        if a.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
            break
        f.decode.clock.now += INTERVAL_S / 10
        time.sleep(0.01)
    held = f.decode.pool.get_num_free_blocks()
    for _ in range(3):
        f.decode.step(fenced_ranks=[0])
    assert a.status == RequestStatus.FINISHED_ERROR
    assert f.decode.pool.get_num_free_blocks() == held


def test_accepting_prefill_is_never_fenced(fence):
    import socket

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(8)
    try:
        f = fence
        a = f.decode.add("a", port=sock.getsockname()[1])
        _renew(f, "a")
        _expire(f, a, steps=20)
        assert f.decode.fences == []
    finally:
        sock.close()


def test_receive_without_a_manifest_is_held_not_fenced(fence):
    """An older prefill (no manifest) keeps today's fail-and-hold."""
    f = fence
    a = f.decode.add("a")
    f.decode.step(heartbeat={"a"})
    _expire(f, a)
    assert a.status == RequestStatus.FINISHED_ERROR
    assert f.decode.fences == []


def test_fence_includes_the_incarnations_other_receives_only(fence):
    """Same address: only receives a heartbeat tied to the fenced
    incarnation are fenced; a restarted incarnation's receive, and receives
    no heartbeat tied to any incarnation, stay as they are."""
    f = fence
    port = f.decode.add("a").kv_transfer_params  # noqa: F841
    conn = f.conn
    addr = conn._write_recv_peers[next(iter(conn._write_recv_peers))][0]
    host, port = addr
    b = f.decode.add("b", host=host, port=port)  # no manifest
    f.decode.clock.now += 1
    _renew(f, "a")
    f.decode.clock.now += 1
    c = f.decode.add("c", host=host, port=port)
    _renew(f, "c", P_RESTARTED)
    d = f.decode.add("d", host=host, port=port)  # no manifest
    a = next(
        r
        for r in f.decode.scheduler.requests.values()
        if r.kv_transfer_params.get("transfer_id") == "a"
    )
    f.decode.clock.now += EXTENSION_S + 1
    for _ in range(60):
        f.decode.step(heartbeat={"c"})
        if a.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
            f.decode.step(heartbeat={"c"})
            break
        time.sleep(0.01)
    assert f.decode.fences and f.decode.fences[0].transfer_ids == {"a"}
    assert b.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert c.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert d.status == RequestStatus.WAITING_FOR_REMOTE_KVS


def test_same_incarnation_receive_mapped_onto_another_decode_tp_is_left(fence):
    """Its writers differ from the triggering receive's: fencing those keys
    says nothing about it, so it is not freed with them."""
    f = fence
    a = f.decode.add("a")
    host, port = f.conn._write_recv_peers[a.request_id][0]
    b = f.decode.add("b", host=host, port=port)
    other = WriterManifest(P.ip, P.handshake_port, P.dp_rank, 2, 1, P.boot, 4)
    f.decode.step(heartbeat={"a", "b"}, manifests={"a": P, "b": other})
    f.decode.clock.now += EXTENSION_S + 1
    for _ in range(60):
        f.decode.step(heartbeat={"b"}, manifests={"b": other})
        if a.status != RequestStatus.WAITING_FOR_REMOTE_KVS:
            f.decode.step(heartbeat={"b"}, manifests={"b": other})
            break
        time.sleep(0.01)
    assert f.decode.fences and f.decode.fences[0].transfer_ids == {"a"}
    assert b.status == RequestStatus.WAITING_FOR_REMOTE_KVS


def _fenced(f):
    a = f.decode.add("a")
    _renew(f, "a")
    _expire(f, a)
    [order] = f.decode.fences
    return a, order


def test_same_incarnation_acks_on_every_rank_then_unfence(fence):
    f = fence
    _, order = _fenced(f)
    f.decode.step(acks=[(order.fence_id, (0, 0), 2, "boot-x")])
    assert f.decode.unfences == set()
    f.decode.step(acks=[(order.fence_id, (0, 1), 2, "boot-x")])
    f.decode.step()
    assert f.decode.unfences == {order.fence_id}


def test_restarted_prefill_ack_never_unfences_the_old_one(fence):
    f = fence
    _, order = _fenced(f)
    f.decode.step(acks=[(order.fence_id, (0, 0), 2, "boot-y")])
    f.decode.step(acks=[(order.fence_id, (0, 1), 2, "boot-y")])
    f.decode.step()
    assert f.decode.unfences == set()
    assert order.fence_id not in f.conn._write_fence_pending


def test_new_grants_to_a_prefill_being_fenced_wait_for_its_ack(fence):
    f = fence
    a, order = _fenced(f)
    host, port = (
        f.conn._write_recv_peers[a.request_id][0]
        if a.request_id in (f.conn._write_recv_peers)
        else next(iter(f.conn._write_parked))
    )
    n = f.decode.add("n", host=host, port=port)
    assert "n" not in f.granted
    f.decode.step(acks=[(order.fence_id, (0, 0), 2, "boot-y")])
    f.decode.step()
    assert "n" in f.granted and n.status == RequestStatus.WAITING_FOR_REMOTE_KVS


def test_parked_grant_that_times_out_is_freed_at_once(fence):
    f = fence
    a, _ = _fenced(f)
    host, port = next(iter(f.conn._write_parked))
    free = f.decode.pool.get_num_free_blocks()
    n = f.decode.add("n", host=host, port=port)
    f.decode.clock.now += f.conn._write_recv_timeout + 1
    for _ in range(4):
        f.decode.step()
    assert n.status == RequestStatus.FINISHED_ERROR
    assert f.decode.pool.get_num_free_blocks() == free


def test_aborts_are_resent_until_acked(fence):
    f = fence
    _, order = _fenced(f)
    first = sum(m["type"] == "fence_abort" for m in f.sent)
    f.decode.clock.now += moriio_connector._FENCE_ABORT_RESEND_S + 1
    f.decode.step()
    assert sum(m["type"] == "fence_abort" for m in f.sent) > first


@pytest.mark.parametrize("api", [False, True])
def test_write_fence_needs_the_mori_fence_api(monkeypatch, role, api):
    """Without fence_remote_engine (MoRI before v1.2.6) write_fence is off:
    nothing is fenced and no other receive fails with it."""
    role(moriio_common.ROLE.CONSUMER)
    monkeypatch.setattr(moriio_connector, "has_moriio_fence", lambda: api)
    config = create_moriio_config(role="kv_consumer", block_size=BLOCK_SIZE)
    config.kv_transfer_config.kv_connector_extra_config["write_fence"] = True
    scheduler = create_scheduler(config)
    assert _connector_scheduler(scheduler)._write_fence is api
