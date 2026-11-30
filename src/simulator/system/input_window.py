"""Registered MEM_WRITE/ACK input phase of the windowed GEMV RTL experiment."""
from dataclasses import dataclass

from hardware import DEFAULT_HARDWARE
from simulator.communication import MemAckPacket, MemWritePacket, StatusCode
from simulator.communication.v0_1 import Flit
from simulator.system.demo1 import commit_mem_write


def gemv_input_writes(plan, vector):
    """Emit four-byte writes in the GEMV driver's offset-major Worker order."""
    maximum = max(shard.k_end - shard.k_start for shard in plan.slices)
    for sequence, offset in enumerate(range(0, maximum, 4)):
        for shard in plan.slices:
            start = shard.k_start + offset
            if start >= shard.k_end:
                continue
            chunk = vector[start:min(start + 4, shard.k_end)]
            yield MemWritePacket(
                plan.host_tile, shard.tile_id, plan.tid, DEFAULT_HARDWARE.input.base + offset,
                (1 << len(chunk)) - 1, sequence,
                sum((value & 255) << (8 * lane) for lane, value in enumerate(chunk)),
            )


@dataclass(frozen=True)
class InputEvent:
    cycle: int
    event: str
    node: int
    sequence: int
    outstanding: int


@dataclass(frozen=True)
class InputFlit:
    cycle: int
    node: int
    flit: Flit


@dataclass(frozen=True)
class InputWindowResult:
    cycles: int
    window: int
    peak_outstanding: int
    packet_count: int
    host_events: tuple[InputEvent, ...]
    flits: tuple[InputFlit, ...]


@dataclass
class _TileWrite:
    packet: MemWritePacket
    commit_cycle: int
    ack_ready_cycle: int
    ack: MemAckPacket | None = None


def load_gemv_input(mesh, tiles, writes, *, host_tile, window, max_cycles, trace=False):
    """Write input SRAM through the shared Mesh, then leave its RR state intact.

    The trace uses the RTL convention: the first edge after load_start is zero,
    and the first Host enqueue occurs on edge one. The input phase ends at the
    start of the task launch cycle, two cycles after the last Host ACK edge.
    """
    if type(window) is not int or window < 1:
        raise ValueError('input_window must be a positive packet count')
    active = {}
    outstanding = set()
    events = []
    flits = []
    seen_packets = [0] * mesh.tile_count
    seen_flits = [0] * mesh.tile_count
    next_write = acknowledged = peak = 0
    host_armed = False
    for _ in range(max_cycles):
        cycle = mesh.cycle
        send = None
        if host_armed and mesh.can_inject(host_tile, 2):
            send = writes[next_write]
        # Once credit is visible, the testbench arms valid for the following
        # edge. An accepted send never arms its successor on the same edge.
        arm_next = host_armed or (next_write < len(writes) and len(outstanding) < window)

        replies = []
        for node, pending in active.items():
            if cycle == pending.commit_cycle:
                pending.ack = commit_mem_write(tiles[node], pending.packet, idle=True)
            if (pending.ack is not None and cycle >= pending.ack_ready_cycle
                    and mesh.can_inject(node, 1)):
                replies.append((node, pending.ack))

        # Only previously registered flits can use the NI output on this edge.
        mesh.step(registered_ni=True)
        host_armed = arm_next and send is None
        if send is not None:
            mesh.inject_packet(send)
            key = (send.dst_tile, send.tid, send.sequence)
            if key in outstanding:
                raise RuntimeError('duplicate outstanding GEMV write')
            outstanding.add(key)
            next_write += 1
            peak = max(peak, len(outstanding))
            if len(outstanding) > window:
                raise RuntimeError('Host input window overflow')
            if trace:
                events.append(InputEvent(cycle, 'send', send.dst_tile, send.sequence, len(outstanding)))

        for node, ack in replies:
            mesh.inject_packet(ack)
            del active[node]
            mesh.ejection_ready[node] = True

        for node, packets in enumerate(mesh.received_packets):
            for packet in packets[seen_packets[node]:]:
                if isinstance(packet, MemWritePacket):
                    if node in active:
                        raise RuntimeError('GEMV write accepted while Tile was busy')
                    # Tail -> request (1), then four byte slots even for a
                    # sparse strobe. A response edge precedes ACK enqueue.
                    active[node] = _TileWrite(packet, cycle + 5, cycle + 7)
                    mesh.ejection_ready[node] = False
                elif isinstance(packet, MemAckPacket):
                    key = (packet.src_tile, packet.tid, packet.sequence)
                    if node != host_tile or key not in outstanding or packet.status != StatusCode.OK:
                        raise RuntimeError('unexpected/error windowed input acknowledgement')
                    outstanding.remove(key)
                    acknowledged += 1
                    if trace:
                        events.append(InputEvent(cycle, 'ack', packet.src_tile, packet.sequence,
                                                 len(outstanding)))
                else:
                    raise RuntimeError('unexpected packet during GEMV input load')
            seen_packets[node] = len(packets)
            if trace:
                node_flits = mesh.received_flits[node]
                flits.extend(InputFlit(cycle, node, flit) for flit in node_flits[seen_flits[node]:])
                seen_flits[node] = len(node_flits)

        if acknowledged == len(writes):
            if active or outstanding or not mesh.idle():
                raise RuntimeError('GEMV input completed with work still in flight')
            if mesh.cycle >= max_cycles:
                break
            mesh.step(registered_ni=True)
            return InputWindowResult(mesh.cycle, window, peak, acknowledged, tuple(events), tuple(flits))

    raise TimeoutError(f'GEMV input load exceeded {max_cycles} modeled cycles')
