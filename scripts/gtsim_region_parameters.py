"""Auditable four-parameter view of the shared hardware profile (ISSUE 13).

No hardware values are duplicated here. Legacy instruction fields stay in the
source profile for the warp backend, but are not effective tile restrictions.
"""

from math import prod


def describe(profile):
    p = profile
    capacities = {
        "HBM": ("dram_size_bytes", "device"),
        "LLC": ("device_cache_bytes", "device"),
        "L2": ("local_cache_bytes", "CE"),
        "KVD": ("kvd_bytes", "CU"),
        "TSM": ("shared_bytes_per_cu", "CU"),
        "register": ("register_bytes_per_cu", "CU"),
    }
    # Latencies below are stage increments, exclusive of service. In the
    # current scenario they are assumptions, not cumulative hit measurements.
    paths = {
        "HBM": ("HBM", "LLC", "dram_latency_cycles"),
        "LLC": ("LLC", "fabric", "device_cache_latency_cycles"),
        "CE_RETURN": ("fabric", "CE", "fabric_latency_cycles"),
        "L2": ("CE L2", "CU", "local_cache_latency_cycles"),
        "L2_WRITE": ("CU", "CE L2", "local_cache_latency_cycles"),
        "KVD": ("CU KVD", "tile consumer", "kvd_latency_cycles"),
        "TSM": ("TSM", "tile consumer", "shared_latency_cycles"),
    }
    ports = {}
    for port, (src, dst, key) in paths.items():
        rates, latency = p.port(port)
        ports[port] = dict(source=src, destination=dst, bandwidths=[
            dict(resource=r, value=value, unit="B/cycle") for r, value in rates],
            latency=dict(value=latency, unit="cycle", kind="incremental", excludes_service=True,
                         parameter=key, source=p.values["tile_latency_source"]),
            sharing="read/write shared" if port not in ("L2_WRITE", "CE_RETURN") else "directional ceiling")
    peaks = {}
    for key, value in p.values.items():
        if key.startswith("tile_peak.cube."):
            peak, source = value.split()
            shape = list(map(int, p.values[key.replace("tile_peak.", "", 1)].split()[:3]))
            peaks[key] = dict(value=float(peak), unit="FLOP/cycle", scope="CU", resource="CUBE",
                              shape_mnk=shape, equivalent_ii=2 * prod(shape) / float(peak), source=source)
        elif key.startswith("cost."):
            fu, rate, grain, lowered, _, unit, flops, source = value.split()
            peaks[key] = dict(value=float(rate), unit="element-op/cycle", scope="CU", resource=fu,
                              flops_per_element=int(flops), logical_grain=int(grain), lowered_grain=int(lowered),
                              source=source)
    peaks["atomic_elements_per_cycle"] = dict(value=p.rate("atomic_elements_per_cycle"),
        unit="FP32 RMW/cycle", scope="device", resource="ATOMIC", source=p.values["atomic_source"])
    ignored = [key for key in p.values if
               key.startswith("dependency.") or key.endswith(("_queue_depth", "_inflight_requests", "_writeback_bytes", "_tail_cycles"))
               or key in {"max_blocks_per_cu", "warp_slots_per_cu", "matrix_instances_per_cu",
                          "shared_requests_per_cycle", "copy_command_instances_per_cu", "copy_setup_cycles",
                          "copy_command_interval_cycles", "copy_bytes_per_cycle", "load_store_width_bytes",
                          "load_store_batch_bytes", "startup_delay_cycles", "block_schedule_latency_cycles",
                          "cta_barrier_result_latency_cycles", "memory_concurrency_policy"}]
    return dict(model=p.model, capacities={name: dict(value=p.count(key), unit="B", scope=scope, parameter=key,
                                                    source="shared device profile; see parameter provenance document")
                                         for name, (key, scope) in capacities.items()},
                paths=ports, peaks=peaks,
                topology=dict(cus=p.count("cu_count"), cus_per_ce=p.count("cus_per_local_cache"),
                              cus_per_kvd=p.count("cus_per_kvd"), fabric="equal CE / equal ready direction",
                              fabric_write_cap_B_per_cycle=float(p.values["fabric_ce_write_bytes_per_cycle"]),
                              zero_write_cap_means="no additional CE write ceiling"),
                clock_mhz=p.rate("core_frequency_mhz"), cache_initial_state="cold",
                cache_policies=dict(replacement="effective-byte LRU", local_write="write-through",
                                    llc_write="allocate-written-bytes", final_drain=True),
                inactive_fields=sorted(ignored), inactive_subfields=["cube.*: II, L, operand-read",
                    "cost.*: tail", "region delay/drain overrides"],
                assumptions=["Storage increments are explicit unmeasured assumptions, not summed hit measurements.",
                    "SHFL remains a separate CU exchange resource; its work is not also charged as TSM bytes.",
                    "No request/queue/command or warp-slot admission limits; only register and TSM CTA capacity.",
                    "Register overcapacity charges one full CU and excludes spill behavior.",
                    "Explicit TSM/global transfers retain byte service; no extra register-port or scoreboard cost."])
