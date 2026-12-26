"""GPU witness: CUPTI injection library, on-disk records, and the builder.

The injector sources, binary decoder, clock conversion and demangling
live here. `sensorium run --gpu-witness` attaches the decoded records.
The trace contract is ``docs/trace-format/GPU-EVENTS.md``. The on-disk
layout is ``c/gpu_witness/FORMAT.md``.
"""
