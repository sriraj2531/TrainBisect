# Runtime architecture

```mermaid
flowchart LR
    A[Training attempt] --> B[Loss, numerical validity and gradient totals]
    B --> C[Refined V3 evaluation]
    C -->|Sustained suspicion| D[Enhanced monitoring]
    D -->|Cooldown and recovery| B
    C -->|Confirmed stop| E[Restore and verify the fault boundary]
    E --> F[Selective root-cause investigation]
    A --> G[Owned checkpoint snapshot]
    G --> H[Bounded persistence queue]
    H --> E
```

Lite and Balanced start with lightweight monitoring. Both keep the hard input-range contract, numerical checks, and an absolute gradient explosion guard active on each attempt. Parameters are reduced in device and dtype groups. Lightweight reports retain exceptional per-parameter evidence and the global norm while skipping routine per-parameter objects, distribution variance and per-sample loss calculations. AMP overflow filtering and loss/gradient scaling apply to the aggregate and individual readings. Full collects all configured signals each time. See [preset settings and limits](monitoring_modes.md).

Balanced enters enhanced collection on the attempt after two consecutive suspicious observations. Critical observations bypass the waiting period when training continues under a caller policy. Enhanced mode holds for four attempts and can extend on renewed persistent evidence. A four-attempt recovery interval collects details more frequently than the stable cadence and prevents ordinary warnings from immediately rearming the hold. Clean observations reset the streak. A confirmed stop switches the session to diagnosis immediately. The detector persists schedule and warning-confirmation state in the checkpoint, so live and replayed attempts use the same transition rules.

The checkpoint manager captures full-precision immutable CPU state before training resumes, including registered RNG, optimizer, scheduler, sampler and scaler state. One writer owns each preset's pending capture, and the snapshot budget can reject state before serialization. Retention protects initial and referenced recovery anchors. The writer hashes the PyTorch ZIP stream as it writes, seals the same integrity manifest, and atomically publishes it. Restore still verifies the digest before restricted loading. A failed publication preserves earlier usable snapshots, and the session waits for pending writes at stop and shutdown.

Balanced and Lite keep sparse recovery anchors and skip a redundant final clean snapshot. Use `checkpoint_on_exit=True` when you also want saved final weights. Recovery budgets and available checkpoints determine how far back replay can go. If a workload exceeds its state budget, the status reports the checkpoint failure and a verified boundary requires a usable anchor and sufficient replay budget.

Anomalous and final metric snapshots are always retained. The dashboard reports the current tier, a bounded transition history, and separate suspicious signal, emitted warning, and confirmed stop counts. An observation can be suspicious without qualifying as an emitted advisory. Native comparisons require a matched baseline run, so the dashboard displays measured phase times without extrapolating native overhead.
