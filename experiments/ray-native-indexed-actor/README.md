# Native indexed actor lookup for Ray Data

This is a source patch supporting rayhhome's [Ray #68805](https://github.com/ray-project/ray/pull/68805). The Cython method returns a single ActorTableData record, or None when the indexed GCS lookup finds no actor. It forwards an explicit RPC deadline to ActorInfoAccessor::AsyncGet. The actor pool consumes the optional record directly through the native client and preserves the existing behavior for pending or failed lookups. This keeps the Ray Data dependency set. [Earlier indexed transport measurements](https://github.com/apex-mochen/stem-data-lab/tree/912c19660b374b449922a4ce563fdc26687417c7/experiments/ray-indexed-gcs-actor)

```mermaid
flowchart LR
    A[Actor pool expiry watchdog] --> B[Native Python GCS client]
    B --> C[ActorInfoAccessor AsyncGet]
    C --> D[Indexed GetActorInfo]
    D --> E[Optional actor record or RPC error]
```

## Verification

The full Ray _raylet source translated to C++ with the repository-pinned Cython 3.0.12. The generated call invokes AsyncGet with the actor ID, OptionalItemPyCallback and timeout_ms. The C++ patches also update the two test subclasses of the accessor. Both published patches were reapplied to their pinned base files and compared byte by byte. [Build and input hashes](environment.json)

Five watchdog unit tests passed. Two Ray Data runs fed 4,096 CC-News rows through from_arrow, map_batches and iter_batches, with either a delayed real indexed reply or an injected timeout. Both retained the same expanding actor, which supplied 1,984 rows in each run. All records matched the independent PyArrow calculation. The watchdog continued through 22 and 19 scheduling steps during the two lookups. Both drivers returned successfully and cleared pending probes. Windows Raylet logs recorded an access violation in 2 of the two sessions. The contract replay used the released Windows wheel and a test adapter that calls the real indexed endpoint. The local build step ended at C++ source generation. Linking _raylet and running the native integration tests remain required. [Raw receipts](results.json)

## Replay

Apply native-actor-info.patch to the Ray commit in environment.json. A short checkout path helps on Windows. Use a Python environment with Cython 3.0.12. To regenerate the binding, run from the checkout root.

    python -m cython --cplus -3 -I python -o raylet-native.cpp python/ray/_raylet.pyx

After building Ray from that checkout, run the native integration tests. The timeout case uses the repository's Linux GCS pause fixture. [Ray source build guide](https://docs.ray.io/en/latest/ray-contribute/development.html)

    python -m pytest -q python/ray/tests/test_gcs_utils.py -k get_actor_info_aio

To prepare the actor pool, apply the [previous async patch](https://github.com/apex-mochen/stem-data-lab/blob/1753c6d3e17e6ca2a4c57aff2838c668f6489db1/experiments/ray-actor-gcs-watchdog/async-actor-expiry.patch) to the exact #68805 head and then apply use-native-actor-info.patch with Git's core.autocrlf disabled. For the contract replay, copy the resulting actor_pool.py and actor_pool_models.py into a fresh extraction of the official wheel at the source commit, and put that extraction on PYTHONPATH. The test adapter uses grpcio. Prepare input.parquet from the same two pinned CC-News shards described in the earlier replay.

    python test_native_consumer.py -v
    python replay_contract.py input.parquet results-success.json --mode native-contract
    python replay_contract.py input.parquet results-timeout.json --mode native-contract --failure

Set RAY_DATA_ACTOR_ONLY_BACKEND=1 and RAY_prestart_worker_first_driver=0 for both contract runs. Use a short RAY_TMPDIR on Windows. Run each command with a fresh receipt path.
