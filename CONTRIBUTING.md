# Working on TurboFit

## Never edit a script that is currently running

Bash reads a script incrementally from disk as it executes. Rewriting `scripts/turbofit-stack` while an
invocation is in flight makes the running shell resume at a byte offset that no longer exists in the new
file, and it dies with an error that has nothing to do with your edit. Observed once, expensively:

```
./scripts/turbofit-stack: line 215: syntax error near unexpected token `|'
./scripts/turbofit-stack: line 215: `|down"; exit 2;;'
```

Line 215 in the committed file is `tv_probe; echo "device: $(tv_summary)"`. The error named a line that
did not exist, on a file whose current contents pass `bash -n`. The lane it had just started was fine; the
*reporting* half of the run had executed garbage.

The rule: patch first, then run. If a run is already going, wait for it to finish or kill it by PID before
writing the file. Do not "fix it and re-run" in one breath.

## Kill by PID, never by pattern

`pgrep -af "turbofit-up|turbofit-stack" | xargs kill` matches the shell running the command, because the
pattern appears in its own command line. Read the PID from `$RUN_DIR/main.pid`, or from
`nvidia-smi --query-compute-apps=pid`, and kill that.

## A flag that no longer exists looks like a slow server

llama.cpp dropped `--draft-max`; a lane passing it exits during argument parsing. The health loop sees
only "never became healthy", which reads like a memory or timing problem and hides the cause. When a lane
times out, read the server log before touching the configuration.

## A model server is a systemd unit, never a background job

Hermes worker scopes cap memory at 4 GiB (`memory.max=4294967296`). A server started that way is killed by
the kernel the moment it reads a model into anonymous memory, and the only evidence is exit code -9:

```
Memory cgroup out of memory: Killed process 4148474 (llama-server)
constraint=CONSTRAINT_MEMCG oom_memcg=/user.slice/.../hermes-worker-proc_0dc4521128fe.scope
```

An mmap'd model can survive that cap, because file pages are reclaimable — which is exactly the trap: the
lane looks fine until you ask it to hold the whole model in RAM, and then it dies for reasons unrelated to
the model. `scripts/turbofit-unit install|start|stop|status|logs` runs the lane in its own unit with
`MemoryMax=infinity`, survives the shell that started it, and `enable` starts it at login.

## Measurements go in references/, with the method

`references/engine-auditions.json` is the record of which engine won which tier and how it was measured.
`scripts/turbofit-audition detect|measure|report` writes it. A number that is not there, with its endpoint
and its denominator, is a guess that will be repeated as fact.
