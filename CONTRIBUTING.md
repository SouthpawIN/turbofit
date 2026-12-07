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

## Measurements go in references/, with the method

`references/engine-auditions.json` is the record of which engine won which tier and how it was measured.
`scripts/turbofit-audition detect|measure|report` writes it. A number that is not there, with its endpoint
and its denominator, is a guess that will be repeated as fact.
