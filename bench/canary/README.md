# Canary prompts for run_guard.py

20 short, fixed, greedy-answerable prompts. run_guard.py asks them before and after a bench command;
if any normalised answer changes, or the decode rate rises more than the threshold, the run is VOID.
They are a health check, not a benchmark: never score a model on them, never tune against them, and
keep them disjoint from every evaluation battery. Changing this file changes every guard receipt's
baseline - bump the file name (canary-20-v2.jsonl) instead of editing it.
