# Hot-swap files of the Kimi K3.1 Pro tuning

Prototype code that was loaded into running engines with the hot reload PoC of
this branch (`PUT /v1/admin/engine`) to speed up Kimi K3.1 Pro on one node with
eight MI355X. It is a record of the experiments, not code for a release. The
parts that are ready as ordinary patches are on the branch
`k31-single-node-tuning`.

| Set | Server | Result on the full model |
| --- | --- | --- |
| `prefill_8k` | 8 pipeline stages, 8K tokens per step | 38.9K to 58.0K tok/s |
| `prefill_16k` | 8 pipeline stages, 16K tokens per step | 40.7K to 62.1K tok/s |
| `decode` | TP8, DCP8, DSpark with 4 drafts | 21.97 to 12.43 ms per step with 1 request, 55.0 to 42.9 ms with 32 |
| `decode_mono_k1` | the same | 21.97 to 11.69 ms with 1 request; acts at 1 and 2 requests only |

Prefill was measured with 64 prompts of 24K tokens, 16 at a time. Decode was
measured with 4K prompts. GSM8K with 500 questions stayed in the range of the
unchanged engine (0.976 to 0.990).

- `sets.json` lists the functions that each set replaces and the file for each.
- `swap.py` loads a set into a server and takes it out again.
- `bench/` holds the measurement scripts. `arena.py` and `darena.py` compare a
  change with the unchanged engine inside one server. Set `HOT_LAB` to the
  folder with the text corpus.

The files were written against this branch and the AITER build of its image.
After the experiments the files were formatted, unused imports were removed and
paths of the test machine were taken out of `bench/`. The logic is unchanged.
All four sets were loaded again on engines with 12 layers and gave the same
speed as before. Not run again: the transfers between pipeline stages in
`prefill/execute_model.py`, and `bench/`.
