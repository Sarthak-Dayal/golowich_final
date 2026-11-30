# Exact query recovery for SiT group 2

The first attempt to reproduce group 2 failed the archived input hash check. Replaying the original model-loading order matched the input and time hashes. The reconstructed control-teacher velocities differed byte-for-byte from their archived hash. Both attempts stopped before training or scoring the shuffled arm.

Use the same verified group-2 query bank and archived teacher adapters. Save the newly regenerated input tensors and both full teacher velocity banks together. Train all three student arms fresh from this single file so that their comparison is exactly matched, and retain the stopped recovery records. Preserve the original 1,024-update schedule, adapter initialization, shuffling recipe, and planned generation seeds. Exclude the previously cached group-2 aligned and control renderings from the new audit. Groups 0 and 1 matched all original hashes and use their archived aligned and control adapters as planned.
