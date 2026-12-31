# ERET with a register, and DRPS

The field `Rn` of `ERET`, `ERETAA` and `ERETAB` has to be 31. All other values are
UNDEFINED. `DRPS` is UNDEFINED outside of debug state, which RAX does not have. Both
rules are in the decode sections of `aarch64_branch_unconditional_eret` and
`aarch64_branch_unconditional_dret` in
[`arm_instrs.asl`](../../architecture/arm/asl/arm_instrs.asl). The decoder reports
`UNDEFINED` for `ERET` with another register, and the interpreter and native code raise
the exception.

The historical generated tests expected that `ERET` with the registers 0, 1 and 30 and
`DRPS` execute. `legacy-branch-correction.json` lists the words of the 23 corrected
expectations. Check them with:

```sh
python3 -B tools/generators/testgen/a64_exception_return_expectations.py
```
