# Data: verify — warn on sha256 sidecars naming a different file

Reproduction and derivation for the sidecar filename-field fix
(`verify-sidecar-filename` branch; fixes #35).

## The hole (pre-fix)

- a sidecar `Foo-4.50bpw.fitq.sha256` contains a valid digest but its line names
  `model.fitq`;
- `fitq verify` reported `sha256_sidecar: verified` — no warning;
- `sha256sum -c Foo-4.50bpw.fitq.sha256` fails with
  `model.fitq: FAILED open or read`.

So a published `.fitq` renamed/branded without editing the sidecar verified clean
under `fitq verify` while every `sha256sum -c` user hit a failure fitq never flagged.

## Reproduce

The PR ships `tests/test_verify_sha256_sidecar.py` (runs in CI):

1. write any tiny `.fitq` as `Brand-4bpw.fitq`;
2. write a digest-matching sidecar whose filename field says `model.fitq`;
3. `verify_target` → `ok=True`, `sha256_sidecar == "verified (stale name)"`, warning
   `"... digest matches but the sidecar names 'model.fitq' ... (sha256sum -c would
   fail); re-run with --write-sha256 to refresh it"`;
4. `verify_target(write_sha256=True)` → `sha256_sidecar == "rewritten"`, sidecar now
   names `Brand-4bpw.fitq`; re-verify → `"verified"`, no warning;
5. digest mismatch → still hard-fails (unchanged);
6. binary-mode (`*name`) and digest-only sidecars verify without warnings.

Manual CLI reproduction: any `.fitq` + a stale sidecar, then
`fitq verify <model-dir-or-file>` (PASS + warning) and
`sha256sum -c <sidecar>` (FAILED open or read) — the two tools now agree.

## Parser transcript (torch-free, full digest validation paths)

```
$ python -I -c "
import sys; sys.path.insert(0, '.')
from fitq import verify
import tempfile, pathlib
d = pathlib.Path(tempfile.mkdtemp()); p = d / 'x.sha256'
p.write_text('A'*64 + '  model.fitq\n', encoding='utf-8'); print(verify._parse_sha256_sidecar(p))
p.write_text('B'*64 + ' *m.fitq\n', encoding='utf-8'); print(verify._parse_sha256_sidecar(p))
p.write_text('C'*64 + '\n', encoding='utf-8'); print(verify._parse_sha256_sidecar(p))
try:
    p.write_text('nothex\n', encoding='utf-8'); verify._parse_sha256_sidecar(p)
except verify.VerifyError as e: print('malformed OK')
"
COMPILE_OK
('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', 'model.fitq')
('bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb', 'm.fitq')
('cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc', None)
malformed OK
```

(`COMPILE_OK` from the preceding `py_compile` of the three changed files; digests are
synthetic `a`/`b`/`c` fills, not measured hashes.)
