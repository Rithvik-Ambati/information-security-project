# Dataset

The email dataset used for the main results (`docs/results.md`), built by
`scripts/build_dataset.py` with seed 42 and `--max-ham 15000`.

| File | Contents |
|---|---|
| `emails.jsonl` | 19,287 emails, one JSON object per line, sorted by date (1998–2002) |
| `splits.json` | Chronological index ranges: history `[0, 7714)`, train `[7714, 13500)`, test `[13500, 19287)` |
| `registry.json` | Sender-domain **public** keys (Ed25519, hex) used to verify the simulated DKIM signatures |
| `stats.txt` | Build summary (seed, class counts, key rotations) |

## Class balance

| `attack_type` | Count | Meaning |
|---|---|---|
| `legit` | 15,425 | Legitimate mail (Enron + SpamAssassin ham), incl. 1,221 legitimately unsigned |
| `takeover` | 988 | Account takeover: sent from the real account, **valid signature**, phishing/BEC body |
| `tamper` | 968 | Signed mail modified after signing (signature fails) |
| `lookalike` | 962 | Validly signed by a lookalike domain (e.g. `techrnonkeys.net` for `techmonkeys.net`) |
| `spoof` | 944 | Claims a real sender's domain but cannot authenticate (e.g. unsigned) |

## Record fields

- `from`: visible sender; `true_sender`: who actually sent it (differs for spoofs)
- `headers`: `from`, `to`, `subject`, `date`, ...; `body`: plain-text body
- `sig`: simulated DKIM signature (`d` domain, `s` selector, `bh` SHA-256 body hash, `b` Ed25519 signature) or null
- `pub_hex`: public key the signature was made with
- `date`, `n_received`, `id`
- `attack_type` (above) and `label` (0 = legitimate, 1 = attack)

## Sources and rebuilding

Built from public corpora: Enron email (CMU), SpamAssassin public corpus, and the Nazario phishing corpus, plus a
hand-written BEC (business email compromise) text grammar. The raw corpora are **not** included here: they are several GB,
are under their own terms of use, and the Nazario files contain live phishing payloads that antivirus software flags.
Download and rebuild them with the scripts in `scripts/` (see the main README). Using a different `--seed` produces the
other datasets used in the 10-seed evaluation.

The code reads the dataset from `data/processed/`. To use this copy directly, set `EMAIL_DATA_DIR=dataset`.
