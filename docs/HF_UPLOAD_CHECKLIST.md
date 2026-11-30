# Hugging Face Release & Download-Tracking Checklist

Every bare-metal (`custom-cuda`) Hugging Face release paired with `Moissanite-Labs/silqing` (including [`ahrazzle/Silqing`](https://huggingface.co/ahrazzle/Silqing) and [`ahrazzle/Silqing-2.0`](https://huggingface.co/ahrazzle/Silqing-2.0)) MUST satisfy the following pre-upload and post-upload gates:

1. **Root `config.json` from Day One:** Include a valid root `config.json` (e.g., exact copy of `thinkingmachines/Inkling-2-Mini/config.json`, `2,722 B`, SHA-256 `a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2`) in the staging tree **before** generating `SHA256SUMS` and `silqing_verification_receipt.json["file_sha256"]`. Hugging Face Hub activates `trackDownloads: true` only when a root config is present and never backfills downloads recorded prior to its upload.
2. **Complete `SHA256SUMS` Coverage:** Cover `config.json`, `README.md`, `LICENSE`, `NOTICE_UPSTREAM_LICENSE.txt`, `.slqi` weights, tokenizer assets, and verification receipts in `SHA256SUMS` (`sha256sum -c SHA256SUMS` 100% `OK`).
3. **Full-Repo Download Instructions:** Ensure the Hugging Face `README.md` Quickstart fetches the full repository (`hf download ahrazzle/<repo> --local-dir ./<repo>`) or explicitly downloads `config.json` alongside `.slqi` weights so Hub download counters increment on user pulls.
4. **Live Hub Verification:** After upload, confirm `/api/models/ahrazzle/<repo>` returns non-empty `config`, `"config.json"` in `siblings`, `private: false`, and `trackDownloads: true` with no `"Downloads are not tracked"` banner.
