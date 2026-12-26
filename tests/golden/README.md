# Offline samples

Claude, Codex and Gemini inputs are synthetic, minimized from protocol shapes
in the v1 tests. The Hook input is synthetic. The allow response was captured
from the local FuseTap 3297610 CLI with an empty temporary home. These samples
contain no client paths, credentials or original prompt text. Real client
captures with version and provenance remain required for release validation.

The four native SSE files are synthetic offline examples. The loopback tests
add the final blank line, convert Chat Completions to CRLF, and replay HTTP
chunks split inside UTF-8 and JSON. Each stream represents 10,240 prompt
tokens (8,192 cached) and 40 output tokens. The second turn moves 7,168
cached tokens to uncached input while keeping the total prompt size fixed.
