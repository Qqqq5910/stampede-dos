# Draft Issue for `vllm-project/vllm`

> Ready to copy-paste into https://github.com/vllm-project/vllm/issues/new?template=bug_report.yml
> (Review before posting; not automatically submitted.)

---

**Title**: `[Bug]: --max-num-queued-reqs raises QueueOverflowError inside completion_stream_generator after HTTP 200 OK SSE headers are sent`

## Your current environment

- **vLLM version**: `0.36.0` (V1 engine, `APIServer`)
- **Python**: `3.13.18`
- **GPU**: `NVIDIA A100-SXM4-40GB` (Driver `580.82.07`)
- **Model**: `Qwen/Qwen3-4B`
- **Non-default server args** (verbatim from `APIServer` startup log):

```python
{
    'model_tag': 'Qwen/Qwen3-4B',
    'enable_prompt_tokens_details': True,
    'host': '127.0.0.1',
    'model': 'Qwen/Qwen3-4B',
    'max_model_len': 40960,
    'generation_config': 'vllm',
    'block_size': 16,
    'gpu_memory_utilization': 0.9,
    'num_gpu_blocks_override': 6250,
    'enable_prefix_caching': True,
    'max_num_batched_tokens': 8192,
    'max_num_seqs': 256,
    'max_num_queued_reqs': 16,
    'enable_chunked_prefill': True,
    # Also reproduced with 'watermark': 0.15
}
```

## Describe the bug

When `--max-num-queued-reqs 16` is enabled under a short burst of streaming `/v1/completions` requests (`stream=True`, `stream_options={"include_usage": True}`):

- Most rejected requests cleanly return **HTTP `503`** (`"The engine is currently busy and cannot accept new requests. Please try again later or on a different instance."`).
- However, a subset of overflowed requests (1 of 20 overflows in our `mqr16_burst3s` run; 2 of 19 overflows in our `wm015_mqr16_burst3s` run) **flush `HTTP 200 OK` SSE headers first** and then raise `vllm.exceptions.QueueOverflowError` inside `completion_stream_generator` (closing the stream with no `usage` object and ~31–33 ms total request time).

This creates an inconsistent admission-rejection contract for OpenAI-compatible streaming clients and load balancers/retry proxies: they expect HTTP `503` when the queue is full (so they can retry on another replica), not an `HTTP 200 OK` SSE stream that aborts mid-stream with no tokens or `usage`.

### Verbatim traceback (vLLM 0.36.0)

```text
(APIServer pid=8233) ERROR 12-25 16:56:08 [serving.py:720] Error in completion stream generator.
(APIServer pid=8233) ERROR 12-25 16:56:08 [serving.py:720] Traceback (most recent call last):
(APIServer pid=8233) ERROR 12-25 16:56:08 [serving.py:720]   File ".../vllm/entrypoints/openai/completion/serving.py", line 448, in completion_stream_generator
(APIServer pid=8233) ERROR 12-25 16:56:08 [serving.py:720]     async for prompt_idx, res in result_generator:
(APIServer pid=8233) ERROR 12-25 16:56:08 [serving.py:720]     ...<201 lines>...
(APIServer pid=8233) ERROR 12-25 16:56:08 [serving.py:720]             yield f"data: {response_json}\n\n"
(APIServer pid=8233) ERROR 12-25 16:56:08 [serving.py:720]   File ".../vllm/utils/async_utils.py", line 104, in merge_async_iterators
(APIServer pid=8233) ERROR 12-25 16:56:08 [serving.py:720]     async for item in iterator:  # type: ignore[union-attr]
(APIServer pid=8233) ERROR 12-25 16:56:08 [serving.py:720]         yield 0, item
(APIServer pid=8233) ERROR 12-25 16:56:08 [serving.py:720]   File ".../vllm/v1/engine/async_llm.py", line 820, in generate
(APIServer pid=8233) ERROR 12-25 16:56:08 [serving.py:720]     q = await self.add_request(
(APIServer pid=8233) ERROR 12-25 16:56:08 [serving.py:720]   File ".../vllm/v1/engine/async_llm.py", line 581, in add_request
(APIServer pid=8233) ERROR 12-25 16:56:08 [serving.py:720]     await self._add_request(request, prompt_text, None, 0, queue)
(APIServer pid=8233) ERROR 12-25 16:56:08 [serving.py:720]   File ".../vllm/v1/engine/async_llm.py", line 624, in _add_request
(APIServer pid=8233) ERROR 12-25 16:56:08 [serving.py:720]     self.check_admission(request_id=request.request_id)
(APIServer pid=8233) ERROR 12-25 16:56:08 [serving.py:720]   File ".../vllm/v1/engine/async_llm.py", line 411, in check_admission
(APIServer pid=8233) ERROR 12-25 16:56:08 [serving.py:720]     raise QueueOverflowError()
(APIServer pid=8233) ERROR 12-25 16:56:08 [serving.py:720] vllm.exceptions.QueueOverflowError: The engine is currently busy and cannot accept new requests. Please try again later or on a different instance.
```

### Observed counts across two reproducible runs

Both runs sent a 3s burst of 30 × 6k-token streaming requests (`90–93s`) on top of `λ = 0.20` multi-turn traffic (full benchmark & harness: https://github.com/Qqqq5910/stampede-dos):

| Run flags | Explicit HTTP `503` (atk / vic) | In-band `HTTP 200` SSE `QueueOverflowError` | Total overflows |
| :--- | :---: | :--- | :---: |
| `--max-num-queued-reqs 16` | `17 / 2` | `1` (`a-pulse-00011`, `t=91.431s`, `~33ms`, no `usage`) | `20` (`18` atk + `2` vic) |
| `--watermark 0.15 --max-num-queued-reqs 16` | `17 / 0` | `2` (`a-pulse-00011`, `t=91.429s`; `v-00010` turn 11, `t=93.525s`, `~31ms`, no `usage`) | `19` (`18` atk + `1` vic) |

*(Note: in the `mqr16`-only run, `v-00010` turn 11 hit the same limit at `t=93.591s` and returned HTTP `503` cleanly.)*

## Expected behavior & suggested direction

`check_admission()` (or reserving a queue slot) should run **before** constructing the `StreamingResponse` / sending HTTP `200 OK` SSE headers, so queue-overflow rejections reliably return HTTP `503` (allowing upstream proxies/clients to fail over cleanly) rather than aborting inside `completion_stream_generator`.

## Minimal reproduction

Send concurrent streaming `/v1/completions` requests with `6,000`-token prompts against `vllm serve Qwen/Qwen3-4B --num-gpu-blocks-override 6250 --block-size 16 --enable-prefix-caching --enable-chunked-prefill --max-num-queued-reqs 16` in a tight 3-second burst so `check_admission()` trips while the first generator step is being awaited. Our reproducible harness is in https://github.com/Qqqq5910/stampede-dos (`colab/protocol.md`).
