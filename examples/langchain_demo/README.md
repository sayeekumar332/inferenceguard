# LangChain response verification demo

Install the optional integration and run the local demonstration:

```bash
python -m pip install -e '.[langchain]'
python examples/langchain_demo/demo.py
```

A LangChain `RunnableLambda` returns simulated `AIMessage` objects; the
matching text case yields PASS and the changed text case yields FAIL. No
network, actual language model or GPU is involved.

For real chat model messages, call
`compare_messages(reference, candidate, compare_finish_reason=True)` to
require both finish reasons and compare them exactly. If a required field is
unavailable, the verdict is INCONCLUSIVE unless another selected comparison
has already detected a difference, in which case it is FAIL. The default
compares plain text only; finish reasons are NOT_CHECKED.

The adapter deliberately treats token IDs and log probabilities as UNAVAILABLE
because their representation is provider-dependent. It does not retokenize
text or assume that usage token counts are generated token IDs. Structured
or multimodal content, streaming chunks and tool calls are unsupported and
cannot produce a text PASS. Model, tokenizer, prompt and sampling
compatibility are not checked; users must establish them separately.
