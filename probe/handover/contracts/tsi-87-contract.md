# Contract of the count of shortened texts (issue #87), for the tests

- `EmbeddingProvider` has two members with a default, so existing providers keep working: `longest_input: str | None = None` and
  `shortened(self, texts: Sequence[str]) -> Sequence[bool] | None`, which returns None ("cannot say") by default.
- A build (also `rebuild` and `upsert_records`) calls `shortened` with exactly the texts that it gives to `embed`, in the same order, and counts the true answers by kind.
- `Manifest.shortened` is None before the build is complete and if any call returned None, else `catalog.Shortened(limit: str | None, kinds: Mapping[str, int])` with every embedded kind of the
  profile, also with 0, and no kind that is not embedded; `limit` is `longest_input`. It survives the store (another handle reads it), `to_dict` and `from_dict`.
- Another number of answers than texts: `IndexCompatibilityError`, and no build is left as complete.
- Event `index_texts_shortened` once at the end of a build if at least one text was shortened: `{"build_id", "limit", "kinds"}`; no event if none was or it is unknown.
- The report of `SemanticIndex.compare` has `shortened`: null or `{"limit", "kinds"}` of the build.
- A deployment file: the provider of the operator is asked too, and an error in its `shortened` is reported like one in its `embed` (`tsi build` ends with exit code 4 and names the function).
- A catalog document in which a build that is not complete has `shortened`, or in which it is malformed (negative number, wrong type, missing or unknown key), is refused like other damage of a manifest.
