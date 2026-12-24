# Who can send what, and what must never happen

Four kinds of people or programs give something to this package. Their rights differ, so each has a part of its own. **Held by** names the test: `check` is a check of the conformance suite, [`tests/store_contract.py`](../tests/store_contract.py), which
runs on every store; the others are in the named file below [`tests/`](../tests). A row without a test says so.

## Who asks: query text, filter, page and pin

This can be anybody on the internet, through your service. Nothing here is trusted.

| Must never happen | Held by |
| --- | --- |
| A record of another build is found | check `builds_do_not_see_each_others_rows` |
| A record of another collection is found | check `two_collections_do_not_share_builds` |
| A record that does not pass the filter is found, or counted in `total` | `test_index_search.py`: `test_a_filter_narrows_the_page_and_the_total_in_every_mode`; checks `a_filter_removes_records_before_the_window_is_cut`, `total_is_filtered_like_every_search` |
| A filter that nothing passes gives everything | check `a_filter_that_no_record_passes_gives_nothing` |
| A pin gives another build or release than it names | `test_catalog_properties.py`: `test_a_pin_is_served_by_a_build_that_holds_it_or_is_refused` |
| A page has a part of a build that is removed at that moment | `test_index_details.py`: `test_a_build_that_is_superseded_and_removed_while_it_is_read_raises`; check `a_read_that_a_removal_interrupts_is_complete_or_raises` |
| A character of a query or a filter value has a meaning for the database | checks `a_filter_value_is_compared_as_text`, `a_filter_value_is_compared_character_by_character`; `test_postgres_store.py`: `test_a_word_with_a_quote_or_a_backslash_is_stored_and_found_as_it_is`, `test_a_percent_sign_in_a_statement_only_marks_a_parameter`; `test_opensearch_requests.py`: `test_words_and_values_that_look_like_query_syntax_stay_values` |
| A long query makes more work than the longest one that is allowed: 10,000 characters, of which 64 words are searched | `test_index_search.py`: `test_a_query_of_the_longest_length_is_answered`, `test_only_the_first_64_words_of_a_query_are_searched` |

**Not limited here:** how many records a page has, how far one can page, how many values a filter has, and how many searches run at once. A search compares every vector that passes the filter, so each one is work for the server. Your service sets these limits, and a
[limit of time](adopting.md#what-the-application-supplies).

**Your service decides who may see which record.** The package knows no users. A filter is a condition of a search and no protection: whoever can choose the filter can leave it out. If some records are not for everybody, add the condition in your service, or keep them
in a collection of their own.

## Who supplies records and source files

The publisher of a terminology, and whoever can change its files or answers on the way.

| Must never happen | Held by |
| --- | --- |
| A record that is refused, twice there or missing is left out in silence | `test_ingest_properties.py`: `test_any_pages_give_a_complete_release_or_are_refused`; `test_sources.py`: `test_an_entry_of_a_page_that_is_no_record_is_refused_and_not_left_out` |
| Pages of two releases become one build | `test_sources.py`: `test_a_recorded_page_with_a_concept_of_another_release_stops_the_build`, `test_a_total_that_changes_between_pages_stops_the_release` |
| A text, a key or a payload is run or changed | checks `a_payload_comes_back_to_the_byte`, `keys_with_any_characters_stay_apart` |
| A payload that is nested very deeply ends the process | `test_ingest.py`: `test_a_payload_that_is_nested_too_deeply_for_the_temporary_file_is_refused` |
| An error shows the content of a refused record | `test_sources.py`: `test_a_refused_record_is_named_with_its_path_and_without_its_content` |

**Not limited here:** the size of a release, a text or a payload. A build takes as much time and disk as the source is large. Your `fetch` limits what one answer may have.

## Who can write into the database or the file

They can change every answer, and no check of this package stops that. What it does is to notice loss.

| Must never happen | Held by |
| --- | --- |
| A build that lost rows is served | `test_sqlite_store.py`: `test_damage_in_a_finished_build_is_a_storage_error`; `test_postgres_store.py`: `test_candidates_of_a_damaged_build_raise`; check `counts_notices_a_lost_record` |
| A store of another program or format is read as ours | `test_postgres_store.py`: `test_a_catalog_of_another_format_is_refused_by_number` |
| A stored value runs as a program or as Python | No test of its own. The package reads JSON and numbers, and never unpickles. A trigger or a function in the database does run, there |
| An error shows a password or stored text | checks `no_error_names_a_credential`, `the_location_holds_no_credentials`; `test_postgres_store.py`: `test_an_error_does_not_show_stored_text` |

**Not noticed:** a value that changed while the rows stayed. See [checks and errors](index.md#checks-and-errors).

## Who writes the deployment file of `tsi`

It names functions to run, so **this file is as trusted as code**, and so are the modules that it names. Keep it where only operators can write.

| Must never happen | Held by |
| --- | --- |
| A value of the file, which can be a password, is shown in an error | `test_command.py`: `test_an_unknown_key_is_refused_by_name_and_its_value_never_appears` |
| A source file, an evaluation set or a file of questions names a function to run | No test of its own. Only the deployment file has keys for functions; the others refuse a key that they do not know, `test_sources.py`: `test_an_unknown_key_is_refused_by_name_and_its_value_is_not_repeated` |

A fault in any of this is a vulnerability: please [report it privately](../SECURITY.md).
