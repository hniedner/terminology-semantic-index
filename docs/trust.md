# Who can send what, and what must never happen

Several kinds of people or programs give something to this package. Their rights differ, so each has a part of its own. **Held by** names the test: `check` is a check of the conformance suite, [`tests/store_contract.py`](../tests/store_contract.py), which
runs on every store; the others are in the named file below [`tests/`](../tests). Every row has one.

## Who asks: query text, filter, page and pin

This can be anybody on the internet, through your service. Nothing here is trusted.

| Must never happen | Held by |
| --- | --- |
| A record of another build is found | check `builds_do_not_see_each_others_rows` |
| A record of another collection is found | check `two_collections_do_not_share_builds` |
| A record that does not pass the filter is found, or counted in `total` | `test_index_search.py`: `test_a_filter_narrows_the_page_and_the_total_in_every_mode`; checks `a_filter_removes_records_before_the_window_is_cut`, `total_is_filtered_like_every_search` |
| A filter that the caller changes during the search is taken for another one | `test_index_search.py`: `test_a_filter_that_is_changed_during_a_search_does_not_change_the_answer` |
| A filter has another meaning at the next search with it, because its values can be read only once, or because it names an attribute twice | `test_index_search.py`: `test_values_that_could_be_gone_at_the_next_search_are_refused`, `test_a_filter_that_names_an_attribute_twice_is_refused` |
| A filter that nothing passes gives everything | check `a_filter_that_no_record_passes_gives_nothing` |
| A pin gives another build or release than it names | `test_catalog_properties.py`: `test_a_pin_is_served_by_a_build_that_holds_it_or_is_refused` |
| A page has a part of a build that is removed at that moment | `test_index_details.py`: `test_a_build_that_is_superseded_and_removed_while_it_is_read_raises`; check `a_read_that_a_removal_interrupts_is_complete_or_raises` |
| Marks of a text in a wrong order, such as thousands of accents on one letter, take a time that grows with the square of their number. This holds for the texts of records too | `test_words.py`: `test_many_marks_in_disorder_are_put_in_order_before_python_does_it` |
| A character of a query or a filter value has a meaning for the database | checks `a_filter_value_is_compared_as_text`, `a_filter_value_is_compared_character_by_character`; `test_postgres_store.py`: `test_a_word_with_a_quote_or_a_backslash_is_stored_and_found_as_it_is`, `test_a_percent_sign_in_a_statement_only_marks_a_parameter`; `test_opensearch_requests.py`: `test_words_and_values_that_look_like_query_syntax_stay_values` |
| A condition that the build cannot answer is ignored, such as an attribute that it does not have, or a limit that is no whole number is taken for one | `test_index_search.py`: `test_a_search_that_cannot_be_answered_as_asked_is_refused` |
| For a page of a few records, the application gets every record that has the query as its name from the store | `test_index_search.py`: `test_a_name_that_very_many_records_share_costs_no_more_of_them_than_the_page`, `test_a_page_that_a_shared_name_fills_reads_no_field_by_words`; check `exact_gives_only_the_first_records_in_their_order` |
| A long query makes more work than the longest one that is allowed: 10,000 characters, of which 64 words are searched | `test_index_search.py`: `test_a_query_of_the_longest_length_is_answered`, `test_only_the_first_64_words_of_a_query_are_searched`, `test_a_search_that_cannot_be_answered_as_asked_is_refused` |
| A filter holds so many values that the search ends the server: 65,536 for all attributes together. More are refused before anything is sent | `test_index_search.py`: `test_a_filter_with_too_many_values_is_refused_before_anything_is_sent` |

**At 65,536 values an OpenSearch with 1 GB of heap has little room left:** 28 of 28 such servers lived after six searches of each of 1 to 4 clients, and on 3.10.1 the heap was filled to between 76 and 99 percent at its peak, against 68 with 10 values. If many clients send long filters, set a lower limit in your service.

**Not limited here:** how many records a page has, how far one can page, how long the values of a filter are, and how many searches run at once. On SQLite, several searches at once in one process take about as long as the same ones one after the other. A search compares every vector that passes the filter, so each one is work for the server. In PostgreSQL the work for a filter grows with the number of its values times the number of values that a record has. Your service sets these limits, and a
[limit of time](adopting.md#what-the-application-supplies).

**Your service decides who may see which record.** The package knows no users. A filter is a condition of a search and no protection: whoever can choose the filter can leave it out. If some records are not for everybody, add the condition in your service, or keep them
in a collection of their own.

**A pin reaches older builds.** Whoever may choose the pin can read every build that is still kept and was active once, also one that a rollback withdrew. So what a newer release took out can be found until that build is removed. If that must not be, your service does not pass a pin
on. `discard_build` removes a withdrawn build, but not the one that is kept for a rollback: that one goes only when another build is activated after it.

## Who supplies records and source files

The publisher of a terminology, and whoever can change its files or answers on the way.

| Must never happen | Held by |
| --- | --- |
| Of a source that is read in pages, a record that is refused, twice there or missing is left out in silence | `test_ingest_properties.py`: `test_any_pages_give_a_complete_release_or_are_refused`; `test_sources.py`: `test_an_entry_of_a_page_that_is_no_record_is_refused_and_not_left_out` |
| Of a key that an object of the source has twice, one value is lost without a sign | `test_sources.py`: `test_a_key_that_an_object_has_twice_is_refused_by_its_name`, `test_a_page_with_an_object_that_has_a_key_twice_is_refused_by_the_name_of_the_key` |
| Pages of two releases become one build, if the source file says where a record names its release (`must_equal`) | `test_sources.py`: `test_a_recorded_page_with_a_concept_of_another_release_stops_the_build`, `test_a_total_that_changes_between_pages_stops_the_release` |
| A text, a key or a payload is run, or changed by a store | checks `scan_gives_the_fields_as_written_and_in_their_order`, `keys_with_any_characters_stay_apart`, `a_payload_comes_back_to_the_byte` |
| A payload that is nested very deeply ends the process | `test_ingest.py`: `test_a_payload_that_is_nested_too_deeply_for_the_temporary_file_is_refused` |
| An error shows the content of a refused record, beyond 200 characters of its key, of a key that it has twice, or of a name that is wrong | `test_sources.py`: `test_a_refused_record_is_named_with_its_path_and_without_its_content` |

**Not noticed:**

- An answer that gives another release than its address asked for, if the source file does not say where a record names its release.
- A file of JSON lines that was cut off at the end of a line. It has no total, so compare the number of records yourself.
- A number with more digits than Python's `float` has. It is rounded when the JSON is read, before a store sees it.

**Not limited here:** the size of a release, a text or a payload, or how many texts a record has. **Many texts in one record make every search that finds it slow** ([figures](adopting.md#what-fits-and-what-does-not)). Check this before you activate a build of a source that you do not control: an evaluation shows it only if one of its queries finds such a record. A build takes as much time and disk as the source is large. Your `fetch` limits what one answer may have.

## Who can write into the database or the file

They can change every answer, and no check of this package stops that. What it does is to notice loss.

| Must never happen | Held by |
| --- | --- |
| A build that has lost rows before a handle first reads it is served. The rows are counted then, and at each activation and rollback | `test_sqlite_store.py`: `test_damage_in_a_finished_build_is_a_storage_error`; `test_postgres_store.py`: `test_candidates_of_a_damaged_build_raise`; check `counts_notices_a_lost_record`; `test_index_builds.py`: `test_a_handle_that_has_read_one_build_still_notices_that_another_has_lost_a_record` |
| A changed number makes a search take memory or a request that do not fit the size of the store | `test_postgres_store.py`: `test_a_high_number_of_a_record_takes_no_memory`; `test_opensearch_requests.py`: `test_another_width_than_that_of_the_field_is_damage_and_makes_no_long_request` |
| A store of another program or format is read as ours | `test_sqlite_store.py`: `test_a_store_of_another_schema_is_refused_by_number_and_not_changed`; `test_postgres_store.py`: `test_a_catalog_of_another_format_is_refused_by_number` |
| A stored value runs as a program or as Python | check `a_stored_value_is_never_run`. A trigger or a function in the database does run, there |
| An error shows a password, or the stored text of a refused row | checks `no_error_names_a_credential`, `the_location_holds_no_credentials`; `test_postgres_store.py`: `test_an_error_does_not_show_stored_text` |

**Not noticed:** a value that changed while the rows stayed, and rows that are lost after a handle has counted them, unless the search itself meets the gap. See [checks and errors](index.md#checks-and-errors).

## Who writes the deployment file of `tsi`

It names functions to run, so **this file is as trusted as code**, and so are the modules that it names. Keep it where only operators can write.

| Must never happen | Held by |
| --- | --- |
| The store undoes a time limit, a role or another setting that `connect` set and did not commit, so a search runs without the limit or with more rights | `test_postgres_store.py`: `test_a_safety_setting_is_never_lost_in_silence`; `test_postgres_statements.py`: `test_a_connection_in_a_transaction_is_refused_before_anything_is_sent`, `test_a_pool_does_not_lend_a_refused_connection_again`. |
| A value of the file is shown in an error, except its paths, the schema or prefix, and the names of its functions, so no key takes a password | `test_command.py`: `test_an_unknown_key_is_refused_by_name_and_its_value_never_appears` |
| A source file, an evaluation set or a file of questions names a function to run | `test_operator_files_run_nothing.py`: `test_a_function_that_a_file_names_as_a_value_is_not_loaded`, `test_a_key_for_a_function_is_refused`. The part "ranking" of an evaluation set takes any key, and is only compared |

**Not noticed:** a `connect` that rolls back what it set, a setting that the `creator` of a pool of SQLAlchemy made without a commit, a wrapper of your own that hides the state of its connection, what was set only for one transaction (`SET LOCAL`), what a pooler for transactions loses, a pool other than that of SQLAlchemy that lends a refused connection again, and a driver that does not show its state. See [time limits, roles and pools](adopting.md#what-the-application-supplies)

## The model, and a service that sends JSON

| Must never happen | Held by |
| --- | --- |
| Vectors so long or so short that a store multiplies them to 0 or to infinity, and gives a wrong order, are stored or searched | `test_embeddings.py`: `test_a_value_that_no_store_can_compare_is_refused`, `test_the_length_counts_and_not_each_number`; check `dot_products_of_very_short_and_very_long_vectors_are_exact` |
| One array that the provider fills again for each text, and returns for all of them, gives every record the vector of the last text without an error, except as named below | `test_index_providers.py`: `test_one_array_that_stands_for_several_texts_ends_the_build` |
| Vectors of another shape, number or width, or with a value that is no number, are stored or searched | `test_index_providers.py`: `test_a_query_answer_of_a_wrong_shape_is_incompatible`, `test_an_answer_of_a_wrong_shape_stops_a_build_as_incompatible`; `test_index_details.py`: `test_vectors_that_do_not_fit_the_texts_end_the_build` |
| A build is searched, or written, with another model than its own | `test_index_search.py`: `test_another_model_is_refused_in_every_mode_before_anything_is_embedded`; `test_index_details.py`: `test_a_model_that_changes_while_it_embeds_the_query_gives_no_answer`; `test_index_providers.py`: `test_a_model_that_changes_during_the_first_batch_leaves_no_build` |
| `from_dict` makes a page out of something that is none | `test_results.py`: `test_a_document_that_is_no_page_is_refused_without_its_text` |

**Not noticed:** a model that changes and is the old one again before `embed` returns, and arrays that a list holds more than once, if the one text for which the build asks alone has its right vector. Give each text an array of its own, and take a new model only between two calls.

A row of this page that does not hold is a vulnerability: please [report it privately](../SECURITY.md).
