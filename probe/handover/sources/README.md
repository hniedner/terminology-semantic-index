# Counts of judged-query sources (issue #85, step 1)

`count_sources.py` holds the counts behind the research report of 2026-12-23. It contains code only: no data, no pairs.

**Status:** the original scratch scripts were deleted after the research, and their logic was put back together from the
session record. On 23 December 2026 (12:24 PST) the commands `synonyms`, `gloss` and `cadsr` ran again on the real files
and gave every number of the table below. `mondo`, `medmentions`, `mapsets` and `hpo` were only tried on invented records.

## Local files that were read

They belong to the project oncospec (`github.com/hniedner/oncospec`, a checkout beside this one), were only read, and are
**ignored by git: a clone on another computer does not have them.** Paths are below
`oncospec/data/`.

| File | Bytes | What it is |
| --- | ---: | --- |
| `ncit/26.09d/state-f/concepts.jsonl` | 335,945,395 | NCIt **26.09d**, one concept per line. The manifest gives sha256 `3bb20887d45c0b43a512fb7bcd1d9493b88cab28de746367044a0ee143582c0b`; `states/ncit-26.09d/concepts.jsonl` has the same size and the same hash in its manifest |
| `states/cadsr-2026-07-01/value_meanings.jsonl` | 49,562,156 | caDSR export of **2026-07-01** |
| `states/cadsr-2026-07-01/permissible_values.jsonl` | 29,664,425 | same |
| `states/cadsr-2026-07-01/concept_usage.jsonl` | 199,151,511 | same |

oncospec built them from these sources, which the counts did not read directly:

| Source | Bytes | sha256 (from oncospec's manifests, not computed again) |
| --- | ---: | --- |
| `ncit/26.09d/Thesaurus.owl` (from `Thesaurus_26.09d.OWL.zip`, 45,866,376) | 753,577,794 | `98514c446767fbf184a4a36b86b690c1db719454cd7a2a598dd28ec8afe2bfd3` |
| `cadsr/2026-07-01/releasedCDEsXML-OD.zip` | 122,068,427 | `68a99b43cd763b063394b545e1ff02f38051927bf8a50c8d7cb1c388e2d39748` |

Rebuild in oncospec, as its README says (it was at `91705d7` when this was written, not necessarily when they were built):

    uv run oncospec build ncit data/ncit/26.09d/Thesaurus.owl data/states/ncit-26.09d
    uv run oncospec build cadsr data/cadsr/2026-07-01/releasedCDEsXML-OD.zip data/states/cadsr-2026-07-01

**Copy the caDSR zip to the new computer.** On 2026-12-23 its directory
(https://cadsr.nci.nih.gov/ftp/caDSR_Downloads/CDE/XML/) offered one export, with the same size and the date 2026-07-01. According to
a search excerpt of CBIIT/nci-si-mcp#359, a new export replaces the old one.

## Downloads

All on 2026-12-23, between about 10:40 and 10:50 PST, and deleted afterwards. **No checksums were recorded.** Files from
GitHub came from the default branch, and the commit was not recorded.

| Address | Bytes | Version | Used for |
| --- | ---: | --- | --- |
| https://evs.nci.nih.gov/ftp1/NCI_Thesaurus/nci_code_cui_map_202402.dat | 14,817,549 | NCIt 26.11e, NCIm 202402 (EVS ReadMe) | `medmentions` |
| https://github.com/chanzuckerberg/MedMentions/raw/master/full/data/corpus_pubtator.txt.gz | 6,928,546 | archived repository | `medmentions` |
| https://github.com/obophenotype/human-phenotype-ontology/releases/latest/download/hp.obo | 10,958,642 | v2026-12-09 | `hpo` |
| https://raw.githubusercontent.com/monarch-initiative/mondo/master/src/ontology/mappings/mondo_exactmatch_ncit.sssom.tsv | 928,293 (GitHub listing) | 2026-12-01 | `mondo` |
| https://api-evsrest.nci.nih.gov/api/v1/mapset/{name}/maps | not recorded | 26.11e | `mapsets` |
| https://raw.githubusercontent.com/biopragmatics/biomappings/master/src/biomappings/resources/positive.sssom.tsv | 2,098,939 (listing) | default branch | one-line count below |
| https://raw.githubusercontent.com/EBISPOT/EFO-UKB-mappings/master/UK_Biobank_master_file.tsv | 128,298 (listing) | 2019 | one-line count below |
| https://raw.githubusercontent.com/NCI-GDC/gdcdictionary/HEAD/src/gdcdictionary/schemas/_terms_enum.yaml | 3,899,447 (listing) | default branch | looked at, not in the report |
| https://aclanthology.org/2020.emnlp-main.253.pdf and https://arxiv.org/pdf/2308.11537 | not recorded | – | not readable here, not used |

Licence pages were read, not kept; their links are in the report.

## Definitions

- **Text** is compared after `norm`: lower case, runs of `a-z0-9` joined by one space. Other characters, also letters
  with accents and Greek letters, only separate words.
- **Active concept:** P310 contains neither `Retired` nor `Obsolete`. Only active concepts count.
- **Name:** the preferred name (P108) or a synonym (P90). The source of a synonym is its qualifier P384.
- **has a word:** three letters in a row. **2-8 words:** after `norm`.
- **New:** the text is no name of the concept it is paired with, and no name of any other active concept.
- **No shared word:** the text has no word in common with all (other) names of its concept.

| Command | What is counted | Numbers of the original run |
| --- | --- | --- |
| `synonyms` | Names other than the preferred one that belong to exactly one concept, have a word and 2-8 words | 204,721 active, 8,803 retired; 250,433 pairs, 115,439 codes, 12,473 without a shared word |
| | Concepts with at least one synonym of the source caDSR | 25,949 |
| | "Only from X": same filter, and no other source and no preferred name gives the text | caDSR 7,250; GDC 1,755; NCI-GLOSS 867; CTRP 1,214; PCDC 480; CDISC 23,728; FDA 2,600; NICHD 1,978 |
| `gloss` | First NCI-GLOSS definition (P325, P378 = NCI-GLOSS) per concept; dropped if it contains a name of over 2 characters, or if its word set overlaps another definition by more than 0.6 (Jaccard); then 5-40 words | 4,982 definitions, 4,970 codes; 2,441 usable, 210 near copies |
| | Lay terms = "only from NCI-GLOSS". Nothing tests that they are lay wording, and some are not | 867 pairs, 722 codes, 99 without a shared word |
| `cadsr` | Value meanings by their concepts. A pair is the text of a value meaning or permissible value with the code, if the value meaning has exactly one concept, from NCIt | 109,418 value meanings: 52,341 one NCIt concept (214 not active), 35,311 none, 17,527 several, 4,239 with another code system |
| | Distinct pairs that have a word; then the "new" filter | 81,540; 68,735 a name of the concept (84%); 2,666 a name of another; 10,139 new; **8,548 new with 2-8 words, 6,471 codes**, 405 without a shared word |
| `mondo` | Rows, not distinct pairs; no limit on length | 7,315; 41 not active; 5,745 a name; 107 a name of another; **1,422 new** |
| `medmentions` | Mention joined to NCIt codes by its CUI; distinct (text, CUI). A CUI can stand for several codes | 352,496 mentions, 226,409 with a code; 50,401 distinct; 37,540 no name of the concept; 32,284 new; **23,223 with 2-8 words, 6,591 CUIs** |
| `mapsets` | Distinct (target name, code) of the type `Has Synonym`; "new" without a limit on length | GDC 9,906, new 230; MedDRA 5,769, new 169; ICD-O-3: 2 such rows of 3,669, new 0 |
| `hpo` | EXACT layperson synonyms that equal no other name of their term; occurrences, terms counted by name | 19,999 active terms; **6,142** synonyms, 4,170 terms, 986 without a shared word |

Two counts were single shell commands: Biomappings, 952 lines without `#` that contain `ncit:` in any case; UK Biobank,
1,565 rows after the header, 927 of them with the mapping type `Exact`.

## Limits

- The names are those of 26.09d. EVS had 26.11e as the monthly release. Repeat the "new" filter on the release you index.
- Text from licensed code systems or questionnaires is **not** removed inside pairs that have one NCIt concept.
- No label was checked by an expert. Some caDSR pairs looked wrong in a random sample of 30.
- The original scripts also printed random samples of pairs. That part is left out on purpose.
