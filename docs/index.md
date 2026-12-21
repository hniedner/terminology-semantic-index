# Terminology semantic index

The package will build semantic indexes from versioned terminology records. NCIt (NCI
Thesaurus) is one configured source. The release and source identify the records in a build;
the index will not require the MCP server to load them.

The current scaffold does not include ingestion, search, or an EVS reader. Follow the
[extraction plan](https://github.com/CBIIT/nci-sip-mcp/issues/1386) for the package boundary
and release sequence.
