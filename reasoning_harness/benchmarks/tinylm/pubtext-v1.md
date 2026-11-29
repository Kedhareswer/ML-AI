# PubText v1: corpus facts

Built 2026-11-29 with `tinylm.corpus.build` from two files approved for download by the user.
Neither the text nor the downloads are in git (`data/` is ignored). The full manifest, with the document list per split and
checksums, is `data/tinylm/pubtext-v1/manifest.json`.

| Source file | Bytes | Licence | Origin |
|---|---:|---|---|
| `python-3.12-docs-text.zip` | 4,067,636 | PSF-2.0 (code examples also 0BSD) | https://docs.python.org/3.12/archives/ |
| `en-00039-of-00052-f766a27e24b911d6.parquet` | 192,144,021 | Project Gutenberg texts: public domain in the USA. The dataset card has no licence tag and links to Gutenberg's licence. | https://huggingface.co/datasets/manu/project_gutenberg |

| Split | Characters | UTF-8 bytes | Documents | of which Python docs pages |
|---|---:|---:|---:|---:|
| Train | 279,066,401 | 280,411,885 | 1,080 | 434 |
| Validation | 15,763,816 | 15,864,174 | 70 | 27 |
| Test | 15,781,442 | 15,859,441 | 73 | 38 |

Checks:
- **Gutenberg boilerplate:** all 1,179 shard rows have START/END markers. Only the text between them is kept, and leftover
  paragraphs mentioning Project Gutenberg are removed.
- **Duplicates:** the shard's 1,179 rows hold 741 distinct book numbers, because most books appear twice in different text encodings
  (`-0` and `-8` IDs). The builder dropped 434 rows whose first 5,000 characters matched a book already kept, and 21 bodies
  under 20,000 characters. 724 distinct books were kept, with no book number appearing twice.
- **Leakage between splits:** 1 of 399 random 64-character test passages occurs verbatim in train (0.3%). The match is the
  stock phrase "of such as are deceased; and to call, in all parts". The pydoc topic split leaked 44.5%.

Not checked:
- **Copyright status, book by book.** The shard has no rights metadata, and Gutenberg's own policy pages returned
  HTTP 503 when checked. Filter against Gutenberg's catalogue before releasing any weights.
- **Scope.** This is one shard of 52, about 2% of the English books.
