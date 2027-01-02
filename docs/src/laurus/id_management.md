# ID Management

Laurus identifies a document by two IDs: the external ID that the application gives, and the internal ID that the `Engine` assigns.

## 1. External ID (String)

The External ID is a **logical identifier** used by users and applications to identify a document.

- **Type**: `String`
- **Role**: You can use any non-empty string, such as UUIDs, URLs, or database primary keys. An empty string is refused: writing, reading or deleting a document with one fails with `LaurusError::InvalidArgument`.
- **Storage**: Kept in the reserved system field `_id`, which is indexed in the Lexical Index and stored with the document.
- **Updates**: `put_document` deletes every document that has the same external ID, then adds the new one (upsert).
- **Chunks**: `add_document` adds a document without deleting the others, so several documents, such as the chunks of one long text, can share an external ID.

## 2. Internal ID (u64)

The Internal ID is a **physical handle** that the Lexical Index, the Vector Index and the document store share to refer to a document.

- **Type**: Unsigned 64-bit Integer (`u64`)
- **Role**: Posting lists, vectors, stored documents and deletion bitmaps all refer to a document by its internal ID.
- **Assignment**: The `Engine` numbers documents from 1 on, in the order in which they are written. Each chunk gets an ID of its own, and a document that is put again gets a new one.
- **Stability**: Once assigned, an internal ID does not change when segments are merged or the index is reopened. After a reopen, the numbering continues above the highest ID in the document store and the write-ahead log, so a new document does not get the ID of a deleted one.
- **Limit**: The Lexical Index holds IDs up to 4,294,967,295 (`u32::MAX`), and writing a document with a larger one fails. Every put takes a new ID, so updates count towards the limit as well.

An internal ID is a plain sequence number. No part of it says where the document is stored.

## ID Lifecycle

1. **Registration (`engine.put_document()` / `engine.add_document()`)**: The application passes a document with an external ID.
2. **ID Assignment**: The `Engine` gives the document the next internal ID, and records both IDs in the write-ahead log.
3. **Mapping**: The `_id` field holds the relationship between the two IDs: the Lexical Index finds the internal IDs of an external ID, and the stored document gives the external ID of an internal ID.
4. **Search**: The indexes find and score documents by internal ID. The `Engine` then reads the stored documents, and returns each result with its external ID.
5. **Retrieval/Deletion**: `engine.get_documents()` and `engine.delete_documents()` look up the external ID in the `_id` field, then read or delete every document found, including all chunks.

The document store finds a document by its internal ID through offset indexes in memory: it skips the segments whose range of IDs does not include the ID, and looks up the position of the document in the index of each remaining one. The index of a segment is built by reading its whole file once, at the latest when a document is first read from it, so the first read after a reopen takes longer.
