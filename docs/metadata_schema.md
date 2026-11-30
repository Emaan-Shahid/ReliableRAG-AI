# ReliableRAG Metadata Schema

## Purpose

ReliableRAG extends traditional Retrieval-Augmented Generation (RAG) by attaching structured metadata to every document chunk. Instead of retrieving information based only on semantic similarity, the system also considers document versions, temporal validity, and document status. This enables the retriever to reduce outdated responses and improve answer reliability.

---

## Why Metadata?

Traditional RAG systems store only the chunk text and its embedding. As a result, they cannot distinguish between multiple versions of the same document.

For example:

- Employee Policy v1
- Employee Policy v2
- Employee Policy v3

A standard retriever may return v1 simply because its wording is more semantically similar to the query, even though v3 is the current policy.

ReliableRAG solves this by storing additional metadata with every chunk.

---

# Metadata Fields

## chunk_id

Unique identifier for each chunk.

Example:

emp_policy_v3_chunk_001

---

## document_id

A unique identifier shared by every version of the same document.

Example:

employee_policy

---

## document_name

Human-readable document name.

Example:

Employee Policy

---

## version

Document version label.

Examples:

v1
v2
v3

---

## version_number

Numeric version used for comparison.

Example:

1
2
3

---

## created_date

The date when the document was created.

---

## effective_date

The date from which the document became valid.

---

## expiry_date

The date when the document is no longer valid.

If the document is still valid, this field remains null.

---

## status

Current document state.

Possible values:

- active
- expired
- deprecated
- draft

---

## source_file

Original file name.

Example:

Employee_Policy_v3.pdf

---

## page_number

Original page number from which the chunk was extracted.

---

## authority_level

Represents how trustworthy the source document is.

Example scale:

10 = Official policy
7 = Internal documentation
5 = User uploaded document

---

# Example Metadata Object

```json
{
  "chunk_id": "emp_policy_v3_chunk_015",
  "document_id": "employee_policy",
  "document_name": "Employee Policy",
  "version": "v3",
  "version_number": 3,
  "created_date": "2025-01-01",
  "effective_date": "2025-02-01",
  "expiry_date": null,
  "status": "active",
  "source_file": "Employee_Policy_v3.pdf",
  "page_number": 12,
  "authority_level": 10
}
```

# How ReliableRAG Uses Metadata

The metadata is not stored only for documentation purposes. It is used during retrieval to:

- Identify the latest valid version of a document.
- Filter deprecated or expired documents.
- Support time-aware queries.
- Detect conflicting information between document versions.
- Generate reliable citations for answers.

This metadata forms the foundation of the Version-Aware Retrieval mechanism used in ReliableRAG.