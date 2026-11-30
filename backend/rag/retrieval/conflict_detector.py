from packaging.version import Version


class ConflictDetector:
    """
    Detects version conflicts among retrieved documents.
    """

    def detect(self, retrieved_docs):

        versions = []

        for doc in retrieved_docs:

            version = doc["metadata"]["version"]

            if version not in versions:
                versions.append(version)

        # Sort using semantic versioning
        versions = sorted(
            versions,
            key=Version,
            reverse=True
        )

        return {
            "conflict": len(versions) > 1,
            "versions": versions,
            "latest": versions[0]
        }