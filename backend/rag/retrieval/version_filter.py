from collections import defaultdict
from packaging import version


class VersionFilter:
    """
    Filters and ranks retrieved documents by version.
    """

    def filter_latest(self, results):
        """
        Keep only the newest version for each technology.
        """

        grouped = defaultdict(list)

        for item in results:
            tech = item["metadata"]["technology"]
            grouped[tech].append(item)

        filtered = []

        for tech, docs in grouped.items():

            docs.sort(
                key=lambda x: version.parse(x["metadata"]["version"]),
                reverse=True
            )

            filtered.append(docs[0])

        return filtered

    def detect_outdated(self, results):
        """
        Detect if multiple versions were retrieved.
        """

        grouped = defaultdict(set)

        for item in results:

            grouped[
                item["metadata"]["technology"]
            ].add(
                item["metadata"]["version"]
            )

        warnings = []

        for tech, versions in grouped.items():

            if len(versions) > 1:

                ordered = sorted(
                    versions,
                    key=version.parse,
                    reverse=True
                )

                warnings.append(
                    {
                        "technology": tech,
                        "latest": ordered[0],
                        "older": ordered[1:]
                    }
                )

        return warnings