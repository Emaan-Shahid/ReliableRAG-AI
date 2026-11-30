from rag.retrieval.version_ranker import VersionRanker


ranker = VersionRanker()


versions = [
    "0.95.0",
    "0.100.0",
    "0.110.0",
    "0.99.0"
]


print(
    "Latest:",
    ranker.get_latest_version(
        versions
    )
)


print(
    "Ranking:",
    ranker.rank_versions(
        versions
    )
)