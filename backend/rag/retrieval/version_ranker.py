from packaging import version


class VersionRanker:
    """
    Selects the most relevant version
    from available document versions.
    """


    def __init__(self):
        pass


    def get_latest_version(
        self,
        versions
    ):
        """
        Returns newest version.

        Example:

        Input:
        [
          "0.95.0",
          "0.100.0",
          "0.110.0"
        ]

        Output:
        "0.110.0"
        """

        clean_versions = []


        for v in versions:

            try:

                clean_versions.append(
                    version.parse(v)
                )

            except:
                continue


        if not clean_versions:
            return None


        latest = max(
            clean_versions
        )


        return str(latest)



    def rank_versions(
        self,
        versions
    ):
        """
        Sort versions newest first.
        """

        valid_versions = []


        for v in versions:

            try:

                valid_versions.append(
                    version.parse(v)
                )

            except:
                continue


        valid_versions.sort(
            reverse=True
        )


        return [
            str(v)
            for v in valid_versions
        ]