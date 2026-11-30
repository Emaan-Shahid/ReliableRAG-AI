class CitationFormatter:
    """
    Formats retrieval metadata into a readable
    reliability report.
    """

    def __init__(self):
        pass

    def format(self, documents, warnings=None):

        report = []

        report.append("=" * 60)
        report.append("RELIABILITY REPORT")
        report.append("=" * 60)

        if not documents:
            report.append("No supporting documentation found.")
            return "\n".join(report)

        latest = documents[0]["metadata"]

        report.append(f"Technology : {latest.get('technology', 'Unknown')}")
        report.append(f"Version    : {latest.get('version', 'Unknown')}")
        report.append(f"Source     : {latest.get('source', 'Unknown')}")

        if warnings:

            report.append("\nOlder Versions Detected:")

            for version in warnings[0].get("older", []):
                report.append(f"  • {version}")

            report.append("\nStatus : ✓ Latest documentation selected")

        else:

            report.append("\nStatus : ✓ No outdated versions detected")

        return "\n".join(report)