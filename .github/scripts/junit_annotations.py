"""Print GitHub Actions error annotations for failed tests in a JUnit XML report.

Annotations show on the run page and through the public checks API, so a failure can be
read without access to the full job log.

Usage: python junit_annotations.py pytest-junit.xml
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET


def _escape(text: str) -> str:
    # Workflow-command escaping for the message part.
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def main(path: str) -> int:
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as exc:
        print(f"::warning::No JUnit report to annotate ({exc})")
        return 0
    failures = 0
    for case in root.iter("testcase"):
        for kind in ("failure", "error"):
            node = case.find(kind)
            if node is None:
                continue
            failures += 1
            name = f"{case.get('classname', '')}::{case.get('name', '')}"
            detail = (node.get("message") or "") + "\n" + (node.text or "")
            # Keep the tail: the assertion and the frame that raised it are at the end.
            detail = detail.strip()[-3000:]
            print(f"::error title={kind}: {name}::{_escape(detail)}")
    print(f"{failures} failed test(s) annotated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1] if len(sys.argv) > 1 else "pytest-junit.xml"))
