"""
Checks a built site (mkdocs build -d DIR) for same-page links whose target id does not
exist; MkDocs validates links between pages but not anchors within one.

Usage: python docs/check_site.py DIR
"""
import html.parser
import pathlib
import sys


class Page(html.parser.HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: set[str] = set()
        self.anchors: set[str] = set()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("id"):
            self.ids.add(attrs["id"])
        href = attrs.get("href") or ""
        if tag == "a" and href.startswith("#") and len(href) > 1:
            self.anchors.add(href[1:])


def main() -> int:
    problems = []
    for path in sorted(pathlib.Path(sys.argv[1]).rglob("*.html")):
        page = Page()
        page.feed(path.read_text(encoding="utf-8"))
        problems += [f"{path}: #{a}" for a in sorted(page.anchors - page.ids)]
    for problem in problems:
        print(f"broken same-page link: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
